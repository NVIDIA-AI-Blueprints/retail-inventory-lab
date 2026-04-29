"""Ray Tune trainable wrapping the PPO training loop.

Each trial receives a ``trial_config`` dict from Ray Tune containing:
- sampled hyperparameters (dotted-path keys)
- ``_experiment_yaml``: path to the base experiment YAML
- ``_tuning_config``: serialized TuningConfig for metric/checkpoint settings

The trainable loads the experiment config, applies hyperparameter overrides,
builds the environment and policy, and runs PPO training while reporting
metrics to Ray Tune after each update cycle.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def ppo_trainable(config: dict[str, Any]) -> None:
    """Ray Tune function trainable that runs the PPO training loop.

    This function is called by Ray Tune for each trial. It:
    1. Loads the base experiment config
    2. Applies hyperparameter overrides from the search space
    3. Builds environment, policy, and trainer
    4. Runs training, reporting metrics to Ray Tune at each update

    Parameters
    ----------
    config:
        Trial config from Ray Tune. Contains sampled hyperparameters
        plus internal keys prefixed with ``_``.
    """
    from ray import tune
    from ray.tune import Checkpoint
    from ray.tune import report as tune_report

    from inventory_lab.config.experiment import load_experiment
    from inventory_lab.config.simulator import resolve_device
    from inventory_lab.envs.vec_env import InventoryVecEnv
    from inventory_lab.graph.compiler import compile_graph
    from inventory_lab.policies.mlp_policy import MLPPolicy
    from inventory_lab.sim.costs import CostModule
    from inventory_lab.sim.demand import DemandSampler
    from inventory_lab.sim.lead_time import LeadTimeModule
    from inventory_lab.tracking.tracker import create_tracker
    from inventory_lab.training.ppo import PPOConfig, PPOTrainer

    # Extract internal keys (pop so they don't pollute hp_overrides)
    experiment_yaml = Path(config.pop("_experiment_yaml"))
    config.pop("_tuning_metric", None)
    config.pop("_tuning_mode", None)
    # Fixed overrides are not part of the search space but force specific
    # config values (e.g., tiny total_steps for testing).
    fixed_overrides: dict[str, Any] = config.pop("_fixed_overrides", {})
    # Phase 5: parent sweep run id + sweep name. The parent id is set
    # as the ``mlflow.parentRunId`` tag on this trial's MLflow run so
    # the trial nests under the sweep parent across processes.
    mlflow_parent_run_id: str | None = config.pop("_mlflow_parent_run_id", None)
    sweep_name: str | None = config.pop("_sweep_name", None)

    # Remaining keys are hyperparameter overrides
    hp_overrides = config

    # Load and override experiment config
    exp_config = load_experiment(experiment_yaml)

    # Apply hyperparameter overrides from search space
    all_overrides = {**hp_overrides, **fixed_overrides}
    exp_config = _apply_hp_overrides(exp_config, all_overrides)

    # Resolve device and compile graph
    device = exp_config.simulator.device
    if device.startswith("cuda"):
        device = resolve_device(device)
    graph = compile_graph(exp_config.network, device=device)

    # Build tracker for this trial
    tracker = create_tracker(exp_config.tracking)
    trial_name = tune.get_context().get_trial_name() or "trial"

    start_kwargs = _build_trial_start_kwargs(
        trial_name=trial_name,
        hp_overrides=hp_overrides,
        sweep_name=sweep_name,
        mlflow_parent_run_id=mlflow_parent_run_id,
        tracking_config=exp_config.tracking,
    )
    tracker.start_run(**start_kwargs)

    try:
        # Build simulator components
        cost_module = CostModule(exp_config.cost, graph, device=device)
        demand_sampler = DemandSampler(exp_config.demand, graph, device=device)
        lead_time_module = LeadTimeModule(exp_config.lead_time, graph, device=device)

        # Build environment
        sim_cfg = exp_config.simulator
        env = InventoryVecEnv(
            num_envs=sim_cfg.num_envs,
            episode_length=sim_cfg.episode_horizon,
            graph=graph,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            device=device,
            seed=exp_config.metadata.seed,
        )

        # Build policy
        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        assert obs_shape is not None and act_shape is not None
        policy_cfg = exp_config.training.policy
        policy = MLPPolicy(
            obs_dim=obs_shape[-1],
            action_dim=act_shape[-1],
            hidden_sizes=policy_cfg.hidden_sizes,
            activation=policy_cfg.activation,
        ).to(device)

        # Build PPO config via the shared factory (single source of truth);
        # override fields that Ray Tune owns: checkpointing and ASHA-driven
        # early stopping.
        ppo_cfg = PPOConfig.from_training_config(
            exp_config.training,
            device=device,
            seed=exp_config.metadata.seed,
            checkpoint_dir=None,
            checkpoint_every_updates=0,
            early_stop_patience=0,
        )

        trainer = PPOTrainer(env=env, policy=policy, config=ppo_cfg)

        # Run training loop manually to report per-update metrics to Ray Tune
        steps_per_rollout = ppo_cfg.rollout_length * env.num_envs
        num_updates = ppo_cfg.total_steps // steps_per_rollout

        if num_updates == 0:
            raise ValueError(
                f"total_steps ({ppo_cfg.total_steps}) < steps per rollout ({steps_per_rollout})"
            )

        obs, _ = env.reset(seed=ppo_cfg.seed)

        for update in range(1, num_updates + 1):
            trainer._update_lr(update, num_updates)
            obs = trainer.collect_rollout(obs)
            update_metrics = trainer.update()

            env_steps = update * steps_per_rollout
            update_metrics["env_steps"] = float(env_steps)
            update_metrics["update"] = float(update)

            # Periodic evaluation
            if ppo_cfg.eval_every_updates > 0 and update % ppo_cfg.eval_every_updates == 0:
                eval_metrics = trainer.evaluate(
                    num_episodes=ppo_cfg.eval_episodes,
                    seed=ppo_cfg.seed + update,
                )
                update_metrics.update(eval_metrics)

            # Log to tracker
            tracker.log_metrics(update_metrics, step=env_steps)

            # Report to Ray Tune (with checkpoint)
            report_metrics = {k: v for k, v in update_metrics.items()}
            report_metrics["training_iteration"] = update

            # Save checkpoint for Ray Tune
            if update % max(num_updates // 10, 1) == 0 or update == num_updates:
                import tempfile

                with tempfile.TemporaryDirectory() as tmpdir:
                    ckpt_path = Path(tmpdir) / "checkpoint.pt"
                    trainer.save_checkpoint(ckpt_path, update, env_steps)
                    checkpoint = Checkpoint.from_directory(tmpdir)
                    tune_report(report_metrics, checkpoint=checkpoint)
            else:
                tune_report(report_metrics)

    finally:
        tracker.end_run()


def ppo_train_ddp_worker(config: dict[str, Any]) -> None:
    """Ray Train worker for one DDP-backed Tune trial.

    This worker is launched by ``ray.train.torch.TorchTrainer`` when a sweep
    config requests ``gpus_per_trial > 1``. Ray Train owns process launch and
    rendezvous; the existing inventory-lab distributed module consumes the
    standard ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK`` environment that Ray
    exposes to each worker.
    """
    from ray.train import Checkpoint
    from ray.train import get_context as ray_train_context
    from ray.train import report as ray_report

    from inventory_lab.config.experiment import load_experiment
    from inventory_lab.config.simulator import resolve_device
    from inventory_lab.distributed import SEED_STRIDE, broadcast_object, init_distributed
    from inventory_lab.envs.actions import NonNegativityMethod
    from inventory_lab.envs.vec_env import InventoryVecEnv
    from inventory_lab.graph.compiler import compile_graph
    from inventory_lab.policies.mlp_policy import MLPPolicy
    from inventory_lab.run import _apply_capacity_config, _build_tracker
    from inventory_lab.sim.costs import CostModule
    from inventory_lab.sim.demand import DemandSampler
    from inventory_lab.sim.lead_time import LeadTimeModule
    from inventory_lab.sim.state import build_initial_inventory_fn
    from inventory_lab.training.ppo import PPOConfig, PPOTrainer

    experiment_yaml = Path(config.pop("_experiment_yaml"))
    config.pop("_tuning_metric", None)
    config.pop("_tuning_mode", None)
    fixed_overrides: dict[str, Any] = config.pop("_fixed_overrides", {})
    mlflow_parent_run_id: str | None = config.pop("_mlflow_parent_run_id", None)
    sweep_name: str | None = config.pop("_sweep_name", None)
    config.pop("_gpus_per_trial", None)

    hp_overrides = config
    exp_config = load_experiment(experiment_yaml)
    all_overrides = {**hp_overrides, **fixed_overrides}
    exp_config = _apply_hp_overrides(exp_config, all_overrides)

    dist_info = init_distributed(exp_config.simulator.device)
    device = (
        f"cuda:{dist_info.local_rank}"
        if dist_info.is_distributed
        else exp_config.simulator.device
    )
    if device.startswith("cuda"):
        device = resolve_device(device)

    graph = compile_graph(exp_config.network, device=device)
    _apply_capacity_config(graph, exp_config)

    tracker = _build_tracker(exp_config, dist_info)
    trial_name = ray_train_context().get_trial_id() or "trial"
    start_kwargs = _build_trial_start_kwargs(
        trial_name=trial_name,
        hp_overrides=hp_overrides,
        sweep_name=sweep_name,
        mlflow_parent_run_id=mlflow_parent_run_id,
        tracking_config=exp_config.tracking,
    )
    tracker.start_run(**start_kwargs)

    try:
        cost_module = CostModule(exp_config.cost, graph, device=device)
        demand_sampler = DemandSampler(exp_config.demand, graph, device=device)
        lead_time_module = LeadTimeModule(exp_config.lead_time, graph, device=device)

        sim_cfg = exp_config.simulator
        if dist_info.is_distributed and sim_cfg.num_envs % dist_info.world_size != 0:
            raise ValueError(
                "simulator.num_envs must be divisible by WORLD_SIZE for DDP-per-trial "
                f"sweeps (got num_envs={sim_cfg.num_envs}, "
                f"world_size={dist_info.world_size})."
            )
        per_rank_envs = (
            sim_cfg.num_envs // dist_info.world_size
            if dist_info.is_distributed
            else sim_cfg.num_envs
        )
        rank_seed = exp_config.metadata.seed + dist_info.rank * SEED_STRIDE
        action_cfg = exp_config.training.action
        initial_inv_fn = build_initial_inventory_fn(
            sim_cfg,
            graph,
            device,
            policy_config=exp_config.policy,
        )

        env = InventoryVecEnv(
            num_envs=per_rank_envs,
            episode_length=sim_cfg.episode_horizon,
            graph=graph,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            device=device,
            seed=rank_seed,
            action_method=NonNegativityMethod(action_cfg.method),
            action_scale=action_cfg.scale,
            action_round_to_int=action_cfg.round_to_int,
            initial_inventory_fn=initial_inv_fn,
        )

        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        assert obs_shape is not None and act_shape is not None
        policy_cfg = exp_config.training.policy
        policy = MLPPolicy(
            obs_dim=obs_shape[-1],
            action_dim=act_shape[-1],
            hidden_sizes=policy_cfg.hidden_sizes,
            activation=policy_cfg.activation,
        ).to(device)

        ppo_cfg = PPOConfig.from_training_config(
            exp_config.training,
            device=device,
            seed=rank_seed,
            checkpoint_dir=None,
            checkpoint_every_updates=0,
            early_stop_patience=0,
        )
        trainer = PPOTrainer(
            env=env,
            policy=policy,
            config=ppo_cfg,
            tracker=tracker,
            dist_info=dist_info,
        )

        steps_per_rollout = ppo_cfg.rollout_length * env.num_envs * dist_info.world_size
        num_updates = ppo_cfg.total_steps // steps_per_rollout
        if num_updates == 0:
            raise ValueError(
                f"total_steps ({ppo_cfg.total_steps}) < steps per rollout ({steps_per_rollout})"
            )

        obs, _ = env.reset(seed=ppo_cfg.seed)

        for update in range(1, num_updates + 1):
            trainer._update_lr(update, num_updates)
            obs = trainer.collect_rollout(obs)
            update_metrics = trainer.update()

            env_steps = update * steps_per_rollout
            update_metrics["env_steps"] = float(env_steps)
            update_metrics["update"] = float(update)
            update_metrics.update(trainer._drain_completed_episode_metrics())
            update_metrics.update(trainer._drain_completed_kpi_metrics())

            if ppo_cfg.eval_every_updates > 0 and update % ppo_cfg.eval_every_updates == 0:
                if dist_info.rank == 0:
                    eval_metrics = trainer.evaluate(
                        num_episodes=ppo_cfg.eval_episodes,
                        seed=ppo_cfg.seed + update,
                    )
                else:
                    eval_metrics = {}
                update_metrics.update(broadcast_object(eval_metrics, src=0))

            if dist_info.rank == 0:
                tracker.log_metrics(update_metrics, step=env_steps)

            report_metrics = {k: v for k, v in update_metrics.items()}
            report_metrics["training_iteration"] = update

            checkpoint = None
            should_checkpoint = update % max(num_updates // 10, 1) == 0 or update == num_updates
            if should_checkpoint and dist_info.rank == 0:
                import tempfile

                with tempfile.TemporaryDirectory() as tmpdir:
                    ckpt_path = Path(tmpdir) / "checkpoint.pt"
                    trainer.save_checkpoint(ckpt_path, update, env_steps)
                    checkpoint = Checkpoint.from_directory(tmpdir)
                    ray_report(report_metrics, checkpoint=checkpoint)
            else:
                ray_report(report_metrics)
    finally:
        tracker.end_run()


def _apply_hp_overrides(
    config: Any,
    overrides: dict[str, Any],
) -> Any:
    """Apply dotted-path hyperparameter overrides to an ExperimentConfig.

    Rebuilds the config through its dict representation so Pydantic
    re-validates the modified fields.
    """
    from inventory_lab.config.experiment import ExperimentConfig
    from inventory_lab.tuning.search_space import apply_overrides

    # Convert to dict, apply overrides, rebuild
    config_dict = config.model_dump()
    config_dict = apply_overrides(config_dict, overrides)
    return ExperimentConfig.model_validate(config_dict)


def _flat_overrides(overrides: dict[str, Any]) -> dict[str, str]:
    """Flatten override values to strings for tracker params."""
    return {k: str(v) for k, v in overrides.items()}


def _build_trial_start_kwargs(
    trial_name: str,
    hp_overrides: dict[str, Any],
    sweep_name: str | None,
    mlflow_parent_run_id: str | None,
    tracking_config: Any,
) -> dict[str, Any]:
    """Build the ``tracker.start_run`` kwargs for a sweep trial.

    Phase 5 contract:

    - ``mlflow.parentRunId`` tag links the child trial run to the parent
      sweep run across processes (Ray workers don't share the driver's
      MLflow active-run state).
    - ``sweep`` / ``sweep.name`` tags make sweep membership filterable
      in the MLflow UI.
    - The TensorBoard ``log_dir`` for the trial nests under
      ``<base_log_dir>/<sweep_name>/<trial_name>/`` so a single
      ``tensorboard --logdir runs/<sweep_name>/`` shows all N trials
      side-by-side in real time. Skipped when no sweep_name (non-sweep
      callers) or TB is disabled — preserves prior behavior.
    """
    tb_log_dir: str | None = None
    if sweep_name and tracking_config is not None and tracking_config.tensorboard.enabled:
        tb_log_dir = str(
            Path(tracking_config.tensorboard.log_dir) / sweep_name / trial_name,
        )

    trial_tags: dict[str, str] = {"trial_name": trial_name}
    if sweep_name:
        trial_tags["sweep.name"] = sweep_name
        trial_tags["sweep"] = "child"
    if mlflow_parent_run_id:
        trial_tags["mlflow.parentRunId"] = mlflow_parent_run_id

    return {
        "run_name": f"sweep_{trial_name}",
        "params": {**_flat_overrides(hp_overrides), "trial_name": trial_name},
        "log_dir": tb_log_dir,
        "tags": trial_tags,
    }


__all__ = ["ppo_train_ddp_worker", "ppo_trainable"]
