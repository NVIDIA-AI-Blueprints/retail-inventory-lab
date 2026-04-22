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
    from ray.train import Checkpoint
    from ray.train import report as ray_report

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

        # Build PPO config
        t = exp_config.training.training
        o = exp_config.training.optimizer
        r = exp_config.training.runtime
        ppo_cfg = PPOConfig(
            total_steps=t.total_steps,
            rollout_length=t.rollout_length,
            minibatch_size=t.minibatch_size,
            update_epochs=t.update_epochs,
            gamma=t.gamma,
            gae_lambda=t.gae_lambda,
            clip_ratio=t.clip_ratio,
            value_loss_coef=t.value_loss_coef,
            entropy_coef=t.entropy_coef,
            max_grad_norm=t.max_grad_norm or 0.5,
            normalize_advantages=(
                t.normalize_advantages if t.normalize_advantages is not None else True
            ),
            normalize_rewards=(
                t.normalize_rewards if t.normalize_rewards is not None else True
            ),
            normalize_observations=(
                t.normalize_observations if t.normalize_observations is not None else True
            ),
            lr=o.lr,
            lr_schedule=o.lr_schedule or "linear",
            eps=o.eps or 1e-8,
            device=device,
            # Checkpointing handled by Ray Tune
            checkpoint_dir=None,
            checkpoint_every_updates=0,
            log_every_updates=r.log_every_updates or 10 if r else 10,
            eval_every_updates=r.eval_every_updates or 0 if r else 0,
            eval_episodes=r.eval_episodes or 10 if r else 10,
            early_stop_patience=0,  # ASHA handles early stopping
            seed=exp_config.metadata.seed,
        )

        trainer = PPOTrainer(env=env, policy=policy, config=ppo_cfg)

        # Run training loop manually to report per-update metrics to Ray Tune
        steps_per_rollout = ppo_cfg.rollout_length * env.num_envs
        num_updates = ppo_cfg.total_steps // steps_per_rollout

        if num_updates == 0:
            raise ValueError(
                f"total_steps ({ppo_cfg.total_steps}) < steps per rollout "
                f"({steps_per_rollout})"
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
            if (
                ppo_cfg.eval_every_updates > 0
                and update % ppo_cfg.eval_every_updates == 0
            ):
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
    if (
        sweep_name
        and tracking_config is not None
        and tracking_config.tensorboard.enabled
    ):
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


__all__ = ["ppo_trainable"]
