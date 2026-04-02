"""Experiment orchestration functions.

Each ``run_*`` function takes a path to an experiment YAML, loads and validates
the config, compiles the graph, and delegates to the appropriate subsystem.

These are the backend for the CLI commands defined in ``cli.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from inventory_lab.config.experiment import (
    ExperimentConfig,
    load_experiment,
    validate_experiment_consistency,
)
from inventory_lab.config.simulator import resolve_device
from inventory_lab.evaluation.manifest import build_manifest
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.tracking.tracker import CompositeTracker, create_tracker

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_and_validate(
    experiment_config: ExperimentConfig,
) -> tuple[str, CompiledGraph]:
    """Resolve device, compile graph, and run consistency checks.

    Returns (device, graph).
    """
    device = experiment_config.simulator.device
    if device.startswith("cuda"):
        device = resolve_device(device)

    graph = compile_graph(experiment_config.network, device=device)

    errors = validate_experiment_consistency(experiment_config, graph)
    if errors:
        details = "\n".join(f"  - {msg}" for msg in errors)
        raise ValueError(
            f"Experiment config is inconsistent with compiled graph:\n{details}"
        )

    return device, graph


def _build_tracker(config: ExperimentConfig) -> CompositeTracker:
    """Build a tracker from the experiment config."""
    return create_tracker(config.tracking)


def _config_params(config: ExperimentConfig) -> dict[str, Any]:
    """Extract a flat dictionary of config parameters for tracking."""
    params: dict[str, Any] = {
        "experiment_name": config.metadata.name,
        "seed": config.metadata.seed,
        "device": config.simulator.device,
        "num_envs": config.simulator.num_envs,
        "episode_horizon": config.simulator.episode_horizon,
        "demand_family": config.demand.family,
        "lead_time_mode": config.lead_time.mode,
        "policy_family": config.policy.family,
    }
    # Training params (if present)
    t = config.training.training
    params["algorithm"] = config.training.algorithm
    params["total_steps"] = t.total_steps
    params["rollout_length"] = t.rollout_length
    params["minibatch_size"] = t.minibatch_size
    params["gamma"] = t.gamma
    params["gae_lambda"] = t.gae_lambda
    params["clip_ratio"] = t.clip_ratio
    params["lr"] = config.training.optimizer.lr
    return params


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def run_validate(experiment_yaml: Path) -> ExperimentConfig:
    """Load, validate, and cross-check an experiment config.

    Performs all validation that can happen before GPU allocation:
    Pydantic schema, path existence, and consistency with the compiled graph.

    Returns the validated ExperimentConfig.
    """
    config = load_experiment(experiment_yaml)
    _log.info("Config loaded: %s", config.metadata.name)

    _device, _graph = _resolve_and_validate(config)
    _log.info("Validation passed (device=%s, nodes=%d, edges=%d)",
              _device, _graph.num_nodes, _graph.num_edges)

    return config


# ---------------------------------------------------------------------------
# baseline
# ---------------------------------------------------------------------------


def run_baseline(
    experiment_yaml: Path,
    output_dir: str | Path | None = None,
    store_trajectories: bool = False,
) -> Any:
    """Run (s,S) baseline Monte Carlo evaluation.

    Returns a :class:`~inventory_lab.evaluation.monte_carlo.MonteCarloResult`.
    """
    from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
    from inventory_lab.evaluation.reporting import print_summary_table, save_results

    config = load_experiment(experiment_yaml)
    _log.info("Running baseline evaluation: %s", config.metadata.name)

    tracker = _build_tracker(config)
    tracker.start_run(
        run_name=f"baseline_{config.metadata.name}",
        params=_config_params(config),
    )

    manifest = build_manifest(
        config, run_type="baseline", device=config.simulator.device, tracker=tracker,
    )

    try:
        result = run_monte_carlo_evaluation(config, store_trajectories=store_trajectories)

        print_summary_table(result)

        # Log evaluation summary to tracker
        tracker.log_summary(result.summary)

        manifest.finalize(wall_clock_seconds=result.wall_clock_seconds)

        results_dir = save_results(result, output_dir=output_dir, manifest=manifest)
        if results_dir is not None:
            _log.info("Results saved to %s", results_dir)
            tracker.log_artifact(results_dir / "summary.json")
            tracker.log_artifact(results_dir / "manifest.json")
    finally:
        tracker.end_run()

    return result


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


def run_train(
    experiment_yaml: Path,
    output_dir: str | Path | None = None,
) -> Any:
    """Run PPO training.

    Returns :class:`~inventory_lab.training.ppo.TrainMetrics`.
    """
    from inventory_lab.envs.vec_env import InventoryVecEnv
    from inventory_lab.policies.mlp_policy import MLPPolicy
    from inventory_lab.sim.costs import CostModule
    from inventory_lab.sim.demand import DemandSampler
    from inventory_lab.sim.lead_time import LeadTimeModule
    from inventory_lab.training.ppo import PPOConfig, PPOTrainer

    config = load_experiment(experiment_yaml)
    _log.info("Running PPO training: %s", config.metadata.name)

    device, graph = _resolve_and_validate(config)

    tracker = _build_tracker(config)
    tracker.start_run(
        run_name=f"train_{config.metadata.name}",
        params=_config_params(config),
    )

    manifest = build_manifest(
        config, run_type="train", device=device, tracker=tracker,
    )

    try:
        # Build simulator components
        cost_module = CostModule(config.cost, graph, device=device)
        demand_sampler = DemandSampler(config.demand, graph, device=device)
        lead_time_module = LeadTimeModule(config.lead_time, graph, device=device)

        # Build environment
        sim_cfg = config.simulator
        env = InventoryVecEnv(
            num_envs=sim_cfg.num_envs,
            episode_length=sim_cfg.episode_horizon,
            graph=graph,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            device=device,
            seed=config.metadata.seed,
        )

        # Build policy
        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        assert obs_shape is not None and act_shape is not None
        policy_cfg = config.training.policy
        policy = MLPPolicy(
            obs_dim=obs_shape[-1],
            action_dim=act_shape[-1],
            hidden_sizes=policy_cfg.hidden_sizes,
            activation=policy_cfg.activation,
        ).to(device)

        # Build PPO config from experiment training config
        t = config.training.training
        o = config.training.optimizer
        r = config.training.runtime
        checkpoint_dir = str(output_dir) if output_dir is not None else None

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
            checkpoint_dir=checkpoint_dir,
            checkpoint_every_updates=r.checkpoint_every_updates or 50 if r else 50,
            log_every_updates=r.log_every_updates or 10 if r else 10,
            eval_every_updates=r.eval_every_updates or 0 if r else 0,
            eval_episodes=r.eval_episodes or 10 if r else 10,
            early_stop_patience=r.early_stop_patience or 0 if r else 0,
            seed=config.metadata.seed,
        )

        trainer = PPOTrainer(env=env, policy=policy, config=ppo_cfg)
        metrics = trainer.train()

        # Log final training metrics
        if metrics.update_metrics:
            last = metrics.update_metrics[-1]
            tracker.log_metrics(last, step=metrics.total_env_steps)
        tracker.log_metrics({
            "train/total_updates": float(metrics.total_updates),
            "train/total_env_steps": float(metrics.total_env_steps),
            "train/throughput_steps_per_sec": metrics.throughput_steps_per_sec,
            "train/wall_time_seconds": metrics.wall_time_seconds,
        })

        _log.info(
            "Training complete: %d updates, %d env steps, %.1f steps/s",
            metrics.total_updates,
            metrics.total_env_steps,
            metrics.throughput_steps_per_sec,
        )

        manifest.finalize(wall_clock_seconds=metrics.wall_time_seconds)
        manifest.extra["total_updates"] = metrics.total_updates
        manifest.extra["total_env_steps"] = metrics.total_env_steps
        manifest.extra["throughput_steps_per_sec"] = metrics.throughput_steps_per_sec
        if checkpoint_dir:
            manifest_path = manifest.save(Path(checkpoint_dir))
            tracker.log_artifact(manifest_path)
    finally:
        tracker.end_run()

    return metrics


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


def run_evaluate(
    experiment_yaml: Path,
    checkpoint: Path,
    output_dir: str | Path | None = None,
    store_trajectories: bool = False,
) -> Any:
    """Evaluate a trained policy checkpoint via Monte Carlo rollouts.

    Loads the checkpoint, builds the environment, and runs evaluation episodes
    using the trained policy instead of the (s,S) baseline.

    Returns a list of per-episode record dicts.
    """
    import math
    import statistics

    import torch

    from inventory_lab.envs.vec_env import InventoryVecEnv
    from inventory_lab.policies.mlp_policy import MLPPolicy
    from inventory_lab.sim.costs import CostModule
    from inventory_lab.sim.demand import DemandSampler
    from inventory_lab.sim.lead_time import LeadTimeModule
    from inventory_lab.training.rollout_buffer import RunningMeanStd

    config = load_experiment(experiment_yaml)
    _log.info("Evaluating checkpoint: %s", checkpoint)

    device, graph = _resolve_and_validate(config)

    tracker = _build_tracker(config)
    tracker.start_run(
        run_name=f"evaluate_{config.metadata.name}",
        params=_config_params(config),
    )

    manifest = build_manifest(
        config,
        run_type="evaluate",
        device=device,
        tracker=tracker,
        extra={"checkpoint": str(checkpoint)},
    )

    try:
        # Build simulator components
        cost_module = CostModule(config.cost, graph, device=device)
        demand_sampler = DemandSampler(config.demand, graph, device=device)
        lead_time_module = LeadTimeModule(config.lead_time, graph, device=device)

        # Build environment (for shape info)
        sim_cfg = config.simulator
        env = InventoryVecEnv(
            num_envs=sim_cfg.num_envs,
            episode_length=sim_cfg.episode_horizon,
            graph=graph,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            device=device,
            seed=config.metadata.seed,
        )

        # Load policy from checkpoint
        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        assert obs_shape is not None and act_shape is not None
        policy_cfg = config.training.policy
        policy = MLPPolicy(
            obs_dim=obs_shape[-1],
            action_dim=act_shape[-1],
            hidden_sizes=policy_cfg.hidden_sizes,
            activation=policy_cfg.activation,
        ).to(device)

        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy_state_dict"])
        policy.eval()
        _log.info("Loaded checkpoint from step %s", ckpt.get("env_steps", "unknown"))

        # Restore observation normalizer from checkpoint (if present).
        obs_normalizer: RunningMeanStd | None = None
        if "obs_normalizer" in ckpt:
            on = ckpt["obs_normalizer"]
            obs_normalizer = RunningMeanStd(
                shape=tuple(on["mean"].shape), device=device,
            )
            obs_normalizer.mean = on["mean"].to(device)
            obs_normalizer.var = on["var"].to(device)
            obs_normalizer.count = on["count"].to(device)

        # Run evaluation rollouts using the trained policy.
        # Uses the same batched pattern as PPOTrainer.evaluate(): all
        # num_envs environments run in parallel with auto-reset, and
        # completed episodes are collected as they terminate.
        eval_cfg = config.evaluation
        seeds = eval_cfg.seeds
        num_episodes = eval_cfg.num_episodes
        episodes_per_seed = math.ceil(num_episodes / len(seeds))

        # On-device accumulators — single host transfer at the end.
        cost_batches: list[torch.Tensor] = []
        seed_batches: list[list[float]] = []
        all_episode_records: list[dict[str, float]] = []
        completed = 0

        for _seed_idx, seed in enumerate(seeds):
            if completed >= num_episodes:
                break
            remaining = num_episodes - completed
            eps_this_seed = min(episodes_per_seed, remaining)

            obs, _ = env.reset(seed=seed)
            current_returns = torch.zeros(env.num_envs, device=device)
            seed_completed = 0

            with torch.no_grad():
                while seed_completed < eps_this_seed:
                    policy_obs = obs
                    if obs_normalizer is not None:
                        policy_obs = obs_normalizer.normalize(obs)
                    action_mean, _value = policy(policy_obs)
                    obs, reward, terminated, _truncated, info = env.step(
                        action_mean
                    )
                    current_returns += reward

                    if terminated.any():
                        done_idx = terminated.nonzero(as_tuple=False).squeeze(-1)
                        n_done = done_idx.numel()
                        take = min(n_done, eps_this_seed - seed_completed)
                        done_idx = done_idx[:take]

                        # Collect costs on-device, defer host transfer
                        if "kpis" in info and "total_cost" in info["kpis"]:
                            cost_batches.append(
                                info["kpis"]["total_cost"][done_idx].clone()
                            )
                        else:
                            cost_batches.append(
                                (-current_returns[done_idx]).clone()
                            )

                        seed_batches.append(
                            [float(seed)] * take
                        )
                        current_returns[done_idx] = 0.0
                        seed_completed += take

            completed += seed_completed

        # Single host transfer: build per-episode records
        if cost_batches:
            all_costs = torch.cat(cost_batches).cpu().tolist()
            all_seeds: list[float] = []
            for sb in seed_batches:
                all_seeds.extend(sb)
            for ep_idx, (cost_val, seed_val) in enumerate(
                zip(all_costs, all_seeds, strict=True)
            ):
                all_episode_records.append({
                    "episode_id": float(ep_idx),
                    "seed": seed_val,
                    "total_cost": cost_val,
                })

        all_episode_records = all_episode_records[:num_episodes]

        # Log evaluation metrics to tracker
        if all_episode_records:
            costs = [r["total_cost"] for r in all_episode_records]
            mean_cost = statistics.mean(costs)
            std_cost = statistics.stdev(costs) if len(costs) > 1 else 0.0
            tracker.log_metrics({
                "eval/mean_cost": mean_cost,
                "eval/std_cost": std_cost,
                "eval/num_episodes": float(len(costs)),
            })
            _log.info(
                "Evaluation: %d episodes, mean cost=%.2f, std=%.2f",
                len(costs), mean_cost, std_cost,
            )
            manifest.extra["mean_cost"] = mean_cost
            manifest.extra["std_cost"] = std_cost
            manifest.extra["num_episodes"] = len(costs)

        manifest.finalize()
        if output_dir is not None:
            manifest_path = manifest.save(Path(output_dir))
            tracker.log_artifact(manifest_path)
    finally:
        tracker.end_run()

    return all_episode_records


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------


def run_sweep(
    sweep_yaml: Path,
    output_dir: str | None = None,
) -> Any:
    """Run a Ray Tune hyperparameter sweep.

    Returns :class:`~inventory_lab.tuning.sweep.SweepResult`.
    """
    from inventory_lab.tuning.sweep import run_sweep as _run_sweep

    return _run_sweep(sweep_yaml, output_dir=output_dir)


__all__ = [
    "run_baseline",
    "run_evaluate",
    "run_sweep",
    "run_train",
    "run_validate",
]
