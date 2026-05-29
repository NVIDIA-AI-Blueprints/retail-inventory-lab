"""Experiment orchestration functions.

Each ``run_*`` function takes a path to an experiment YAML, loads and validates
the config, compiles the graph, and delegates to the appropriate subsystem.

These are the backend for the CLI commands defined in ``cli.py``.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import torch

from inventory_lab.config.discovery import GateExecutionMode
from inventory_lab.config.experiment import (
    ExperimentConfig,
    load_experiment,
    validate_experiment_consistency,
)
from inventory_lab.config.simulator import resolve_device
from inventory_lab.distributed import (
    SEED_STRIDE,
    DistInfo,
    all_gather_object,
    broadcast_object,
    format_env_snapshot,
    init_distributed,
    nccl_env_snapshot,
)
from inventory_lab.distributed import (
    barrier as dist_barrier,
)
from inventory_lab.evaluation.manifest import build_manifest
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.state import build_initial_inventory_fn
from inventory_lab.tracking.tracker import CompositeTracker, create_tracker

_log = logging.getLogger(__name__)
TRAIN_METRICS_FILENAME = "train_metrics.json"
_NAT_WORKFLOW_CONFIG_DEPRECATION = (
    "--nat-workflow-config is deprecated; use --agent-workflow-config. "
    "It routes to the NAT compatibility adapter only when a legacy NAT workflow "
    "path or executor is explicitly supplied."
)


def train_metrics_payload(metrics: Any) -> dict[str, Any]:
    """Serialize PPO training metrics for subprocess-backed workflows."""
    return {
        "schema_version": 1,
        "total_env_steps": int(metrics.total_env_steps),
        "total_updates": int(metrics.total_updates),
        "wall_time_seconds": float(metrics.wall_time_seconds),
        "throughput_steps_per_sec": float(metrics.throughput_steps_per_sec),
        "early_stopped": bool(metrics.early_stopped),
        "update_metrics": [dict(item) for item in metrics.update_metrics],
    }


def _write_train_metrics(checkpoint_dir: Path, metrics: Any) -> Path:
    path = checkpoint_dir / TRAIN_METRICS_FILENAME
    path.write_text(
        json.dumps(train_metrics_payload(metrics), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _resolve_agent_workflow_config_arg(
    agent_workflow_config: str | Path | None,
    nat_workflow_config: str | Path | None,
) -> Path | None:
    from inventory_lab.discovery.agent_runtime import resolve_agent_workflow_config_path

    if nat_workflow_config is not None:
        warnings.warn(_NAT_WORKFLOW_CONFIG_DEPRECATION, DeprecationWarning, stacklevel=3)
    return resolve_agent_workflow_config_path(agent_workflow_config, nat_workflow_config)


def _resolve_agent_executor_arg(agent_executor: Any | None, nat_executor: Any | None) -> Any | None:
    executors_conflict = (
        agent_executor is not None
        and nat_executor is not None
        and agent_executor is not nat_executor
    )
    if executors_conflict:
        raise ValueError("agent_executor and nat_executor must refer to the same executor")
    return agent_executor or nat_executor


def _resolve_preferred_alias_arg(
    preferred: Any | None,
    legacy: Any | None,
    *,
    preferred_name: str,
    legacy_name: str,
) -> Any | None:
    if preferred is not None and legacy is not None and preferred is not legacy:
        raise ValueError(f"{preferred_name} and {legacy_name} must refer to the same object")
    if legacy is not None:
        warnings.warn(
            f"{legacy_name} is deprecated; use {preferred_name}.",
            DeprecationWarning,
            stacklevel=3,
        )
    return preferred or legacy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_and_validate(
    experiment_config: ExperimentConfig,
    device_override: str | None = None,
) -> tuple[str, CompiledGraph]:
    """Resolve device, compile graph, and run consistency checks.

    Returns (device, graph).
    """
    device = device_override or experiment_config.simulator.device
    if device.startswith("cuda"):
        device = resolve_device(device)

    graph = compile_graph(experiment_config.network, device=device)

    # Apply node-level capacity constraints from simulator config (X1/X2).
    _apply_capacity_config(graph, experiment_config)

    errors = validate_experiment_consistency(experiment_config, graph)
    if errors:
        details = "\n".join(f"  - {msg}" for msg in errors)
        raise ValueError(f"Experiment config is inconsistent with compiled graph:\n{details}")

    return device, graph


def _apply_capacity_config(
    graph: CompiledGraph,
    config: ExperimentConfig,
) -> None:
    """Set node-level capacity tensors on the graph from experiment config.

    Applies supplier outbound capacity (X2) from ``simulator.supplier_model``
    and storage capacity (X1) from ``simulator.storage_capacity`` when present.
    """
    import torch

    sup = config.simulator.supplier_model
    if sup is not None and sup.mode == "capacitated" and sup.capacity_per_period is not None:
        graph.supplier_out_cap = torch.where(
            graph.supplier_mask,
            torch.tensor(sup.capacity_per_period, dtype=torch.float32, device=graph.device),
            graph.supplier_out_cap,
        )
        graph.has_finite_supplier_cap = True


def _build_tracker(
    config: ExperimentConfig,
    dist_info: DistInfo | None = None,
) -> CompositeTracker:
    """Build a tracker from the experiment config."""
    if dist_info is not None and dist_info.is_distributed and dist_info.rank != 0:
        return CompositeTracker([])
    return create_tracker(config.tracking)


def _log_distributed_environment(dist_info: DistInfo) -> None:
    """Log rendezvous and NCCL transport variables on rank 0."""
    if dist_info.is_distributed and dist_info.rank == 0:
        _log.info(
            "DDP/NCCL environment snapshot:\n%s",
            format_env_snapshot(nccl_env_snapshot()),
        )


def _probe_shared_checkpoint_dir(
    output_dir: str | Path,
    dist_info: DistInfo,
    experiment_name: str,
) -> dict[str, Any]:
    """Check that rank 0 can write and all ranks can read ``output_dir``.

    This preflights the shared directory used for checkpoints, TensorBoard
    events, and rank-0 artifacts in distributed training. It deliberately
    checks the cross-rank visibility property, not just local POSIX writability.
    """
    shared_dir = Path(output_dir)
    probe_id = f"{os.getpid()}-{uuid4().hex}" if dist_info.rank == 0 else ""
    probe_id = broadcast_object(probe_id, src=0)
    marker_path = shared_dir / f".inventory_lab_multinode_probe_{probe_id}.json"

    write_error: str | None = None
    if dist_info.rank == 0:
        try:
            shared_dir.mkdir(parents=True, exist_ok=True)
            with marker_path.open("w") as f:
                json.dump(
                    {
                        "experiment": experiment_name,
                        "probe_id": probe_id,
                        "rank": dist_info.rank,
                        "world_size": dist_info.world_size,
                    },
                    f,
                )
        except OSError as exc:
            write_error = f"{type(exc).__name__}: {exc}"

    write_error = broadcast_object(write_error, src=0)
    if write_error is not None:
        raise RuntimeError(
            f"Rank 0 could not write shared checkpoint directory {shared_dir}: {write_error}"
        )

    dist_barrier()
    read_result: dict[str, Any] = {
        "rank": dist_info.rank,
        "readable": False,
        "error": None,
    }
    try:
        with marker_path.open() as f:
            payload = json.load(f)
        read_result["readable"] = (
            payload.get("probe_id") == probe_id
            and payload.get("world_size") == dist_info.world_size
        )
        if not read_result["readable"]:
            read_result["error"] = "probe marker contents did not match"
    except OSError as exc:
        read_result["error"] = f"{type(exc).__name__}: {exc}"
    except json.JSONDecodeError as exc:
        read_result["error"] = f"{type(exc).__name__}: {exc}"

    rank_results = all_gather_object(read_result)
    failures = [r for r in rank_results if not r.get("readable")]

    if dist_info.rank == 0:
        marker_path.unlink(missing_ok=True)
    dist_barrier()

    if failures:
        details = "; ".join(f"rank {r.get('rank')}: {r.get('error')}" for r in failures)
        raise RuntimeError(
            f"Shared checkpoint directory {shared_dir} is not readable from "
            f"all ranks after rank 0 writes the probe marker: {details}"
        )

    return {
        "output_dir": str(shared_dir),
        "world_size": dist_info.world_size,
        "rank_results": rank_results,
    }


def _snapshot_resolved_config(
    config: ExperimentConfig,
    tracker: CompositeTracker,
    output_dir: str | Path | None,
) -> None:
    """Serialize the resolved ``ExperimentConfig`` and log it as an artifact.

    The snapshot is the single source of truth for what was actually run
    (after path-resolution and Pydantic validation): every MLflow run can
    be re-launched from this artifact alone, without the original YAML
    fragments.

    The file is written into ``output_dir`` when supplied so it lives next
    to checkpoints / TensorBoard events on disk; otherwise a temp file is
    used (the artifact is what we care about — local persistence falls
    back to MLflow's artifact store).
    """
    import json
    import tempfile

    payload = config.model_dump(mode="json")

    if output_dir is not None:
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = target_dir / "resolved_config.json"
        with open(snapshot_path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        tracker.log_artifact(snapshot_path)
        return

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="resolved_config_", delete=False
    ) as f:
        json.dump(payload, f, indent=2, default=str)
        snapshot_path = Path(f.name)
    try:
        tracker.log_artifact(snapshot_path)
    finally:
        snapshot_path.unlink(missing_ok=True)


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
    _log.info(
        "Validation passed (device=%s, nodes=%d, edges=%d)",
        _device,
        _graph.num_nodes,
        _graph.num_edges,
    )

    return config


def run_validate_multinode(
    experiment_yaml: Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Preflight a multi-node DDP training launch.

    The validation covers the same config/schema/graph checks as
    :func:`run_validate`, initializes the existing M7 DDP abstraction when
    launched under ``torchrun``, logs rendezvous/NCCL environment settings,
    and verifies that rank 0's checkpoint/log directory is visible to every
    rank. It does not run simulator steps or alter training semantics.
    """
    config = load_experiment(experiment_yaml)
    _check_execution_mode(config, "train")
    _log.info("Validating multi-node launch: %s", config.metadata.name)

    dist_info = init_distributed(config.simulator.device)
    device_override = f"cuda:{dist_info.local_rank}" if dist_info.is_distributed else None
    device, graph = _resolve_and_validate(config, device_override=device_override)
    _log_distributed_environment(dist_info)

    if dist_info.is_distributed and config.simulator.num_envs % dist_info.world_size != 0:
        raise ValueError(
            "simulator.num_envs must be divisible by WORLD_SIZE for DDP "
            f"(got num_envs={config.simulator.num_envs}, "
            f"world_size={dist_info.world_size})."
        )

    shared_probe = _probe_shared_checkpoint_dir(
        output_dir,
        dist_info,
        experiment_name=config.metadata.name,
    )
    if dist_info.rank == 0:
        _log.info(
            "Multi-node validation passed (device=%s, nodes=%d, edges=%d, "
            "world_size=%d, output_dir=%s)",
            device,
            graph.num_nodes,
            graph.num_edges,
            dist_info.world_size,
            output_dir,
        )

    return {
        "experiment_name": config.metadata.name,
        "device": device,
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
        "world_size": dist_info.world_size,
        "rank": dist_info.rank,
        "is_distributed": dist_info.is_distributed,
        "shared_probe": shared_probe,
        "nccl_env": nccl_env_snapshot(),
    }


# ---------------------------------------------------------------------------
# baseline (thin wrapper preserved for backwards compatibility)
# ---------------------------------------------------------------------------


def run_baseline(
    experiment_yaml: Path,
    output_dir: str | Path | None = None,
    store_trajectories: bool = False,
) -> Any:
    """Run (s,S) baseline Monte Carlo evaluation.

    Delegates to :func:`run_evaluate` with no checkpoint (baseline mode).
    """
    return run_evaluate(
        experiment_yaml,
        checkpoint=None,
        output_dir=output_dir,
        store_trajectories=store_trajectories,
    )


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


def _check_execution_mode(
    config: ExperimentConfig,
    run_type: str,
) -> None:
    """Validate that the experiment's execution config allows this run type.

    Raises ValueError when the execution config explicitly disables the
    requested run type.  Does nothing when execution config is absent
    (backwards compatibility).
    """
    ex = config.execution
    if ex is None:
        return
    if run_type == "train" and not ex.enable_training:
        raise ValueError(
            f"Experiment '{config.metadata.name}' has execution.enable_training=false "
            f"but run_train was called.  Set enable_training=true or use a different "
            f"run mode."
        )
    if run_type in ("evaluate", "baseline") and not ex.enable_evaluation:
        raise ValueError(
            f"Experiment '{config.metadata.name}' has execution.enable_evaluation=false "
            f"but evaluation was requested.  Set enable_evaluation=true or use a "
            f"different run mode."
        )


def _resolve_checkpoint_path(resume_from: Path) -> Path:
    """Resolve a checkpoint path from either a file or a run directory.

    If *resume_from* is a directory, returns the latest ``checkpoint_*.pt``
    file inside it.  If it is a file, returns it directly.

    Raises
    ------
    FileNotFoundError
        If the path does not exist or the directory contains no checkpoints.
    """
    if resume_from.is_file():
        return resume_from
    if resume_from.is_dir():
        checkpoints = sorted(resume_from.glob("checkpoint_*.pt"))
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoint_*.pt files found in {resume_from}")
        return checkpoints[-1]
    raise FileNotFoundError(f"Resume path does not exist: {resume_from}")


def run_train(
    experiment_yaml: Path,
    output_dir: str | Path | None = None,
    resume_from: Path | None = None,
) -> Any:
    """Run PPO training.

    Parameters
    ----------
    resume_from:
        Path to a checkpoint file or run directory.  When a directory is
        given, the latest ``checkpoint_*.pt`` is used.  Training continues
        from the checkpoint boundary; ``training.total_steps`` is treated
        as the absolute budget.

    Returns :class:`~inventory_lab.training.ppo.TrainMetrics`.
    """
    from inventory_lab.envs.actions import NonNegativityMethod
    from inventory_lab.envs.vec_env import InventoryVecEnv
    from inventory_lab.policies.mlp_policy import MLPPolicy
    from inventory_lab.sim.costs import CostModule
    from inventory_lab.sim.demand import DemandSampler
    from inventory_lab.sim.lead_time import LeadTimeModule
    from inventory_lab.training.ppo import PPOConfig, PPOTrainer

    config = load_experiment(experiment_yaml)
    _check_execution_mode(config, "train")
    _log.info("Running PPO training: %s", config.metadata.name)

    dist_info = init_distributed(config.simulator.device)
    device_override = f"cuda:{dist_info.local_rank}" if dist_info.is_distributed else None
    device, graph = _resolve_and_validate(config, device_override=device_override)
    if dist_info.is_distributed and dist_info.rank == 0:
        _log.info(
            "Distributed training initialized: world_size=%d, backend=NCCL",
            dist_info.world_size,
        )
    _log_distributed_environment(dist_info)

    # Resolve checkpoint for resume (before output_dir logic so we can
    # default output_dir to the resumed run directory).
    resolved_ckpt: Path | None = None
    if resume_from is not None:
        resolved_ckpt = _resolve_checkpoint_path(resume_from)
        _log.info("Resuming from checkpoint: %s", resolved_ckpt)
        # Default output_dir to the resumed run directory when not specified
        if output_dir is None:
            output_dir = resolved_ckpt.parent

    # Create output directory upfront so checkpoints, TensorBoard events,
    # and the manifest all land in the same place.
    checkpoint_dir: str | None = None
    if output_dir is not None:
        checkpoint_dir = str(output_dir)
        if dist_info.rank == 0:
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        dist_barrier()

    tracker = _build_tracker(config, dist_info)
    tracker.start_run(
        run_name=f"train_{config.metadata.name}",
        params=_config_params(config),
        log_dir=checkpoint_dir,
    )
    if dist_info.rank == 0:
        _snapshot_resolved_config(config, tracker, checkpoint_dir)

    manifest = build_manifest(
        config,
        run_type="train",
        device=device,
        tracker=tracker,
    )

    try:
        # Build simulator components
        cost_module = CostModule(config.cost, graph, device=device)
        demand_sampler = DemandSampler(config.demand, graph, device=device)
        lead_time_module = LeadTimeModule(config.lead_time, graph, device=device)

        # Build environment
        sim_cfg = config.simulator
        action_cfg = config.training.action
        if dist_info.is_distributed and sim_cfg.num_envs % dist_info.world_size != 0:
            raise ValueError(
                "simulator.num_envs must be divisible by WORLD_SIZE for DDP "
                f"(got num_envs={sim_cfg.num_envs}, world_size={dist_info.world_size})."
            )
        per_rank_envs = (
            sim_cfg.num_envs // dist_info.world_size
            if dist_info.is_distributed
            else sim_cfg.num_envs
        )
        rank_seed = config.metadata.seed + dist_info.rank * SEED_STRIDE
        initial_inv_fn = build_initial_inventory_fn(
            sim_cfg,
            graph,
            device,
            policy_config=config.policy,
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

        # Build a separate evaluation environment so that periodic eval
        # does not reset or advance the training env's state.
        eval_env: InventoryVecEnv | None = None
        _rt = config.training.runtime
        if _rt and _rt.eval_every_updates and _rt.eval_every_updates > 0:
            eval_cost = CostModule(config.cost, graph, device=device)
            eval_demand = DemandSampler(config.demand, graph, device=device)
            eval_lead_time = LeadTimeModule(config.lead_time, graph, device=device)
            eval_initial_inv_fn = build_initial_inventory_fn(
                sim_cfg,
                graph,
                device,
                policy_config=config.policy,
            )
            eval_env = InventoryVecEnv(
                num_envs=per_rank_envs,
                episode_length=sim_cfg.episode_horizon,
                graph=graph,
                cost_module=eval_cost,
                demand_sampler=eval_demand,
                lead_time_module=eval_lead_time,
                device=device,
                seed=rank_seed + 1_000_000,
                action_method=NonNegativityMethod(action_cfg.method),
                action_scale=action_cfg.scale,
                action_round_to_int=action_cfg.round_to_int,
                initial_inventory_fn=eval_initial_inv_fn,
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

        # Build PPO config from experiment training config via the single
        # factory shared with the Ray Tune trainable (see PPOConfig.from_training_config).
        ppo_cfg = PPOConfig.from_training_config(
            config.training,
            device=device,
            seed=rank_seed,
            checkpoint_dir=checkpoint_dir,
        )

        trainer = PPOTrainer(
            env=env,
            policy=policy,
            config=ppo_cfg,
            tracker=tracker,
            eval_env=eval_env,
            dist_info=dist_info,
        )

        # Resume from checkpoint if requested
        resume_update = 0
        resume_env_steps = 0
        if resolved_ckpt is not None:
            ckpt_data = trainer.load_checkpoint(resolved_ckpt)
            resume_update = ckpt_data["update_step"]
            resume_env_steps = ckpt_data["env_steps"]
            if resume_env_steps >= ppo_cfg.total_steps:
                raise ValueError(
                    f"Checkpoint env_steps ({resume_env_steps}) >= "
                    f"training.total_steps ({ppo_cfg.total_steps}). "
                    f"Increase total_steps to continue training."
                )

        try:
            metrics = trainer.train(
                resume_update=resume_update,
                resume_env_steps=resume_env_steps,
            )
        except torch.cuda.OutOfMemoryError:
            if (
                os.environ.get("INVENTORY_LAB_MEM_DEBUG", "0") not in ("0", "", "false", "False")
                and dist_info.rank == 0
                and torch.cuda.is_available()
                and checkpoint_dir is not None
            ):
                snap_dir = Path(checkpoint_dir).parent / "memory_snapshots"
                snap_dir.mkdir(parents=True, exist_ok=True)
                snap_path = snap_dir / "memory_snapshot_oom.pickle"
                try:
                    torch.cuda.memory._dump_snapshot(str(snap_path))
                    _log.error("Dumped OOM memory snapshot to %s", snap_path)
                except (RuntimeError, AttributeError) as snap_err:
                    _log.warning("Could not dump OOM snapshot: %s", snap_err)
            raise

        if dist_info.rank == 0:
            _log.info(
                "Training complete: %d updates, %d env steps, %.1f steps/s",
                metrics.total_updates,
                metrics.total_env_steps,
                metrics.throughput_steps_per_sec,
            )

        if dist_info.rank == 0:
            manifest.finalize(wall_clock_seconds=metrics.wall_time_seconds)
            manifest.extra["total_updates"] = metrics.total_updates
            manifest.extra["total_env_steps"] = metrics.total_env_steps
            manifest.extra["throughput_steps_per_sec"] = metrics.throughput_steps_per_sec
            if checkpoint_dir:
                metrics_path = _write_train_metrics(Path(checkpoint_dir), metrics)
                tracker.log_artifact(metrics_path)
                manifest_path = manifest.save(Path(checkpoint_dir))
                tracker.log_artifact(manifest_path)
    finally:
        tracker.end_run()

    return metrics


# ---------------------------------------------------------------------------
# evaluate (unified: baseline when checkpoint=None, trained when provided)
# ---------------------------------------------------------------------------


def _load_policy_from_registry(
    model_uri: str,
    config: ExperimentConfig,
    graph: CompiledGraph,
    device: str,
) -> Any:
    """Load an MLP rollout policy from an MLflow Model Registry URI.

    Resolves ``model_uri`` (``runs:/...``, ``models:/<name>/<version>``,
    ``models:/<name>/<stage>``) via ``mlflow.pytorch.load_model``, then
    rebuilds the :class:`MLPRolloutPolicy` adapter using the run's
    ``policy_state.pt`` extras (obs_normalizer, log_std). Mirrors the
    local-checkpoint branch so business semantics stay identical.

    Used by registry-backed evaluation:
    ``inventory-lab evaluate --model-uri models:/<name>/Production``.
    """
    import mlflow
    import mlflow.artifacts
    import mlflow.pytorch
    import torch

    from inventory_lab.envs.actions import NonNegativityMethod
    from inventory_lab.envs.observations import ObservationConfig
    from inventory_lab.policies.mlp_policy import MLPRolloutPolicy
    from inventory_lab.training.rollout_buffer import RunningMeanStd

    _log.info("Loading policy from MLflow Model Registry: %s", model_uri)
    model = mlflow.pytorch.load_model(model_uri, map_location=device)
    model.eval()

    sim_cfg = config.simulator
    obs_config = ObservationConfig(episode_length=sim_cfg.episode_horizon)

    obs_normalizer: RunningMeanStd | None = None
    try:
        local_dir = Path(mlflow.artifacts.download_artifacts(model_uri))
        extras_path = local_dir / "policy_state.pt"
        if extras_path.exists():
            extras = torch.load(extras_path, map_location=device, weights_only=False)
            on = extras.get("obs_normalizer")
            if on is not None:
                obs_normalizer = RunningMeanStd(
                    shape=tuple(on["mean"].shape),
                    device=device,
                )
                obs_normalizer.mean = on["mean"].to(device)
                obs_normalizer.var = on["var"].to(device)
                obs_normalizer.count = on["count"].to(device)
        else:
            _log.warning(
                "No policy_state.pt next to %s; evaluating without an "
                "observation normalizer (predictions may diverge from "
                "training-time behavior).",
                model_uri,
            )
    except Exception:
        _log.warning(
            "Could not download policy_state.pt from %s; falling back to "
            "no observation normalizer.",
            model_uri,
            exc_info=True,
        )

    action_cfg = config.training.action
    return MLPRolloutPolicy(
        policy=model,
        graph=graph,
        obs_config=obs_config,
        obs_normalizer=obs_normalizer,
        action_method=NonNegativityMethod(action_cfg.method),
        action_scale=action_cfg.scale,
        action_round_to_int=action_cfg.round_to_int,
    )


def run_evaluate(
    experiment_yaml: Path,
    checkpoint: Path | None = None,
    output_dir: str | Path | None = None,
    store_trajectories: bool = False,
    model_uri: str | None = None,
) -> Any:
    """Evaluate a policy via Monte Carlo rollouts.

    Policy source precedence: ``model_uri`` > ``checkpoint`` > ``(s, S)``
    baseline. ``model_uri`` accepts any URI ``mlflow.pytorch.load_model``
    understands: ``runs:/<run_id>/policy``,
    ``models:/<name>/<version>``, ``models:/<name>/<stage>``.

    Returns
    -------
    MonteCarloResult
    """
    from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
    from inventory_lab.evaluation.reporting import print_summary_table, save_results

    config = load_experiment(experiment_yaml)
    _check_execution_mode(config, "evaluate")
    if model_uri is not None and checkpoint is not None:
        raise ValueError(
            "Pass either --model-uri or --checkpoint, not both: their "
            "obs_normalizer / policy weights would otherwise compete."
        )

    dist_info = init_distributed(config.simulator.device)
    device_override = f"cuda:{dist_info.local_rank}" if dist_info.is_distributed else None
    device, graph = _resolve_and_validate(config, device_override=device_override)
    if dist_info.is_distributed and dist_info.rank == 0:
        _log.info(
            "Distributed evaluation initialized: world_size=%d, backend=NCCL",
            dist_info.world_size,
        )
    _log_distributed_environment(dist_info)
    if dist_info.is_distributed:
        if store_trajectories:
            raise ValueError(
                "Distributed evaluation does not support --trajectories yet. "
                "Run without --trajectories or use single-process evaluation."
            )
        if config.simulator.num_envs % dist_info.world_size != 0:
            raise ValueError(
                "simulator.num_envs must be divisible by WORLD_SIZE for DDP "
                f"evaluation (got num_envs={config.simulator.num_envs}, "
                f"world_size={dist_info.world_size})."
            )
    per_rank_envs = (
        config.simulator.num_envs // dist_info.world_size
        if dist_info.is_distributed
        else config.simulator.num_envs
    )

    # --- Build the policy ---
    policy: Any
    if model_uri is not None:
        policy = _load_policy_from_registry(
            model_uri,
            config,
            graph,
            device,
        )
        run_type = "evaluate"
    elif checkpoint is not None:
        import torch

        from inventory_lab.envs.actions import NonNegativityMethod
        from inventory_lab.envs.observations import ObservationConfig, compute_obs_dim
        from inventory_lab.policies.mlp_policy import MLPPolicy, MLPRolloutPolicy
        from inventory_lab.training.rollout_buffer import RunningMeanStd

        _log.info("Evaluating checkpoint: %s", checkpoint)

        sim_cfg = config.simulator
        obs_config = ObservationConfig(episode_length=sim_cfg.episode_horizon)
        obs_dim = compute_obs_dim(graph, obs_config)

        policy_cfg = config.training.policy
        mlp = MLPPolicy(
            obs_dim=obs_dim,
            action_dim=graph.num_actions,
            hidden_sizes=policy_cfg.hidden_sizes,
            activation=policy_cfg.activation,
        ).to(device)

        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        mlp.load_state_dict(ckpt["policy_state_dict"])
        mlp.eval()
        _log.info("Loaded checkpoint from step %s", ckpt.get("env_steps", "unknown"))

        obs_normalizer: RunningMeanStd | None = None
        if "obs_normalizer" in ckpt:
            on = ckpt["obs_normalizer"]
            obs_normalizer = RunningMeanStd(
                shape=tuple(on["mean"].shape),
                device=device,
            )
            obs_normalizer.mean = on["mean"].to(device)
            obs_normalizer.var = on["var"].to(device)
            obs_normalizer.count = on["count"].to(device)

        action_cfg = config.training.action
        policy = MLPRolloutPolicy(
            policy=mlp,
            graph=graph,
            obs_config=obs_config,
            obs_normalizer=obs_normalizer,
            action_method=NonNegativityMethod(action_cfg.method),
            action_scale=action_cfg.scale,
            action_round_to_int=action_cfg.round_to_int,
        )
        run_type = "evaluate"
    else:
        from inventory_lab.policies.ss_policy import SSPolicy

        _log.info("Running baseline evaluation: %s", config.metadata.name)
        policy = SSPolicy(config.policy, graph)
        run_type = "baseline"

    # --- Tracking & manifest ---
    eval_log_dir: str | None = None
    if output_dir is not None:
        eval_log_dir = str(output_dir)
        if dist_info.rank == 0:
            Path(eval_log_dir).mkdir(parents=True, exist_ok=True)
        dist_barrier()

    tracker = _build_tracker(config, dist_info)
    tracker.start_run(
        run_name=f"{run_type}_{config.metadata.name}",
        params=_config_params(config),
        log_dir=eval_log_dir,
    )
    if dist_info.rank == 0:
        _snapshot_resolved_config(config, tracker, eval_log_dir)

    extra: dict[str, Any] = {}
    if model_uri is not None:
        extra["model_uri"] = model_uri
    elif checkpoint is not None:
        extra["checkpoint"] = str(checkpoint)
    manifest = (
        build_manifest(
            config,
            run_type=run_type,
            device=device,
            tracker=tracker,
            extra=extra,
        )
        if dist_info.rank == 0
        else None
    )

    try:
        result = run_monte_carlo_evaluation(
            config,
            policy=policy,
            store_trajectories=store_trajectories,
            graph=graph,
            device=device,
            num_envs_override=per_rank_envs,
            dist_info=dist_info,
        )

        if dist_info.rank == 0:
            print_summary_table(result)
            tracker.log_summary(result.summary)

            assert manifest is not None
            manifest.finalize(wall_clock_seconds=result.wall_clock_seconds)

            results_dir = save_results(
                result,
                output_dir=output_dir,
                manifest=manifest,
                tracker=tracker,
            )
            if results_dir is not None:
                _log.info("Results saved to %s", results_dir)
    finally:
        tracker.end_run()
        dist_barrier()

    return result


# ---------------------------------------------------------------------------
# discover-evaluate
# ---------------------------------------------------------------------------


def run_discover_evaluate(
    discovery_yaml: Path,
    *,
    candidate: str,
    output: str | Path,
    gate: str | None = None,
    legacy_review_compatibility: bool = False,
    gate_execution_mode: GateExecutionMode | None = None,
    cascade: bool | None = None,
) -> Any:
    """Run the discovery evaluator and configured gate cascade."""
    from inventory_lab.discovery.evaluator import run_discover_evaluate as _run

    return _run(
        discovery_yaml,
        candidate=candidate,
        output=Path(output),
        gate_name=gate,
        legacy_review_compatibility=legacy_review_compatibility,
        gate_execution_mode=gate_execution_mode,
        cascade=cascade,
    )


def run_discover_review(
    discovery_yaml: Path,
    *,
    candidate: str,
    output: str | Path,
    gate: str | None = None,
    task_packet_id: str | None = None,
) -> Any:
    """Run the pre-simulation discovery review gate."""
    from inventory_lab.discovery.review import run_discover_review as _run

    return _run(
        discovery_yaml,
        candidate=candidate,
        output=Path(output),
        gate_name=gate,
        task_packet_id=task_packet_id,
    )


def run_discover_baseline(
    discovery_yaml: Path,
    *,
    output: str | Path,
    gate: str | None = None,
    baseline_policy_ref: str | Path | None = None,
    command_argv: list[str] | None = None,
) -> Any:
    """Run discovery baseline intake and write a baseline evidence pack."""
    from inventory_lab.discovery.baseline import run_discover_baseline as _run

    return _run(
        discovery_yaml,
        output=Path(output),
        gate_name=gate,
        baseline_policy_ref=Path(baseline_policy_ref) if baseline_policy_ref is not None else None,
        command_argv=command_argv,
    )


def run_discovery_runner(
    discovery_yaml: Path,
    *,
    output: str | Path,
    max_candidates: int | None = None,
    gate: str | None = None,
    gate_execution_mode: GateExecutionMode | None = None,
    cascade: bool | None = None,
    resume: bool = True,
    max_workers: int = 1,
    automation_overrides: dict[str, Any] | None = None,
    agent_executor: Any | None = None,
    nat_executor: Any | None = None,
) -> Any:
    """Run the discovery candidate loop and experiment-tree artifacts."""
    from inventory_lab.discovery.runner import run_discovery_runner as _run

    return _run(
        discovery_yaml,
        output=Path(output),
        max_candidates=max_candidates,
        gate_name=gate,
        gate_execution_mode=gate_execution_mode,
        cascade=cascade,
        resume=resume,
        max_workers=max_workers,
        automation_overrides=automation_overrides,
        agent_executor=_resolve_agent_executor_arg(agent_executor, nat_executor),
    )


def run_discover_suggest(
    discovery_yaml: Path,
    *,
    output: str | Path,
    baseline_pack: str | Path | None = None,
    idea_budget: int = 4,
    user_preference_tags: list[str] | None = None,
    agent_workflow_config: str | Path | None = None,
    nat_workflow_config: str | Path | None = None,
    agent_executor: Any | None = None,
    nat_executor: Any | None = None,
) -> Any:
    """Run mandatory agent idea discovery and read generated artifacts.

    ``nat_workflow_config`` is a deprecated alias for ``agent_workflow_config``
    and routes suggest to the legacy NAT adapter.
    """
    from inventory_lab.discovery.ideas import run_discover_suggest as _run

    workflow_config = _resolve_agent_workflow_config_arg(
        agent_workflow_config,
        nat_workflow_config,
    )
    return _run(
        discovery_yaml,
        output=Path(output),
        baseline_pack=Path(baseline_pack) if baseline_pack is not None else None,
        idea_budget=idea_budget,
        user_preference_tags=user_preference_tags or [],
        agent_workflow_config=workflow_config if nat_workflow_config is None else None,
        nat_workflow_config=workflow_config if nat_workflow_config is not None else None,
        agent_executor=agent_executor,
        nat_executor=nat_executor,
    )


def run_discover_plan_candidates(
    discovery_yaml: Path,
    *,
    run_dir: str | Path,
    idea_ids: list[str] | None = None,
    idea_budget: int = 4,
    candidate_budget: int = 4,
    combine: bool = True,
    user_preference_tags: list[str] | None = None,
    baseline_pack: str | Path | None = None,
    interactive: bool = False,
    agent_workflow_config: str | Path | None = None,
    nat_workflow_config: str | Path | None = None,
    agent_executor: Any | None = None,
    nat_executor: Any | None = None,
) -> Any:
    """Run mandatory agent candidate planning and read generated artifacts."""
    from inventory_lab.discovery.planning import run_discover_plan_candidates as _run

    workflow_config = _resolve_agent_workflow_config_arg(
        agent_workflow_config,
        nat_workflow_config,
    )
    return _run(
        discovery_yaml,
        run_dir=Path(run_dir),
        idea_ids=idea_ids,
        idea_budget=idea_budget,
        candidate_budget=candidate_budget,
        combine=combine,
        user_preference_tags=user_preference_tags,
        baseline_pack=Path(baseline_pack) if baseline_pack is not None else None,
        interactive=interactive,
        agent_workflow_config=workflow_config if nat_workflow_config is None else None,
        nat_workflow_config=workflow_config if nat_workflow_config is not None else None,
        agent_executor=agent_executor,
        nat_executor=nat_executor,
    )


def run_discover_implement_candidate(
    discovery_yaml: Path,
    *,
    run_dir: str | Path,
    task_packet: str | Path,
    gate: str | None = None,
    legacy_review_compatibility: bool = False,
    gate_execution_mode: GateExecutionMode | None = None,
    cascade: bool | None = None,
    agent_workflow_config: str | Path | None = None,
    nat_workflow_config: str | Path | None = None,
    agent_executor: Any | None = None,
    nat_executor: Any | None = None,
    candidate_harness_runtime_config: Any | None = None,
    candidate_harness_runner: Any | None = None,
    opencode_runtime_config: Any | None = None,
    opencode_runner: Any | None = None,
    deep_agents_runtime_config: Any | None = None,
    deep_agents_runner: Any | None = None,
    repo_root: str | Path | None = None,
) -> Any:
    """Run candidate-harness implementation and hand off to review/evaluation."""
    from inventory_lab.discovery.implementation import (
        run_discover_implement_candidate as _run,
    )

    workflow_config = _resolve_agent_workflow_config_arg(
        agent_workflow_config,
        nat_workflow_config,
    )
    runtime_config = _resolve_preferred_alias_arg(
        candidate_harness_runtime_config,
        deep_agents_runtime_config,
        preferred_name="candidate_harness_runtime_config",
        legacy_name="deep_agents_runtime_config",
    )
    runner = _resolve_preferred_alias_arg(
        candidate_harness_runner,
        deep_agents_runner,
        preferred_name="candidate_harness_runner",
        legacy_name="deep_agents_runner",
    )
    return _run(
        discovery_yaml,
        run_dir=Path(run_dir),
        task_packet=task_packet,
        gate_name=gate,
        legacy_review_compatibility=legacy_review_compatibility,
        gate_execution_mode=gate_execution_mode,
        cascade=cascade,
        nat_workflow_config=workflow_config,
        nat_executor=_resolve_agent_executor_arg(agent_executor, nat_executor),
        opencode_runtime_config=opencode_runtime_config,
        opencode_runner=opencode_runner,
        deep_agents_runtime_config=runtime_config,
        deep_agents_runner=runner,
        repo_root=Path(repo_root) if repo_root is not None else None,
    )


def run_discover_trainable_checkpoint(
    discovery_yaml: Path,
    *,
    run_dir: str | Path,
    training_experiment: str | Path | None = None,
    stage: str = "ts1_ranking_training",
    representation: str = "centralized_mlp",
    gate: str | None = None,
    candidate_id: str | None = None,
    resume: bool = True,
) -> Any:
    """Run the first-class trainable checkpoint workflow."""
    from inventory_lab.discovery.trainable_checkpoint import (
        run_trainable_checkpoint_workflow as _run,
    )

    return _run(
        discovery_yaml,
        run_dir=Path(run_dir),
        training_experiment_path=(
            Path(training_experiment) if training_experiment is not None else None
        ),
        stage_name=stage,
        representation=representation,
        gate_name=gate,
        candidate_id=candidate_id,
        resume=resume,
    )


def run_discover_analyze(
    run_dir: Path,
    *,
    candidate_ids: list[str] | None = None,
    all_evaluated: bool = False,
    human_notes: str | None = None,
    agent_workflow_config: str | Path | None = None,
    nat_workflow_config: str | Path | None = None,
    agent_executor: Any | None = None,
    nat_executor: Any | None = None,
) -> Any:
    """Run mandatory agent analysis and read solution-memory records."""
    from inventory_lab.discovery.analysis import run_discover_analyze as _run

    workflow_config = _resolve_agent_workflow_config_arg(
        agent_workflow_config,
        nat_workflow_config,
    )
    return _run(
        Path(run_dir),
        candidate_ids=candidate_ids,
        all_evaluated=all_evaluated,
        human_notes=human_notes,
        agent_workflow_config=workflow_config if nat_workflow_config is None else None,
        nat_workflow_config=workflow_config if nat_workflow_config is not None else None,
        agent_executor=agent_executor,
        nat_executor=nat_executor,
    )


def run_discover_final_report(
    discovery_yaml: Path,
    run_dir: Path,
    *,
    output: str | Path | None = None,
) -> Any:
    """Generate the durable final findings report from persisted discovery artifacts."""
    from inventory_lab.discovery.analysis import generate_final_findings_report

    return generate_final_findings_report(
        Path(discovery_yaml),
        Path(run_dir),
        output=Path(output) if output is not None else None,
    )


def run_discover_human_decision(
    run_dir: Path,
    *,
    candidate_id: str,
    decision: str,
    reviewer: str,
    rationale: str,
) -> Any:
    """Record an explicit human accept/reject decision."""
    from inventory_lab.discovery.human_interaction import record_human_decision

    if decision not in ("accepted", "rejected"):
        raise ValueError("decision must be 'accepted' or 'rejected'")
    validated_decision: Literal["accepted", "rejected"] = (
        "accepted" if decision == "accepted" else "rejected"
    )
    return record_human_decision(
        Path(run_dir),
        candidate_id=candidate_id,
        decision=validated_decision,
        reviewer=reviewer,
        rationale=rationale,
    )


def run_discovery_promote(
    run_dir: Path,
    *,
    candidate_node_id: str,
    output: str | Path | None = None,
    validation_commands: list[str] | None = None,
    risks: list[str] | None = None,
    agent_workflow_config: str | Path | None = None,
    nat_workflow_config: str | Path | None = None,
    agent_executor: Any | None = None,
    nat_executor: Any | None = None,
) -> Any:
    """Run mandatory agent champion promotion drafting."""
    from inventory_lab.discovery.promotion import build_champion_promotion_package
    from inventory_lab.discovery.selector import select_promotion_review_candidate

    resolved_candidate_node_id = (
        select_promotion_review_candidate(Path(run_dir)).selected_candidate_id
        if candidate_node_id == "auto"
        else candidate_node_id
    )

    workflow_config = _resolve_agent_workflow_config_arg(
        agent_workflow_config,
        nat_workflow_config,
    )
    return build_champion_promotion_package(
        Path(run_dir),
        candidate_node_id=resolved_candidate_node_id,
        output=Path(output) if output is not None else None,
        validation_commands=validation_commands,
        risks=risks,
        agent_workflow_config=workflow_config,
        agent_executor=_resolve_agent_executor_arg(agent_executor, nat_executor),
    )


# ---------------------------------------------------------------------------
# register-policy (MLflow Model Registry promotion)
# ---------------------------------------------------------------------------


#: Default model name template used when ``--name`` is not supplied to
#: ``inventory-lab register-policy``. Resolved against the run's logged
#: params: ``<experiment_name>-<algorithm>-<policy_family>`` (e.g.
#: ``ts1_structure_train-ppo-mlp``). Documented in the README so users
#: can override deliberately.
DEFAULT_REGISTRY_NAME_PARAMS = ("experiment_name", "algorithm", "policy_family")


def _default_registry_name(run_params: dict[str, str]) -> str:
    """Build the default Model Registry name for a run.

    Falls back through the configured params so the helper still produces
    a valid name on older runs that may not have all three. Raises if no
    usable param is present (the caller must then pass ``--name``).
    """
    parts = [run_params[k] for k in DEFAULT_REGISTRY_NAME_PARAMS if run_params.get(k)]
    if not parts:
        raise ValueError(
            "Cannot derive registry name automatically: run is missing "
            f"params {DEFAULT_REGISTRY_NAME_PARAMS!r}. Pass --name explicitly."
        )
    return "-".join(parts)


def run_register_policy(
    run_id: str,
    name: str | None = None,
    stage: str = "Staging",
    artifact_path: str = "policy",
) -> dict[str, Any]:
    """Register a run's logged policy into the MLflow Model Registry.

    Resolves ``runs:/<run_id>/<artifact_path>`` (logged by
    ``PPOTrainer.save_checkpoint``), creates a new version under
    ``name`` (auto-derived from run params when omitted), and transitions
    it to ``stage``.

    Returns a dict with the resolved registry name, version, and stage so
    the CLI layer can surface it. Raises if MLflow is not installed or the
    artifact does not exist on the run.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    run = client.get_run(run_id)
    resolved_name = name or _default_registry_name(run.data.params)

    model_uri = f"runs:/{run_id}/{artifact_path}"
    _log.info(
        "Registering %s as Model Registry entry %r (stage=%s)",
        model_uri,
        resolved_name,
        stage,
    )
    version = mlflow.register_model(model_uri=model_uri, name=resolved_name)

    if stage:
        client.transition_model_version_stage(
            name=resolved_name,
            version=version.version,
            stage=stage,
            archive_existing_versions=False,
        )

    return {
        "name": resolved_name,
        "version": str(version.version),
        "stage": stage,
        "source": model_uri,
    }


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
    "run_discover_analyze",
    "run_discover_baseline",
    "run_discover_evaluate",
    "run_discover_final_report",
    "run_discover_human_decision",
    "run_discover_implement_candidate",
    "run_discover_plan_candidates",
    "run_discover_review",
    "run_discover_suggest",
    "run_discover_trainable_checkpoint",
    "run_discovery_promote",
    "run_discovery_runner",
    "run_evaluate",
    "run_register_policy",
    "run_sweep",
    "run_train",
    "run_validate",
    "run_validate_multinode",
]
