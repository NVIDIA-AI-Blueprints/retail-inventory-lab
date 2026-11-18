# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monte Carlo evaluation runner.

Orchestrates batched rollouts across multiple seeds, aggregates episode-level
KPIs into statistical summaries (mean, std, quantiles, VaR, CVaR), and returns
a structured result object.

MDP element: objective function (evaluation/reporting side).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from inventory_lab._device import resolve_execution_device
from inventory_lab.config.evaluation import EvaluationProtocol
from inventory_lab.config.runtime import (
    ResolvedRuntime,
    RuntimeConfig,
    resolve_launcher_runtime,
)
from inventory_lab.config.scenario import ScenarioComponents, scenario_components_digest
from inventory_lab.distributed import DistInfo, all_gather_object
from inventory_lab.evaluation.manifest import ExecutionIdentity, completed_execution_identity
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim._trajectory import validate_trajectory_options
from inventory_lab.sim.kpi import _var_cvar
from inventory_lab.sim.policy_inputs import PolicyInputProvider
from inventory_lab.sim.randomness import RANDOMNESS_CONTRACT_VERSION, RANDOMNESS_SCOPE
from inventory_lab.sim.rollout import RolloutResult, run_rollout

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class MonteCarloResult:
    """Aggregated results from a multi-seed Monte Carlo evaluation.

    Attributes
    ----------
    summary : dict[str, dict[str, float]]
        Per-metric aggregation: ``{metric_name: {"mean": ..., "std": ..., "q0.05": ...}}``.
    episode_records : list[dict[str, Any]]
        Per-episode flat dicts (one per completed episode across all seeds).
        Each dict has keys including ``episode_id``, ``master_seed``, and
        ``rollout_seed`` as integers; metric values are floats. Metrics include
        ``total_cost``, per-component costs, ``fill_rate``, ``service_level``,
        ``stockout_node_sku_days``, its ``stockout_events`` count alias,
        ``inventory_turns`` and measured-window
        daily, inventory, pipeline, and ordering comparison metrics.
    node_sku_records : list[dict[str, Any]]
        Per-episode, per-node, per-SKU breakdowns: ``fill_rate``,
        ``stockout_rate``, ``cumulative_lost_sales``, ``cumulative_demand``.
    rollout_results : list[RolloutResult]
        Raw per-group rollout results (for trajectory access).
    wall_clock_seconds : float
        Total wall-clock time for the full evaluation.
    """

    summary: dict[str, dict[str, float]]
    episode_records: list[dict[str, Any]]
    node_sku_records: list[dict[str, Any]]
    rollout_results: list[RolloutResult]
    wall_clock_seconds: float
    execution_identity: ExecutionIdentity
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeSpec:
    """Deterministic assignment metadata for one evaluation episode."""

    episode_id: int
    master_seed: int
    rollout_seed: int


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_scenario_evaluation(
    *,
    scenario_components: ScenarioComponents,
    policy: Any,
    runtime: RuntimeConfig,
    resolved_runtime: ResolvedRuntime | None = None,
    evaluation_protocol: EvaluationProtocol,
    horizon: int,
    dist_info: DistInfo | None = None,
    store_trajectories: bool = False,
    trajectory_fields: tuple[str, ...] | None = None,
    trajectory_chunk_size: int | None = None,
    retain_rollout_results: bool = True,
    include_node_sku_records: bool = True,
    policy_input_provider: PolicyInputProvider | None = None,
    action_metric_mask: Tensor | None = None,
    policy_factory: Callable[[], Any] | None = None,
) -> MonteCarloResult:
    """Evaluate directly from public Inventory Lab models, without a RunSpec."""
    return run_monte_carlo_evaluation(
        policy=policy,
        store_trajectories=store_trajectories,
        trajectory_fields=trajectory_fields,
        trajectory_chunk_size=trajectory_chunk_size,
        dist_info=dist_info,
        retain_rollout_results=retain_rollout_results,
        include_node_sku_records=include_node_sku_records,
        policy_input_provider=policy_input_provider,
        action_metric_mask=action_metric_mask,
        scenario_components=scenario_components,
        evaluation_protocol=evaluation_protocol,
        runtime=runtime,
        resolved_runtime=resolved_runtime,
        horizon=horizon,
        policy_factory=policy_factory,
    )


def run_monte_carlo_evaluation(
    *,
    scenario_components: ScenarioComponents,
    policy: Any,
    runtime: RuntimeConfig,
    evaluation_protocol: EvaluationProtocol,
    horizon: int,
    resolved_runtime: ResolvedRuntime | None = None,
    store_trajectories: bool = False,
    trajectory_fields: tuple[str, ...] | None = None,
    trajectory_chunk_size: int | None = None,
    dist_info: DistInfo | None = None,
    retain_rollout_results: bool = True,
    include_node_sku_records: bool = True,
    policy_input_provider: PolicyInputProvider | None = None,
    action_metric_mask: Tensor | None = None,
    policy_factory: Callable[[], Any] | None = None,
) -> MonteCarloResult:
    """Run Monte Carlo evaluation across multiple seeds.

    Parameters
    ----------
    policy:
        A callable satisfying ``Policy(SimState) -> Tensor``. Pass ``None``
        when supplying ``policy_factory``.
    policy_factory:
        Optional factory called once per native rollout group. Each returned
        policy is closed after that group when it defines ``close()``. This
        supports stateful policies and resources that cannot be copied.
    store_trajectories:
        Whether to store per-step trajectory snapshots in rollout results.
    trajectory_fields:
        Optional unique trajectory fields, in canonical output order.
    trajectory_chunk_size:
        Optional positive bounded recording chunk length; CPU output remains complete.
    dist_info:
        Distributed runtime metadata. When ``world_size > 1``, episodes are
        sharded across ranks and rank 0 aggregates gathered records.
    retain_rollout_results:
        Whether to retain raw per-seed :class:`RolloutResult` objects in the
        returned result. Summary-only consumers can disable this to avoid
        keeping rollout KPI tensors alive after aggregation.
    include_node_sku_records:
        Whether to materialize per-episode node/SKU detail records. Summary-only
        consumers can disable this when only aggregate metrics are needed.
    policy_input_provider:
        Optional trusted-local provider for complete atomic policy inputs.
    action_metric_mask:
        Optional Boolean tensor selecting flat action identities for request,
        acceptance, and constraint-binding metrics only. ``None`` includes
        every eligible action. The selection does not change policy actions,
        feasibility, transitions, costs, rewards, or service metrics.

    Returns
    -------
    MonteCarloResult
        Aggregated evaluation results.

    Notes
    -----
    To serialize results to disk, call
    :func:`~inventory_lab.evaluation.reporting.save_results` on the
    returned :class:`MonteCarloResult`.
    """
    validate_trajectory_options(store_trajectories, trajectory_fields, trajectory_chunk_size)
    if policy_factory is not None and policy is not None:
        raise ValueError("supply either policy or policy_factory, not both")
    wall_start = time.perf_counter()

    resolved = resolved_runtime or resolve_launcher_runtime(runtime)
    if resolved.runtime != runtime:
        raise ValueError("resolved_runtime does not belong to runtime")
    evaluation_protocol.validate_for_execution(
        horizon=horizon, world_size=runtime.world_size
    )
    execution_device = resolve_execution_device(resolved.device)
    if (
        resolve_execution_device(scenario_components.device) != execution_device
        or scenario_components.graph.device != execution_device
    ):
        raise ValueError("scenario_components device does not match resolved runtime device")
    graph = scenario_components.graph
    resolved_device = str(execution_device)
    cost_module = scenario_components.cost_module
    demand_sampler = scenario_components.demand_sampler
    lead_time_module = scenario_components.lead_time_module
    initial_inventory_template = scenario_components.initial_inventory_template
    retailer_node_indices = (
        [int(index) for index in graph.retailer_indices.detach().cpu().tolist()]
        if include_node_sku_records
        else []
    )
    serviceable_sku_ids_by_node = {
        node_idx: graph.serviceable_sku_ids(node_idx)
        for node_idx in retailer_node_indices
    }
    eval_cfg = evaluation_protocol
    episode_horizon = horizon
    global_num_envs = runtime.num_envs
    local_num_envs = resolved.local_num_envs
    scenario_metadata_source: Any = scenario_components.scenario
    scenario_result_metadata = {
        "scenario_reference": scenario_components.scenario.reference.model_dump(
            mode="json", exclude_none=True
        ),
        "scenario_digest": scenario_components.scenario.digest,
        "evaluation_protocol": evaluation_protocol.model_dump(mode="json"),
    }
    if runtime.world_size > 1 and dist_info is None:
        raise ValueError("distributed scenario evaluation requires resolved dist_info")
    if dist_info is not None and (
        dist_info.world_size != resolved.world_size
        or dist_info.rank != resolved.rank
        or dist_info.local_rank != resolved.local_rank
        or dist_info.is_distributed != resolved.is_distributed
    ):
        raise ValueError("dist_info does not match resolved_runtime")

    metric_device = torch.device(resolved_device)
    if action_metric_mask is None:
        action_metric_scope = "all_eligible"
        action_metric_indices = list(range(graph.num_actions))
    else:
        if action_metric_mask.dtype != torch.bool or action_metric_mask.shape != (graph.num_actions,):
            raise ValueError(
                "action_metric_mask must be Boolean with shape "
                f"({graph.num_actions},), got dtype={action_metric_mask.dtype}, "
                f"shape={tuple(action_metric_mask.shape)}"
            )
        if action_metric_mask.device != metric_device:
            raise ValueError(
                f"action_metric_mask must be on the simulator device {metric_device}, got {action_metric_mask.device}"
            )
        action_metric_scope = "explicit"
        action_metric_indices = action_metric_mask.nonzero(as_tuple=False).flatten().cpu().tolist()
    action_metric_count = len(action_metric_indices)

    resolved_warmup_steps = eval_cfg.warmup_steps or 0
    if resolved_warmup_steps == 0:
        resolved_measurement_steps = episode_horizon
    elif eval_cfg.measurement_steps is None:
        resolved_measurement_steps = episode_horizon - resolved_warmup_steps
    else:
        resolved_measurement_steps = eval_cfg.measurement_steps
    dist = dist_info if dist_info is not None else DistInfo()
    if local_num_envs <= 0:
        raise ValueError(f"local num_envs must be positive, got {local_num_envs}")
    if dist.is_distributed and store_trajectories:
        raise ValueError(
            "Distributed evaluation does not support --trajectories yet; "
            "disable trajectory storage or run single-process evaluation."
        )

    # --- Seed / episode assignment ---
    seeds = eval_cfg.episode_seeds
    num_episodes = eval_cfg.num_episodes
    episode_plan = [
        EpisodeSpec(episode_id=index, master_seed=seed, rollout_seed=seed)
        for index, seed in enumerate(seeds)
    ]
    local_plan = _shard_episode_plan(episode_plan, dist.rank, dist.world_size)

    _log.info(
        "Monte Carlo evaluation: %d episodes across %d seeds, %d envs, %d-step horizon",
        num_episodes,
        len(seeds),
        local_num_envs,
        episode_horizon,
    )
    if dist.is_distributed:
        _log.info(
            "Distributed evaluation shard: rank=%d/%d local_episodes=%d",
            dist.rank,
            dist.world_size,
            len(local_plan),
        )

    # Capture resolved execution truth immediately before rollout work. Digest
    # computation deliberately remains outside run_rollout's synchronized cycle.
    execution_digest_before = scenario_components_digest(scenario_components)

    # --- Run consecutive, bounded device-local rollout groups ---
    all_rollout_results: list[RolloutResult] = []
    all_episode_records: list[dict[str, Any]] = []
    all_node_sku_records: list[dict[str, Any]] = []

    rollout_plan = _bounded_episode_plan(local_plan, local_num_envs)
    rollout_batch_sizes: list[int] = []
    for group_idx, specs in enumerate(rollout_plan):
        episodes_in_group = len(specs)
        num_envs = episodes_in_group
        ep_seeds = [spec.rollout_seed for spec in specs]
        rollout_batch_sizes.append(num_envs)

        _log.info(
            "  Group %d/%d: collecting %d episodes with %d envs",
            group_idx + 1,
            len(rollout_plan),
            episodes_in_group,
            num_envs,
        )

        group_policy = policy_factory() if policy_factory is not None else policy
        try:
            result = run_rollout(
                num_envs=num_envs,
                episode_horizon=episode_horizon,
                device=resolved_device,
                graph=graph,
                policy=group_policy,
                cost_module=cost_module,
                demand_sampler=demand_sampler,
                lead_time_module=lead_time_module,
                num_episodes=episodes_in_group,
                seeds=ep_seeds,
                store_trajectories=store_trajectories,
                trajectory_fields=trajectory_fields,
                trajectory_chunk_size=trajectory_chunk_size,
                initial_inventory_template=initial_inventory_template,
                warmup_steps=resolved_warmup_steps,
                measurement_steps=resolved_measurement_steps,
                action_metric_mask=action_metric_mask,
                policy_input_provider=policy_input_provider,
            )
        finally:
            if policy_factory is not None:
                close = getattr(group_policy, "close", None)
                if callable(close):
                    close()

        if retain_rollout_results:
            all_rollout_results.append(result)

        # Pack all report KPIs into one device-to-host transfer. Scalar records
        # reuse the existing row helper; node/SKU values are converted as one
        # batch to avoid per-record tensor scalar extraction.
        materialized_kpis = _materialize_kpi_batch(
            result.batched_kpis,
            include_node_sku=include_node_sku_records,
        )
        for _i, spec in enumerate(specs):
            kpis = _slice_kpis_batch_row(materialized_kpis, _i)
            rec = _kpi_dict_to_flat_record(
                kpis,
                episode_id=spec.episode_id,
                master_seed=spec.master_seed,
            )
            rec["rollout_seed"] = spec.rollout_seed
            stream_seeds = result.metadata["random_stream_seeds"]
            rec.update(
                {
                    "randomness_contract_version": result.metadata["randomness_contract_version"],
                    "randomness_scope": result.metadata["randomness_scope"],
                    "rollout_group_seed": result.metadata["rollout_group_seed"],
                    "rank": dist.rank,
                    "world_size": dist.world_size,
                    "batch_row": result.metadata["episode_batch_rows"][_i],
                    "batch_cycle": result.metadata["episode_batch_cycles"][_i],
                    "rollout_batch_size": result.metadata["rollout_batch_size"],
                    "demand_seed": stream_seeds["demand"],
                    "actual_lead_time_seed": stream_seeds["actual_lead_time"],
                }
            )
            all_episode_records.append(rec)

        if include_node_sku_records:
            all_node_sku_records.extend(
                _node_sku_records_from_materialized_batch(
                    materialized_kpis,
                    specs,
                    graph,
                    retailer_node_indices=retailer_node_indices,
                    serviceable_sku_ids_by_node=serviceable_sku_ids_by_node,
                )
            )

    execution_digest_after = scenario_components_digest(scenario_components)
    identity_checks = [
        {
            "rank": dist.rank,
            "before": execution_digest_before,
            "after": execution_digest_after,
        }
    ]
    if dist.is_distributed:
        identity_checks = all_gather_object(identity_checks[0])
    if any(
        check is None
        or check.get("before") != check.get("after")
        or check.get("before") != execution_digest_before
        for check in identity_checks
    ):
        raise RuntimeError("scenario components mutated during evaluation")
    execution_identity = completed_execution_identity(
        source_scenario_digest=scenario_components.scenario.digest,
        execution_digest=execution_digest_after,
    )

    wall_end = time.perf_counter()
    local_wall_clock = wall_end - wall_start
    rank_local_batch_sizes: list[dict[str, Any]] = [
        {
            "rank": dist.rank,
            "batch_sizes": rollout_batch_sizes,
            "max_batch_size": max(rollout_batch_sizes, default=0),
        }
    ]

    if dist.is_distributed:
        rank_payload = {
            "rank": dist.rank,
            "episode_records": all_episode_records,
            "node_sku_records": all_node_sku_records,
            "wall_clock_seconds": local_wall_clock,
            "rollout_batch_sizes": rollout_batch_sizes,
        }
        gathered_payloads = all_gather_object(rank_payload)
        if dist.rank == 0:
            rank_local_batch_sizes = sorted(
                (
                    {
                        "rank": int(payload["rank"]),
                        "batch_sizes": list(payload.get("rollout_batch_sizes", [])),
                        "max_batch_size": max(
                            payload.get("rollout_batch_sizes", []), default=0
                        ),
                    }
                    for payload in gathered_payloads
                    if payload is not None
                ),
                key=lambda item: int(item["rank"]),
            )
            all_episode_records, all_node_sku_records, local_wall_clock = _merge_distributed_record_payloads(
                gathered_payloads, num_episodes
            )
        else:
            all_episode_records = []
            all_node_sku_records = []
    else:
        all_episode_records = sorted(
            all_episode_records,
            key=lambda r: int(r["episode_id"]),
        )[:num_episodes]
        if include_node_sku_records:
            all_node_sku_records = sorted(
                all_node_sku_records,
                key=lambda r: int(r["episode_id"]),
            )

    # --- Aggregate ---
    summary = _aggregate_summary(all_episode_records, eval_cfg)

    mc_result = MonteCarloResult(
        summary=summary,
        episode_records=all_episode_records,
        node_sku_records=all_node_sku_records[:],
        rollout_results=all_rollout_results,
        wall_clock_seconds=local_wall_clock,
        execution_identity=execution_identity,
        metadata={
            "device": resolved_device,
            "num_seeds": len(seeds),
            "num_episodes": len(all_episode_records),
            "num_envs_per_rollout": max(rollout_batch_sizes, default=0),
            "rollout_batch_sizes": rollout_batch_sizes,
            "rank_local_batch_sizes": rank_local_batch_sizes,
            "global_num_envs": global_num_envs,
            "distributed": dist.is_distributed,
            "rank": dist.rank,
            "world_size": dist.world_size,
            "episode_horizon": episode_horizon,
            "action_metric_scope": action_metric_scope,
            "action_metric_count": action_metric_count,
            "action_metric_indices": action_metric_indices,
            "node_labels_by_idx": [graph.node_idx_to_name.get(i, f"node_{i}") for i in range(graph.num_nodes)],
            "sku_ids_by_idx": [sid for sid, _ in sorted(graph.sku_id_to_idx.items(), key=lambda x: x[1])],
            "serviceable_sku_ids_by_node": {
                name: sorted(skus) for name, skus in graph.serviceable_skus_by_node().items()
            },
            "retailer_node_indices": graph.retailer_mask.nonzero(as_tuple=False).flatten().tolist(),
            "edge_labels_by_idx": _build_edge_labels(graph),
            **scenario_result_metadata,
            "execution_identity": execution_identity.to_dict(),
            **_build_graph_view_metadata(graph, scenario_metadata_source),
        },
    )
    mc_result.metadata.update(
        {
            "randomness_contract_version": RANDOMNESS_CONTRACT_VERSION,
            "randomness_scope": RANDOMNESS_SCOPE,
        }
    )

    return mc_result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


_NODE_TYPE_NAMES = {0: "supplier", 1: "warehouse", 2: "retailer", 3: "dc"}
_LANE_TYPE_NAMES = {0: "INBOUND", 1: "DELIVERY", 2: "TRANSFER"}


def _shard_episode_plan(
    episode_plan: list[EpisodeSpec],
    rank: int,
    world_size: int,
) -> list[EpisodeSpec]:
    """Return the deterministic round-robin shard for one rank."""
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    return episode_plan[rank::world_size]


def _bounded_episode_plan(
    episode_plan: list[EpisodeSpec],
    max_batch_size: int,
) -> list[list[EpisodeSpec]]:
    """Partition consecutive local episodes into non-empty bounded groups."""
    if max_batch_size < 1:
        raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
    return [
        episode_plan[start : start + max_batch_size]
        for start in range(0, len(episode_plan), max_batch_size)
    ]


def _merge_distributed_record_payloads(
    rank_payloads: list[Any],
    num_episodes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Merge all rank-local evaluation payloads on rank 0."""
    episode_records: list[dict[str, Any]] = []
    node_sku_records: list[dict[str, Any]] = []
    wall_clock_seconds = 0.0
    for payload in rank_payloads:
        if payload is None:
            continue
        episode_records.extend(payload.get("episode_records", []))
        node_sku_records.extend(payload.get("node_sku_records", []))
        wall_clock_seconds = max(
            wall_clock_seconds,
            float(payload.get("wall_clock_seconds", 0.0)),
        )
    episode_records = sorted(
        episode_records,
        key=lambda r: int(r["episode_id"]),
    )[:num_episodes]
    node_sku_records = sorted(
        node_sku_records,
        key=lambda r: int(r["episode_id"]),
    )
    return episode_records, node_sku_records, wall_clock_seconds


def _build_graph_view_metadata(
    graph: CompiledGraph,
    experiment_config: Any,
) -> dict[str, Any]:
    """Build graph-view metadata for evaluation artifacts."""
    # --- Node records ---
    node_records: list[dict[str, Any]] = []
    for i in range(graph.num_nodes):
        canonical = graph.node_idx_to_name.get(i, f"node_{i}")
        node_type_int = int(graph.node_types[i].item())
        node_records.append(
            {
                "idx": i,
                "id": canonical,
                "label": canonical,
                "type": _NODE_TYPE_NAMES.get(node_type_int, "unknown"),
            }
        )

    # --- Edge records (with lead-time mean/std) ---
    lt_cfg = experiment_config.lead_time
    # Build reverse mapping: edge_id -> edge_idx
    edge_idx_to_id: dict[int, str] = {v: k for k, v in graph.edge_id_to_idx.items()}

    edge_records: list[dict[str, Any]] = []
    for e in range(graph.num_edges):
        src_idx = int(graph.edge_src[e].item())
        dst_idx = int(graph.edge_dst[e].item())
        src_name = graph.node_idx_to_name.get(src_idx, f"node_{src_idx}")
        dst_name = graph.node_idx_to_name.get(dst_idx, f"node_{dst_idx}")
        lane_int = int(graph.lane_types[e].item())
        lane_name = _LANE_TYPE_NAMES.get(lane_int, "UNKNOWN")

        # Resolve lead-time mean/std: check edge_overrides first, then group
        edge_id = edge_idx_to_id.get(e, "")
        lt_mean: float | None = None
        lt_std: float | None = None
        if lane_name in lt_cfg.edge_groups:
            group = lt_cfg.edge_groups[lane_name]
            lt_mean = group.mean
            lt_std = group.std
        if edge_id in lt_cfg.edge_overrides:
            override = lt_cfg.edge_overrides[edge_id]
            if override.mean is not None:
                lt_mean = override.mean
            if override.std is not None:
                lt_std = override.std

        rec: dict[str, Any] = {
            "idx": e,
            "source": src_name,
            "target": dst_name,
            "label": f"{src_name} \u2192 {dst_name}",
            "lane_type": lane_name,
        }
        if lt_mean is not None:
            rec["lead_time_mean"] = lt_mean
        if lt_std is not None:
            rec["lead_time_std"] = lt_std
        edge_records.append(rec)

    # --- Retailer demand records ---
    demand_cfg = experiment_config.demand
    retailer_demand: list[dict[str, Any]] = []
    for i in range(graph.num_nodes):
        if not graph.retailer_mask[i]:
            continue
        node_name = graph.node_idx_to_name.get(i, f"node_{i}")
        target = demand_cfg.target_nodes.get(node_name)
        if target is None:
            continue
        if target.per_sku is not None:
            for sku_id, params in sorted(target.per_sku.items()):
                retailer_demand.append(
                    {
                        "node": node_name,
                        "node_idx": i,
                        "sku_id": sku_id,
                        "mean": params.mean,
                        "std": params.std,
                    }
                )
        elif target.mean is not None and target.std is not None:
            retailer_demand.append(
                {
                    "node": node_name,
                    "node_idx": i,
                    "sku_id": None,
                    "mean": target.mean,
                    "std": target.std,
                }
            )

    return {
        "graph_nodes": node_records,
        "graph_edges": edge_records,
        "retailer_demand": retailer_demand,
    }


def _build_edge_labels(graph: CompiledGraph) -> list[str]:
    """Build human-readable edge labels from source/dest node names."""
    labels = []
    for e in range(graph.num_edges):
        src_idx = int(graph.edge_src[e].item())
        dst_idx = int(graph.edge_dst[e].item())
        src = graph.node_idx_to_name.get(src_idx, f"node_{src_idx}")
        dst = graph.node_idx_to_name.get(dst_idx, f"node_{dst_idx}")
        labels.append(f"{src} \u2192 {dst}")
    return labels


_FLAT_RECORD_KPI_KEYS: tuple[str, ...] = (
    "total_cost",
    "holding_cost",
    "lost_sales_cost",
    "fixed_cost",
    "variable_cost",
    "shipping_cost",
    "fill_rate",
    "service_level",
    "inventory_turns",
    "average_daily_total_cost",
    "average_daily_holding_cost",
    "average_daily_lost_sales_cost",
    "average_daily_fixed_order_cost",
    "average_daily_variable_order_cost",
    "average_daily_shipping_cost",
    "total_lost_units",
    "stockout_node_sku_days",
    "average_on_hand_units",
    "average_pipeline_units",
    "requested_order_frequency",
    "average_accepted_order_size",
    "total_requested_quantity",
    "total_accepted_quantity",
    "constraint_binding_frequency",
)

_NODE_SKU_RECORD_KPI_KEYS: tuple[str, ...] = (
    "fill_rate_by_node_sku",
    "stockout_rate_by_node_sku",
    "cumulative_lost_sales_by_node_sku",
    "cumulative_demand_by_node_sku",
)


def _materialize_kpi_batch(
    kpis: dict[str, Tensor],
    *,
    include_node_sku: bool,
) -> dict[str, Tensor]:
    """Pack report KPIs and transfer the complete batch to CPU once."""
    keys = [key for key in _FLAT_RECORD_KPI_KEYS if key in kpis]
    if include_node_sku:
        keys.extend(key for key in _NODE_SKU_RECORD_KPI_KEYS if key in kpis)
    if not keys:
        return {}

    row_count = kpis[keys[0]].shape[0]
    columns = [kpis[key].detach().reshape(row_count, -1).float() for key in keys]
    widths = [column.shape[1] for column in columns]
    packed = torch.cat(columns, dim=1).cpu()

    unpacked: dict[str, Tensor] = {}
    start = 0
    for key, width in zip(keys, widths, strict=True):
        shape = kpis[key].shape
        unpacked[key] = packed[:, start : start + width].reshape(shape)
        start += width
    return unpacked


def _node_sku_records_from_materialized_batch(
    kpis: dict[str, Tensor],
    specs: list[EpisodeSpec],
    graph: CompiledGraph,
    *,
    retailer_node_indices: list[int],
    serviceable_sku_ids_by_node: dict[int, set[int]],
) -> list[dict[str, Any]]:
    """Build node/SKU records after one batch-level tensor conversion."""
    fill_rate = kpis.get("fill_rate_by_node_sku")
    if fill_rate is None:
        return []

    values_by_key = {
        key: value.tolist()
        for key in _NODE_SKU_RECORD_KPI_KEYS
        if (value := kpis.get(key)) is not None
    }
    sku_idx_to_id = {index: sku_id for sku_id, index in graph.sku_id_to_idx.items()}
    records: list[dict[str, Any]] = []
    for episode_row, spec in enumerate(specs):
        for retailer_row, node_idx in enumerate(retailer_node_indices):
            node_name = graph.node_idx_to_name.get(node_idx, f"node_{node_idx}")
            serviceable = serviceable_sku_ids_by_node[node_idx]
            for sku_idx in range(fill_rate.shape[-1]):
                sku_id = sku_idx_to_id.get(sku_idx)
                if sku_id is not None and sku_id not in serviceable:
                    continue
                record: dict[str, Any] = {
                    "episode_id": spec.episode_id,
                    "node": node_name,
                    "node_idx": node_idx,
                    "sku_idx": sku_idx,
                    "sku_id": sku_id,
                    "fill_rate": values_by_key["fill_rate_by_node_sku"][episode_row][
                        retailer_row
                    ][sku_idx],
                }
                for source_key, output_key in (
                    ("stockout_rate_by_node_sku", "stockout_rate"),
                    ("cumulative_lost_sales_by_node_sku", "cumulative_lost_sales"),
                    ("cumulative_demand_by_node_sku", "cumulative_demand"),
                ):
                    values = values_by_key.get(source_key)
                    if values is not None:
                        record[output_key] = values[episode_row][retailer_row][sku_idx]
                records.append(record)
    return records


def _kpi_dict_to_flat_record(
    kpis: dict[str, Tensor],
    episode_id: int,
    master_seed: int,
) -> dict[str, int | float]:
    """Convert KPIs to scalar metrics while retaining integer episode identity.

    Batches the per-KPI ``.cpu()`` transfers into a single host copy to keep
    GPU sync overhead at one boundary per episode rather than O(num KPIs).
    """
    # Reduce each tensor to a scalar on its current device, stack into one
    # 1-D tensor, then move once to CPU. Avoids O(N) host-device syncs.
    present_keys = [key for key in _FLAT_RECORD_KPI_KEYS if key in kpis]
    scalars = []
    for key in present_keys:
        t = kpis[key].detach()
        if t.numel() == 1:
            scalars.append(t.reshape(()))
        else:
            scalars.append(t.float().mean())
    stacked = torch.stack(scalars).cpu().tolist()
    values = dict(zip(present_keys, stacked, strict=True))
    return {
        "episode_id": episode_id,
        "seed": master_seed,
        "master_seed": master_seed,
        **values,
        "stockout_events": values["stockout_node_sku_days"],
    }


_BATCH_LEVEL_KPI_KEYS = frozenset({"var_95", "cvar_95"})


def _slice_kpis_batch_row(kpis: dict[str, Tensor], row: int) -> dict[str, Tensor]:
    """Select one episode row from batched KPI tensors (vec-env terminal batch)."""
    out: dict[str, Tensor] = {}
    for k, v in kpis.items():
        if k in _BATCH_LEVEL_KPI_KEYS:
            continue
        if not isinstance(v, Tensor):
            continue
        if v.dim() == 0:
            continue
        if v.shape[0] <= row:
            raise ValueError(f"KPI '{k}' batch dim {v.shape[0]} too small for row index {row}")
        out[k] = v[row : row + 1]
    return out


def episode_records_from_kpi_batch_row(
    kpis_batch: dict[str, Tensor],
    row: int,
    episode_id: int,
    master_seed: int,
    graph: CompiledGraph,
) -> tuple[dict[str, int | float], list[dict[str, Any]]]:
    """Convert one row of batched terminal KPIs into flat + node-SKU records.

    Used by neural-policy evaluation paths where
    :class:`~inventory_lab.envs.vec_env.InventoryVecEnv` returns batched
    ``info["kpis"]`` for all finished environments in a step.
    """
    single = _slice_kpis_batch_row(kpis_batch, row)
    flat = _kpi_dict_to_flat_record(single, episode_id, master_seed)
    node_sku = _extract_node_sku_records(single, episode_id, graph)
    return flat, node_sku


def _extract_node_sku_records(
    kpis: dict[str, Tensor],
    episode_id: int,
    graph: CompiledGraph,
) -> list[dict[str, Any]]:
    """Extract per-node per-SKU KPI records from episode KPIs."""
    records: list[dict[str, Any]] = []

    fill_rate_ns = kpis.get("fill_rate_by_node_sku")  # (1, N_ret, K) or (N_ret, K)
    if fill_rate_ns is None:
        return records

    def _squeeze(t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        t = t.detach().cpu()
        if t.dim() == 3:
            t = t.squeeze(0)
        return t

    fr = _squeeze(fill_rate_ns)
    assert fr is not None  # guaranteed: fill_rate_ns was checked above
    stockout_rate_ns = _squeeze(kpis.get("stockout_rate_by_node_sku"))
    cum_lost_ns = _squeeze(kpis.get("cumulative_lost_sales_by_node_sku"))
    cum_demand_ns = _squeeze(kpis.get("cumulative_demand_by_node_sku"))

    _N_ret, K = fr.shape

    # Map retailer indices to node names
    retailer_indices = []
    for n_idx in range(graph.num_nodes):
        if graph.retailer_mask[n_idx]:
            retailer_indices.append(n_idx)

    sku_idx_to_id = {idx: sid for sid, idx in graph.sku_id_to_idx.items()}

    for r_local, n_idx in enumerate(retailer_indices):
        node_name = graph.node_idx_to_name.get(n_idx, f"node_{n_idx}")
        serviceable = graph.serviceable_sku_ids(n_idx)
        for k in range(K):
            sku_id = sku_idx_to_id.get(k)
            if sku_id is not None and sku_id not in serviceable:
                continue
            rec: dict[str, Any] = {
                "episode_id": episode_id,
                "node": node_name,
                "node_idx": n_idx,
                "sku_idx": k,
                "sku_id": sku_id,
                "fill_rate": float(fr[r_local, k].item()),
            }
            if stockout_rate_ns is not None:
                rec["stockout_rate"] = float(stockout_rate_ns[r_local, k].item())
            if cum_lost_ns is not None:
                rec["cumulative_lost_sales"] = float(cum_lost_ns[r_local, k].item())
            if cum_demand_ns is not None:
                rec["cumulative_demand"] = float(cum_demand_ns[r_local, k].item())
            records.append(rec)

    return records


def _aggregate_summary(
    episode_records: list[dict[str, Any]],
    eval_cfg: Any,
) -> dict[str, dict[str, float]]:
    """Aggregate per-episode records into statistical summaries per metric."""
    if not episode_records:
        return {}

    agg_cfg = eval_cfg.aggregation

    # Collect metric values as tensors
    metric_keys = {
        "total_cost": "total_cost",
        "holding_cost": "holding_cost",
        "fill_rate": "fill_rate",
        "lost_sales_units": "total_lost_units",
        "lost_sales_cost": "lost_sales_cost",
        "stockout_events": "stockout_events",
        "service_level": "service_level",
        "inventory_turns": "inventory_turns",
        "var_95": None,  # computed from total_cost distribution
        "cvar_95": None,  # computed from total_cost distribution
    }

    summary: dict[str, dict[str, float]] = {}
    # Build tensors from episode records
    values: dict[str, Tensor] = {}
    for key, rec_key in metric_keys.items():
        if rec_key and rec_key in episode_records[0]:
            values[key] = torch.tensor([r[rec_key] for r in episode_records], dtype=torch.float64)

    # total_cost tensor for VaR/CVaR
    total_costs = values.get("total_cost")

    # Iterate in YAML list order (not set order) for consistent display
    for metric in eval_cfg.metrics:
        stats: dict[str, float] = {}

        if metric in _BATCH_LEVEL_KPI_KEYS and total_costs is not None:
            var, cvar = _var_cvar(total_costs, quantile=0.95)
            stats["value"] = float((var if metric == "var_95" else cvar).item())
            summary[metric] = stats
            continue

        if metric not in values:
            continue

        v = values[metric]

        if agg_cfg.compute_mean:
            stats["mean"] = float(v.mean().item())
        if agg_cfg.compute_std:
            stats["std"] = float(v.std().item()) if v.numel() > 1 else 0.0
        if agg_cfg.compute_quantiles:
            for q in agg_cfg.compute_quantiles:
                q_val = float(torch.quantile(v, q).item())
                stats[f"q{q}"] = q_val

        summary[metric] = stats

    return summary


__all__ = [
    "MonteCarloResult",
    "episode_records_from_kpi_batch_row",
    "run_monte_carlo_evaluation",
    "run_scenario_evaluation",
]
