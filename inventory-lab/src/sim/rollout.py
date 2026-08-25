"""Rollout runner: orchestrates full episodes on GPU.

Executes synchronized reset → fixed-horizon cycle → KPI collection for
batched parallel environments. Direct calls can collect multiple cycles from a
fixed batch allocation.

All hot-path operations stay on-device. No .cpu() calls during the step loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import PolicyInputProvider, resolve_policy_inputs
from inventory_lab.sim.randomness import (
    RANDOMNESS_CONTRACT_VERSION,
    RANDOMNESS_SCOPE,
    derive_named_stream_seed,
    derive_rollout_group_seed,
    make_named_generator,
)
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step

# ---------------------------------------------------------------------------
# Policy protocol
# ---------------------------------------------------------------------------


class Policy(Protocol):
    """Minimal interface for policies consumed by the rollout runner.

    Any callable ``(SimState) -> Tensor`` with shape ``(B, |F|)`` satisfies
    this protocol.  Example policies and learned policies both work.
    """

    def __call__(self, state: SimState) -> Tensor: ...


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class RolloutResult:
    """Container for rollout results.

    Attributes
    ----------
    episode_kpis : list[dict[str, Tensor]]
        Per-completed-episode KPI dicts (from :func:`compute_episode_kpis`).
        Each dict has keys like ``total_cost``, ``fill_rate``, etc.
        Per-environment tensors are squeezed to scalars or 1-D where
        the batch dimension was 1 (single env slice).
    episode_seeds : list[int]
        Immutable per-episode seed identities (parallel to ``episode_kpis``).
        The complete ordered list and allocated batch size derive one rollout
        group seed; one device-local generator per named stream drives batched
        stochastic draws. Reproducibility is fixed-topology only.
    num_episodes : int
        Total number of completed episodes.
    horizon : int
        Episode length (number of steps per episode).
    wall_clock_seconds : float
        Wall-clock time for the entire rollout (seconds).
    trajectories : dict[str, Tensor] | None
        When trajectory storage is enabled, contains:
        - ``inventory``:           (num_episodes, T, N, K)  end-of-period on-hand
        - ``inventory_after_arrivals``: (num_episodes, T, N, K) step-2 pre-demand
        - ``demand``:              (num_episodes, T, N_ret, K)
        - ``lost_sales``:          (num_episodes, T, N_ret, K)
        - ``costs``:               (num_episodes, T, 5)
        - ``actions``:             (num_episodes, T, |F|)
        - ``costs_by_node_sku``:   (num_episodes, T, N, K, 5)
        - ``actions_by_node_sku``: (num_episodes, T, N, K)
        - ``lead_times``:          (num_episodes, T, E, K)
        All on CPU. ``None`` when trajectory storage is disabled.
    metadata : dict[str, Any]
        Additional metadata (device, num_envs, etc.).
    """

    episode_kpis: list[dict[str, Tensor]]
    episode_seeds: list[int]
    num_episodes: int
    horizon: int
    wall_clock_seconds: float
    trajectories: dict[str, Tensor] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Rollout runner
# ---------------------------------------------------------------------------


def run_rollout(
    *,
    num_envs: int,
    episode_horizon: int,
    device: str,
    graph: CompiledGraph,
    policy: Policy,
    cost_module: CostModule,
    demand_sampler: DemandSampler,
    lead_time_module: LeadTimeModule,
    num_episodes: int,
    seeds: list[int] | None = None,
    store_trajectories: bool = False,
    initial_inventory_fn: Any | None = None,
    warmup_steps: int = 0,
    measurement_steps: int | None = None,
    action_metric_mask: Tensor | None = None,
    policy_input_provider: PolicyInputProvider | None = None,
) -> RolloutResult:
    """Run a batched rollout collecting *num_episodes* complete episodes.

    Parameters
    ----------
    num_envs:
        Number of parallel environments (batch size B).
    episode_horizon:
        Number of steps per episode (T).
    device:
        PyTorch device string (e.g. ``"cuda:0"``).
    graph:
        Compiled graph (read-only).
    policy:
        Policy callable: ``(SimState) -> (B, |F|)`` action tensor.
    cost_module:
        Cost module for per-step cost computation.
    demand_sampler:
        Demand sampler for exogenous demand.
    lead_time_module:
        Lead-time module for pipeline insertion.
    num_episodes:
        Total number of complete episodes to collect.
    seeds:
        Optional exact list of one seed identity per episode. The ordered list
        and ``num_envs`` derive the version-4 rollout-group seed. If ``None``,
        sequential integers are used. Exact replay requires the same ordered
        seeds, batch size, device class, policy RNG configuration, and pinned
        PyTorch/CUDA runtime.
    store_trajectories:
        When ``True``, pre-allocate and fill per-step trajectory tensors
        on-device, then transfer to CPU at the end.
    initial_inventory_fn:
        Optional callable ``(SimState, Tensor | None) -> None`` that sets
        initial inventory on the state after reset.  The second argument
        is a boolean mask of shape ``(B,)`` indicating which envs were
        reset (``None`` on the initial call, meaning all envs).
        If ``None``, inventory starts at zero.
    warmup_steps:
        Number of initial transitions excluded from all episode metrics.
        Physical inventory, pipeline, time, done flags, and per-step values
        are retained.
    measurement_steps:
        Number of transitions included in episode metrics. With zero warm-up,
        the episode horizon is always used for legacy compatibility. With
        nonzero warm-up, ``None`` resolves to the remaining horizon and an
        explicit value must fill the horizon exactly.
    action_metric_mask:
        Optional Boolean tensor of shape ``(|F|,)`` on the simulator device.
        It selects flat action identities used by request/acceptance metrics;
        ``None`` includes every eligible action.
    policy_input_provider:
        Optional trusted-local provider for the complete atomic policy-input
        snapshot. Resolution occurs immediately before every policy call.
    Returns
    -------
    RolloutResult
        Collected KPIs, seeds, timing, and optional trajectories.

    Notes
    -----
    Direct multi-cycle calls retain the allocated ``num_envs`` for every
    cycle. Surplus rows in a partial final cycle may consume named-stream RNG
    draws, but are omitted from episode results. This is intentional and part
    of version-4 fixed-topology replay.
    """
    dev = torch.device(device)
    B = num_envs
    T = episode_horizon

    if B < 1:
        raise ValueError(f"num_envs must be positive, got {B}")
    if T < 1:
        raise ValueError(f"episode_horizon must be positive, got {T}")
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be positive, got {num_episodes}")

    N = graph.num_nodes
    K = graph.num_skus
    N_ret = int(graph.retailer_mask.sum().item())
    F = graph.num_actions

    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
    measured_horizon = T if warmup_steps == 0 else T - warmup_steps if measurement_steps is None else measurement_steps
    if measured_horizon <= 0:
        raise ValueError(f"measurement_steps must be positive, got {measured_horizon}")
    if warmup_steps + measured_horizon != T:
        raise ValueError(
            f"warmup_steps + measurement_steps must equal episode_horizon: {warmup_steps} + {measured_horizon} != {T}"
        )

    if action_metric_mask is None:
        resolved_action_metric_mask = torch.ones(F, dtype=torch.bool, device=dev)
    else:
        if action_metric_mask.dtype != torch.bool or action_metric_mask.shape != (F,):
            raise ValueError(
                "action_metric_mask must be Boolean with shape "
                f"({F},), got dtype={action_metric_mask.dtype}, "
                f"shape={tuple(action_metric_mask.shape)}"
            )
        if action_metric_mask.device != dev:
            raise ValueError(
                f"action_metric_mask must be on the simulator device {dev}, got {action_metric_mask.device}"
            )
        resolved_action_metric_mask = action_metric_mask
    action_metric_count = resolved_action_metric_mask.sum()

    # ---------------------------------------------------------------
    # Seed management
    # ---------------------------------------------------------------
    if seeds is not None and len(seeds) != num_episodes:
        raise ValueError(
            f"seeds list length ({len(seeds)}) must equal num_episodes ({num_episodes})"
        )
    episode_seeds = list(seeds) if seeds is not None else list(range(num_episodes))
    rollout_group_seed = derive_rollout_group_seed(episode_seeds, B)
    actual_lead_time_gen = make_named_generator(
        rollout_group_seed,
        "actual_lead_time",
        dev,
    )
    demand_gen = make_named_generator(rollout_group_seed, "demand", dev)

    # Track which episode seed label each env slot is currently running.
    seed_cursor = 0
    n_initial = min(B, num_episodes)
    env_seed = torch.full((B,), -1, dtype=torch.long, device=dev)
    env_seed[:n_initial] = torch.tensor(
        episode_seeds[:n_initial], dtype=torch.long, device=dev
    )
    seed_cursor = n_initial

    # ---------------------------------------------------------------
    # State initialization
    # ---------------------------------------------------------------
    L_max = lead_time_module.L_max
    state = SimState.zeros(B, graph, L_max, dev)
    step_buffers = StepBuffers.create(B, graph, L_max, dev)
    if initial_inventory_fn is not None:
        initial_inventory_fn(state, None)

    # ---------------------------------------------------------------
    # Trajectory storage (on-device during rollout)
    # ---------------------------------------------------------------
    # We store trajectories in per-env-slot buffers of shape (T, ...).
    # When an episode completes, the trajectory is sliced and saved.
    traj_inv: Tensor | None = None
    traj_inv_aa: Tensor | None = None  # inventory_after_arrivals (step-2)
    traj_demand: Tensor | None = None
    traj_lost: Tensor | None = None
    traj_costs: Tensor | None = None
    traj_actions: Tensor | None = None
    traj_costs_nk: Tensor | None = None
    traj_actions_nk: Tensor | None = None
    traj_lead_times: Tensor | None = None

    E_edges = graph.num_edges

    if store_trajectories:
        traj_inv = torch.zeros(B, T, N, K, dtype=torch.float32, device=dev)
        traj_inv_aa = torch.zeros(B, T, N, K, dtype=torch.float32, device=dev)
        traj_demand = torch.zeros(B, T, N_ret, K, dtype=torch.float32, device=dev)
        traj_lost = torch.zeros(B, T, N_ret, K, dtype=torch.float32, device=dev)
        traj_costs = torch.zeros(B, T, 5, dtype=torch.float32, device=dev)
        traj_actions = torch.zeros(B, T, F, dtype=torch.float32, device=dev)
        traj_costs_nk = torch.zeros(B, T, N, K, 5, dtype=torch.float32, device=dev)
        traj_actions_nk = torch.zeros(B, T, N, K, dtype=torch.float32, device=dev)
        traj_lead_times = torch.zeros(B, T, E_edges, K, dtype=torch.float32, device=dev)

    # ---------------------------------------------------------------
    # Collection buffers
    # ---------------------------------------------------------------
    # Batch-level KPI dicts and seed tensors are accumulated on-device
    # during the loop.  Per-episode splitting happens after the loop
    # to avoid per-env Python loops and host-device sync in the hot path.
    episodes_collected = 0
    collected_batch_kpis: list[dict[str, Tensor]] = []
    collected_seed_batches: list[Tensor] = []
    collected_traj_inv: list[Tensor] = []
    collected_traj_inv_aa: list[Tensor] = []
    collected_traj_demand: list[Tensor] = []
    collected_traj_lost: list[Tensor] = []
    collected_traj_costs: list[Tensor] = []
    collected_traj_actions: list[Tensor] = []
    collected_traj_costs_nk: list[Tensor] = []
    collected_traj_actions_nk: list[Tensor] = []
    collected_traj_lead_times: list[Tensor] = []
    collected_batch_rows: list[Tensor] = []
    collected_batch_cycles: list[Tensor] = []

    batch_idx = torch.arange(B, device=dev)  # constant index vector
    cycle_reset_mask = torch.ones(B, dtype=torch.bool, device=dev)

    # Pre-allocated buffer for inbound action aggregation (trajectory recording)
    inbound_buffer: Tensor | None = None
    if store_trajectories:
        inbound_buffer = torch.zeros(B, N, K, dtype=torch.float32, device=dev)
        inbound_edge_dst = graph.edge_dst.view(1, E_edges, 1).expand(B, E_edges, K)
    else:
        inbound_edge_dst = None

    # Pre-allocate seeds on GPU to avoid per-reset CPU→GPU transfers
    all_seeds_t = torch.tensor(episode_seeds, dtype=torch.long, device=dev)

    # ---------------------------------------------------------------
    # Rollout loop
    # ---------------------------------------------------------------
    wall_start = time.perf_counter()

    cycle = 0
    while episodes_collected < num_episodes:
        # The named product range covers exactly one synchronized fixed-horizon
        # cycle and closes before rollout-boundary result materialization.
        with torch.profiler.record_function("inventory_lab.rollout.synchronized_cycle"):
            for period in range(T):
                # --- Forecast and policy action ---
                resolve_policy_inputs(
                    state,
                    graph,
                    demand_sampler,
                    lead_time_module,
                    cost_module,
                    policy_input_provider,
                )
                actions = policy(state)  # (B, F)

                # --- Record trajectory (pre-step: actions only) ---
                if store_trajectories:
                    traj_actions[:, period] = actions  # type: ignore[index]

                # --- Batched sampling for lead-times and demand ---
                # Reuse step_buffers' noise scratch tensors to avoid per-step
                # allocator churn. Fixed lead times use the cached (E, K)
                # tensor and ignore ``out``.
                lt_out = (
                    step_buffers.lead_time_noise
                    if lead_time_module._config.mode != "fixed"
                    else None
                )
                lt_batch = lead_time_module.sample(
                    B,
                    generator=actual_lead_time_gen,
                    out=lt_out,
                )
                demand_batch = demand_sampler.sample(
                    B,
                    generator=demand_gen,
                    out=step_buffers.demand_noise,
                )

                # --- Transition step ---
                step_result = step(
                    state=state,
                    actions=actions,
                    graph=graph,
                    demand_sampler=demand_sampler,
                    lead_time_module=lead_time_module,
                    episode_length=T,
                    cost_module=cost_module,
                    demand_override=demand_batch,
                    lead_time_override=lt_batch,
                    compute_detailed_costs=store_trajectories,
                    buffers=step_buffers,
                    action_metric_mask=resolved_action_metric_mask,
                )

                # Unpack: when detailed costs are requested, step returns a tuple.
                detailed_costs: Tensor | None
                _reward: Tensor
                if store_trajectories and isinstance(step_result, tuple):
                    _reward, detailed_costs = step_result
                else:
                    assert isinstance(step_result, Tensor)
                    _reward = step_result
                    detailed_costs = None

                # --- Record post-step trajectory data (same-period quantities) ---
                if store_trajectories:
                    assert inbound_buffer is not None
                    assert inbound_edge_dst is not None
                    traj_inv[:, period] = state.inventory  # type: ignore[index]
                    traj_inv_aa[:, period] = state.inventory_after_arrivals  # type: ignore[index]
                    traj_demand[:, period] = state.demand  # type: ignore[index]
                    traj_lost[:, period] = state.lost_sales  # type: ignore[index]
                    traj_costs[:, period] = state.costs  # type: ignore[index]

                    if lt_batch.dim() == 2:
                        traj_lead_times[:, period] = lt_batch.float().unsqueeze(0).expand(  # type: ignore[index]
                            B, -1, -1
                        )
                    else:
                        traj_lead_times[:, period] = lt_batch.float()  # type: ignore[index]

                    if detailed_costs is not None:
                        traj_costs_nk[:, period] = detailed_costs  # type: ignore[index]

                    inbound_buffer.zero_()
                    inbound_buffer.scatter_add_(
                        1,
                        inbound_edge_dst,
                        state.realized_shipments,
                    )
                    traj_actions_nk[:, period] = inbound_buffer  # type: ignore[index]

                # The transition that reaches ``warmup_steps`` evolves physical
                # state normally, then its metrics are discarded exactly once.
                # Measurement begins with the following transition.
                if warmup_steps > 0 and period + 1 == warmup_steps:
                    state.reset_metrics()

            # Every row has now completed exactly T transitions. Select the
            # required prefix with the static batch index vector; surplus rows
            # in a partial final cycle are intentionally omitted only here.
            remaining = num_episodes - episodes_collected
            n_collect = min(B, remaining)
            cycle_indices = batch_idx[:n_collect]
            batch_kpis = _compute_batch_env_kpis(
                state,
                cycle_indices,
                graph,
                action_metric_count,
            )
            collected_batch_kpis.append(batch_kpis)
            collected_seed_batches.append(env_seed[cycle_indices].clone())
            collected_batch_rows.append(cycle_indices.clone())
            collected_batch_cycles.append(
                torch.full((n_collect,), cycle, dtype=torch.long, device=dev)
            )
            episodes_collected += n_collect

            if store_trajectories:
                collected_traj_inv.append(traj_inv[:n_collect].clone())  # type: ignore[index]
                collected_traj_inv_aa.append(traj_inv_aa[:n_collect].clone())  # type: ignore[index]
                collected_traj_demand.append(traj_demand[:n_collect].clone())  # type: ignore[index]
                collected_traj_lost.append(traj_lost[:n_collect].clone())  # type: ignore[index]
                collected_traj_costs.append(traj_costs[:n_collect].clone())  # type: ignore[index]
                collected_traj_actions.append(traj_actions[:n_collect].clone())  # type: ignore[index]
                collected_traj_costs_nk.append(traj_costs_nk[:n_collect].clone())  # type: ignore[index]
                collected_traj_actions_nk.append(traj_actions_nk[:n_collect].clone())  # type: ignore[index]
                collected_traj_lead_times.append(traj_lead_times[:n_collect].clone())  # type: ignore[index]

            # Keep reset and seed placement at the synchronized cycle boundary.
            n_assign = min(B, num_episodes - seed_cursor)
            if n_assign > 0:
                env_seed[:n_assign] = all_seeds_t[
                    seed_cursor : seed_cursor + n_assign
                ]
                seed_cursor += n_assign

            state.reset(cycle_reset_mask)
            if initial_inventory_fn is not None:
                initial_inventory_fn(state, cycle_reset_mask)

            if store_trajectories:
                traj_inv.zero_()  # type: ignore[union-attr]
                traj_inv_aa.zero_()  # type: ignore[union-attr]
                traj_demand.zero_()  # type: ignore[union-attr]
                traj_lost.zero_()  # type: ignore[union-attr]
                traj_costs.zero_()  # type: ignore[union-attr]
                traj_actions.zero_()  # type: ignore[union-attr]
                traj_costs_nk.zero_()  # type: ignore[union-attr]
                traj_actions_nk.zero_()  # type: ignore[union-attr]
                traj_lead_times.zero_()  # type: ignore[union-attr]
            cycle += 1

    wall_end = time.perf_counter()

    # ---------------------------------------------------------------
    # Split batch KPIs into per-episode dicts (post-loop, single pass)
    # ---------------------------------------------------------------
    _BATCH_LEVEL_KEYS = {"var_95", "cvar_95"}
    collected_kpis: list[dict[str, Tensor]] = []
    for batch_kpis in collected_batch_kpis:
        n = next(iter(batch_kpis.values())).shape[0]
        for i in range(n):
            kpis = {k: v[i : i + 1].clone() for k, v in batch_kpis.items() if k not in _BATCH_LEVEL_KEYS}
            collected_kpis.append(kpis)
    collected_kpis = collected_kpis[:num_episodes]

    # Transfer seeds to CPU (single host sync at rollout boundary)
    collected_seeds: list[int] = []
    if collected_seed_batches:
        collected_seeds = torch.cat(collected_seed_batches)[:num_episodes].cpu().tolist()

    # ---------------------------------------------------------------
    # Assemble trajectories (transfer to CPU at the end)
    # ---------------------------------------------------------------
    trajectories: dict[str, Tensor] | None = None
    if store_trajectories and collected_traj_inv:
        # Each element is (n_done_i, T, ...) from a batch of done envs.
        # Concatenate along dim 0 and trim to num_episodes.
        trajectories = {
            "inventory": torch.cat(collected_traj_inv, dim=0)[:num_episodes].cpu(),
            "inventory_after_arrivals": (torch.cat(collected_traj_inv_aa, dim=0)[:num_episodes].cpu()),
            "demand": torch.cat(collected_traj_demand, dim=0)[:num_episodes].cpu(),
            "lost_sales": torch.cat(collected_traj_lost, dim=0)[:num_episodes].cpu(),
            "costs": torch.cat(collected_traj_costs, dim=0)[:num_episodes].cpu(),
            "actions": torch.cat(collected_traj_actions, dim=0)[:num_episodes].cpu(),
            "costs_by_node_sku": torch.cat(collected_traj_costs_nk, dim=0)[:num_episodes].cpu(),
            "actions_by_node_sku": torch.cat(collected_traj_actions_nk, dim=0)[:num_episodes].cpu(),
            "lead_times": torch.cat(collected_traj_lead_times, dim=0)[:num_episodes].cpu(),
        }
    metadata: dict[str, Any] = {
        "num_envs": B,
        "device": str(dev),
        "randomness_contract_version": RANDOMNESS_CONTRACT_VERSION,
        "randomness_scope": RANDOMNESS_SCOPE,
        "rollout_group_seed": rollout_group_seed,
        "rollout_batch_size": B,
        "episode_batch_rows": (
            torch.cat(collected_batch_rows)[:num_episodes].cpu().tolist()
        ),
        "episode_batch_cycles": (
            torch.cat(collected_batch_cycles)[:num_episodes].cpu().tolist()
        ),
        "random_stream_seeds": {
            "demand": derive_named_stream_seed(rollout_group_seed, "demand"),
            "actual_lead_time": derive_named_stream_seed(
                rollout_group_seed,
                "actual_lead_time",
            ),
        },
    }
    if warmup_steps > 0:
        metadata.update(
            {
                "warmup_steps": warmup_steps,
                "measurement_steps": measured_horizon,
            }
        )

    return RolloutResult(
        episode_kpis=collected_kpis,
        episode_seeds=collected_seeds,
        num_episodes=len(collected_kpis),
        horizon=T,
        wall_clock_seconds=wall_end - wall_start,
        trajectories=trajectories,
        metadata=metadata,
    )


def _compute_batch_env_kpis(
    state: SimState,
    indices: Tensor,
    graph: CompiledGraph,
    action_metric_count: Tensor,
) -> dict[str, Tensor]:
    """Extract KPIs for a subset of environments from the batched state.

    Creates a temporary SimState view over the selected *indices* and calls
    :func:`compute_episode_kpis`.  All tensors stay on-device.

    Parameters
    ----------
    indices:
        1-D int64 tensor of environment indices to extract.
    """
    sub = state.subset(indices)
    return compute_episode_kpis(
        sub,
        graph,
        action_metric_count=action_metric_count,
    )


__all__ = ["Policy", "RolloutResult", "run_rollout"]
