"""Rollout runner: orchestrates full episodes on GPU.

Executes reset → step loop → KPI collection for batched parallel environments.
Supports masked auto-reset (when an env finishes, collect its KPIs and reset it)
to collect an arbitrary number of episodes from a fixed batch of environments.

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
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step

# ---------------------------------------------------------------------------
# Policy protocol
# ---------------------------------------------------------------------------


class Policy(Protocol):
    """Minimal interface for policies consumed by the rollout runner.

    Any callable ``(SimState) -> Tensor`` with shape ``(B, |F|)`` satisfies
    this protocol.  Both :class:`SSPolicy` and future NN policies work.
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
        Metadata seed labels for each completed episode (parallel to
        ``episode_kpis``).  These are *not* independent replay seeds:
        reproducibility is at the rollout level (same initial seed +
        same ``num_envs`` = identical results).  Individual episodes
        cannot be replayed in isolation from these values.
    num_episodes : int
        Total number of completed episodes.
    horizon : int
        Episode length (number of steps per episode).
    wall_clock_seconds : float
        Wall-clock time for the entire rollout (seconds).
    trajectories : dict[str, Tensor] | None
        When trajectory storage is enabled, contains:
        - ``inventory``:           (num_episodes, T, N, K)
        - ``demand``:              (num_episodes, T, N_ret, K)
        - ``lost_sales``:          (num_episodes, T, N_ret, K)
        - ``costs``:               (num_episodes, T, 5)
        - ``actions``:             (num_episodes, T, |F|)
        - ``costs_by_node_sku``:   (num_episodes, T, N, K, 5)
        - ``actions_by_node_sku``: (num_episodes, T, N, K)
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
        Optional list of seeds for reproducibility.
        Length must be >= *num_episodes*.  A single rollout-level
        generator is seeded from ``seeds[0]`` and shared across all
        envs.  Reproducibility is guaranteed per-rollout: same seed
        list + same ``num_envs`` = identical results.  Per-episode
        isolation across different batch sizes is *not* guaranteed.
        If ``None``, sequential integers are used.
    store_trajectories:
        When ``True``, pre-allocate and fill per-step trajectory tensors
        on-device, then transfer to CPU at the end.
    initial_inventory_fn:
        Optional callable ``(SimState, Tensor | None) -> None`` that sets
        initial inventory on the state after reset.  The second argument
        is a boolean mask of shape ``(B,)`` indicating which envs were
        reset (``None`` on the initial call, meaning all envs).
        If ``None``, inventory starts at zero.

    Returns
    -------
    RolloutResult
        Collected KPIs, seeds, timing, and optional trajectories.
    """
    dev = torch.device(device)
    B = num_envs
    T = episode_horizon

    N = graph.num_nodes
    K = graph.num_skus
    N_ret = int(graph.retailer_mask.sum().item())
    F = graph.num_actions

    # ---------------------------------------------------------------
    # Seed management — single rollout-level generator
    # ---------------------------------------------------------------
    if seeds is not None and len(seeds) < num_episodes:
        raise ValueError(
            f"seeds list length ({len(seeds)}) < num_episodes ({num_episodes})"
        )

    # Single generator shared across all envs.  Batched sample(B) calls
    # draw B independent samples in one kernel launch instead of B
    # sequential single-sample calls.
    rollout_gen = torch.Generator(device=dev)
    initial_seed = seeds[0] if seeds is not None else 0
    rollout_gen.manual_seed(initial_seed)

    # Track which episode seed each env slot is currently running
    # (metadata only — does not drive per-env generators).
    # Kept as a device tensor to avoid host-device sync during the loop.
    seed_cursor = 0
    n_initial = min(B, num_episodes)
    env_seed = torch.full((B,), -1, dtype=torch.long, device=dev)
    if seeds is not None:
        env_seed[:n_initial] = torch.tensor(seeds[:n_initial], dtype=torch.long, device=dev)
    else:
        env_seed[:n_initial] = torch.arange(n_initial, dtype=torch.long, device=dev)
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
    traj_demand: Tensor | None = None
    traj_lost: Tensor | None = None
    traj_costs: Tensor | None = None
    traj_actions: Tensor | None = None
    traj_costs_nk: Tensor | None = None
    traj_actions_nk: Tensor | None = None

    if store_trajectories:
        traj_inv = torch.zeros(B, T, N, K, dtype=torch.float32, device=dev)
        traj_demand = torch.zeros(B, T, N_ret, K, dtype=torch.float32, device=dev)
        traj_lost = torch.zeros(B, T, N_ret, K, dtype=torch.float32, device=dev)
        traj_costs = torch.zeros(B, T, 5, dtype=torch.float32, device=dev)
        traj_actions = torch.zeros(B, T, F, dtype=torch.float32, device=dev)
        traj_costs_nk = torch.zeros(B, T, N, K, 5, dtype=torch.float32, device=dev)
        traj_actions_nk = torch.zeros(B, T, N, K, dtype=torch.float32, device=dev)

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
    collected_traj_demand: list[Tensor] = []
    collected_traj_lost: list[Tensor] = []
    collected_traj_costs: list[Tensor] = []
    collected_traj_actions: list[Tensor] = []
    collected_traj_costs_nk: list[Tensor] = []
    collected_traj_actions_nk: list[Tensor] = []

    # Track per-env step index for trajectory recording
    env_step = torch.zeros(B, dtype=torch.long, device=dev)
    batch_idx = torch.arange(B, device=dev)  # constant index vector

    # ---------------------------------------------------------------
    # Rollout loop
    # ---------------------------------------------------------------
    wall_start = time.perf_counter()

    while episodes_collected < num_episodes:
        # --- Policy action ---
        actions = policy(state)  # (B, F)

        # --- Record trajectory (pre-step: actions only) ---
        if store_trajectories:
            valid = env_step < T
            if valid.any():
                vi = batch_idx[valid]
                vt = env_step[valid]
                traj_actions[vi, vt] = actions[valid]  # type: ignore[index]

        # --- Batched sampling for lead-times and demand ---
        lt_batch = lead_time_module.sample(B, generator=rollout_gen)   # (B, E, K) or (E, K)
        demand_batch = demand_sampler.sample(B, generator=rollout_gen)  # (B, N_ret, K)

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

        # --- Record post-step trajectory data (all same-period quantities) ---
        if store_trajectories:
            valid = env_step < T
            if valid.any():
                vi = batch_idx[valid]
                vt = env_step[valid]
                traj_inv[vi, vt] = state.inventory_after_arrivals[valid]  # type: ignore[index]
                traj_demand[vi, vt] = state.demand[valid]  # type: ignore[index]
                traj_lost[vi, vt] = state.lost_sales[valid]  # type: ignore[index]
                traj_costs[vi, vt] = state.costs[valid]  # type: ignore[index]

                # Per-node x SKU cost breakdown (already computed by step)
                if detailed_costs is not None:
                    traj_costs_nk[vi, vt] = detailed_costs[valid]  # type: ignore[index]

                # Inbound realized shipments per (node, SKU)
                E = graph.num_edges
                a_bar_valid = state.realized_shipments[valid]  # (V, E, K)
                V = a_bar_valid.shape[0]
                edge_dst_exp = graph.edge_dst.view(1, E, 1).expand(V, E, K)
                inbound = torch.zeros(V, N, K, dtype=torch.float32, device=dev)
                inbound.scatter_add_(1, edge_dst_exp, a_bar_valid)
                traj_actions_nk[vi, vt] = inbound  # type: ignore[index]

        env_step += 1

        # --- Check for done environments and collect KPIs ---
        done_mask = state.done  # (B,) bool
        if done_mask.any():
            done_indices = torch.where(done_mask)[0]

            # Limit to the number of episodes we still need.
            remaining = num_episodes - episodes_collected
            done_indices = done_indices[:remaining]

            # Compute KPIs for all done envs at once (on-device).
            # Clone values so that state.reset() doesn't zero them.
            n_done = done_indices.numel()
            if n_done > 0:
                batch_kpis = _compute_batch_env_kpis(
                    state, done_indices, graph, cost_module
                )
                # Accumulate batch KPIs and seeds on-device.
                # Per-episode splitting is deferred to after the loop.
                collected_batch_kpis.append(batch_kpis)
                collected_seed_batches.append(env_seed[done_indices].clone())
                episodes_collected += n_done

                # Collect trajectories: batch-slice all done envs at once.
                if store_trajectories:
                    collected_traj_inv.append(
                        traj_inv[done_indices].clone()  # type: ignore[index]
                    )
                    collected_traj_demand.append(
                        traj_demand[done_indices].clone()  # type: ignore[index]
                    )
                    collected_traj_lost.append(
                        traj_lost[done_indices].clone()  # type: ignore[index]
                    )
                    collected_traj_costs.append(
                        traj_costs[done_indices].clone()  # type: ignore[index]
                    )
                    collected_traj_actions.append(
                        traj_actions[done_indices].clone()  # type: ignore[index]
                    )
                    collected_traj_costs_nk.append(
                        traj_costs_nk[done_indices].clone()  # type: ignore[index]
                    )
                    collected_traj_actions_nk.append(
                        traj_actions_nk[done_indices].clone()  # type: ignore[index]
                    )

            # --- Masked reset for done envs ---
            reset_mask = done_mask.clone()

            # Update seed tracking for metadata (no per-env reseed needed;
            # the shared rollout generator continues its RNG stream).
            # Vectorized: assign new seeds to reset env slots without
            # a per-env Python loop.
            reset_indices = torch.where(reset_mask)[0]
            n_reset = reset_indices.numel()
            n_assign = min(n_reset, num_episodes - seed_cursor)
            if n_assign > 0:
                if seeds is not None:
                    new_seeds = torch.tensor(
                        seeds[seed_cursor : seed_cursor + n_assign],
                        dtype=torch.long, device=dev,
                    )
                else:
                    new_seeds = torch.arange(
                        seed_cursor, seed_cursor + n_assign,
                        dtype=torch.long, device=dev,
                    )
                env_seed[reset_indices[:n_assign]] = new_seeds
                seed_cursor += n_assign

            state.reset(reset_mask)
            if initial_inventory_fn is not None:
                initial_inventory_fn(state, reset_mask)

            # Reset trajectory buffers and step counters for reset envs
            env_step[reset_mask] = 0
            if store_trajectories:
                traj_inv[reset_mask] = 0.0  # type: ignore[index]
                traj_demand[reset_mask] = 0.0  # type: ignore[index]
                traj_lost[reset_mask] = 0.0  # type: ignore[index]
                traj_costs[reset_mask] = 0.0  # type: ignore[index]
                traj_actions[reset_mask] = 0.0  # type: ignore[index]
                traj_costs_nk[reset_mask] = 0.0  # type: ignore[index]
                traj_actions_nk[reset_mask] = 0.0  # type: ignore[index]

    wall_end = time.perf_counter()

    # ---------------------------------------------------------------
    # Split batch KPIs into per-episode dicts (post-loop, single pass)
    # ---------------------------------------------------------------
    _BATCH_LEVEL_KEYS = {"var_95", "cvar_95"}
    collected_kpis: list[dict[str, Tensor]] = []
    for batch_kpis in collected_batch_kpis:
        n = next(iter(batch_kpis.values())).shape[0]
        for i in range(n):
            kpis = {
                k: v[i : i + 1].clone()
                for k, v in batch_kpis.items()
                if k not in _BATCH_LEVEL_KEYS
            }
            collected_kpis.append(kpis)
    collected_kpis = collected_kpis[:num_episodes]

    # Transfer seeds to CPU (single host sync at rollout boundary)
    collected_seeds: list[int] = []
    if collected_seed_batches:
        collected_seeds = (
            torch.cat(collected_seed_batches)[:num_episodes].cpu().tolist()
        )

    # ---------------------------------------------------------------
    # Assemble trajectories (transfer to CPU at the end)
    # ---------------------------------------------------------------
    trajectories: dict[str, Tensor] | None = None
    if store_trajectories and collected_traj_inv:
        # Each element is (n_done_i, T, ...) from a batch of done envs.
        # Concatenate along dim 0 and trim to num_episodes.
        trajectories = {
            "inventory": torch.cat(collected_traj_inv, dim=0)[:num_episodes].cpu(),
            "demand": torch.cat(collected_traj_demand, dim=0)[:num_episodes].cpu(),
            "lost_sales": torch.cat(collected_traj_lost, dim=0)[:num_episodes].cpu(),
            "costs": torch.cat(collected_traj_costs, dim=0)[:num_episodes].cpu(),
            "actions": torch.cat(collected_traj_actions, dim=0)[:num_episodes].cpu(),
            "costs_by_node_sku": torch.cat(collected_traj_costs_nk, dim=0)[:num_episodes].cpu(),
            "actions_by_node_sku": torch.cat(collected_traj_actions_nk, dim=0)[:num_episodes].cpu(),
        }

    return RolloutResult(
        episode_kpis=collected_kpis,
        episode_seeds=collected_seeds,
        num_episodes=len(collected_kpis),
        horizon=T,
        wall_clock_seconds=wall_end - wall_start,
        trajectories=trajectories,
        metadata={
            "num_envs": B,
            "device": str(dev),
        },
    )


def _compute_batch_env_kpis(
    state: SimState,
    indices: Tensor,
    graph: CompiledGraph,
    cost_module: CostModule | None,
) -> dict[str, Tensor]:
    """Extract KPIs for a subset of environments from the batched state.

    Creates a temporary SimState view over the selected *indices* and calls
    :func:`compute_episode_kpis`.  All tensors stay on-device.

    Parameters
    ----------
    indices:
        1-D int64 tensor of environment indices to extract.
    """
    sub = SimState(
        inventory=state.inventory[indices],
        pipeline=state.pipeline[indices],
        time_step=state.time_step[indices],
        done=state.done[indices],
        lost_sales=state.lost_sales[indices],
        demand=state.demand[indices],
        costs=state.costs[indices],
        realized_shipments=state.realized_shipments[indices],
        cumulative_cost=state.cumulative_cost[indices],
        cumulative_costs_by_component=state.cumulative_costs_by_component[indices],
        cumulative_lost_sales=state.cumulative_lost_sales[indices],
        cumulative_demand=state.cumulative_demand[indices],
        stockout_steps=state.stockout_steps[indices],
        cumulative_inventory=state.cumulative_inventory[indices],
        inventory_after_arrivals=state.inventory_after_arrivals[indices],
    )
    return compute_episode_kpis(sub, graph, cost_module)


__all__ = ["Policy", "RolloutResult", "run_rollout"]
