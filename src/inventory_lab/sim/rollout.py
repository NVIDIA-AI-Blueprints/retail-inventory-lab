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
        Per-episode seed labels (parallel to ``episode_kpis``).

        When ``per_env_seeding=False`` (default): metadata-only labels.
        A single shared generator is seeded from ``seeds[0]``.
        Reproducibility is at the rollout level only.

        When ``per_env_seeding=True``: each environment's demand and
        lead-time draws are driven by its own ``torch.Generator``
        seeded from this value.  Replaying with the same episode seed
        reproduces that episode's stochastic draws.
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
    per_env_seeding: bool = False,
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
        When *per_env_seeding* is ``False`` (default), a single
        rollout-level generator is seeded from ``seeds[0]`` and shared
        across all envs.  Reproducibility is per-rollout: same
        ``seeds[0]`` + same ``num_envs`` = identical results.
        When *per_env_seeding* is ``True``, each environment gets its
        own ``torch.Generator`` seeded from its corresponding entry in
        ``seeds``, giving per-episode reproducibility.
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
    per_env_seeding:
        When ``True``, each environment slot gets its own
        ``torch.Generator`` seeded from the episode seed assigned to
        that slot.  This enables per-episode reproducibility: replaying
        with the same episode seed reproduces that episode's demand and
        lead-time draws.  Involves a Python loop of B small kernel
        launches per step - suitable for evaluation (B typically 8-64),
        not recommended for large-batch training.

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
    # Seed management
    # ---------------------------------------------------------------
    if seeds is not None and len(seeds) < num_episodes:
        raise ValueError(
            f"seeds list length ({len(seeds)}) < num_episodes ({num_episodes})"
        )

    # Shared rollout-level generator (always created; used when
    # per_env_seeding is False).
    rollout_gen = torch.Generator(device=dev)
    initial_seed = seeds[0] if seeds is not None else 0
    rollout_gen.manual_seed(initial_seed)

    # Track which episode seed each env slot is currently running.
    # When per_env_seeding is True, this also drives per-env generators.
    seed_cursor = 0
    n_initial = min(B, num_episodes)
    env_seed = torch.full((B,), -1, dtype=torch.long, device=dev)
    if seeds is not None:
        env_seed[:n_initial] = torch.tensor(seeds[:n_initial], dtype=torch.long, device=dev)
    else:
        env_seed[:n_initial] = torch.arange(n_initial, dtype=torch.long, device=dev)
    seed_cursor = n_initial

    # Per-env generators: each env gets its own torch.Generator seeded
    # from its episode seed.  Enables per-episode reproducibility at the
    # cost of B sequential sample calls per step.
    env_gens: list[torch.Generator] | None = None
    if per_env_seeding:
        env_gens = []
        for b in range(B):
            g = torch.Generator(device=dev)
            s = seeds[b] if seeds is not None and b < len(seeds) else b
            g.manual_seed(s)
            env_gens.append(g)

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

    if store_trajectories:
        traj_inv = torch.zeros(B, T, N, K, dtype=torch.float32, device=dev)
        traj_inv_aa = torch.zeros(B, T, N, K, dtype=torch.float32, device=dev)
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
    collected_traj_inv_aa: list[Tensor] = []
    collected_traj_demand: list[Tensor] = []
    collected_traj_lost: list[Tensor] = []
    collected_traj_costs: list[Tensor] = []
    collected_traj_actions: list[Tensor] = []
    collected_traj_costs_nk: list[Tensor] = []
    collected_traj_actions_nk: list[Tensor] = []

    # Track per-env step index for trajectory recording
    env_step = torch.zeros(B, dtype=torch.long, device=dev)
    batch_idx = torch.arange(B, device=dev)  # constant index vector

    # Pre-allocated buffer for inbound action aggregation (trajectory recording)
    inbound_buffer: Tensor | None = None
    if store_trajectories:
        inbound_buffer = torch.zeros(B, N, K, dtype=torch.float32, device=dev)

    # Pre-allocate seeds on GPU to avoid per-reset CPU→GPU transfers
    all_seeds_t = torch.tensor(seeds, dtype=torch.long, device=dev) if seeds is not None else None

    # ---------------------------------------------------------------
    # Rollout loop
    # ---------------------------------------------------------------
    wall_start = time.perf_counter()

    while episodes_collected < num_episodes:
        # --- Policy action ---
        actions = policy(state)  # (B, F)

        # --- Record trajectory (pre-step: actions only) ---
        # Unconditional masked indexing: avoids .any() host-device sync.
        # When valid is all-False, vi/vt are empty and assignments are no-ops.
        if store_trajectories:
            valid = env_step < T
            vi = batch_idx[valid]
            vt = env_step[valid]
            traj_actions[vi, vt] = actions[valid]  # type: ignore[index]

        # --- Batched sampling for lead-times and demand ---
        if env_gens is not None:
            # Per-env generators: loop over envs for per-episode reproducibility.
            demand_parts = [
                demand_sampler.sample(1, generator=env_gens[b]) for b in range(B)
            ]
            demand_batch = torch.cat(demand_parts, dim=0)  # (B, N_ret, K)
            lt_single = lead_time_module.sample(1, generator=env_gens[0])
            if lt_single.dim() == 2:
                # Fixed mode: (E, K), deterministic — no per-env variation.
                lt_batch = lt_single
            else:
                lt_parts = [lt_single] + [
                    lead_time_module.sample(1, generator=env_gens[b])
                    for b in range(1, B)
                ]
                lt_batch = torch.cat(lt_parts, dim=0)  # (B, E, K)
        else:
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
        # Unconditional masked indexing: avoids .any() host-device sync.
        if store_trajectories:
            valid = env_step < T
            vi = batch_idx[valid]
            vt = env_step[valid]
            traj_inv[vi, vt] = state.inventory[valid]  # type: ignore[index]
            traj_inv_aa[vi, vt] = state.inventory_after_arrivals[valid]  # type: ignore[index]
            traj_demand[vi, vt] = state.demand[valid]  # type: ignore[index]
            traj_lost[vi, vt] = state.lost_sales[valid]  # type: ignore[index]
            traj_costs[vi, vt] = state.costs[valid]  # type: ignore[index]

            # Per-node x SKU cost breakdown (already computed by step)
            if detailed_costs is not None:
                traj_costs_nk[vi, vt] = detailed_costs[valid]  # type: ignore[index]

            # Inbound realized shipments per (node, SKU)
            E_edges = graph.num_edges
            a_bar_valid = state.realized_shipments[valid]  # (V, E, K)
            V = a_bar_valid.shape[0]
            if V > 0:
                edge_dst_exp = graph.edge_dst.view(1, E_edges, 1).expand(V, E_edges, K)
                inbound = inbound_buffer[:V]  # type: ignore[index]
                inbound.zero_()
                inbound.scatter_add_(1, edge_dst_exp, a_bar_valid)
                traj_actions_nk[vi, vt] = inbound  # type: ignore[index]

        env_step += 1

        # --- Check for done environments and collect KPIs ---
        # Single torch.where replaces .any() + torch.where() to cut one
        # host-device sync per step.  .numel() reads cached shape (no sync).
        done_mask = state.done  # (B,) bool
        done_indices_all = torch.where(done_mask)[0]
        n_done_all = done_indices_all.numel()

        if n_done_all > 0:
            # Limit to the number of episodes we still need.
            remaining = num_episodes - episodes_collected
            done_indices = done_indices_all[:remaining]
            n_done = done_indices.numel()

            # Compute KPIs for done envs we still need (on-device).
            # Clone values so that state.reset() doesn't zero them.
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
                    collected_traj_inv_aa.append(
                        traj_inv_aa[done_indices].clone()  # type: ignore[index]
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

            # --- Masked reset for ALL done envs ---
            # Reuse done_indices_all to avoid a second torch.where sync.
            n_assign = min(n_done_all, num_episodes - seed_cursor)
            if n_assign > 0:
                if all_seeds_t is not None:
                    new_seeds = all_seeds_t[seed_cursor : seed_cursor + n_assign]
                else:
                    new_seeds = torch.arange(
                        seed_cursor, seed_cursor + n_assign,
                        dtype=torch.long, device=dev,
                    )
                env_seed[done_indices_all[:n_assign]] = new_seeds

                # Re-seed per-env generators for reset env slots.
                if env_gens is not None:
                    new_seeds_cpu = new_seeds.cpu().tolist()
                    done_slots = done_indices_all[:n_assign].cpu().tolist()
                    for slot, s in zip(done_slots, new_seeds_cpu, strict=True):
                        env_gens[slot].manual_seed(s)

                seed_cursor += n_assign

            state.reset(done_mask)
            if initial_inventory_fn is not None:
                initial_inventory_fn(state, done_mask)

            # Reset trajectory buffers and step counters for reset envs
            env_step[done_mask] = 0
            if store_trajectories:
                traj_inv[done_mask] = 0.0  # type: ignore[index]
                traj_inv_aa[done_mask] = 0.0  # type: ignore[index]
                traj_demand[done_mask] = 0.0  # type: ignore[index]
                traj_lost[done_mask] = 0.0  # type: ignore[index]
                traj_costs[done_mask] = 0.0  # type: ignore[index]
                traj_actions[done_mask] = 0.0  # type: ignore[index]
                traj_costs_nk[done_mask] = 0.0  # type: ignore[index]
                traj_actions_nk[done_mask] = 0.0  # type: ignore[index]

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
            "inventory_after_arrivals": (
                torch.cat(collected_traj_inv_aa, dim=0)[:num_episodes].cpu()
            ),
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
    sub = state.subset(indices)
    return compute_episode_kpis(sub, graph, cost_module)


__all__ = ["Policy", "RolloutResult", "run_rollout"]
