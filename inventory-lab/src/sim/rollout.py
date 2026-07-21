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
from inventory_lab.sim.forecast import LeadTimeForecaster
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.randomness import (
    RANDOMNESS_CONTRACT_VERSION,
    RANDOMNESS_SCOPE,
    derive_named_stream_seed,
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
        Per-episode seed labels (parallel to ``episode_kpis``).
        These are metadata labels only. A single shared generator is
        seeded from ``seeds[0]`` and drives all stochastic draws, so
        reproducibility is at the rollout level only.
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
        - ``lead_time_forecasts``: (num_episodes, T, E), forecast-aware path only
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
    lead_time_forecaster: LeadTimeForecaster | None = None,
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
        A single rollout-level generator is seeded from ``seeds[0]``
        and shared across all envs. Reproducibility is per-rollout:
        same ``seeds[0]`` + same ``num_envs`` = identical results.
        Additional entries in ``seeds`` are carried through as
        per-episode metadata labels in the result.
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
    lead_time_forecaster:
        Optional provider for a policy-visible ``(B, E)`` lead-time forecast.
        The forecast is validated and assigned immediately before each policy
        call. Actual lead time and demand are sampled only after the policy.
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

    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
    measured_horizon = (
        T
        if warmup_steps == 0
        else T - warmup_steps
        if measurement_steps is None
        else measurement_steps
    )
    if measured_horizon <= 0:
        raise ValueError(f"measurement_steps must be positive, got {measured_horizon}")
    if warmup_steps + measured_horizon != T:
        raise ValueError(
            "warmup_steps + measurement_steps must equal episode_horizon: "
            f"{warmup_steps} + {measured_horizon} != {T}"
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
                "action_metric_mask must be on the simulator device "
                f"{dev}, got {action_metric_mask.device}"
            )
        resolved_action_metric_mask = action_metric_mask
    action_metric_count = resolved_action_metric_mask.sum()

    # ---------------------------------------------------------------
    # Seed management
    # ---------------------------------------------------------------
    if seeds is not None and len(seeds) < num_episodes:
        raise ValueError(f"seeds list length ({len(seeds)}) < num_episodes ({num_episodes})")

    # Preserve the legacy shared generator path exactly when no forecaster is
    # supplied. Forecast-aware rollouts split only the two exogenous streams.
    rollout_gen = torch.Generator(device=dev)
    initial_seed = seeds[0] if seeds is not None else 0
    rollout_gen.manual_seed(initial_seed)
    if lead_time_forecaster is None:
        actual_lead_time_gen = rollout_gen
        demand_gen = rollout_gen
    else:
        actual_lead_time_gen = make_named_generator(
            initial_seed,
            "actual_lead_time",
            dev,
        )
        demand_gen = make_named_generator(initial_seed, "demand", dev)

    # Track which episode seed label each env slot is currently running.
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
    traj_inv_aa: Tensor | None = None  # inventory_after_arrivals (step-2)
    traj_demand: Tensor | None = None
    traj_lost: Tensor | None = None
    traj_costs: Tensor | None = None
    traj_actions: Tensor | None = None
    traj_costs_nk: Tensor | None = None
    traj_actions_nk: Tensor | None = None
    traj_lead_times: Tensor | None = None
    traj_lead_time_forecasts: Tensor | None = None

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
        if lead_time_forecaster is not None:
            traj_lead_time_forecasts = torch.zeros(
                B,
                T,
                E_edges,
                dtype=torch.float32,
                device=dev,
            )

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
    collected_traj_lead_time_forecasts: list[Tensor] = []
    collected_batch_rows: list[Tensor] = []
    collected_batch_cycles: list[Tensor] = []

    # Track per-env step index for trajectory recording
    env_step = torch.zeros(B, dtype=torch.long, device=dev)
    env_cycle = torch.zeros(B, dtype=torch.long, device=dev)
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
        # --- Forecast and policy action ---
        if lead_time_forecaster is not None:
            forecast = lead_time_forecaster.forecast(state)
            _validate_lead_time_forecast(forecast, B, E_edges, dev)
            state.lead_time_forecast = forecast
        actions = policy(state)  # (B, F)

        # --- Record trajectory (pre-step: actions only) ---
        # Unconditional masked indexing: avoids .any() host-device sync.
        # When valid is all-False, vi/vt are empty and assignments are no-ops.
        if store_trajectories:
            valid = env_step < T
            vi = batch_idx[valid]
            vt = env_step[valid]
            traj_actions[vi, vt] = actions[valid]  # type: ignore[index]
            if traj_lead_time_forecasts is not None:
                assert state.lead_time_forecast is not None
                traj_lead_time_forecasts[vi, vt] = state.lead_time_forecast[valid]

        # --- Batched sampling for lead-times and demand ---
        # Reuse step_buffers' noise scratch tensors to avoid per-step allocator
        # churn for the (B, E, K) and (B, N_ret, K) standard-normal draws.
        # In fixed-lead-time mode the sampler ignores `out` and returns the
        # cached (E, K) tensor.
        lt_out = step_buffers.lead_time_noise if lead_time_module._config.mode != "fixed" else None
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

            # Sampled lead times: (B, E, K) stochastic or (E, K) fixed
            if lt_batch.dim() == 2:
                # Fixed mode: broadcast (E, K) to all valid envs
                traj_lead_times[vi, vt] = lt_batch.float().unsqueeze(0).expand(vi.shape[0], -1, -1)  # type: ignore[index]
            else:
                traj_lead_times[vi, vt] = lt_batch[valid].float()  # type: ignore[index]

            # Per-node x SKU cost breakdown (already computed by step)
            if detailed_costs is not None:
                traj_costs_nk[vi, vt] = detailed_costs[valid]  # type: ignore[index]

            # Inbound realized shipments per (node, SKU)
            a_bar_valid = state.realized_shipments[valid]  # (V, E, K)
            V = a_bar_valid.shape[0]
            if V > 0:
                edge_dst_exp = graph.edge_dst.view(1, E_edges, 1).expand(V, E_edges, K)
                inbound = inbound_buffer[:V]  # type: ignore[index]
                inbound.zero_()
                inbound.scatter_add_(1, edge_dst_exp, a_bar_valid)
                traj_actions_nk[vi, vt] = inbound  # type: ignore[index]

        env_step += 1

        # The transition that reaches ``warmup_steps`` evolves physical state
        # normally, then its metrics are discarded exactly once. Measurement
        # begins with the following transition.
        if warmup_steps > 0:
            state.reset_metrics(env_step == warmup_steps)

        # --- Check for done environments and collect KPIs ---
        # Single torch.where replaces .any() + torch.where() to cut one
        # host-device sync per step.  .numel() reads cached shape (no sync).
        # Snapshot terminal rows before reset mutates ``state.done`` in place.
        # The independent mask owns the entire reset lifecycle below: physical
        # state, initial inventory, step counters, and trajectory buffers.
        done_mask = state.done.clone()  # (B,) bool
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
                    state,
                    done_indices,
                    graph,
                    cost_module,
                    action_metric_count,
                )
                # Accumulate batch KPIs and seeds on-device.
                # Per-episode splitting is deferred to after the loop.
                collected_batch_kpis.append(batch_kpis)
                collected_seed_batches.append(env_seed[done_indices].clone())
                if lead_time_forecaster is not None:
                    collected_batch_rows.append(done_indices.clone())
                    collected_batch_cycles.append(env_cycle[done_indices].clone())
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
                    collected_traj_lead_times.append(
                        traj_lead_times[done_indices].clone()  # type: ignore[index]
                    )
                    if traj_lead_time_forecasts is not None:
                        collected_traj_lead_time_forecasts.append(
                            traj_lead_time_forecasts[done_indices].clone()
                        )

            # --- Masked reset for ALL done envs ---
            # Reuse done_indices_all to avoid a second torch.where sync.
            n_assign = min(n_done_all, num_episodes - seed_cursor)
            if n_assign > 0:
                if all_seeds_t is not None:
                    new_seeds = all_seeds_t[seed_cursor : seed_cursor + n_assign]
                else:
                    new_seeds = torch.arange(
                        seed_cursor,
                        seed_cursor + n_assign,
                        dtype=torch.long,
                        device=dev,
                    )
                env_seed[done_indices_all[:n_assign]] = new_seeds

                seed_cursor += n_assign

            state.reset(done_mask)
            env_cycle[done_mask] += 1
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
                traj_lead_times[done_mask] = 0.0  # type: ignore[index]
                if traj_lead_time_forecasts is not None:
                    traj_lead_time_forecasts[done_mask] = 0.0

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
                k: v[i : i + 1].clone() for k, v in batch_kpis.items() if k not in _BATCH_LEVEL_KEYS
            }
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
            "inventory_after_arrivals": (
                torch.cat(collected_traj_inv_aa, dim=0)[:num_episodes].cpu()
            ),
            "demand": torch.cat(collected_traj_demand, dim=0)[:num_episodes].cpu(),
            "lost_sales": torch.cat(collected_traj_lost, dim=0)[:num_episodes].cpu(),
            "costs": torch.cat(collected_traj_costs, dim=0)[:num_episodes].cpu(),
            "actions": torch.cat(collected_traj_actions, dim=0)[:num_episodes].cpu(),
            "costs_by_node_sku": torch.cat(collected_traj_costs_nk, dim=0)[:num_episodes].cpu(),
            "actions_by_node_sku": torch.cat(collected_traj_actions_nk, dim=0)[:num_episodes].cpu(),
            "lead_times": torch.cat(collected_traj_lead_times, dim=0)[:num_episodes].cpu(),
        }
        if collected_traj_lead_time_forecasts:
            trajectories["lead_time_forecasts"] = torch.cat(
                collected_traj_lead_time_forecasts,
                dim=0,
            )[:num_episodes].cpu()

    metadata: dict[str, Any] = {
        "num_envs": B,
        "device": str(dev),
    }
    if lead_time_forecaster is not None:
        metadata.update(
            {
                "randomness_contract_version": RANDOMNESS_CONTRACT_VERSION,
                "randomness_scope": RANDOMNESS_SCOPE,
                "rollout_group_seed": initial_seed,
                "rollout_batch_size": B,
                "episode_batch_rows": (
                    torch.cat(collected_batch_rows)[:num_episodes].cpu().tolist()
                ),
                "episode_batch_cycles": (
                    torch.cat(collected_batch_cycles)[:num_episodes].cpu().tolist()
                ),
                "random_stream_seeds": {
                    "demand": derive_named_stream_seed(initial_seed, "demand"),
                    "actual_lead_time": derive_named_stream_seed(
                        initial_seed,
                        "actual_lead_time",
                    ),
                },
            }
        )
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
    cost_module: CostModule | None,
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
        cost_module,
        action_metric_count=action_metric_count,
    )


def _validate_lead_time_forecast(
    forecast: Tensor,
    batch_size: int,
    num_edges: int,
    device: torch.device,
) -> None:
    """Validate a provider result before exposing it to the policy."""
    if not isinstance(forecast, Tensor):
        raise TypeError(
            "lead-time forecaster must return a Tensor, "
            f"got {type(forecast).__name__}"
        )
    if forecast.shape != (batch_size, num_edges):
        raise ValueError(
            "lead-time forecast must have shape "
            f"({batch_size}, {num_edges}), got {tuple(forecast.shape)}"
        )
    if forecast.device != device:
        raise ValueError(
            f"lead-time forecast must be on simulator device {device}, "
            f"got {forecast.device}"
        )
    if forecast.dtype != torch.float32:
        raise ValueError(
            "lead-time forecast must have dtype torch.float32, "
            f"got {forecast.dtype}"
        )
    if not bool(torch.isfinite(forecast).all()):
        raise ValueError("lead-time forecast must contain only finite values")
    if not bool((forecast > 0).all()):
        raise ValueError("lead-time forecast must contain only positive values")


__all__ = ["Policy", "RolloutResult", "run_rollout"]
