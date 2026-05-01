"""Vectorized Gymnasium-compatible environment wrapping the inventory simulator.

This is a thin wrapper: all transition, reward, and stochastic semantics live
in the sim/ layer.  The wrapper exposes reset()/step() and defines
observation_space / action_space with correct shapes and dtypes.

Observation: flat feature vector built by envs.observations.build_obs().
Action: continuous non-negative shipment quantities, shape (B, |F|),
decoded by envs.actions.decode_actions().

All tensors stay on the device specified at construction time.
"""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from inventory_lab.envs.actions import NonNegativityMethod, decode_actions
from inventory_lab.envs.observations import ObservationConfig, build_obs, compute_obs_dim
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step as sim_step


def obs_dim(graph: CompiledGraph, obs_config: ObservationConfig | None = None) -> int:
    """Compute the flat observation dimension.

    Thin wrapper around :func:`observations.compute_obs_dim` for backwards
    compatibility.
    """
    if obs_config is None:
        obs_config = ObservationConfig()
    return compute_obs_dim(graph, obs_config)


# ---------------------------------------------------------------------------
# Vectorized environment
# ---------------------------------------------------------------------------


class InventoryVecEnv(gym.Env):  # type: ignore[type-arg]
    """Batched Gymnasium environment wrapping the inventory simulator.

    Parameters
    ----------
    num_envs:
        Number of parallel environments (batch size B).
    episode_length:
        Number of steps per episode (T).
    graph:
        Compiled graph (read-only).
    cost_module:
        Cost module for per-step cost computation.
    demand_sampler:
        Demand sampler for exogenous demand.
    lead_time_module:
        Lead-time module for pipeline insertion.
    device:
        PyTorch device string (e.g. ``"cuda:0"``).
    seed:
        Optional seed for the shared RNG generator.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}  # type: ignore[misc]

    def __init__(
        self,
        *,
        num_envs: int,
        episode_length: int,
        graph: CompiledGraph,
        cost_module: CostModule,
        demand_sampler: DemandSampler,
        lead_time_module: LeadTimeModule,
        device: str = "cpu",
        seed: int | None = None,
        obs_config: ObservationConfig | None = None,
        action_method: NonNegativityMethod = NonNegativityMethod.SOFTPLUS,
        action_scale: float = 30.0,
        action_round_to_int: bool = True,
        initial_inventory_fn: Any | None = None,
    ) -> None:
        super().__init__()

        self._num_envs = num_envs
        self._episode_length = episode_length
        self._graph = graph
        self._cost_module = cost_module
        self._demand_sampler = demand_sampler
        self._lead_time_module = lead_time_module
        self._device = torch.device(device)
        self._L_max = lead_time_module.L_max
        self._initial_inventory_fn = initial_inventory_fn

        # Observation / action config
        self._obs_config = obs_config or ObservationConfig(episode_length=episode_length)
        self._action_method = action_method
        self._action_scale = action_scale
        self._action_round_to_int = action_round_to_int

        # RNG
        self._generator = torch.Generator(device=self._device)
        if seed is not None:
            self._generator.manual_seed(seed)

        # Spaces
        od = compute_obs_dim(graph, self._obs_config)
        F = graph.num_actions
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(num_envs, od),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(num_envs, F),
            dtype=np.float32,
        )

        # Lazily initialised state and scratch buffers (created on first reset)
        self._state: SimState | None = None
        self._buffers: StepBuffers | None = None
        self._pipe_buffer: Tensor | None = None
        self._mask_buffer: Tensor | None = None
        self._truncated: Tensor | None = None
        self._needs_reset = True

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def state(self) -> SimState:
        """Direct access to the underlying SimState (read-only intent)."""
        assert self._state is not None, "Call reset() before accessing state"
        return self._state

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Reset all environments and return initial observation.

        Parameters
        ----------
        seed:
            Optional seed for the RNG generator.
        options:
            Unused, accepted for Gymnasium compatibility.

        Returns
        -------
        obs:
            Flat observation tensor, shape (B, obs_dim), float32, on device.
        info:
            Dict with ``"cost_components"`` (B, 5) and ``"kpis"`` (empty at reset).
        """
        if seed is not None:
            self._generator.manual_seed(seed)

        if self._state is None:
            self._state = SimState.zeros(self._num_envs, self._graph, self._L_max, self._device)
            self._buffers = StepBuffers.create(
                self._num_envs, self._graph, self._L_max, self._device
            )
            self._pipe_buffer = torch.zeros(
                self._num_envs,
                self._graph.num_nodes,
                self._graph.num_skus,
                dtype=torch.float32,
                device=self._device,
            )
            if self._obs_config.include_action_mask:
                self._mask_buffer = torch.ones(
                    self._num_envs,
                    self._graph.num_actions,
                    dtype=torch.float32,
                    device=self._device,
                )
            self._truncated = torch.zeros(
                self._num_envs,
                dtype=torch.bool,
                device=self._device,
            )
            if self._initial_inventory_fn is not None:
                self._initial_inventory_fn(self._state, None)
        else:
            # Reset all environments
            all_mask = torch.ones(self._num_envs, dtype=torch.bool, device=self._device)
            self._state.reset(all_mask)

        self._needs_reset = False
        obs = build_obs(
            self._state,
            self._graph,
            self._obs_config,
            pipe_buffer=self._pipe_buffer,
            mask_buffer=self._mask_buffer,
        )
        info = self._build_info()
        return obs, info

    def step(  # type: ignore[override]
        self, action: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Any]]:
        """Execute one step across all environments.

        Parameters
        ----------
        action:
            Shipment quantities, shape (B, |F|), float32.

        Returns
        -------
        obs:
            Next observation, shape (B, obs_dim), float32.
        reward:
            Per-env reward (negative cost), shape (B,), float32.
        terminated:
            Per-env terminal flags, shape (B,), bool.
        truncated:
            Always False (episodes end via ``terminated``), shape (B,), bool.
        info:
            Dict with cost decomposition, KPIs for done envs, and
            ``"final_obs"`` for auto-reset envs.
        """
        assert not self._needs_reset, "Call reset() before step()"
        assert self._state is not None

        expected_shape = (self._num_envs, self._graph.num_actions)
        if tuple(action.shape) != expected_shape:
            raise ValueError(f"Expected action shape {expected_shape}, got {tuple(action.shape)}")

        # Decode actions: enforce non-negativity via configured method
        action = decode_actions(
            action,
            self._graph,
            method=self._action_method,
            scale=self._action_scale,
            round_to_int=self._action_round_to_int,
        )

        # --- Simulator transition (all semantics live here) ---
        reward = sim_step(
            state=self._state,
            actions=action,
            graph=self._graph,
            demand_sampler=self._demand_sampler,
            lead_time_module=self._lead_time_module,
            episode_length=self._episode_length,
            cost_module=self._cost_module,
            generator=self._generator,
            buffers=self._buffers,
        )
        # step() returns Tensor when compute_detailed_costs=False (default)
        assert isinstance(reward, Tensor)

        # Terminal flags (set by transition step 10)
        terminated = self._state.done.clone()  # (B,) bool
        assert self._truncated is not None
        truncated = self._truncated  # pre-allocated, always False

        # Build info before auto-reset (so done envs still have their data)
        info = self._build_info(terminated_mask=terminated)

        # --- Masked auto-reset for done environments ---
        # Build pre-reset observation once and save final-obs rows for
        # terminated envs. Skip the post-reset rebuild when no envs are
        # done. Reuses the host sync already paid by _build_info via
        # `done_indices.numel() > 0` so we are not adding a new sync.
        obs = build_obs(
            self._state,
            self._graph,
            self._obs_config,
            pipe_buffer=self._pipe_buffer,
            mask_buffer=self._mask_buffer,
        )
        info["final_obs"] = obs[terminated].clone()
        self._state.reset(terminated)
        if "done_indices" in info:
            reset_obs = build_obs(
                self._state,
                self._graph,
                self._obs_config,
                pipe_buffer=self._pipe_buffer,
                mask_buffer=self._mask_buffer,
            )
            obs[terminated] = reset_obs[terminated]
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Info construction
    # ------------------------------------------------------------------

    def _build_info(self, terminated_mask: Tensor | None = None) -> dict[str, Any]:
        """Build the info dict with cost decomposition and optional KPIs.

        Cost components are always included. KPIs are included only for
        environments that have terminated (computing KPIs requires a
        completed episode).
        """
        assert self._state is not None
        info: dict[str, Any] = {
            # NOTE: shared, read-only view of state.costs (B, 5). Consumers
            # MUST treat this as immutable: it is overwritten by the next
            # transition.step() call. Clone explicitly if longer-lived
            # access is required.
            "cost_components": self._state.costs,
        }

        if terminated_mask is not None:
            done_indices = torch.where(terminated_mask)[0]
            # When no envs are done, done_indices is empty and the subset /
            # KPI ops are zero-cost no-ops — avoids the host-device sync
            # that .any() would force every step.
            if done_indices.numel() > 0:
                sub = self._state.subset(done_indices)
                kpis = compute_episode_kpis(sub, self._graph, self._cost_module)
                info["kpis"] = kpis
                info["done_indices"] = done_indices

        return info


__all__ = ["InventoryVecEnv", "obs_dim"]
