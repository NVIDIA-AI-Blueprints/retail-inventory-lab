"""Vectorized Gymnasium-compatible environment wrapping the inventory simulator.

This is a thin wrapper: all transition, reward, and stochastic semantics live
in the sim/ layer.  The wrapper exposes reset()/step() and defines
observation_space / action_space with correct shapes and dtypes.

Observation: flat feature vector built by envs.observations.build_obs().
Action: continuous non-negative shipment quantities, shape (B, |F|),
decoded by envs.actions.decode_actions().

The vector env is torch-native so large batched rollouts can stay on the device
specified at construction time. In the usual GPU training path, simulator state,
observations, policy actions, rewards, costs, and KPIs can flow
GPU -> policy -> GPU sim step without per-step CPU/GPU copies.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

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
from inventory_lab.sim.policy_inputs import PolicyInputProvider, resolve_policy_inputs
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step as sim_step

if TYPE_CHECKING:
    from inventory_lab.config.experiment import ExperimentConfig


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


class InventoryVecEnv(gym.vector.VectorEnv[Tensor, Tensor | np.ndarray, Tensor]):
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

    metadata: ClassVar[dict[str, Any]] = {  # type: ignore[misc]
        "render_modes": [],
        "autoreset_mode": gym.vector.AutoresetMode.SAME_STEP,
    }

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
        policy_input_provider: PolicyInputProvider | None = None,
        action_method: NonNegativityMethod = NonNegativityMethod.SOFTPLUS,
        action_scale: float = 30.0,
        action_round_to_int: bool = True,
        initial_inventory_fn: Any | None = None,
        experiment: ExperimentConfig | None = None,
        experiment_path: Path | None = None,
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
        self._policy_input_provider = policy_input_provider

        # Observation / action config
        self._obs_config = obs_config or ObservationConfig(episode_length=episode_length)
        self._action_method = action_method
        self._action_scale = action_scale
        self._action_round_to_int = action_round_to_int
        self._experiment = experiment
        self._experiment_path = experiment_path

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
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(od,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(num_envs, F),
            dtype=np.float32,
        )
        self.single_action_space = gym.spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(F,),
            dtype=np.float32,
        )
        self.observation_dim = od
        self.num_actions = F

        # Lazily initialised state and scratch buffers (created on first reset)
        self._state: SimState | None = None
        self._buffers: StepBuffers | None = None
        self._pipe_buffer: Tensor | None = None
        self._mask_buffer: Tensor | None = None
        self._truncated: Tensor | None = None
        self._needs_reset = True
        self._steps_since_reset = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @num_envs.setter
    def num_envs(self, value: int) -> None:
        self._num_envs = value

    @property
    def episode_length(self) -> int:
        return self._episode_length

    @property
    def graph(self) -> CompiledGraph:
        return self._graph

    @property
    def experiment(self) -> ExperimentConfig | None:
        return self._experiment

    @property
    def experiment_path(self) -> Path | None:
        return self._experiment_path

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def obs_config(self) -> ObservationConfig:
        return self._obs_config

    @property
    def policy_input_provider(self) -> PolicyInputProvider | None:
        return self._policy_input_provider

    @property
    def action_method(self) -> NonNegativityMethod:
        return self._action_method

    @property
    def action_scale(self) -> float:
        return self._action_scale

    @property
    def action_round_to_int(self) -> bool:
        return self._action_round_to_int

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
            self._buffers = StepBuffers.create(self._num_envs, self._graph, self._L_max, self._device)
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

        self._steps_since_reset = 0
        self._needs_reset = False
        resolve_policy_inputs(
            self._state,
            self._graph,
            self._demand_sampler,
            self._lead_time_module,
            self._cost_module,
            self._policy_input_provider,
        )
        obs = build_obs(
            self._state,
            self._graph,
            self._obs_config,
            pipe_buffer=self._pipe_buffer,
            mask_buffer=self._mask_buffer,
        )
        info = self._build_info()
        return obs, info

    def step(self, action: Tensor | np.ndarray) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Any]]:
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
            Dict with cost decomposition and fixed-shape ``"final_obs"`` rows.
            Episode KPI tensors and ``"done_mask"`` are included only on
            terminal steps.
        """
        assert not self._needs_reset, "Call reset() before step()"
        assert self._state is not None

        if isinstance(action, Tensor):
            action = action.to(device=self._device, dtype=torch.float32)
        else:
            action = torch.as_tensor(action, dtype=torch.float32, device=self._device)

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

        # Build KPI info only at episode boundaries before auto-reset, so done
        # envs still have their completed episode data.
        self._steps_since_reset += 1
        episode_done = self._steps_since_reset >= self._episode_length
        info = self._build_info(terminated_mask=terminated if episode_done else None)

        # --- Masked auto-reset for done environments ---
        # Keep all tensors fixed-shape on device. Consumers use done_mask to
        # identify rows in final_obs and KPI tensors that correspond to
        # completed episodes.
        final_obs = build_obs(
            self._state,
            self._graph,
            self._obs_config,
            pipe_buffer=self._pipe_buffer,
            mask_buffer=self._mask_buffer,
        )
        info["final_obs"] = final_obs.clone()
        info["_final_obs"] = terminated.clone()
        if episode_done:
            # Preserve the charged step diagnostics before the physical reset
            # clears the simulator's per-step tensors and policy snapshot.
            info["cost_components"] = info["cost_components"].clone()
            self._state.reset(terminated)
            resolve_policy_inputs(
                self._state,
                self._graph,
                self._demand_sampler,
                self._lead_time_module,
                self._cost_module,
                self._policy_input_provider,
            )
            obs = build_obs(
                self._state,
                self._graph,
                self._obs_config,
                pipe_buffer=self._pipe_buffer,
                mask_buffer=self._mask_buffer,
            )
            self._steps_since_reset = 0
        else:
            # Resolve the next decision snapshot only after the completed
            # transition, immediately before exposing its actionable state.
            resolve_policy_inputs(
                self._state,
                self._graph,
                self._demand_sampler,
                self._lead_time_module,
                self._cost_module,
                self._policy_input_provider,
            )
            obs = build_obs(
                self._state,
                self._graph,
                self._obs_config,
                pipe_buffer=self._pipe_buffer,
                mask_buffer=self._mask_buffer,
            )
        return obs, reward, terminated, truncated, info

    def close_extras(self, **kwargs: Any) -> None:
        """Release references to simulator tensors."""
        self._state = None
        self._buffers = None
        self._pipe_buffer = None
        self._mask_buffer = None
        self._truncated = None
        self._needs_reset = True

    # ------------------------------------------------------------------
    # Info construction
    # ------------------------------------------------------------------

    def _build_info(self, terminated_mask: Tensor | None = None) -> dict[str, Any]:
        """Build the info dict with cost decomposition and optional KPIs.

        Cost components are always included. When a terminal-step mask is
        provided, KPI tensors keep their full batch shape and callers use
        ``done_mask`` to identify completed rows.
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
            info["kpis"] = compute_episode_kpis(self._state, self._graph)
            info["done_mask"] = terminated_mask

        return info


InventoryVectorEnv = InventoryVecEnv


__all__ = ["InventoryVecEnv", "InventoryVectorEnv", "obs_dim"]
