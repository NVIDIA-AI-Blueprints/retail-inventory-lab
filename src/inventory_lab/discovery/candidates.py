"""Candidate policy API, built-ins, and rollout adapter."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import types
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from inventory_lab.envs.actions import NonNegativityMethod
from inventory_lab.envs.observations import ObservationConfig, build_obs, compute_obs_dim
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.policies.ss_policy import SSPolicy
from inventory_lab.sim.state import SimState

from .interfaces import DirectPolicyCandidate
from .representations import CandidateActionFormat, decode_candidate_action
from .runtime_guard import CandidateExecutionError, CandidateRuntimeGuard, candidate_runtime_guard

CandidatePolicy = DirectPolicyCandidate


@dataclass(frozen=True)
class CandidateContext:
    """Read-only context passed to direct candidates.

    This context contains interface metadata and action decoding aids only. It
    intentionally excludes promotion seed IDs, hidden stress configs, simulator
    internals, and evaluator artifact paths outside the candidate directory.
    """

    scenario: str
    seed_split: str
    device: str
    batch_size: int
    observation_dim: int
    action_dim: int
    num_nodes: int
    num_skus: int
    num_retailers: int
    episode_horizon: int
    artifact_dir: Path
    primary_action_idx: Tensor
    max_ship: Tensor
    ss_s: Tensor
    ss_S: Tensor


@dataclass(frozen=True)
class LoadedCandidate:
    """Loaded candidate plus provenance metadata."""

    policy: CandidatePolicy | SSPolicy
    metadata: dict[str, Any]
    source_kind: str
    candidate_ref: str


class NoOrderCandidate:
    """Trivial direct policy that never orders."""

    family = "direct_policy"
    representation = "no_order"
    hypothesis = "Never ordering is a trivial lower-control baseline."

    def reset(self, *, batch_size: int, device: str) -> None:
        self._batch_size = batch_size
        self._device = device

    def act(self, observation: Tensor, context: CandidateContext) -> Tensor:
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )


class NoOrderRolloutPolicy:
    """Callable zero-order rollout policy for evaluator-owned trivial baselines."""

    def __init__(self, action_dim: int) -> None:
        self.action_dim = int(action_dim)

    def __call__(self, state: SimState) -> Tensor:
        return torch.zeros(
            state.inventory.shape[0],
            self.action_dim,
            dtype=torch.float32,
            device=state.inventory.device,
        )


class BaseStockCandidate:
    """Simple observation-only base-stock heuristic over primary inbound edges."""

    family = "direct_policy"
    representation = "base_stock"
    hypothesis = "Order primary inbound lanes up to a fixed inventory-position target."

    def __init__(self, base_stock_level: float = 50.0) -> None:
        self.base_stock_level = float(base_stock_level)

    def reset(self, *, batch_size: int, device: str) -> None:
        self._batch_size = batch_size
        self._device = device

    def act(self, observation: Tensor, context: CandidateContext) -> Tensor:
        inventory_position = _inventory_position_from_observation(observation, context)
        order_qty = torch.clamp(self.base_stock_level - inventory_position, min=0.0)
        return _orders_to_actions(order_qty, context)


class DynamicThresholdCandidate:
    """Base-stock variant that reacts to recent lost-sales observations."""

    family = "direct_policy"
    representation = "dynamic_threshold"
    hypothesis = "Raise order-up-to targets for nodes with recent lost sales."

    def __init__(self, base_stock_level: float = 45.0, lost_sales_gain: float = 2.0) -> None:
        self.base_stock_level = float(base_stock_level)
        self.lost_sales_gain = float(lost_sales_gain)

    def reset(self, *, batch_size: int, device: str) -> None:
        self._batch_size = batch_size
        self._device = device

    def act(self, observation: Tensor, context: CandidateContext) -> Tensor:
        inventory_position = _inventory_position_from_observation(observation, context)
        lost_sales = _lost_sales_from_observation(observation, context)
        target = torch.full_like(inventory_position, self.base_stock_level)
        retailer_rows = context.primary_action_idx.shape[0] - context.num_retailers
        target[:, retailer_rows:, :] = (
            target[:, retailer_rows:, :] + self.lost_sales_gain * lost_sales
        )
        order_qty = torch.clamp(target - inventory_position, min=0.0)
        return _orders_to_actions(order_qty, context)


class CandidateRolloutAdapter:
    """Adapt the direct candidate API to ``run_rollout``'s ``policy(state)`` protocol."""

    def __init__(
        self,
        *,
        candidate: CandidatePolicy,
        context: CandidateContext,
        graph: CompiledGraph,
        artifact_dir: Path,
        obs_config: ObservationConfig,
        representation: str = "direct_policy",
        action_format: CandidateActionFormat = "simulator_action",
        action_method: NonNegativityMethod,
        action_scale: float,
        action_round_to_int: bool,
    ) -> None:
        self.candidate = candidate
        self.context = context
        self.graph = graph
        self.artifact_dir = artifact_dir
        self.obs_config = obs_config
        self.representation = representation
        self.action_format = action_format
        self.action_method = action_method
        self.action_scale = action_scale
        self.action_round_to_int = action_round_to_int
        self._pipe_buffer: Tensor | None = None
        self._mask_buffer: Tensor | None = None
        self._runtime_guard = CandidateRuntimeGuard(self.artifact_dir)
        self._actions_finite: Tensor | None = None
        self._actions_nonnegative: Tensor | None = None

    @contextlib.contextmanager
    def runtime_guard(self) -> Iterator[None]:
        """Install candidate side-effect hooks once for a rollout."""
        with self._runtime_guard:
            yield

    def reset_candidate(self) -> None:
        self._actions_finite = None
        self._actions_nonnegative = None
        try:
            with self._runtime_guard.candidate_call():
                self.candidate.reset(batch_size=self.context.batch_size, device=self.context.device)
        except CandidateExecutionError:
            raise
        except Exception as exc:
            raise CandidateExecutionError(
                "invalid_interface",
                f"candidate reset() failed: {type(exc).__name__}: {exc}",
            ) from exc

    def __call__(self, state: SimState) -> Tensor:
        batch_size = state.inventory.shape[0]
        if self._pipe_buffer is None or self._pipe_buffer.shape[0] != batch_size:
            self._pipe_buffer = torch.zeros(
                batch_size,
                self.graph.num_nodes,
                self.graph.num_skus,
                dtype=torch.float32,
                device=state.inventory.device,
            )
        observation = build_obs(
            state,
            self.graph,
            self.obs_config,
            pipe_buffer=self._pipe_buffer,
            mask_buffer=self._mask_buffer,
        )
        try:
            with self._runtime_guard.candidate_call():
                action = self.candidate.act(observation, self.context)
        except CandidateExecutionError:
            raise
        except Exception as exc:
            raise CandidateExecutionError(
                "invalid_interface",
                f"candidate act() failed: {type(exc).__name__}: {exc}",
            ) from exc
        try:
            action = decode_candidate_action(
                action,
                self.graph,
                representation=self.representation,
                action_format=self.action_format,
                method=self.action_method,
                scale=self.action_scale,
                round_to_int=self.action_round_to_int,
            )
        except ValueError as exc:
            raise CandidateExecutionError("shape_or_device_mismatch", str(exc)) from exc
        _validate_action_interface(
            action,
            batch_size,
            self.context.action_dim,
            state.inventory.device,
        )
        self._accumulate_action_invariants(action)
        return action

    def raise_if_action_invariants_failed(self) -> None:
        """Check deferred action-value invariants once after rollout generation."""
        if self._actions_finite is not None and not bool(self._actions_finite.detach().cpu()):
            raise CandidateExecutionError(
                "nan_or_inf",
                "candidate action contained NaN/Inf values during rollout",
            )
        if self._actions_nonnegative is not None and not bool(
            self._actions_nonnegative.detach().cpu()
        ):
            raise CandidateExecutionError(
                "shape_or_device_mismatch",
                "candidate action contained negative values during rollout",
            )

    def _accumulate_action_invariants(self, action: Tensor) -> None:
        finite = torch.isfinite(action).all()
        nonnegative = (action >= 0).all()
        if self._actions_finite is None:
            self._actions_finite = finite
        else:
            self._actions_finite = self._actions_finite & finite
        if self._actions_nonnegative is None:
            self._actions_nonnegative = nonnegative
        else:
            self._actions_nonnegative = self._actions_nonnegative & nonnegative


def build_candidate_context(
    *,
    scenario: str,
    seed_split: str,
    device: str,
    batch_size: int,
    episode_horizon: int,
    artifact_dir: Path,
    graph: CompiledGraph,
    ss_policy: SSPolicy,
    obs_config: ObservationConfig,
) -> CandidateContext:
    """Construct the direct-candidate context for one gate."""
    return CandidateContext(
        scenario=scenario,
        seed_split=seed_split,
        device=device,
        batch_size=batch_size,
        observation_dim=compute_obs_dim(graph, obs_config),
        action_dim=graph.num_actions,
        num_nodes=graph.num_nodes,
        num_skus=graph.num_skus,
        num_retailers=int(graph.retailer_mask.sum().item()),
        episode_horizon=episode_horizon,
        artifact_dir=artifact_dir,
        primary_action_idx=ss_policy._primary_action_idx.clone(),
        max_ship=ss_policy._max_ship.clone(),
        ss_s=ss_policy._s.clone(),
        ss_S=ss_policy._S.clone(),
    )


def load_candidate_from_ref(candidate_ref: str, context: CandidateContext) -> LoadedCandidate:
    """Load a candidate path or trusted built-in candidate."""
    if candidate_ref.startswith("builtin:"):
        return _load_builtin_candidate(candidate_ref, context)
    return _load_python_candidate(Path(candidate_ref), context)


def _load_builtin_candidate(candidate_ref: str, context: CandidateContext) -> LoadedCandidate:
    name = candidate_ref.removeprefix("builtin:")
    if name == "no_order":
        policy: CandidatePolicy | SSPolicy = NoOrderCandidate()
        metadata = _metadata_from_policy(policy)
    elif name == "base_stock":
        policy = BaseStockCandidate()
        metadata = _metadata_from_policy(policy)
    elif name == "dynamic_threshold":
        policy = DynamicThresholdCandidate()
        metadata = _metadata_from_policy(policy)
    elif name == "ss_policy":
        policy = _SSCandidate(context)
        metadata = {
            "family": "direct_policy",
            "representation": "ss_policy_adapter",
            "hypothesis": "Existing configured (s, S) baseline exposed as a candidate.",
        }
    else:
        raise CandidateExecutionError("import_failed", f"unknown built-in candidate: {name}")
    return LoadedCandidate(
        policy=policy,
        metadata=metadata,
        source_kind="builtin",
        candidate_ref=candidate_ref,
    )


def _load_python_candidate(path: Path, context: CandidateContext) -> LoadedCandidate:
    if not path.exists():
        raise CandidateExecutionError("import_failed", f"candidate path does not exist: {path}")
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    module_name = f"_inventory_lab_candidate_{path.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise CandidateExecutionError("import_failed", f"could not create import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        with candidate_runtime_guard(context.artifact_dir, allowed_read_paths=[path]):
            spec.loader.exec_module(module)
    except CandidateExecutionError:
        raise
    except Exception as exc:
        raise CandidateExecutionError(
            "import_failed", f"candidate import failed: {type(exc).__name__}: {exc}"
        ) from exc

    try:
        with candidate_runtime_guard(context.artifact_dir):
            policy = _construct_policy(module, context)
            _validate_candidate_interface(policy)
            metadata = dict(getattr(module, "CANDIDATE_METADATA", {}) or {})
            metadata.update(
                {k: v for k, v in _metadata_from_policy(policy).items() if k not in metadata}
            )
    except CandidateExecutionError:
        raise
    except Exception as exc:
        raise CandidateExecutionError(
            "import_failed",
            f"candidate construction failed: {type(exc).__name__}: {exc}",
        ) from exc
    return LoadedCandidate(
        policy=policy,
        metadata=metadata,
        source_kind="path",
        candidate_ref=str(path),
    )


def _construct_policy(module: types.ModuleType, context: CandidateContext) -> CandidatePolicy:
    factory = getattr(module, "create_policy", None)
    if callable(factory):
        try:
            return factory(context)
        except TypeError:
            return factory()
    cls = getattr(module, "CandidatePolicy", None)
    if isinstance(cls, type):
        try:
            return cls(context)
        except TypeError:
            return cls()
    raise CandidateExecutionError(
        "invalid_interface",
        "candidate must define create_policy(...) or CandidatePolicy class",
    )


def _validate_candidate_interface(policy: Any) -> None:
    reset = getattr(policy, "reset", None)
    act = getattr(policy, "act", None)
    if not callable(reset) or not callable(act):
        raise CandidateExecutionError(
            "invalid_interface", "candidate policy must provide callable reset() and act()"
        )


def _validate_action_interface(
    action: Any,
    batch_size: int,
    action_dim: int,
    device: torch.device,
) -> None:
    if not isinstance(action, Tensor):
        raise CandidateExecutionError(
            "invalid_interface", f"candidate act() returned {type(action).__name__}, not Tensor"
        )
    if tuple(action.shape) != (batch_size, action_dim):
        raise CandidateExecutionError(
            "shape_or_device_mismatch",
            f"candidate action shape {tuple(action.shape)} != ({batch_size}, {action_dim})",
        )
    if action.device != device:
        raise CandidateExecutionError(
            "shape_or_device_mismatch",
            f"candidate action device {action.device} != expected {device}",
        )
    if not action.dtype.is_floating_point:
        raise CandidateExecutionError(
            "shape_or_device_mismatch", f"candidate action dtype {action.dtype} is not floating"
        )


def _metadata_from_policy(policy: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for name in ("family", "representation", "hypothesis"):
        if hasattr(policy, name):
            metadata[name] = getattr(policy, name)
    return metadata


def _inventory_position_from_observation(observation: Tensor, context: CandidateContext) -> Tensor:
    nk = context.num_nodes * context.num_skus
    inv = observation[:, :nk].reshape(-1, context.num_nodes, context.num_skus)
    pipe = observation[:, nk : 2 * nk].reshape(-1, context.num_nodes, context.num_skus)
    return inv + pipe


def _lost_sales_from_observation(observation: Tensor, context: CandidateContext) -> Tensor:
    nk = context.num_nodes * context.num_skus
    start = 2 * nk
    end = start + context.num_retailers * context.num_skus
    return observation[:, start:end].reshape(-1, context.num_retailers, context.num_skus)


def _orders_to_actions(order_qty: Tensor, context: CandidateContext) -> Tensor:
    batch_size = order_qty.shape[0]
    actions = torch.zeros(
        batch_size,
        context.action_dim,
        dtype=torch.float32,
        device=order_qty.device,
    )
    valid = context.primary_action_idx >= 0
    node_idx, sku_idx = torch.where(valid)
    if node_idx.numel() == 0:
        return actions
    act_idx = context.primary_action_idx[node_idx, sku_idx]
    qty = order_qty[:, node_idx, sku_idx]
    actions.scatter_(1, act_idx.unsqueeze(0).expand(batch_size, -1), qty)
    return torch.clamp(actions, max=context.max_ship.unsqueeze(0))


class _SSCandidate:
    family = "direct_policy"
    representation = "ss_policy_adapter"
    hypothesis = "Configured (s, S) policy adapted to the candidate API."

    def __init__(self, context: CandidateContext) -> None:
        self._context = context

    def reset(self, *, batch_size: int, device: str) -> None:
        self._batch_size = batch_size
        self._device = device

    def act(self, observation: Tensor, context: CandidateContext) -> Tensor:
        inventory_position = _inventory_position_from_observation(observation, context)
        order_qty = torch.where(
            inventory_position < context.ss_s.unsqueeze(0),
            context.ss_S.unsqueeze(0) - inventory_position,
            0.0,
        )
        return _orders_to_actions(order_qty, context)


__all__ = [
    "BaseStockCandidate",
    "CandidateContext",
    "CandidatePolicy",
    "CandidateRolloutAdapter",
    "DynamicThresholdCandidate",
    "LoadedCandidate",
    "NoOrderCandidate",
    "NoOrderRolloutPolicy",
    "build_candidate_context",
    "load_candidate_from_ref",
]
