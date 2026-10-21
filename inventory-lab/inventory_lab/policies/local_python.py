# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict construction and action validation for trusted local Python policies."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, cast

import torch
from torch import Tensor

from inventory_lab._device import resolve_execution_device
from inventory_lab.config.policy import LocalPythonPolicyConfig
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.rollout import Policy
from inventory_lab.sim.state import SimState


@dataclass(frozen=True)
class PolicyBuildContext:
    """Immutable scenario identity and policy-side graph construction context."""

    graph: CompiledGraph
    scenario_digest: str
    device: torch.device

    def __post_init__(self) -> None:
        if not self.scenario_digest:
            raise ValueError("scenario_digest must be non-empty")
        object.__setattr__(self, "device", resolve_execution_device(self.device))
        if self.graph.device != self.device:
            raise ValueError(
                "policy graph must be on the selected device "
                f"{self.device}, got {self.graph.device}"
            )


@dataclass(frozen=True)
class _PolicyProvenanceSnapshot:
    """Builder-owned paths and exact construction-input digests."""

    config_json: str
    source_path: Path
    source_sha256: str
    assets: tuple[tuple[str, Path, str], ...]

    def verified_metadata(self) -> dict[str, Any]:
        """Reverify live inputs and return path-sanitized manifest metadata."""
        source_sha256 = _sha256(self.source_path.read_bytes())
        if source_sha256 != self.source_sha256:
            raise ValueError("local policy source changed after construction")
        asset_sha256: dict[str, str] = {}
        for name, path, expected_sha256 in self.assets:
            actual_sha256 = _sha256(path.read_bytes())
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    f"local policy asset {name!r} changed after construction"
                )
            asset_sha256[name] = expected_sha256
        return {
            "config": json.loads(self.config_json),
            "source_sha256": self.source_sha256,
            "asset_sha256": asset_sha256,
        }


@dataclass(frozen=True)
class ValidatedPolicy:
    """Validate a local policy's exact requested-action contract on every call."""

    policy: Policy
    expected_num_actions: int
    device: torch.device
    _provenance: _PolicyProvenanceSnapshot | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not callable(self.policy):
            raise TypeError("policy must be callable")
        if type(self.expected_num_actions) is not int or self.expected_num_actions < 0:
            raise ValueError("expected_num_actions must be a nonnegative integer")
        object.__setattr__(self, "device", resolve_execution_device(self.device))

    def __call__(self, state: SimState) -> Tensor:
        expected_shape = (
            state.inventory.shape[0],
            self.expected_num_actions,
        )
        actions = self.policy(state)
        if type(actions) is not Tensor:
            raise TypeError(
                "local policy must return exactly torch.Tensor, "
                f"got {type(actions).__name__}"
            )
        if actions.dtype != torch.float32:
            raise ValueError(
                "local policy actions must have dtype torch.float32, "
                f"got {actions.dtype}"
            )
        if actions.shape != expected_shape:
            raise ValueError(
                f"local policy actions must have shape {expected_shape}, "
                f"got {tuple(actions.shape)}"
            )
        if state.inventory.device != self.device:
            raise ValueError(
                "local policy state must be on the simulator device "
                f"{self.device}, got {state.inventory.device}"
            )
        if actions.device != state.inventory.device:
            raise ValueError(
                "local policy actions must be on the simulator device "
                f"{state.inventory.device}, got {actions.device}"
            )
        torch._assert_async(
            torch.isfinite(actions).all(),
            "local policy actions must contain only finite values",
        )
        torch._assert_async(
            (actions >= 0).all(),
            "local policy actions must contain only nonnegative values",
        )
        return actions

    def verified_provenance(self) -> dict[str, Any]:
        """Reverify construction inputs and return sanitized digest metadata."""
        if self._provenance is None:
            raise RuntimeError("local policy has no builder-owned provenance snapshot")
        return self._provenance.verified_metadata()


def _resolve_regular_file(
    root: Path,
    relative_path: str,
    *,
    description: str,
) -> Path:
    root = root.absolute()
    if root.is_symlink():
        raise ValueError(f"policy root cannot be a symlink: {root}")
    if not root.is_dir():
        raise FileNotFoundError(f"policy root must be an existing directory: {root}")

    target = root.joinpath(*PurePosixPath(relative_path).parts)
    current = target
    while current != root.parent:
        if current.is_symlink():
            raise ValueError(f"{description} cannot contain symlinks: {target}")
        if current == root:
            break
        current = current.parent

    root_resolved = root.resolve()
    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{description} resolves outside policy root: {target}") from exc
    if not target_resolved.is_file():
        raise FileNotFoundError(f"{description} must be an existing regular file: {target}")
    return target_resolved


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _restore_module(
    module_name: str,
    previous_module: Any,
    *,
    had_previous_module: bool,
) -> None:
    if had_previous_module:
        sys.modules[module_name] = previous_module
    else:
        sys.modules.pop(module_name, None)


def _load_factory(source_path: Path, source_bytes: bytes) -> tuple[Any, str, Any, bool]:
    module_suffix = hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()
    spec = importlib.util.spec_from_file_location(
        f"_inventory_lab_local_policy_{module_suffix}", source_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load local policy source: {source_path}")
    module = importlib.util.module_from_spec(spec)
    code = compile(source_bytes, str(source_path), "exec", dont_inherit=True)
    had_previous_module = spec.name in sys.modules
    previous_module = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        exec(code, module.__dict__)
    except BaseException:
        _restore_module(
            spec.name,
            previous_module,
            had_previous_module=had_previous_module,
        )
        raise
    try:
        factory = module.build_policy
    except AttributeError as exc:
        _restore_module(
            spec.name,
            previous_module,
            had_previous_module=had_previous_module,
        )
        raise ValueError("local policy source must define top-level build_policy") from exc
    if not callable(factory):
        _restore_module(
            spec.name,
            previous_module,
            had_previous_module=had_previous_module,
        )
        raise TypeError("local policy build_policy entrypoint must be callable")
    return factory, spec.name, previous_module, had_previous_module


def build_local_python_policy(
    config: LocalPythonPolicyConfig,
    *,
    context: PolicyBuildContext,
    policy_root: str | Path,
) -> ValidatedPolicy:
    """Resolve, load, and construct one trusted local policy."""
    if not isinstance(config, LocalPythonPolicyConfig):
        raise TypeError(
            "policy config must be LocalPythonPolicyConfig, "
            f"got {type(config).__name__}"
        )
    expected_num_actions = context.graph.num_actions
    root = Path(policy_root)
    source_path = _resolve_regular_file(
        root, config.source_path, description="local policy source"
    )
    resolved_assets = {
        name: _resolve_regular_file(
            root, relative_path, description=f"local policy asset {name!r}"
        )
        for name, relative_path in config.asset_paths.items()
    }
    source_bytes = source_path.read_bytes()
    provenance = _PolicyProvenanceSnapshot(
        config_json=json.dumps(
            config.model_dump(mode="json"),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
        source_path=source_path,
        source_sha256=_sha256(source_bytes),
        assets=tuple(
            (name, path, _sha256(path.read_bytes()))
            for name, path in sorted(resolved_assets.items())
        ),
    )
    assets: Mapping[str, Path] = MappingProxyType(resolved_assets)
    parameters = cast(
        dict[str, Any],
        json.loads(
            json.dumps(
                config.parameters,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        ),
    )
    factory, module_name, previous_module, had_previous_module = _load_factory(
        source_path, source_bytes
    )
    try:
        policy = factory(context, parameters, assets)
        if not callable(policy):
            raise TypeError("local policy build_policy entrypoint must return a callable")
        validated = ValidatedPolicy(
            policy=policy,
            expected_num_actions=expected_num_actions,
            device=context.device,
            _provenance=provenance,
        )
        validated.verified_provenance()
    except BaseException:
        _restore_module(
            module_name,
            previous_module,
            had_previous_module=had_previous_module,
        )
        raise
    return validated


__all__ = [
    "PolicyBuildContext",
    "ValidatedPolicy",
    "build_local_python_policy",
]
