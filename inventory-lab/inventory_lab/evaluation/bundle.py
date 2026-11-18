# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verified portable Python bundles and isolated public policy inputs.

Bundles execute trusted local Python code. Manifest validation binds their
contents to a result; it is not an operating-system security sandbox.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import re
import sys
import tempfile
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType, ModuleType
from typing import Any, ClassVar, Literal, Protocol, cast

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.policy_inputs import PolicyInputs
from inventory_lab.sim.state import SimState

OBSERVATION_CONTRACT = "inventory-lab-public-v1"
_CAPACITY_WINDOW_DAYS = 15
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class PortablePolicy(Protocol):
    """Policy implemented by a bundle's ``load_policy(directory)`` factory."""

    def reset(self, context: Mapping[str, Any]) -> None:
        """Initialize one rollout group from isolated public graph data."""
        ...

    def act(self, observation: PolicyObservation) -> Tensor:
        """Return nonnegative float32 requests shaped ``(batch, actions)``."""
        ...


class PolicyBundleManifest(BaseModel):
    """Content-addressed staged-policy-v1 Python bundle manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal["staged-policy-v1"]
    adapter: Literal["child"]
    entrypoint: str
    files: dict[str, str]
    contract: str | None = None

    @field_validator("entrypoint")
    @classmethod
    def safe_entrypoint(cls, value: str) -> str:
        """Require a canonical relative Python source path."""
        _safe_relative_path(value)
        if not value.endswith(".py"):
            raise ValueError("bundle entrypoint must be a Python source file")
        return value

    @field_validator("files")
    @classmethod
    def safe_file_manifest(cls, value: dict[str, str]) -> dict[str, str]:
        """Validate every covered path and lowercase SHA-256 digest."""
        if not value:
            raise ValueError("bundle files must not be empty")
        for name, digest in value.items():
            _safe_relative_path(name)
            if name == "bundle.json" or not _SHA256.fullmatch(digest):
                raise ValueError("bundle files require relative paths and SHA-256 hashes")
        return value

    @model_validator(mode="after")
    def entrypoint_is_covered(self) -> PolicyBundleManifest:
        """Prevent importing an entrypoint outside the verified file list."""
        if self.entrypoint not in self.files:
            raise ValueError("bundle entrypoint must be included in files")
        return self


@dataclass(frozen=True)
class VerifiedPolicyBundle:
    """Validated manifest, canonical content identity, and source directory."""

    directory: Path
    manifest: PolicyBundleManifest
    bundle_hash: str


@dataclass(frozen=True, slots=True)
class PolicyObservation:
    """Frozen public envelope whose tensors never alias simulator storage.

    Policies may mutate their private tensor copies. Episode age, horizon,
    seeds, rewards, accumulated metrics, and simulator reset controls are not
    exposed. Calendar features follow physical progression through warm-up.
    """

    inventory: Tensor
    pipeline: Tensor
    policy_inputs: PolicyInputs
    capacity_window: Tensor
    weekday_phase: Tensor

    # Native baseline helpers recognize these inert markers. No resolver trust
    # or reference to configured simulator modules crosses the policy boundary.
    _policy_inputs_origin: ClassVar[None] = None
    _policy_inputs_origin_snapshot: ClassVar[None] = None
    _policy_inputs_configured_source: ClassVar[None] = None


def _safe_relative_path(value: str) -> PurePosixPath:
    """Reject absolute, traversal, and platform-dependent bundle paths."""
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or path.is_absolute()
        or path == PurePosixPath(".")
        or ".." in path.parts
        or path.as_posix() != value
        or "__pycache__" in path.parts
        or path.suffix == ".pyc"
    ):
        raise ValueError(f"unsafe bundle path: {value!r}")
    return path


def _canonical_json(value: Any) -> bytes:
    """Serialize one hash input without whitespace or nonfinite numbers."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def verify_policy_bundle(directory: str | Path) -> VerifiedPolicyBundle:
    """Verify all regular bundle files, rejecting symlinks and extra files."""
    root = Path(directory).absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("policy bundle must be a regular directory")
    manifest_path = root / "bundle.json"
    if manifest_path.is_symlink():
        raise ValueError("bundle manifest must not be a symlink")
    manifest = PolicyBundleManifest.model_validate_json(manifest_path.read_bytes())
    actual: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"bundle symlinks are forbidden: {path.relative_to(root)}")
        if not path.is_file():
            if not path.is_dir():
                raise ValueError("bundle contains a nonregular filesystem entry")
            continue
        relative = path.relative_to(root).as_posix()
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        actual.add(relative)
    if actual != {"bundle.json", *manifest.files}:
        raise ValueError("bundle contents do not match manifest files")
    for name, expected in manifest.files.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"bundle file hash mismatch: {name}")
    return VerifiedPolicyBundle(
        directory=root,
        manifest=manifest,
        bundle_hash=hashlib.sha256(_canonical_json(manifest.model_dump(exclude_none=True))).hexdigest(),
    )


def _clone_public(value: Any) -> Any:
    """Recursively clone public dataclasses and tensors without policy copying."""
    if isinstance(value, Tensor):
        return value.detach().clone()
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(
            **{item.name: _clone_public(getattr(value, item.name)) for item in fields(value) if item.init}
        )
    if isinstance(value, dict):
        return {key: _clone_public(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return type(value)(_clone_public(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool, torch.device)):
        return value
    raise TypeError(f"unsupported public input type: {type(value).__name__}")


class _PolicyRandomStreams:
    """Swap policy RNG states around every lifecycle call and restore callers."""

    def __init__(self, seed: int, device: torch.device) -> None:
        """Seed Python, NumPy, CPU Torch, and the selected CUDA device privately."""
        self._cuda_device = device if device.type == "cuda" else None
        caller = self._capture()
        try:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.set_rng_state(torch.Generator(device="cpu").manual_seed(seed).get_state())
            if self._cuda_device is not None:
                index = self._cuda_device.index or 0
                torch.cuda.default_generators[index].manual_seed(seed)
            self._state = self._capture()
        finally:
            self._restore(caller)

    def _capture(self) -> tuple[Any, Any, Tensor, Tensor | None]:
        """Capture only the global generators used by this policy's device."""
        cuda_state = torch.cuda.get_rng_state(self._cuda_device) if self._cuda_device is not None else None
        return random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda_state

    def _restore(self, state: tuple[Any, Any, Tensor, Tensor | None]) -> None:
        """Restore a previously captured generator set."""
        python_state, numpy_state, torch_state, cuda_state = state
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None and self._cuda_device is not None:
            torch.cuda.set_rng_state(cuda_state, self._cuda_device)

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Continue policy randomness while preserving the caller's streams."""
        caller = self._capture()
        self._restore(self._state)
        try:
            yield
        finally:
            self._state = self._capture()
            self._restore(caller)


class BundlePolicyAdapter:
    """Adapt one fresh portable policy to the native simulator callable API."""

    def __init__(
        self,
        bundle: VerifiedPolicyBundle,
        graph: CompiledGraph,
        *,
        policy_seed: int,
    ) -> None:
        """Snapshot verified sources and load without copying policy resources."""
        self._graph = graph
        self._period = 0
        self._initialized = False
        self._policy: PortablePolicy | None = None
        self._module_prefix = f"_inventory_policy_{uuid.uuid4().hex}"
        self._temporary = tempfile.TemporaryDirectory(prefix="inventory-policy-")
        self._rng = _PolicyRandomStreams(policy_seed, graph.device)
        snapshot = Path(self._temporary.name)
        try:
            for name, expected in bundle.manifest.files.items():
                payload = (bundle.directory / name).read_bytes()
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError(f"bundle changed before loading: {name}")
                target = snapshot / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            (snapshot / "bundle.json").write_bytes(_canonical_json(bundle.manifest.model_dump(exclude_none=True)))
            with self._rng.activate():
                module = self._load_module(snapshot, bundle.manifest.entrypoint)
                factory = getattr(module, "load_policy", None)
                if not callable(factory):
                    raise TypeError("bundle entrypoint must define load_policy(directory)")
                self._policy = cast(PortablePolicy, factory(snapshot))
                if not all(callable(getattr(self._policy, name, None)) for name in ("reset", "act")):
                    raise TypeError("loaded policy must define reset(context) and act(observation)")
        except BaseException:
            self.close()
            raise

    def _load_module(self, root: Path, entrypoint: str) -> ModuleType:
        """Register before execution, supporting dataclasses and relative imports."""
        entry = root / entrypoint
        spec = importlib.util.spec_from_file_location(
            self._module_prefix, entry, submodule_search_locations=[str(entry.parent)]
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import policy entrypoint: {entrypoint}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[self._module_prefix] = module
        spec.loader.exec_module(module)
        return module

    def __call__(self, state: SimState) -> Tensor:
        """Expose private public-input snapshots and validate batched requests."""
        if self._policy is None:
            raise RuntimeError("bundle policy adapter is closed")
        with self._rng.activate(), torch.no_grad():
            if not self._initialized:
                context = MappingProxyType(
                    {
                        "graph": _clone_public(self._graph),
                        "num_actions": self._graph.num_actions,
                        "num_envs": state.inventory.shape[0],
                        "device": str(self._graph.device),
                        "observation_contract": OBSERVATION_CONTRACT,
                    }
                )
                self._policy.reset(context)
                self._initialized = True
            observation = self._observe(state)
            actions = self._policy.act(observation)
        self._validate_actions(actions, state.inventory.shape[0])
        self._period += 1
        # A policy can reuse its output buffer on its next call. The simulator
        # receives owned requests so those later writes cannot alter accounting.
        return actions.detach().clone()

    def _observe(self, state: SimState) -> PolicyObservation:
        """Build public state and a fixed calendar window on the simulator device."""
        if state.policy_inputs is None:
            raise ValueError("portable policy requires resolved public policy inputs")
        pools = self._graph.capacity_pools
        if pools.cycle_length and pools.pool_bucket_daily_caps.shape[1]:
            offsets = (
                torch.arange(_CAPACITY_WINDOW_DAYS, device=self._graph.device) + self._period
            ) % pools.cycle_length
            buckets = (torch.searchsorted(pools.bucket_day_boundaries, offsets, right=True) - 1).clamp(
                0, pools.pool_bucket_daily_caps.shape[1] - 1
            )
            capacity_window = pools.pool_bucket_daily_caps[:, buckets].T.clone()
        else:
            capacity_window = pools.pool_daily_cap[None].expand(_CAPACITY_WINDOW_DAYS, -1).clone()
        angle = 2 * math.pi * (self._period % 7) / 7
        weekday = torch.tensor(
            [[math.sin(angle), math.cos(angle)]],
            dtype=torch.float32,
            device=self._graph.device,
        )
        return PolicyObservation(
            inventory=state.inventory.detach().clone(),
            pipeline=state.pipeline.detach().clone(),
            policy_inputs=_clone_public(state.policy_inputs),
            capacity_window=capacity_window,
            weekday_phase=weekday,
        )

    def _validate_actions(self, actions: Tensor, batch_size: int) -> None:
        """Reject broadcasting, invalid units, and incompatible device/dtype."""
        if not isinstance(actions, Tensor):
            raise TypeError("policy actions must be a torch.Tensor")
        if actions.shape != (batch_size, self._graph.num_actions):
            raise ValueError("policy actions must have shape (batch, num_actions)")
        if actions.dtype != torch.float32 or actions.device != self._graph.device:
            raise ValueError("policy actions must be float32 on the simulator device")
        valid = torch.isfinite(actions).all() & (actions >= 0).all()
        if actions.device.type == "cuda":
            # Validate on-device without synchronizing each rollout decision.
            torch._assert_async(valid, "policy actions must be finite and nonnegative")
        elif not bool(valid):
            raise ValueError("policy actions must be finite and nonnegative")

    def close(self) -> None:
        """Release optional policy resources and unload the private source copy."""
        policy, self._policy = self._policy, None
        try:
            close = getattr(policy, "close", None)
            if callable(close):
                with self._rng.activate():
                    close()
        finally:
            for name in list(sys.modules):
                if name == self._module_prefix or name.startswith(self._module_prefix + "."):
                    del sys.modules[name]
            self._temporary.cleanup()
