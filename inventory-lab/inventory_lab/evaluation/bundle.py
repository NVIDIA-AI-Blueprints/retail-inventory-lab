# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verified portable Python bundles and isolated public policy inputs.

Bundles execute trusted local Python code. Content hashing binds their
code and assets to a result; it is not an operating-system security sandbox.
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
_POLICY_CACHE_DIRECTORIES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache"})
_POLICY_BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})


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
    project_root: Path
    manifest_present: bool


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
        or path.parts[0] == "eval"
        or path.suffix in _POLICY_BYTECODE_SUFFIXES
    ):
        raise ValueError(f"unsafe bundle path: {value!r}")
    return path


def _canonical_json(value: Any) -> bytes:
    """Serialize one hash input without whitespace or nonfinite numbers."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _resolve_policy_path(path: Path, project_root: Path) -> Path:
    """Resolve a live policy input without leaving its project directory."""
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"broken or cyclic policy path: {path}") from error
    if not resolved.is_relative_to(project_root):
        raise ValueError(f"policy path escapes project root: {path}")
    return resolved


def _policy_files(directory: Path, project_root: Path) -> dict[str, Path]:
    """Inventory logical file paths while following contained directory links."""
    files: dict[str, Path] = {}
    resolved_directory = _resolve_policy_path(directory, project_root)
    output = resolved_directory / "eval"
    if output.is_symlink():
        raise ValueError("policy-bundle/eval must not be a symlink")

    def visit(path: Path, relative: PurePosixPath, ancestors: frozenset[Path]) -> None:
        """Traverse linked directories once per path and reject ancestor cycles."""
        resolved = _resolve_policy_path(path, project_root)
        if resolved.is_relative_to(output):
            raise ValueError("policy inputs must not alias generated evaluation output")
        if resolved.is_dir():
            if resolved in ancestors:
                raise ValueError(f"cyclic policy directory link: {path}")
            for child in sorted(resolved.iterdir(), key=lambda item: item.name):
                child_relative = relative / child.name
                if child_relative.parts == ("eval",):
                    continue
                resolved_child = _resolve_policy_path(child, project_root)
                if resolved_child.is_relative_to(output):
                    raise ValueError("policy inputs must not alias generated evaluation output")
                if child.name in _POLICY_CACHE_DIRECTORIES and resolved_child.is_dir():
                    continue
                visit(child, child_relative, ancestors | {resolved})
        elif resolved.is_file():
            if relative.suffix not in _POLICY_BYTECODE_SUFFIXES:
                files[relative.as_posix()] = resolved
        else:
            raise ValueError(f"policy contains a nonregular filesystem entry: {path}")

    visit(directory, PurePosixPath(), frozenset())
    return files


def verify_policy_bundle(directory: str | Path, *, project_root: str | Path | None = None) -> VerifiedPolicyBundle:
    """Hash a portable policy folder, following only project-contained links.

    New folders require ``policy.py`` and need no authored manifest. Legacy
    staged-policy-v1 manifests retain their declared hashes and entrypoints.
    Top-level ``eval/``, cache directories, and bytecode never enter either
    inventory. All other code and assets contribute to the content identity.

    ``project_root`` bounds every resolved link. It defaults to the policy
    folder's parent for standalone callers; services should pass their actual
    project root explicitly, as the CLI does for its working directory.
    """
    directory = Path(directory).absolute()
    containment = Path(project_root).resolve() if project_root is not None else directory.parent.resolve()
    resolved_root = _resolve_policy_path(directory, containment)
    if not resolved_root.is_dir():
        raise ValueError("policy bundle must be a directory")
    files = _policy_files(directory, containment)
    manifest_present = "bundle.json" in files
    if manifest_present:
        manifest = PolicyBundleManifest.model_validate_json(files.pop("bundle.json").read_bytes())
        if set(files) != set(manifest.files):
            raise ValueError("bundle contents do not match manifest files")
        for name, expected in manifest.files.items():
            if hashlib.sha256(files[name].read_bytes()).hexdigest() != expected:
                raise ValueError(f"bundle file hash mismatch: {name}")
    else:
        if "policy.py" not in files:
            raise ValueError("policy folder must contain policy.py exposing load_policy(bundle_dir)")
        manifest = PolicyBundleManifest(
            format="staged-policy-v1",
            adapter="child",
            entrypoint="policy.py",
            files={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
            contract=OBSERVATION_CONTRACT,
        )
    return VerifiedPolicyBundle(
        directory=directory,
        manifest=manifest,
        bundle_hash=hashlib.sha256(_canonical_json(manifest.model_dump(exclude_none=True))).hexdigest(),
        project_root=containment,
        manifest_present=manifest_present,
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
            current = verify_policy_bundle(bundle.directory, project_root=bundle.project_root)
            if current.bundle_hash != bundle.bundle_hash:
                raise ValueError("policy bundle changed before loading")
            for name, expected in bundle.manifest.files.items():
                source = _resolve_policy_path(bundle.directory / name, bundle.project_root)
                payload = source.read_bytes()
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError(f"bundle changed before loading: {name}")
                target = snapshot / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            if bundle.manifest_present:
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
