# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File identities and explicit adapters for the two preserved policy packages."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import torch


def sha256(path: Path) -> str:
    """Hash bytes without materializing large checkpoints."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    """Atomically persist finite JSON evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_state(path: Path) -> dict[str, Any]:
    """Read trusted tensor checkpoints, including original lossless compression.

    The heterogeneous third-party checkpoint boundary is intentionally untyped.
    No original file or link is rewritten.
    """
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as source:
            return torch.load(source, map_location="cpu", weights_only=True)
    return torch.load(path, map_location="cpu", weights_only=True)


def _module(name: str, path: Path) -> ModuleType:
    """Load a reviewed source file without changing the Python search path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def modules(subject: str, source: Path) -> dict[str, ModuleType]:
    """Bind one subject's preserved imports in a dedicated audit process."""
    if subject == "mlp":
        result = {
            name: _module(name, source / f"{name}.py")
            for name in ("features", "model", "artifacts", "collector")
        }
    elif subject == "gnn":
        _module("reference", source / "reference/__init__.py")
        result = {
            name: _module(f"reference.{name}", source / f"reference/{name}.py")
            for name in ("features", "model", "artifacts", "collector")
        }
        result["graph"] = _module("graph", source / "graph.py")
        result["bundle"] = _module("bundle", source / "bundle.py")
    else:
        raise ValueError("Unknown subject")
    return result


def load_policy(
    subject: str, root: Path, name: str, components: Any, loaded: dict[str, ModuleType]
) -> tuple[Any, Any, Any]:
    """Use native subject bundle loaders and restore a real saved critic only."""
    path = root / "frozen" / subject / name
    if subject == "mlp":
        return loaded["artifacts"].load_bundle(path / "bundle", components)
    policy = loaded["bundle"].load(path / "bundle", components)
    state = read_state(path / "state.pt")
    critic = loaded["model"].Critic(policy.distribution.reference)
    critic.load_state_dict(
        {
            key.removeprefix("critic."): value
            for key, value in state["model"].items()
            if key.startswith("critic.")
        }
    )
    for key, tensor in policy.distribution.state_dict().items():
        if not torch.equal(tensor.cpu(), state["model"][f"distribution.{key}"]):
            raise ValueError(f"Bundle/trainer mismatch: {name}/{key}")
    return policy.projection, policy.distribution, critic.eval()
