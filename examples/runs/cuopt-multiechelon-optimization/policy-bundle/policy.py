# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind the retained a1-15 allocation policy to Inventory Lab's bundle API."""

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path

from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from torch import Tensor


def _solver_python(bundle_dir: Path) -> Path:
    """Reuse a provisioned solver or install the bundled lock into uv's cache."""
    configured = os.environ.get("INVENTORY_CUOPT_SOLVER_PYTHON")
    if configured:
        return Path(configured).absolute()

    runtime = bundle_dir / "solver-runtime"
    lock_hash = hashlib.sha256((runtime / "uv.lock").read_bytes()).hexdigest()
    cache_dir = Path(subprocess.check_output(["uv", "cache", "dir"], text=True).strip())
    environment = cache_dir / "inventory-cuopt" / lock_hash
    ready = environment / "solver-ready"
    if not ready.is_file():
        subprocess.run(
            ["uv", "sync", "--frozen", "--project", str(runtime)],
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(environment)},
            check=True,
        )
        ready.touch()
    return environment / "bin" / "python"


def _ensure_scipy(solver_python: Path) -> None:
    """Use the locked runtime's SciPy when the simulator extra is absent."""
    if find_spec("scipy") is not None:
        return
    probe = "import sysconfig; print(sysconfig.get_path('platlib'))"
    site_packages = subprocess.check_output(
        [str(solver_python), "-c", probe], text=True
    ).strip()
    sys.path.append(site_packages)
    try:
        import scipy.sparse  # noqa: F401
    finally:
        sys.path.remove(site_packages)


class PortableCuOpt:
    """Own the per-group rollout state and isolated solver process."""

    def __init__(self, bundle_dir: Path) -> None:
        self._bundle_dir = bundle_dir
        parameters = bundle_dir / "assets" / "policy.json"
        self._parameters = json.loads(parameters.read_text(encoding="utf-8"))[
            "parameters"
        ]
        self._policy = None

    def reset(self, context: Mapping[str, object]) -> None:
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("The a1-15 policy requires a compiled Inventory Lab graph")
        self.close()
        solver_python = _solver_python(self._bundle_dir)
        _ensure_scipy(solver_python)
        from .cuopt_policy import CuOptPolicy

        self._policy = CuOptPolicy(
            graph, self._parameters, solver_python=str(solver_python)
        )

    def act(self, observation: PolicyObservation) -> Tensor:
        if self._policy is None:
            raise RuntimeError("Reset the a1-15 policy before requesting actions")
        return self._policy(observation)

    def close(self) -> None:
        if self._policy is not None:
            policy, self._policy = self._policy, None
            policy.close()


def load_policy(bundle_dir: Path) -> PortableCuOpt:
    """Load the retained a1-15 parameters from the verified bundle snapshot."""
    return PortableCuOpt(bundle_dir)
