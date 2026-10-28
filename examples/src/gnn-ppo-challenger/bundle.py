# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone, hash-checked GNN inference bundle with immutable reference weights."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from graph import GraphActor
from inventory_lab.config.scenario import ScenarioComponents
from reference.artifacts import _check_projection, scenario_hashes, sha256, write_json
from reference.features import Actor, Policy, Projection
from reference.model import Distribution


class GNNPolicy:
    """Deterministic native action adapter with no online teacher dependency."""

    def __init__(self, projection: Projection, distribution: Distribution) -> None:
        """Keep the original action geometry and effective conditional-median decoder."""
        self.projection = projection
        self.distribution = distribution.eval().requires_grad_(False)
        self.graph = projection.graph

    @torch.no_grad()
    def __call__(self, state) -> torch.Tensor:
        """Request physical-unit shipments through the exact canonical action mapping."""
        return self.projection.native(self.distribution.decode(self.projection(state)))


def from_checkpoint(path: Path, components: ScenarioComponents) -> GNNPolicy:
    """Load one distillation checkpoint for development qualification only."""
    data = torch.load(path, map_location=components.graph.device, weights_only=True)
    p = Projection(components)
    _check_projection(p, data["projection"])
    original = Actor(635, components.graph.device)
    d = Distribution(Policy(p, original), components)
    d.actor = GraphActor(p, "dense").to(components.graph.device)
    state = {
        name.removeprefix("distribution."): tensor
        for name, tensor in data["actor"].items()
    }
    d.load_state_dict(state)
    return GNNPolicy(p, d)


def export(
    path: Path,
    policy: GNNPolicy,
    components: ScenarioComponents,
    provenance: dict[str, object],
) -> None:
    """Freeze inference tensors and every local inference dependency in a new folder."""
    path.mkdir(parents=True, exist_ok=False)
    for name in ("graph.py", "bundle.py"):
        shutil.copy2(Path(__file__).with_name(name), path / name)
    (path / "reference").mkdir()
    for name in ("__init__.py", "features.py", "model.py", "artifacts.py"):
        shutil.copy2(
            Path(__file__).parent / "reference" / name, path / "reference" / name
        )
    torch.save(
        {
            "projection": policy.projection.state_dict(),
            "distribution": policy.distribution.state_dict(),
        },
        path / "policy.pt",
    )
    write_json(path / "graph-manifest.json", policy.distribution.actor.manifest)
    write_json(path / "semantics.json", policy.distribution.metadata())
    write_json(path / "provenance.json", provenance)
    write_json(
        path / "identity.json",
        {
            "format": "gnn-ppo-challenger-v1",
            "files": {
                str(file.relative_to(path)): sha256(file)
                for file in sorted(path.rglob("*"))
                if file.is_file()
            },
            "scenario_files": scenario_hashes(components),
            "immutable_dependency": "distribution.reference.* tensors and original transforms are embedded in policy.pt and reference/model.py",
        },
    )


def load(path: Path, components: ScenarioComponents) -> GNNPolicy:
    """Reject changed weights, source, normalization, or executable scenario inputs."""
    identity = json.loads((path / "identity.json").read_text())
    if identity["format"] != "gnn-ppo-challenger-v1":
        raise ValueError("Unknown GNN bundle version")
    for name, expected in identity["files"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Bundle dependency hash mismatch: {name}")
    if scenario_hashes(components) != identity["scenario_files"]:
        raise ValueError("Bundle scenario identity mismatch")
    data = torch.load(
        path / "policy.pt", map_location=components.graph.device, weights_only=True
    )
    p = Projection(components)
    _check_projection(p, data["projection"])
    d = Distribution(Policy(p, Actor(635, components.graph.device)), components)
    d.actor = GraphActor(p, "dense").to(components.graph.device)
    d.load_state_dict(data["distribution"])
    return GNNPolicy(p, d)
