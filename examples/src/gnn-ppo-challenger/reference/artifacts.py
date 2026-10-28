# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verified initialization and portable inference bundles; no trainer dependency."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import torch
from inventory_lab.config.scenario import ScenarioComponents

from .features import Actor, Policy, Projection
from .model import Critic, Distribution

INITIAL_ACTOR_SHA256 = (
    "d29abf52056f27ef70848058ef7b75427ccd986e394284ef462f718d3a7a4801"
)
UPLOADED_POLICY_SHA256 = (
    "6a630544a68bb6b7db94b37ab205108937d15857520aa3fa7b42aadf38f383ee"
)


def sha256(path: Path) -> str:
    """Hash a file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    """Atomically replace a finite JSON evidence record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def scenario_hashes(components: ScenarioComponents) -> dict[str, str]:
    """Hash authoritative scenario inputs, excluding prose documentation."""
    root = components.scenario.bundle_root
    return {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix != ".md"
    }


def _validate_scenario(components: ScenarioComponents, identity: dict) -> None:
    """Reject changed simulator inputs; the separately audited README is prose."""
    expected = {
        name: digest
        for name, digest in identity["scenario_files"].items()
        if not name.endswith(".md")
    }
    if expected != scenario_hashes(components):
        raise ValueError("Scenario inputs differ from the frozen bundle")


def load_imitation(path: Path, components: ScenarioComponents) -> Policy:
    """Load only the original byte-identified seed-1103 imitation initialization."""
    if sha256(path / "actor.pt") != INITIAL_ACTOR_SHA256:
        raise ValueError("Initialization is not the original imitation actor.pt")
    identity = json.loads((path / "identity.json").read_text())
    _validate_scenario(components, identity)
    data = torch.load(
        path / "actor.pt", map_location=components.graph.device, weights_only=True
    )
    projection = Projection(components)
    _check_projection(projection, data["projection"])
    actor = Actor(data["F"], components.graph.device)
    actor.load_state_dict(data["actor"])
    return Policy(projection, actor.eval())


def _check_projection(projection: Projection, saved: dict[str, torch.Tensor]) -> None:
    """Validate geometry and preserve uploaded numerical constants on CPU too."""
    for name, value in projection.state_dict().items():
        if value.dtype.is_floating_point and value.device.type == "cpu":
            torch.testing.assert_close(value, saved[name], rtol=2e-6, atol=1e-7)
        elif not torch.equal(value, saved[name]):
            raise ValueError(f"Projection differs from the bundle: {name}")
    projection.load_state_dict(saved)


def initialize(
    path: Path, components: ScenarioComponents
) -> tuple[Projection, Distribution, Critic]:
    """Use pristine imitation, a fresh critic, and original GPU RNG call order."""
    if components.graph.device.type == "cuda":
        torch.cuda.manual_seed(81001)
    else:
        torch.manual_seed(81001)
    policy = load_imitation(path, components)
    if components.graph.device.type == "cuda":
        torch.cuda.manual_seed(81002)
    else:
        torch.manual_seed(81002)
    critic = Critic(policy.actor)
    distribution = Distribution(policy, components)
    return policy.projection, distribution, critic


def load_bundle(
    path: Path, components: ScenarioComponents
) -> tuple[Projection, Distribution, Critic]:
    """Load uploaded or clean inference weights after identity and geometry checks."""
    identity = json.loads((path / "identity.json").read_text())
    for name, expected in identity["files"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Bundle file hash mismatch: {name}")
    _validate_scenario(components, identity)
    data = torch.load(
        path / "policy.pt", map_location=components.graph.device, weights_only=True
    )
    projection = Projection(components)
    _check_projection(projection, data["projection"])
    actor = Actor(635, components.graph.device)
    distribution = Distribution(Policy(projection, actor), components)
    critic = Critic(actor)
    distribution.load_state_dict(data["distribution"])
    critic.load_state_dict(data["critic"])
    return projection, distribution.eval(), critic.eval()


def export_bundle(
    path: Path,
    projection: Projection,
    distribution: Distribution,
    critic: Critic,
    components: ScenarioComponents,
) -> None:
    """Export inference state plus standalone loader code to a new directory."""
    path.mkdir(parents=True, exist_ok=False)
    for name in ["features.py", "model.py", "artifacts.py"]:
        shutil.copy2(Path(__file__).with_name(name), path / name)
    torch.save(
        {
            "distribution": distribution.state_dict(),
            "critic": critic.state_dict(),
            "projection": projection.state_dict(),
        },
        path / "policy.pt",
    )
    write_json(path / "semantics.json", distribution.metadata())
    write_json(path / "projection.json", projection.manifest)
    write_json(
        path / "identity.json",
        {
            "files": {file.name: sha256(file) for file in sorted(path.iterdir())},
            "scenario_files": scenario_hashes(components),
            "initial_actor": INITIAL_ACTOR_SHA256,
        },
    )
