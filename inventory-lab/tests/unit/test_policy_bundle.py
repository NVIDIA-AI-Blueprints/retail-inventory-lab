# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable policy manifest, loader, observation, and RNG boundary contracts."""

from __future__ import annotations

import hashlib
import json
import random
import textwrap
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
import torch

from inventory_lab.evaluation.bundle import BundlePolicyAdapter, verify_policy_bundle
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.state import SimState
from tests.scenario_fixtures import load_test_scenario_components


def _write_bundle(directory: Path, source: str) -> Path:
    """Write one fully covered local policy bundle."""
    directory.mkdir()
    payload = textwrap.dedent(source).encode("utf-8")
    (directory / "loader.py").write_bytes(payload)
    (directory / "bundle.json").write_text(
        json.dumps(
            {
                "format": "staged-policy-v1",
                "adapter": "child",
                "entrypoint": "loader.py",
                "files": {"loader.py": hashlib.sha256(payload).hexdigest()},
            }
        )
    )
    return directory


@pytest.mark.parametrize("attack", ["hash", "entrypoint", "extra", "traversal", "symlink"])
def test_bundle_rejects_unverified_source_paths(tmp_path: Path, attack: str) -> None:
    """Only manifest-covered regular files can be loaded."""
    bundle = _write_bundle(tmp_path / "bundle", "pass\n")
    manifest_path = bundle / "bundle.json"
    manifest = json.loads(manifest_path.read_text())
    if attack == "hash":
        (bundle / "loader.py").write_text("raise RuntimeError('unverified')\n")
    elif attack == "entrypoint":
        manifest["entrypoint"] = "outside.py"
    elif attack == "extra":
        (bundle / "unlisted.py").write_text("pass\n")
    elif attack == "traversal":
        manifest["files"] = {"../outside.py": "0" * 64}
    else:
        target = tmp_path / "target.py"
        target.write_bytes((bundle / "loader.py").read_bytes())
        (bundle / "loader.py").unlink()
        (bundle / "loader.py").symlink_to(target)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verify_policy_bundle(bundle, project_root=bundle)


def test_loader_supports_dataclasses_and_noncopyable_resources(tmp_path: Path) -> None:
    """A frozen envelope and copied graph/forecasts isolate native state."""
    bundle = _write_bundle(
        tmp_path / "bundle",
        """
        from dataclasses import dataclass, field
        import threading
        import torch

        @dataclass
        class Policy:
            resource: object = field(default_factory=threading.Lock)

            def reset(self, context):
                self.count = context["num_actions"]
                context["graph"].edge_costs.fill_(999)

            def act(self, observation):
                assert not hasattr(observation, "time_step")
                assert not hasattr(observation, "cumulative_costs")
                observation.inventory.fill_(999)
                observation.pipeline.fill_(999)
                observation.policy_inputs.costs.holding.fill_(999)
                return torch.zeros(
                    observation.inventory.shape[0], self.count,
                    device=observation.inventory.device,
                )

        def load_policy(directory):
            return Policy()
        """,
    )
    components = load_test_scenario_components("baseline", device="cpu")
    graph = components.graph
    state = SimState.zeros(2, graph, components.lead_time_module.L_max, "cpu")
    resolve_policy_inputs(
        state,
        graph,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    inventory = state.inventory.clone()
    pipeline = state.pipeline.clone()
    holding = components.cost_module.default_parameters.holding.clone()
    edge_costs = graph.edge_costs.clone()
    adapter = BundlePolicyAdapter(verify_policy_bundle(bundle), graph, policy_seed=10)
    try:
        assert adapter(state).shape == (2, graph.num_actions)
        observation = adapter._observe(state)
        with pytest.raises(FrozenInstanceError):
            observation.inventory = torch.empty(0)
    finally:
        adapter.close()
    assert torch.equal(state.inventory, inventory)
    assert torch.equal(state.pipeline, pipeline)
    assert torch.equal(components.cost_module.default_parameters.holding, holding)
    assert torch.equal(graph.edge_costs, edge_costs)


def test_policy_rng_covers_initialization_reset_actions_and_cleanup(tmp_path: Path) -> None:
    """Policy randomness replays while preserving caller RNG states."""
    bundle = _write_bundle(
        tmp_path / "bundle",
        """
        import random
        import numpy as np
        import torch

        def draw():
            return random.random() + np.random.random() + torch.rand(()).item()

        MODULE_OFFSET = draw()

        class Policy:
            def __init__(self):
                self.offset = MODULE_OFFSET + draw()

            def reset(self, context):
                self.actions = context["num_actions"]
                self.offset += draw()

            def act(self, observation):
                return observation.inventory.new_full(
                    (observation.inventory.shape[0], self.actions),
                    self.offset + draw(),
                )

            def close(self):
                draw()

        def load_policy(directory):
            return Policy()
        """,
    )
    components = load_test_scenario_components("baseline", device="cpu")
    state = SimState.zeros(1, components.graph, components.lead_time_module.L_max, "cpu")
    resolve_policy_inputs(
        state,
        components.graph,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state()
    sequences = []
    for seed in (17, 17, 18):
        adapter = BundlePolicyAdapter(verify_policy_bundle(bundle), components.graph, policy_seed=seed)
        try:
            sequences.append(torch.stack([adapter(state), adapter(state)]))
        finally:
            adapter.close()
    assert torch.equal(sequences[0], sequences[1])
    assert not torch.equal(sequences[0], sequences[2])
    assert random.getstate() == python_before
    np.testing.assert_equal(np.random.get_state(), numpy_before)
    assert torch.equal(torch.get_rng_state(), torch_before)


@pytest.mark.parametrize(
    "action",
    [
        "torch.zeros(1, self.actions)",
        "torch.full((2, self.actions), -1.)",
        "torch.full((2, self.actions), float('nan'))",
        "torch.zeros(2, self.actions, dtype=torch.float64)",
    ],
)
def test_adapter_rejects_invalid_batched_actions(tmp_path: Path, action: str) -> None:
    """Action validation rejects implicit broadcasting and invalid quantities."""
    bundle = _write_bundle(
        tmp_path / "bundle",
        f"""
        import torch

        class Policy:
            def reset(self, context):
                self.actions = context["num_actions"]

            def act(self, observation):
                return {action}

        def load_policy(directory):
            return Policy()
        """,
    )
    components = load_test_scenario_components("baseline", device="cpu")
    state = SimState.zeros(2, components.graph, components.lead_time_module.L_max, "cpu")
    resolve_policy_inputs(
        state,
        components.graph,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    adapter = BundlePolicyAdapter(verify_policy_bundle(bundle), components.graph, policy_seed=0)
    try:
        with pytest.raises(ValueError):
            adapter(state)
    finally:
        adapter.close()


def _write_policy_folder(directory: Path, source: str = "pass\n") -> Path:
    """Create the manifest-free policy.py convention used by new runs."""
    directory.mkdir(parents=True)
    (directory / "policy.py").write_text(textwrap.dedent(source))
    return directory


def test_policy_folder_hash_covers_assets_and_ignores_official_outputs(tmp_path: Path) -> None:
    """Policy identity is automatic and independent of eval results/caches."""
    folder = _write_policy_folder(tmp_path / "policy-bundle")
    (folder / "weights.bin").write_bytes(b"trained weights")
    before = verify_policy_bundle(folder, project_root=tmp_path)
    assert before.manifest.entrypoint == "policy.py"
    assert not before.manifest_present
    assert set(before.manifest.files) == {"policy.py", "weights.bin"}
    expected = {
        "format": "staged-policy-v1",
        "adapter": "child",
        "entrypoint": "policy.py",
        "files": before.manifest.files,
        "contract": "inventory-lab-public-v1",
    }
    assert (
        before.bundle_hash
        == hashlib.sha256(json.dumps(expected, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    )
    for excluded in ("eval", "__pycache__", ".cache", ".pytest_cache", ".mypy_cache", ".ruff_cache"):
        (folder / excluded).mkdir()
        (folder / excluded / "ignored.json").write_text("unrelated")
    (folder / "ignored.pyc").write_bytes(b"bytecode")
    assert verify_policy_bundle(folder, project_root=tmp_path).bundle_hash == before.bundle_hash
    (folder / "weights.bin").write_bytes(b"new trained weights")
    assert verify_policy_bundle(folder, project_root=tmp_path).bundle_hash != before.bundle_hash


def test_policy_root_and_asset_links_resolve_inside_project(tmp_path: Path) -> None:
    """Root, file, and directory links hash their resolved content by logical path."""
    source = _write_policy_folder(tmp_path / "trained" / "model")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "weights.bin").write_bytes(b"model")
    (source / "weights.bin").symlink_to(shared / "weights.bin")
    (source / "assets").symlink_to(shared, target_is_directory=True)
    linked = tmp_path / "runs" / "experiment" / "policy-bundle"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(source, target_is_directory=True)
    verified = verify_policy_bundle(linked, project_root=tmp_path)
    assert verified.directory == linked
    assert verified.manifest.files["weights.bin"] == hashlib.sha256(b"model").hexdigest()
    assert verified.manifest.files["assets/weights.bin"] == verified.manifest.files["weights.bin"]
    assert verified.bundle_hash == verify_policy_bundle(source, project_root=tmp_path).bundle_hash
    (shared / "weights.bin").write_bytes(b"new model")
    assert verify_policy_bundle(linked, project_root=tmp_path).bundle_hash != verified.bundle_hash


@pytest.mark.parametrize("attack", ["root_escape", "file_escape", "directory_escape", "file_cycle", "directory_cycle"])
def test_policy_links_cannot_escape_or_cycle(tmp_path: Path, attack: str) -> None:
    """Project containment holds for every linked file and traversed directory."""
    project = tmp_path / "project"
    folder = _write_policy_folder(project / "policy-bundle")
    outside = _write_policy_folder(tmp_path / "outside")
    if attack == "root_escape":
        folder = project / "linked-policy"
        folder.symlink_to(outside, target_is_directory=True)
    elif attack == "file_escape":
        (folder / "outside.py").symlink_to(outside / "policy.py")
    elif attack == "directory_escape":
        (folder / "assets").symlink_to(outside, target_is_directory=True)
    elif attack == "file_cycle":
        (folder / "a.py").symlink_to("b.py")
        (folder / "b.py").symlink_to("a.py")
    else:
        (folder / "recursive").symlink_to(folder, target_is_directory=True)
    with pytest.raises(ValueError, match=r"escapes project|cyclic"):
        verify_policy_bundle(folder, project_root=project)


def test_policy_folder_snapshot_resolves_links_and_excludes_eval(tmp_path: Path) -> None:
    """Loading copies assets once and never exposes live links or official output."""
    folder = _write_policy_folder(
        tmp_path / "model",
        """
        from pathlib import Path

        class Policy:
            def __init__(self, directory):
                self.directory = directory
                assert not (directory / "eval").exists()
                assert not (directory / "weights.txt").is_symlink()
                assert not (directory / "bundle.json").exists()

            def reset(self, context):
                self.actions = context["num_actions"]

            def act(self, observation):
                value = float((self.directory / "weights.txt").read_text())
                return observation.inventory.new_full(
                    (observation.inventory.shape[0], self.actions), value
                )

        def load_policy(bundle_dir):
            return Policy(bundle_dir)
        """,
    )
    asset = tmp_path / "trained-weights.txt"
    asset.write_text("3")
    (folder / "weights.txt").symlink_to(asset)
    (folder / "eval").mkdir()
    (folder / "eval" / "evaluation.json").write_text("official output")
    components = load_test_scenario_components("baseline", device="cpu")
    state = SimState.zeros(1, components.graph, components.lead_time_module.L_max, "cpu")
    resolve_policy_inputs(
        state,
        components.graph,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    adapter = BundlePolicyAdapter(verify_policy_bundle(folder, project_root=tmp_path), components.graph, policy_seed=0)
    try:
        asset.write_text("99")
        assert torch.equal(adapter(state), torch.full((1, components.graph.num_actions), 3.0))
    finally:
        adapter.close()


@pytest.mark.parametrize("alias", ["eval_symlink", "directory_alias", "file_alias", "cache_alias"])
def test_policy_inputs_cannot_alias_generated_eval_outputs(tmp_path: Path, alias: str) -> None:
    """Excluded official results cannot return through another input path."""
    folder = _write_policy_folder(tmp_path / "model")
    if alias == "eval_symlink":
        actual = tmp_path / "generated"
        actual.mkdir()
        (folder / "eval").symlink_to(actual, target_is_directory=True)
    else:
        output = folder / "eval"
        output.mkdir()
        (output / "evaluation.json").write_text("result")
        target = output if alias in {"directory_alias", "cache_alias"} else output / "evaluation.json"
        name = ".cache" if alias == "cache_alias" else "old-results"
        (folder / name).symlink_to(target, target_is_directory=target.is_dir())
    with pytest.raises(ValueError, match=r"eval must not be a symlink|alias generated"):
        verify_policy_bundle(folder, project_root=tmp_path)


def test_policy_cache_exclusions_apply_to_directories_and_bytecode_to_files(tmp_path: Path) -> None:
    """Names alone do not hide ordinary assets from the policy identity."""
    folder = _write_policy_folder(tmp_path / "model")
    (folder / ".cache").write_bytes(b"configuration asset")
    asset_directory = folder / "assets.pyc"
    asset_directory.mkdir()
    (asset_directory / "weights.bin").write_bytes(b"trained model")
    (folder / "bytecode.pyc").write_bytes(b"ignored bytecode")
    verified = verify_policy_bundle(folder, project_root=tmp_path)
    assert set(verified.manifest.files) == {"policy.py", ".cache", "assets.pyc/weights.bin"}
