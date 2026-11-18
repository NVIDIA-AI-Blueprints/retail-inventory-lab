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
        verify_policy_bundle(bundle)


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
