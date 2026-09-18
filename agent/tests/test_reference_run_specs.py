"""Source parity and packaging checks for the maintained reference."""

from __future__ import annotations

import json
from importlib import resources

from inventory_lab.config import FreshMLPPolicyConfig, load_scenario
from inventory_lab_assistant.experiments import validate_run_spec


def _references() -> dict[str, object]:
    root = resources.files("inventory_lab_assistant").joinpath("reference_run_specs")
    names = sorted(entry.name for entry in root.iterdir() if entry.name.endswith(".json"))
    assert names == ["baseline_mlp_train.json"]
    return {
        name: validate_run_spec(json.loads(root.joinpath(name).read_text(encoding="utf-8")))
        for name in names
    }


def test_reference_run_specs_match_selected_source_workflows() -> None:
    references = _references()
    baseline = references["baseline_mlp_train.json"]

    assert baseline.mode == "train"
    assert baseline.scenario.id == "baseline"
    assert baseline.scenario_digest == load_scenario("baseline").digest
    assert baseline.base_seed == 42
    assert baseline.horizon == 90
    assert baseline.runtime.model_dump() == {
        "device": "cpu",
        "num_envs": 256,
        "world_size": 1,
    }
    assert isinstance(baseline.policy, FreshMLPPolicyConfig)
    assert baseline.policy.observation.time_scale_steps == baseline.horizon == 90
    assert baseline.post_training_evaluation_protocol is not None
    assert baseline.post_training_evaluation_protocol.warmup_steps == 0
    assert baseline.post_training_evaluation_protocol.measurement_steps == 90


def test_references_pin_explicit_episode_seeds_and_no_treatment() -> None:
    references = _references()
    protocols = []
    for reference in references.values():
        protocol = (
            reference.post_training_evaluation_protocol
            if reference.mode == "train"
            else reference.evaluation_protocol
        )
        protocols.append(protocol)
        assert reference.treatment.kind == "none"
        assert reference.base_seed == 42
        assert protocol.num_episodes == 1_000
        assert len(protocol.episode_seeds) == len(set(protocol.episode_seeds)) == 1_000
        assert "lost_sales_units" in protocol.metrics
        assert "lost_sales_cost" not in protocol.metrics

    assert protocols[0].episode_seeds[:3] == [398764591, 1478610112, 1537364731]
    assert protocols[0].episode_seeds[-3:] == [1010941114, 1742722554, 2025950338]
