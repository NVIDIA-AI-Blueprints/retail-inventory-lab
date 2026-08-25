"""Strict assistant RunSpec schema and identity tests."""

from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from inventory_lab.config import load_scenario
from inventory_lab_assistant.experiments import run_spec_digest, validate_run_spec


def _spec() -> dict[str, object]:
    return {
        "schema_version": 1,
        "mode": "evaluate",
        "metadata": {"experiment_id": "experiment-1"},
        "base_seed": 7,
        "horizon": 10,
        "scenario": {"id": "baseline"},
        "scenario_digest": load_scenario("baseline").digest,
        "policy": {"kind": "dynamic_ss_policy"},
        "runtime": {"device": "cpu", "num_envs": 1, "world_size": 1},
        "tracking": {"backends": []},
        "treatment": {"kind": "none"},
        "artifacts": {
            "run_output_dir": "runs/r1",
        },
        "evaluation_protocol": {
            "num_episodes": 2,
            "episode_seeds": [101, 102],
            "warmup_steps": 0,
            "measurement_steps": 10,
            "metrics": ["total_cost", "fill_rate"],
        },
    }


def test_canonical_identity_is_order_independent_and_field_sensitive() -> None:
    first = validate_run_spec(_spec())
    reordered = dict(reversed(list(_spec().items())))
    second = validate_run_spec(reordered)
    changed = _spec()
    changed["base_seed"] = 8

    assert run_spec_digest(first) == run_spec_digest(second)
    assert run_spec_digest(first) != run_spec_digest(validate_run_spec(changed))


@pytest.mark.parametrize("mode", ["simulate", "rollout", "legacy"])
def test_only_evaluate_and_train_modes_are_supported(mode: str) -> None:
    value = _spec()
    value["mode"] = mode
    with pytest.raises(ValidationError, match="union_tag_invalid"):
        validate_run_spec(value)


def test_evaluate_rejects_training_and_neural_construction_fields() -> None:
    value = _spec()
    value["training_protocol"] = {}
    with pytest.raises(ValidationError, match="training_protocol"):
        validate_run_spec(value)

    value = _spec()
    value["policy"] = {
        "kind": "fresh_mlp",
        "architecture": {"family": "mlp", "hidden_sizes": [32], "activation": "relu"},
        "observation": {},
        "action_decoder": {},
    }
    with pytest.raises(ValidationError, match="union_tag_invalid"):
        validate_run_spec(value)


@pytest.mark.parametrize("field", ["checkpoint_dir", "policy_bundle_path"])
def test_evaluate_rejects_training_artifact_routes(field: str) -> None:
    value = _spec()
    value["artifacts"][field] = f"runs/r1/{field}"  # type: ignore[index]

    with pytest.raises(ValidationError, match="evaluate artifacts support only run_output_dir"):
        validate_run_spec(value)


def test_artifact_and_serialized_policy_paths_are_contained() -> None:
    value = _spec()
    value["artifacts"] = {"run_output_dir": "../outside"}
    with pytest.raises(ValidationError, match="safe POSIX-relative"):
        validate_run_spec(value)

    value = _spec()
    value["policy"] = {
        "kind": "serialized_mlp",
        "bundle_path": "../../bundle.pt",
        "bundle_digest": "0" * 64,
    }
    with pytest.raises(ValidationError, match="bundle_path"):
        validate_run_spec(value)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("artifacts", "report_path", "reports/r1.md"),
        ("treatment", "resolved_metadata", {"source": "derived"}),
        ("treatment", "schedules", []),
        (
            "treatment",
            "action_metric_mask",
            {"path": "runs/inputs/mask.json", "digest": "2" * 64},
        ),
    ],
)
def test_unused_identity_fields_are_rejected(section: str, field: str, value: object) -> None:
    run_spec = _spec()
    if section == "treatment":
        run_spec["treatment"] = {
            "kind": "decision_context",
            "treatment_id": "lead-time-bias",
            "driver": {"path": "runs/inputs/driver.py", "digest": "1" * 64},
        }
    run_spec[section][field] = value  # type: ignore[index]

    with pytest.raises(ValidationError, match=field):
        validate_run_spec(run_spec)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "baseline evaluation"),
        ("description", "Evaluate the baseline policy"),
        ("tags", {"suite": "cpu"}),
        ("provenance", {"approved": True}),
    ],
)
def test_unused_metadata_fields_are_rejected(field: str, value: object) -> None:
    run_spec = _spec()
    run_spec["metadata"][field] = value  # type: ignore[index]

    with pytest.raises(ValidationError, match=field):
        validate_run_spec(run_spec)


def test_treatment_parameters_and_driver_affect_identity() -> None:
    first = _spec()
    first["treatment"] = {
        "kind": "decision_context",
        "treatment_id": "lead-time-bias",
        "parameters": {"bias": 0.1},
        "driver": {"path": "runs/inputs/driver.py", "digest": "1" * 64},
    }
    second = deepcopy(first)
    second["treatment"]["parameters"]["bias"] = 0.2  # type: ignore[index]

    assert run_spec_digest(validate_run_spec(first)) != run_spec_digest(validate_run_spec(second))

    second = deepcopy(first)
    second["treatment"]["driver"]["digest"] = "2" * 64  # type: ignore[index]

    assert run_spec_digest(validate_run_spec(first)) != run_spec_digest(validate_run_spec(second))


def test_local_python_policy_is_evaluation_only_and_all_fields_affect_identity() -> None:
    value = _spec()
    value["policy"] = {
        "kind": "local_python_policy",
        "source": {"path": "runs/inputs/policy.py", "digest": "1" * 64},
        "parameters": {"nested": {"thresholds": [1.0, 2.0]}},
        "assets": {
            "selection": {"path": "runs/inputs/selection.json", "digest": "2" * 64},
        },
    }
    parsed = validate_run_spec(value)
    baseline_digest = run_spec_digest(parsed)

    for mutate in (
        lambda policy: policy["source"].update(digest="3" * 64),
        lambda policy: policy["parameters"].update(extra=True),
        lambda policy: policy["assets"]["selection"].update(digest="4" * 64),
    ):
        changed = deepcopy(value)
        mutate(changed["policy"])
        assert run_spec_digest(validate_run_spec(changed)) != baseline_digest

    train = deepcopy(value)
    train.pop("evaluation_protocol")
    train["mode"] = "train"
    train["training_protocol"] = {
        "algorithm": "ppo",
        "optimizer": {"name": "adam", "lr": 0.001},
        "training": {
            "total_steps": 100,
            "rollout_length": 10,
            "minibatch_size": 4,
            "update_epochs": 2,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "value_loss_coef": 0.5,
            "entropy_coef": 0.01,
        },
    }
    with pytest.raises(ValidationError, match="local_python_policy"):
        validate_run_spec(train)


@pytest.mark.parametrize(
    "policy",
    [
        {
            "kind": "local_python_policy",
            "source": {"path": "policy.py", "digest": "1" * 64},
            "parameters": {},
            "assets": {},
        },
        {
            "kind": "local_python_policy",
            "source": {"path": "runs/inputs/policy.txt", "digest": "1" * 64},
            "parameters": {},
            "assets": {},
        },
        {
            "kind": "local_python_policy",
            "source": {"path": "runs/inputs/policy.py", "digest": "1" * 64},
            "parameters": {},
            "assets": {
                "unsafe/name": {"path": "runs/inputs/asset.json", "digest": "2" * 64},
            },
        },
        {
            "kind": "local_python_policy",
            "source": {"path": "runs/inputs/policy.py", "digest": "1" * 64},
            "parameters": {},
            "assets": {
                "same": {"path": "runs/inputs/policy.py", "digest": "1" * 64},
            },
        },
        {
            "kind": "local_python_policy",
            "source": {"path": "runs/inputs/policy.py", "digest": "1" * 64},
            "parameters": {"bad": float("inf")},
            "assets": {},
        },
    ],
)
def test_local_python_policy_rejects_unsafe_or_noncanonical_inputs(policy: dict[str, object]) -> None:
    value = _spec()
    value["policy"] = policy
    with pytest.raises(ValidationError):
        validate_run_spec(value)


def test_mode_protocol_and_distributed_constraints_fail_during_validation() -> None:
    value = _spec()
    value["runtime"] = {"device": "cpu", "num_envs": 2, "world_size": 2}
    with pytest.raises(ValidationError, match="world_size > 1"):
        validate_run_spec(value)

    value = _spec()
    value["evaluation_protocol"] = {
        "num_episodes": 1,
        "episode_seeds": [1],
        "warmup_steps": 5,
        "measurement_steps": 4,
        "metrics": ["total_cost"],
    }
    with pytest.raises(ValidationError, match="must equal horizon"):
        validate_run_spec(value)


def test_train_mode_composes_fresh_policy_protocol_and_optional_resume_identity() -> None:
    value = _spec()
    value.pop("evaluation_protocol")
    value["mode"] = "train"
    value["policy"] = {
        "kind": "fresh_mlp",
        "architecture": {"family": "mlp", "hidden_sizes": [32], "activation": "relu"},
        "observation": {"time_scale_steps": 10},
        "action_decoder": {"method": "softplus", "scale": 10.0, "round_to_int": True},
    }
    value["training_protocol"] = {
        "algorithm": "ppo",
        "optimizer": {"name": "adam", "lr": 0.001},
        "training": {
            "total_steps": 100,
            "rollout_length": 10,
            "minibatch_size": 4,
            "update_epochs": 2,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "value_loss_coef": 0.5,
            "entropy_coef": 0.01,
        },
    }
    fresh = validate_run_spec(value)
    assert fresh.policy.observation.time_scale_steps == 10
    value["resume_checkpoint"] = {"path": "runs/prior/checkpoint.pt", "digest": "a" * 64}
    resumed = validate_run_spec(value)

    assert fresh.mode == "train"
    assert run_spec_digest(fresh) != run_spec_digest(resumed)


@pytest.mark.parametrize("time_scale_steps", [True, 1.0, "1", 0, -1])
def test_fresh_policy_run_spec_requires_strict_positive_time_scale(
    time_scale_steps: object,
) -> None:
    value = _spec()
    value.pop("evaluation_protocol")
    value["mode"] = "train"
    value["policy"] = {
        "kind": "fresh_mlp",
        "architecture": {"family": "mlp", "hidden_sizes": [32], "activation": "relu"},
        "observation": {"time_scale_steps": time_scale_steps},
        "action_decoder": {"method": "softplus", "scale": 10.0, "round_to_int": True},
    }
    value["training_protocol"] = {
        "algorithm": "ppo",
        "optimizer": {"name": "adam", "lr": 0.001},
        "training": {
            "total_steps": 100,
            "rollout_length": 10,
            "minibatch_size": 4,
            "update_epochs": 2,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "value_loss_coef": 0.5,
            "entropy_coef": 0.01,
        },
    }

    with pytest.raises(ValidationError, match="time_scale_steps"):
        validate_run_spec(value)
