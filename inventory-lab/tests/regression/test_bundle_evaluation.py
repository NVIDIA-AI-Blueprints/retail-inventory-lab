# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit evaluator receipts and fresh native rollout policy lifecycles."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from inventory_lab.config import EvaluationProtocol, RuntimeConfig
from inventory_lab.evaluation import evaluate_policy_bundle, run_scenario_evaluation, verify_policy_bundle
from inventory_lab.evaluation.__main__ import main
from inventory_lab.policies import BaselineSSPolicy
from tests.scenario_fixtures import FIXTURE_SCENARIOS, load_test_scenario_components
from tests.unit.test_policy_bundle import _write_bundle, _write_policy_folder


def _write_protocol(path: Path) -> Path:
    """Author a tiny protocol with a warm-up and a partial final batch."""
    path.write_text(
        yaml.safe_dump(
            {
                "num_episodes": 3,
                "episode_seeds": [11, 22, 33],
                "warmup_steps": 1,
                "measurement_steps": 3,
                "metrics": ["total_cost", "fill_rate", "service_level", "var_95", "cvar_95"],
            }
        )
    )
    return path


def test_real_cpu_bundle_matches_native_accounting_and_warmup(tmp_path: Path) -> None:
    """Native metrics, saved identities, and every group lifecycle agree."""
    events = tmp_path / "events.log"
    bundle = _write_bundle(
        tmp_path / "bundle",
        f"""
        from dataclasses import dataclass, field
        from pathlib import Path
        import threading
        from inventory_lab.policies import BaselineSSPolicy

        def record(event):
            with Path({str(events)!r}).open("a") as stream:
                stream.write(event + "\\n")

        @dataclass
        class Policy:
            resource: object = field(default_factory=threading.Lock)

            def reset(self, context):
                self.calls = 0
                self.policy = BaselineSSPolicy(context["graph"])
                record("reset:" + str(context["num_envs"]))

            def act(self, observation):
                self.calls += 1
                record("act:" + str(self.calls))
                return self.policy(observation)

            def close(self):
                assert self.calls == 4
                record("close")

        def load_policy(directory):
            record("load")
            return Policy()
        """,
    )
    protocol_path = _write_protocol(tmp_path / "protocol.yaml")
    output = tmp_path / "evaluation"
    receipt = evaluate_policy_bundle(
        bundle_directory=bundle,
        scenario="baseline",
        catalog_root=FIXTURE_SCENARIOS,
        protocol_path=protocol_path,
        horizon=4,
        output_directory=output,
        num_envs=2,
        policy_seed=19,
        request_id="evaluation-request",
    )
    protocol = EvaluationProtocol.model_validate(yaml.safe_load(protocol_path.read_bytes()))
    components = load_test_scenario_components("baseline", device="cpu")
    native = run_scenario_evaluation(
        scenario_components=components,
        policy=BaselineSSPolicy(components.graph),
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        evaluation_protocol=protocol,
        horizon=4,
        retain_rollout_results=False,
        include_node_sku_records=False,
    )
    assert receipt["status"] == "complete"
    assert receipt["request_id"] == "evaluation-request"
    assert receipt["protocol_sha256"] == hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    assert receipt["execution_identity"] == native.execution_identity.to_dict()
    assert receipt == json.loads((output / "evaluation.json").read_text())
    metrics = receipt["metrics"]
    assert metrics["mean_total_cost"] == native.summary["total_cost"]["mean"]
    assert metrics["total_cost_std"] == native.summary["total_cost"]["std"]
    assert metrics["mean_fill_rate_percentage"] == native.summary["fill_rate"]["mean"] * 100
    assert metrics["mean_service_level_percentage"] == native.summary["service_level"]["mean"] * 100
    assert metrics["var_95"] == native.summary["var_95"]["value"]
    assert metrics["cvar_95_total_cost"] == native.summary["cvar_95"]["value"]
    for relative in receipt["artifacts"].values():
        assert (output / relative).is_file()
    episodes = pd.read_parquet(output / receipt["artifacts"]["episodes"])
    assert episodes["total_cost"].tolist() == [row["total_cost"] for row in native.episode_records]
    assert episodes["rollout_seed"].tolist() == [11, 22, 33]
    assert events.read_text().splitlines() == [
        "load",
        "reset:2",
        "act:1",
        "act:2",
        "act:3",
        "act:4",
        "close",
        "load",
        "reset:1",
        "act:1",
        "act:2",
        "act:3",
        "act:4",
        "close",
    ]
    with pytest.raises(FileExistsError):
        evaluate_policy_bundle(
            bundle_directory=bundle,
            scenario="baseline",
            protocol_path=protocol_path,
            horizon=4,
            output_directory=output,
            catalog_root=FIXTURE_SCENARIOS,
        )
    assert receipt == json.loads((output / "evaluation.json").read_text())


def test_failed_policy_closes_resources_and_publishes_failed_receipt(tmp_path: Path) -> None:
    """A policy exception cannot become a successful evaluation artifact."""
    closed = tmp_path / "closed"
    bundle = _write_bundle(
        tmp_path / "bundle",
        f"""
        from pathlib import Path

        class Policy:
            def reset(self, context):
                pass

            def act(self, observation):
                raise RuntimeError("intentional policy failure")

            def close(self):
                Path({str(closed)!r}).write_text("closed")

        def load_policy(directory):
            return Policy()
        """,
    )
    protocol_path = _write_protocol(tmp_path / "protocol.yaml")
    output = tmp_path / "evaluation"
    exit_code = main(
        [
            "--bundle",
            str(bundle),
            "--project-root",
            str(tmp_path),
            "--scenario",
            "baseline",
            "--catalog",
            str(FIXTURE_SCENARIOS),
            "--protocol",
            str(protocol_path),
            "--horizon",
            "4",
            "--output",
            str(output),
        ]
    )
    assert exit_code == 1
    assert closed.read_text() == "closed"
    receipt = json.loads((output / "evaluation.json").read_text())
    assert receipt["status"] == "failed"
    assert receipt["error"]["message"] == "intentional policy failure"
    assert "metrics" not in receipt


def test_protocol_changes_during_execution_fail_the_receipt(tmp_path: Path) -> None:
    """A receipt cannot authenticate protocol bytes changed after validation."""
    protocol_path = _write_protocol(tmp_path / "protocol.yaml")
    bundle = _write_bundle(
        tmp_path / "bundle",
        f"""
        from pathlib import Path

        class Policy:
            def reset(self, context):
                self.actions = context["num_actions"]

            def act(self, observation):
                Path({str(protocol_path)!r}).write_text("changed")
                return observation.inventory.new_zeros(
                    (observation.inventory.shape[0], self.actions)
                )

        def load_policy(directory):
            return Policy()
        """,
    )
    output = tmp_path / "evaluation"
    with pytest.raises(ValueError, match="protocol changed"):
        evaluate_policy_bundle(
            bundle_directory=bundle,
            scenario="baseline",
            protocol_path=protocol_path,
            horizon=4,
            output_directory=output,
            catalog_root=FIXTURE_SCENARIOS,
        )
    assert json.loads((output / "evaluation.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("source", ["bundle", "scenario"])
def test_output_must_not_mutate_input_source_directories(tmp_path: Path, source: str) -> None:
    """Reject nested output before it can add files to an authenticated input."""
    bundle = _write_bundle(tmp_path / "bundle", "pass\n")
    protocol_path = _write_protocol(tmp_path / "protocol.yaml")
    source_root = bundle if source == "bundle" else FIXTURE_SCENARIOS / "baseline"
    output = source_root / "rejected-evaluation-output"
    with pytest.raises(ValueError, match="outside bundle, scenario, and package"):
        evaluate_policy_bundle(
            bundle_directory=bundle,
            scenario="baseline",
            protocol_path=protocol_path,
            horizon=4,
            output_directory=output,
            catalog_root=FIXTURE_SCENARIOS,
        )
    assert not output.exists()


@pytest.mark.parametrize("argument", ["horizon", "num_envs", "policy_seed"])
def test_api_rejects_boolean_execution_values(tmp_path: Path, argument: str) -> None:
    """Booleans cannot silently become integer execution parameters."""
    bundle = _write_bundle(tmp_path / "bundle", "pass\n")
    protocol_path = _write_protocol(tmp_path / "protocol.yaml")
    output = tmp_path / "evaluation"
    arguments = {"horizon": 4, "num_envs": 1, "policy_seed": 0}
    arguments[argument] = True
    with pytest.raises(ValueError, match=argument):
        evaluate_policy_bundle(
            bundle_directory=bundle,
            scenario="baseline",
            protocol_path=protocol_path,
            output_directory=output,
            catalog_root=FIXTURE_SCENARIOS,
            **arguments,
        )
    assert json.loads((output / "evaluation.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("argument", ["horizon", "num_envs", "policy_seed"])
def test_nonfinite_execution_inputs_still_write_failed_receipts(tmp_path: Path, argument: str) -> None:
    """Invalid API values never leak nonfinite JSON into a failure receipt."""
    bundle = _write_bundle(tmp_path / "bundle", "pass\n")
    protocol_path = _write_protocol(tmp_path / "protocol.yaml")
    output = tmp_path / "evaluation"
    arguments = {"horizon": 4, "num_envs": 1, "policy_seed": 0}
    arguments[argument] = float("nan")
    with pytest.raises(ValueError, match=argument):
        evaluate_policy_bundle(
            bundle_directory=bundle,
            scenario="baseline",
            protocol_path=protocol_path,
            output_directory=output,
            catalog_root=FIXTURE_SCENARIOS,
            **arguments,
        )
    receipt = json.loads((output / "evaluation.json").read_text())
    assert receipt["status"] == "failed"
    assert "metrics" not in receipt


def test_native_cost_overflow_writes_finite_failed_receipt(tmp_path: Path) -> None:
    """Finite unit costs can overflow native float32 aggregate accounting."""
    catalog = tmp_path / "catalog"
    shutil.copytree(FIXTURE_SCENARIOS / "baseline", catalog / "baseline")
    (catalog / "catalog.yaml").write_text(yaml.safe_dump({"schema_version": 1, "scenarios": {"baseline": "baseline"}}))
    objective_path = catalog / "baseline" / "objective.yaml"
    objective = yaml.safe_load(objective_path.read_text())
    for rates in objective["lost_sales_penalty"].values():
        rates["default"] = 1e38
    objective_path.write_text(yaml.safe_dump(objective))
    bundle = _write_bundle(
        tmp_path / "bundle",
        """
        class Policy:
            def reset(self, context):
                self.actions = context["num_actions"]

            def act(self, observation):
                return observation.inventory.new_zeros(
                    (observation.inventory.shape[0], self.actions)
                )

        def load_policy(directory):
            return Policy()
        """,
    )
    protocol_path = _write_protocol(tmp_path / "protocol.yaml")
    output = tmp_path / "evaluation"
    with pytest.raises(ValueError, match="metrics must be finite"):
        evaluate_policy_bundle(
            bundle_directory=bundle,
            scenario="baseline",
            protocol_path=protocol_path,
            horizon=4,
            output_directory=output,
            catalog_root=catalog,
        )
    receipt = json.loads((output / "evaluation.json").read_text())
    assert receipt["status"] == "failed"
    assert "metrics" not in receipt
    assert not (output / "results").exists()


def test_manifest_free_linked_policy_evaluates_into_reserved_eval_folder(tmp_path: Path) -> None:
    """An experiment handoff can link its final policy and keep official eval nearby."""
    model = _write_policy_folder(
        tmp_path / "models" / "final",
        """
        class Policy:
            def reset(self, context):
                self.actions = context["num_actions"]

            def act(self, observation):
                return observation.inventory.new_zeros(
                    (observation.inventory.shape[0], self.actions)
                )

        def load_policy(bundle_dir):
            return Policy()
        """,
    )
    handoff = tmp_path / "runs" / "experiment" / "policy-bundle"
    handoff.parent.mkdir(parents=True)
    handoff.symlink_to(model, target_is_directory=True)
    identity = verify_policy_bundle(handoff, project_root=tmp_path).bundle_hash
    output = handoff / "eval"
    receipt = evaluate_policy_bundle(
        bundle_directory=handoff,
        scenario="baseline",
        protocol_path=_write_protocol(tmp_path / "protocol.yaml"),
        horizon=4,
        output_directory=output,
        catalog_root=FIXTURE_SCENARIOS,
        project_root=tmp_path,
    )
    assert receipt["status"] == "complete"
    assert receipt["bundle_hash"] == identity
    assert (output / "evaluation.json").is_file()
    assert verify_policy_bundle(handoff, project_root=tmp_path).bundle_hash == identity
