"""Phase 4 OpenCode implementation-boundary regressions."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from inventory_lab.discovery.constants import OPENCODE_REQUIRED_CODING_PROFILE
from inventory_lab.discovery.evaluator import run_discover_evaluate
from inventory_lab.discovery.models import CodingTaskPacket, OpenCodeJobManifest
from inventory_lab.discovery.opencode_harness import (
    OpenCodeHarnessConfig,
    OpenCodeProcessResult,
    OpenCodeProcessRunner,
    opencode_command_template_hash,
    run_opencode_harness,
)
from inventory_lab.discovery.review import run_discover_review
from inventory_lab.run import run_discover_plan_candidates
from tests.regression.test_discovery_nat_config import MockNatExecutor
from tests.regression.test_discovery_review import _zero_candidate_body
from tests.regression.test_discovery_task_packets import (
    NOW,
    _write_baseline_pack,
    _write_ideas_and_selector,
)


@dataclass
class _FakeOpenCodeRunner(OpenCodeProcessRunner):
    writes: Mapping[str, str]
    argv: list[str] = field(default_factory=list)

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_sec: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> OpenCodeProcessResult:
        del env, timeout_sec
        self.argv = list(argv)
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text('{"event":"done"}\n', encoding="utf-8")
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.write_text("", encoding="utf-8")
        for relative, content in self.writes.items():
            destination = cwd / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        return OpenCodeProcessResult(exit_code=0, timeout_exceeded=False)


def test_opencode_handoff_records_provenance_and_review_acceptance(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)

    harness_result = _run_successful_harness(run_dir, task_packet, tmp_path)
    candidate_path = harness_result.accepted_artifact_dir / "candidate.py"
    metadata = _candidate_metadata_from_source(candidate_path)
    pending = metadata["implementation_provenance"]
    assert pending["task_packet_hash"] == task_packet.task_packet_hash
    assert pending["prompt_hash"] == task_packet.prompt_hash
    assert pending["source_diff_hash"]
    assert pending["output_summary_hash"]
    assert pending["review_status"] == "blocked"
    assert pending["accepted_rejected_reason"] == "pending_deterministic_review"

    review = run_discover_review(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        task_packet_id=task_packet.task_packet_id,
    )

    assert review.review_record.review_status == "accepted"
    accepted = _candidate_metadata_from_source(candidate_path)["implementation_provenance"]
    assert accepted["review_status"] == "accepted"
    assert accepted["accepted_rejected_reason"] == "accepted"
    assert accepted["review_record_path"].startswith("reviews/")

    result = run_discover_evaluate(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        cascade=False,
    )
    assert result.score.status == "passed"


def test_direct_evaluation_requires_accepted_review_record(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    harness_result = _run_successful_harness(run_dir, task_packet, tmp_path)
    candidate_path = harness_result.accepted_artifact_dir / "candidate.py"

    result = run_discover_evaluate(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        cascade=False,
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "unreproducible_artifact"
    assert "accepted deterministic review" in (result.score.failure_reason or "")


def test_review_rejects_missing_opencode_run_record(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    harness_result = _run_successful_harness(run_dir, task_packet, tmp_path)
    assert harness_result.run_record_path is not None
    harness_result.run_record_path.unlink()
    candidate_path = harness_result.accepted_artifact_dir / "candidate.py"

    review = run_discover_review(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        task_packet_id=task_packet.task_packet_id,
    )

    assert review.review_record.review_status == "rejected"
    assert "OpenCodeRunRecord" in (review.review_record.check_results["failure"]["reason"])


def test_review_rejects_invalid_opencode_output_summary_hash(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    harness_result = _run_successful_harness(run_dir, task_packet, tmp_path)
    assert harness_result.output_summary_path is not None
    summary = json.loads(harness_result.output_summary_path.read_text(encoding="utf-8"))
    summary["output_hashes"]["candidate.py"] = "bad-hash"
    harness_result.output_summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    candidate_path = harness_result.accepted_artifact_dir / "candidate.py"

    review = run_discover_review(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        task_packet_id=task_packet.task_packet_id,
    )

    assert review.review_record.review_status == "rejected"
    assert "output hashes" in review.review_record.check_results["failure"]["reason"]


def _opencode_discovery_config(tmp_path: Path) -> Path:
    search = _seed_bundle(tmp_path, name="search_test", split="search", visible=True, seeds=[11])
    validation = _seed_bundle(
        tmp_path,
        name="validation_test",
        split="validation",
        visible=True,
        seeds=[33],
    )
    promotion = _seed_bundle(
        tmp_path,
        name="hidden_promotion_test",
        split="promotion",
        visible=False,
        seeds=[999_991, 999_992],
    )
    payload = {
        "name": "phase4_opencode_discovery_test",
        "schema_version": 1,
        "artifact_root": "artifacts/discovery",
        "target": {
            "scenario": "baseline_structure",
            "experiment": "configs/experiments/baseline_experiment.yaml",
            "primary_metric": "mean_total_cost",
        },
        "candidate": {
            "family": "direct_policy",
            "representations": ["direct_policy"],
            "policy_search_representations": ["direct_policy"],
            "implementation_mechanisms": ["opencode_candidate"],
            "action_formats": ["simulator_action"],
            "action_shape": "(B, 37)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config"],
        },
        "seeds": {
            "search": str(search),
            "validation": str(validation),
            "promotion": str(promotion),
            "common_random_numbers": True,
        },
        "gates": [
            {
                "name": "static_scan",
                "seed_split": "search",
                "budget": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
            },
            {
                "name": "tiny_invariant_rollout",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 20,
                    "memory_bytes": -1,
                    "device": "cpu",
                    "num_envs": 1,
                    "episode_horizon": 1,
                },
            },
        ],
    }
    path = tmp_path / "opencode_discovery.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _seed_bundle(
    tmp_path: Path,
    *,
    name: str,
    split: str,
    visible: bool,
    seeds: list[int],
) -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": name,
                "split": split,
                "candidate_visible": visible,
                "common_random_numbers": True,
                "deterministic_stream_replay": True,
                "seed_ids": seeds,
                "num_envs": 1,
                "episode_horizon": 1,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _task_packet(tmp_path: Path, config: Path) -> tuple[Path, CodingTaskPacket]:
    run_dir = tmp_path / "implementation_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)
    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id for idea in ideas],
        idea_budget=2,
        candidate_budget=1,
        combine=False,
        baseline_pack=baseline_path,
        nat_executor=MockNatExecutor(),
    )
    assert result.task_packet_bundle is not None
    return run_dir, result.task_packet_bundle.task_packet


def _run_successful_harness(
    run_dir: Path,
    task_packet: CodingTaskPacket,
    repo_root: Path,
):
    metadata = _candidate_metadata(task_packet)
    runner = _FakeOpenCodeRunner(
        writes={
            "candidate.py": f"CANDIDATE_METADATA = {metadata!r}\n\n{_zero_candidate_body()}",
            "candidate_metadata.json": json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            "notes.md": "implementation note\n",
        }
    )
    manifest = _manifest(run_dir, task_packet)
    return run_opencode_harness(
        manifest=manifest,
        task_packet=task_packet,
        prompt_text="Implement only the candidate-local policy.",
        hidden_seed_ids=[999_991, 999_992],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
        manifest_path=run_dir / "opencode" / "jobs" / f"{manifest.manifest_id}.json",
    )


def _candidate_metadata(task_packet: CodingTaskPacket) -> dict[str, Any]:
    return {
        "family": "direct_policy",
        "representation": "direct_policy",
        "policy_search_representation": "direct_policy",
        "action_format": "simulator_action",
        "implementation_mechanism": "opencode_candidate",
        "hypothesis": "OpenCode-authored zero-order candidate for Phase 4 handoff tests",
        "mdp_declaration": {
            "state_variables": {"reads": ["observation"], "changes": []},
            "decision_variables": {
                "emits": "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs",
                "changes": [],
            },
            "exogenous_information": {"reads": [], "changes": []},
            "transition_function": {"reads": "simulator outputs only", "changes": []},
            "objective_function": {
                "training_proxy": None,
                "final_metric": "mean_total_cost",
                "changes": [],
            },
        },
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy"],
        "device": "cpu",
        "budgets": {"timeout_sec": 20, "memory_bytes": -1, "device": "cpu"},
        "task_packet_id": task_packet.task_packet_id,
        "idea_ids": list(task_packet.idea_ids),
        "selector_decision_id": task_packet.selector_decision_id,
        "artifact_output_dir": task_packet.artifact_output_dir,
        "lineage": {
            "mutation_kind": "llm_edit",
            "idea_ids": list(task_packet.idea_ids),
            "selector_decision_id": task_packet.selector_decision_id,
        },
    }


def _manifest(run_dir: Path, task_packet: CodingTaskPacket) -> OpenCodeJobManifest:
    required_outputs = {
        "candidate_module": "candidate.py",
        "candidate_metadata": "candidate_metadata.json",
        "run_log": "run/opencode.log",
        "file_hash_manifest": "run/file_hashes.json",
    }
    return OpenCodeJobManifest(
        manifest_id=f"opencode_job_{task_packet.task_packet_id}",
        created_at=NOW,
        task_packet_id=task_packet.task_packet_id,
        prompt_hash=task_packet.prompt_hash,
        input_artifact_hashes=task_packet.input_artifact_hashes,
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
        run_dir=str(run_dir),
        workspace_path=str(run_dir / "opencode" / task_packet.task_packet_id),
        timeout_sec=30,
        command_template_hash=opencode_command_template_hash(
            OpenCodeHarnessConfig(opencode_executable="fake-opencode")
        ),
        redaction_status="not_scanned",
        required_outputs=required_outputs,
        allowed_output_paths=[*required_outputs.values(), "notes.md"],
        output_hashes={},
        validation_intent={"review": "discover-review", "evaluation": "discover-evaluate"},
    )


def _candidate_metadata_from_source(candidate_path: Path) -> dict[str, Any]:
    import ast

    tree = ast.parse(candidate_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == "CANDIDATE_METADATA"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, dict):
                return value
    raise AssertionError("candidate source did not define literal CANDIDATE_METADATA")
