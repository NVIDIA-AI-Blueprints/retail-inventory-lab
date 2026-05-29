"""Deep Agents candidate harness integration regressions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inventory_lab.discovery.deep_agents_runner import (
    DeepAgentsCandidateRunner,
    DeepAgentsCandidateRunRequest,
    DeepAgentsCandidateRunResult,
)
from inventory_lab.discovery.implementation import run_discover_implement_candidate
from inventory_lab.discovery.prompts import stable_hash
from tests.regression.test_discovery_evaluator import _discovery_config
from tests.regression.test_discovery_implement_candidate import (
    _candidate_metadata,
    _candidate_source,
    _neural_candidate_source,
    _neural_task_packet_bundle,
    _runtime_hot_path_neural_discovery_config,
    _task_packet_bundle,
)


@dataclass
class FakeDeepAgentsImplementRunner(DeepAgentsCandidateRunner):
    candidate_source: str
    candidate_metadata: dict[str, Any]
    custom_output_files: Mapping[str, str] | None = None
    request: DeepAgentsCandidateRunRequest | None = None
    tool_calls: tuple[str, ...] = ("read_file", "write_file")
    session_events: tuple[Mapping[str, object], ...] = ({"type": "done"},)
    calls: list[DeepAgentsCandidateRunRequest] = field(default_factory=list)

    def run(self, request: DeepAgentsCandidateRunRequest) -> DeepAgentsCandidateRunResult:
        self.request = request
        self.calls.append(request)
        output_files = dict(self.custom_output_files) if self.custom_output_files is not None else {
            "candidate.py": self.candidate_source,
            "candidate_metadata.json": (
                json.dumps(self.candidate_metadata, indent=2, sort_keys=True) + "\n"
            ),
            "notes.md": "fake Deep Agents implementation\n",
        }
        return DeepAgentsCandidateRunResult(
            output_files=output_files,
            session_events=self.session_events,
            graph_id="discovery_deep_agents_implement_candidate",
            thread_id="thread-regression",
            run_id="run-regression",
            backend_routes_hash="routes-hash",
            permission_profile_hash="permissions-hash",
            response_hash=stable_hash({"outputs": sorted(output_files)}),
            tool_calls=self.tool_calls,
        )


def test_deep_agents_candidate_harness_default_handoff_end_to_end(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    runner = FakeDeepAgentsImplementRunner(
        candidate_source=_candidate_source(metadata),
        candidate_metadata=metadata,
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        deep_agents_runner=runner,
        repo_root=tmp_path,
    )

    assert result.nat_result is None
    assert result.opencode_result.run_record.status == "succeeded"
    assert result.opencode_result.run_record.candidate_harness_runtime == "deep_agents"
    assert result.opencode_result.output_summary is not None
    assert result.candidate_path is not None
    assert result.candidate_path.exists()
    assert result.review_result is not None
    assert result.review_result.review_record.review_status == "accepted"
    assert result.evaluation_result is not None
    assert result.evaluation_result.score.status == "passed"

    metadata_payload = json.loads(
        result.candidate_path.with_name("candidate_metadata.json").read_text()
    )
    provenance = metadata_payload["implementation_provenance"]
    assert provenance["candidate_harness_manifest_path"].startswith("deep_agents/jobs/")
    assert provenance["candidate_harness_run_record_path"].startswith("deep_agents/runs/")
    assert provenance["candidate_workspace_output_summary_path"].startswith("deep_agents/runs/")
    assert provenance["review_status"] == "accepted"

    handoff = json.loads(result.handoff_path.read_text(encoding="utf-8"))
    assert handoff["nat"]["status"] == "skipped"
    assert handoff["candidate_harness"]["runtime"] == "deep_agents"
    assert handoff["candidate_harness"]["virtual_workspace"] is True
    assert handoff["candidate_harness"]["filesystem_tool_access"] == (
        "built_in_filesystem_only"
    )
    assert ".cursor/skills" not in json.dumps(handoff, sort_keys=True)
    assert runner.request is not None
    assert sorted(runner.request.virtual_input_files) == [
        "/task/candidate_metadata_template.json",
        "/task/prompt.md",
        "/task/task_packet.json",
    ]


def test_deep_agents_neural_candidate_reaches_runtime_hot_path_gate(
    tmp_path: Path,
) -> None:
    config = _runtime_hot_path_neural_discovery_config(tmp_path)
    run_dir, bundle = _neural_task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    runner = FakeDeepAgentsImplementRunner(
        candidate_source=_neural_candidate_source(metadata),
        candidate_metadata=metadata,
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="runtime_gpu_hot_path",
        cascade=False,
        deep_agents_runner=runner,
        repo_root=tmp_path,
    )

    assert result.opencode_result.run_record.status == "succeeded"
    assert result.opencode_result.run_record.candidate_harness_runtime == "deep_agents"
    assert result.pre_handoff_validation is not None
    assert result.pre_handoff_validation.status == "passed"
    assert result.review_result is not None
    assert result.review_result.review_record.review_status == "accepted"
    assert result.evaluation_result is not None
    assert result.evaluation_result.score.status == "passed"

    runtime_gate = next(
        gate for gate in result.evaluation_result.score.gates if gate.name == "runtime_gpu_hot_path"
    )
    assert runtime_gate.status == "passed"
    assert runtime_gate.details["action_dim"] == 37
    assert runtime_gate.details["candidate_to_baseline_ratio"] >= 0.0
    assert result.evaluation_result.candidate_record.policy_search_representation == (
        "centralized_mlp"
    )
    assert result.evaluation_result.candidate_record.action_format == "raw_representation"

    serialized = json.dumps(
        {
            "handoff": json.loads(result.handoff_path.read_text(encoding="utf-8")),
            "score": result.evaluation_result.score.model_dump(mode="json"),
        },
        sort_keys=True,
    )
    assert ".cursor/skills" not in serialized
    assert "999991" not in serialized
    assert "999992" not in serialized


def test_deep_agents_candidate_harness_malformed_outputs_are_artifact_blockers(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    runner = FakeDeepAgentsImplementRunner(
        candidate_source=_candidate_source(metadata),
        candidate_metadata=metadata,
        custom_output_files={
            "candidate.py": _candidate_source(metadata),
            "candidate_metadata.json": "{not json",
        },
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        deep_agents_runner=runner,
        repo_root=tmp_path,
    )

    run_record = result.opencode_result.run_record
    assert run_record.status == "rejected"
    assert run_record.failure_category == "static_check_failed"
    assert run_record.contract_diagnostics
    diagnostic = run_record.contract_diagnostics[0]
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert diagnostic.missing_or_invalid_field == "candidate_metadata.json"
    assert diagnostic.owner == "Runtime-neutral candidate harness artifact contract"
    assert result.candidate_path is None
