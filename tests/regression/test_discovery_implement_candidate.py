"""Phase 4 NAT/OpenCode implementation handoff tests."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from inventory_lab.config.discovery import DiscoveryCandidateConfig
from inventory_lab.discovery.artifacts import DiscoveryArtifactStore
from inventory_lab.discovery.implementation import run_discover_implement_candidate
from inventory_lab.discovery.models import CodingTaskPacket, OpenCodeJobManifest
from inventory_lab.discovery.nat_runner import (
    NatWorkflowExecutionResult,
    collect_validated_nat_result,
)
from inventory_lab.discovery.nat_tools import (
    create_nat_trace_record,
    load_nat_workflow_config,
    write_nat_trace_record,
)
from inventory_lab.discovery.opencode_harness import (
    OpenCodeProcessResult,
    OpenCodeProcessRunner,
    opencode_command_template_hash,
)
from inventory_lab.discovery.static_scan import scan_candidate_file
from inventory_lab.run import run_discover_plan_candidates
from tests.regression.test_discovery_evaluator import (
    _default_candidate_metadata,
    _discovery_config,
)
from tests.regression.test_discovery_nat_config import MockNatExecutor
from tests.regression.test_discovery_review import (
    _zero_candidate_body,
)
from tests.regression.test_discovery_task_packets import (
    NOW,
    _write_baseline_pack,
    _write_ideas_and_selector,
)


@dataclass
class FakeNatImplementExecutor:
    """Schema-valid NAT executor fake that only writes an OpenCode manifest."""

    calls: list[dict[str, Any]] = field(default_factory=list)

    def run(
        self,
        workflow_config_path: Path,
        *,
        run_dir: Path,
        input_artifact_ids: list[str],
        output_artifact_ids: list[str],
        proposed_command_or_task: str,
        hidden_seed_ids: list[int] | None = None,
        workflow_input: dict[str, Any] | None = None,
    ) -> NatWorkflowExecutionResult:
        self.calls.append(
            {
                "workflow_config_path": workflow_config_path,
                "input_artifact_ids": list(input_artifact_ids),
                "output_artifact_ids": list(output_artifact_ids),
                "proposed_command_or_task": proposed_command_or_task,
                "workflow_input": dict(workflow_input or {}),
            }
        )
        store = DiscoveryArtifactStore(run_dir)
        config = load_nat_workflow_config(workflow_config_path)
        task_packet = store.read_json(input_artifact_ids[0], CodingTaskPacket)
        manifest_artifact_id = output_artifact_ids[0]
        manifest = OpenCodeJobManifest(
            manifest_id=Path(manifest_artifact_id).stem,
            created_at=NOW,
            task_packet_id=task_packet.task_packet_id,
            prompt_hash=task_packet.prompt_hash,
            input_artifact_hashes=task_packet.input_artifact_hashes,
            coding_agent_profile=task_packet.coding_agent_profile,
            run_dir=str(run_dir),
            workspace_path=str(run_dir / "opencode" / task_packet.task_packet_id),
            timeout_sec=30,
            command_template_hash=opencode_command_template_hash(),
            redaction_status="not_scanned",
            required_outputs={
                "candidate_module": "candidate.py",
                "candidate_metadata": "candidate_metadata.json",
                "run_log": "run/opencode.log",
                "file_hash_manifest": "run/file_hashes.json",
            },
            allowed_output_paths=[
                "candidate.py",
                "candidate_metadata.json",
                "run/opencode.log",
                "run/file_hashes.json",
                "notes.md",
            ],
            output_hashes={},
            validation_intent={"review": "discover-review", "evaluation": "discover-evaluate"},
        )
        store.write_json(
            manifest_artifact_id,
            manifest,
            hidden_seed_ids=hidden_seed_ids or [],
            scan_for_seed_leaks=True,
        )
        trace = create_nat_trace_record(
            config,
            workflow_config_path=workflow_config_path,
            agent_role="candidate_implementation_agent",
            function_name="prepare_opencode_job_manifest",
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            proposed_command_or_task=proposed_command_or_task,
            status="succeeded",
        )
        write_nat_trace_record(
            store,
            config,
            trace,
            hidden_seed_ids=hidden_seed_ids or [],
        )
        return collect_validated_nat_result(
            config,
            workflow_config_path=workflow_config_path,
            run_dir=run_dir,
            output_artifact_ids=output_artifact_ids,
            hidden_seed_ids=hidden_seed_ids or [],
        )


@dataclass
class FakeOpenCodeRunner(OpenCodeProcessRunner):
    """Writes deterministic candidate-local outputs without live model access."""

    candidate_source: str
    candidate_metadata: dict[str, Any]
    write_legacy_workspace_home_state: bool = False
    argv: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: dict[str, str],
        timeout_sec: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> OpenCodeProcessResult:
        del timeout_sec
        self.argv = list(argv)
        self.env = dict(env)
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text('{"event":"done"}\n', encoding="utf-8")
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.write_text("", encoding="utf-8")
        (cwd / "candidate.py").write_text(self.candidate_source, encoding="utf-8")
        (cwd / "candidate_metadata.json").write_text(
            json.dumps(self.candidate_metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (cwd / "notes.md").write_text("fake OpenCode implementation\n", encoding="utf-8")
        if self.write_legacy_workspace_home_state:
            legacy_home_path = cwd / ".opencode-home" / "auth.json"
            legacy_home_path.parent.mkdir(parents=True, exist_ok=True)
            legacy_home_path.write_text("{}\n", encoding="utf-8")
        return OpenCodeProcessResult(exit_code=0, timeout_exceeded=False)


def test_discover_implement_candidate_runs_handoff_end_to_end(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    nat_executor = FakeNatImplementExecutor()
    opencode_runner = FakeOpenCodeRunner(
        candidate_source=_candidate_source(metadata),
        candidate_metadata=metadata,
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        nat_executor=nat_executor,
        opencode_runner=opencode_runner,
        repo_root=tmp_path,
    )

    assert nat_executor.calls[0]["proposed_command_or_task"] == "discover-implement-candidate"
    assert result.opencode_result.run_record.status == "succeeded"
    assert result.review_result is not None
    assert result.review_result.review_record.review_status == "accepted"
    assert result.evaluation_result is not None
    assert result.evaluation_result.score.status == "passed"
    assert result.candidate_path is not None
    assert result.candidate_path.exists()
    assert result.pre_handoff_validation is not None
    assert result.pre_handoff_validation.status == "passed"
    assert result.pre_handoff_validation.runtime_gates_launched is False
    assert result.pre_handoff_validation.ranking_gates_launched is False
    assert result.pre_handoff_validation.ts2_or_promotion_gates_launched is False
    assert (run_dir / result.pre_handoff_validation.report_artifact_id).exists()

    handoff = json.loads(result.handoff_path.read_text(encoding="utf-8"))
    assert handoff["opencode"]["status"] == "succeeded"
    assert handoff["pre_handoff_validation"]["status"] == "passed"
    assert handoff["pre_handoff_validation"]["path"].endswith(
        f"pre_handoff_validation_{bundle.task_packet.task_packet_id}.json"
    )
    assert handoff["pre_handoff_validation"]["runtime_gates_launched"] is False
    assert handoff["review"]["status"] == "accepted"
    assert handoff["evaluation"]["status"] == "passed"
    assert handoff["review"]["command"][1] == "discover-review"
    assert handoff["evaluation"]["command"][1] == "discover-evaluate"


def test_discover_implement_candidate_default_home_survives_workspace_state(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    opencode_runner = FakeOpenCodeRunner(
        candidate_source=_candidate_source(metadata),
        candidate_metadata=metadata,
        write_legacy_workspace_home_state=True,
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        nat_executor=FakeNatImplementExecutor(),
        opencode_runner=opencode_runner,
        repo_root=tmp_path,
    )

    assert result.opencode_result.run_record.status == "succeeded"
    assert Path(opencode_runner.env["HOME"]) == result.run_dir / "opencode_home"
    assert not Path(opencode_runner.env["HOME"]).is_relative_to(
        Path(result.opencode_result.manifest.workspace_path)
    )


def test_discover_implement_candidate_rejects_stale_prompt_before_nat(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    bundle.prompt_path.write_text(
        "# Candidate Implementation\n\n"
        "Implement candidate.py and candidate_metadata.json with CandidatePolicy "
        "and CANDIDATE_METADATA.\n",
        encoding="utf-8",
    )
    nat_executor = FakeNatImplementExecutor()

    with pytest.raises(ValueError, match="OpenCode prompt artifact missing"):
        run_discover_implement_candidate(
            config,
            run_dir=run_dir,
            task_packet=bundle.task_packet.task_packet_id,
            gate_name="tiny_invariant_rollout",
            cascade=False,
            nat_executor=nat_executor,
            opencode_runner=FakeOpenCodeRunner(
                candidate_source=_candidate_source(_candidate_metadata(bundle.task_packet)),
                candidate_metadata=_candidate_metadata(bundle.task_packet),
            ),
            repo_root=tmp_path,
        )

    assert nat_executor.calls == []


def test_discover_implement_candidate_rejects_task_packet_metadata_drift_before_review(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    metadata["idea_ids"] = ["different_idea"]

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        nat_executor=FakeNatImplementExecutor(),
        opencode_runner=FakeOpenCodeRunner(
            candidate_source=_candidate_source(metadata),
            candidate_metadata=metadata,
        ),
        repo_root=tmp_path,
    )

    assert result.opencode_result.run_record.status == "rejected"
    assert result.opencode_result.run_record.failure_category == "semantic_drift"
    assert "idea_ids" in str(result.opencode_result.run_record.failure_reason)
    assert result.review_result is None
    assert result.evaluation_result is None
    handoff = json.loads(result.handoff_path.read_text(encoding="utf-8"))
    assert handoff["opencode"]["status"] == "rejected"
    assert handoff["pre_handoff_validation"]["status"] == "skipped"
    assert handoff["review"]["status"] == "skipped"
    assert handoff["evaluation"]["status"] == "skipped"
    assert handoff["evaluation"]["failure_reason"] == "opencode_harness_not_succeeded"


def test_discover_implement_candidate_skips_review_when_opencode_generates_no_code(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        nat_executor=FakeNatImplementExecutor(),
        opencode_runner=FakeOpenCodeRunner(candidate_source="", candidate_metadata={}),
        repo_root=tmp_path,
    )

    assert result.opencode_result.run_record.status == "rejected"
    assert result.opencode_result.run_record.failure_category == "static_check_failed"
    assert result.candidate_path is None
    assert result.review_result is None
    assert result.evaluation_result is None

    handoff = json.loads(result.handoff_path.read_text(encoding="utf-8"))
    assert handoff["opencode"]["status"] == "rejected"
    assert handoff["pre_handoff_validation"]["status"] == "skipped"
    assert handoff["review"]["status"] == "skipped"
    assert handoff["evaluation"]["status"] == "skipped"
    assert handoff["evaluation"]["failure_reason"] == "opencode_harness_not_succeeded"


def test_static_scan_rejects_neural_module_setup_inside_act(tmp_path: Path) -> None:
    metadata = {
        "family": "policy_representation",
        "representation": "centralized_mlp",
        "policy_search_representation": "centralized_mlp",
        "implementation_mechanism": "opencode_candidate",
        "action_format": "raw_representation",
        "hypothesis": "bad module setup in act",
        "uses_observation": True,
        "action_decoder": "evaluator_owned_nonnegativity_decode",
        "feature_contract": {
            "observation_scope": "global",
            "state_features": ["on-hand inventory I[n,k]"],
            "action_decoder": "evaluator_owned_nonnegativity_decode",
        },
        "mdp_declaration": {
            "state_variables": {"reads": ["on-hand inventory I[n,k]"], "changes": []},
            "decision_variables": {"emits": "(B, 37)", "changes": []},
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
        "budgets": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
    }
    candidate = tmp_path / "candidate.py"
    candidate.write_text(
        "from torch import nn\n\n"
        f"CANDIDATE_METADATA = {metadata!r}\n\n"
        "class CandidatePolicy:\n"
        "    def reset(self, *, batch_size: int, device: str) -> None:\n"
        "        self.batch_size = batch_size\n"
        "        self.device = device\n\n"
        "    def act(self, observation, context):\n"
        "        layer = nn.Linear(\n"
        "            observation.shape[1], context.action_dim, device=observation.device\n"
        "        )\n"
        "        return layer(observation)\n",
        encoding="utf-8",
    )
    candidate_config = DiscoveryCandidateConfig(
        family="policy_representation",
        representations=["centralized_mlp"],
        policy_search_representations=["centralized_mlp"],
        implementation_mechanisms=["opencode_candidate"],
        action_formats=["raw_representation"],
        action_shape="(B, 37)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert not result.passed
    assert "setup outside rollout-facing act" in result.failure_reason()


def _task_packet_bundle(tmp_path: Path, config: Path):
    run_dir = tmp_path / "implementation_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)
    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[ideas[0].idea_id],
        idea_budget=1,
        candidate_budget=1,
        combine=False,
        baseline_pack=baseline_path,
        nat_executor=MockNatExecutor(),
    )
    assert result.task_packet_bundle is not None
    return run_dir, result.task_packet_bundle


def _candidate_metadata(task_packet: CodingTaskPacket) -> dict[str, Any]:
    metadata = dict(task_packet.candidate_metadata_template)
    metadata.setdefault("hypothesis", _default_candidate_metadata()["hypothesis"])
    return metadata


def _candidate_source(metadata: dict[str, Any]) -> str:
    return f"CANDIDATE_METADATA = {metadata!r}\n\n{_zero_candidate_body()}"
