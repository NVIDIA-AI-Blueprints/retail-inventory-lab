"""Phase 4 NAT/OpenCode implementation handoff tests."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

import inventory_lab.discovery.evaluator as evaluator_module
from inventory_lab.config.discovery import DiscoveryCandidateConfig
from inventory_lab.discovery.artifacts import DiscoveryArtifactStore
from inventory_lab.discovery.ideas import write_idea_records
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
    _idea,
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


def test_fixture_opencode_neural_candidate_reaches_runtime_hot_path_gate(
    tmp_path: Path,
) -> None:
    config = _runtime_hot_path_neural_discovery_config(tmp_path)
    run_dir, bundle = _neural_task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    opencode_runner = FakeOpenCodeRunner(
        candidate_source=_neural_candidate_source(metadata),
        candidate_metadata=metadata,
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="runtime_gpu_hot_path",
        cascade=False,
        nat_executor=FakeNatImplementExecutor(),
        opencode_runner=opencode_runner,
        repo_root=tmp_path,
    )

    assert result.opencode_result.run_record.status == "succeeded"
    assert result.pre_handoff_validation is not None
    assert result.pre_handoff_validation.status == "passed"
    assert result.review_result is not None
    assert result.review_result.review_record.review_status == "accepted"
    assert result.evaluation_result is not None
    assert result.evaluation_result.score.status == "passed"

    task_packet = bundle.task_packet
    hot_path_contract = task_packet.evaluation_plan["runtime_hot_path_contract"]
    assert hot_path_contract["budget_source"] == (
        "validated DiscoveryConfig.runtime_gpu_hot_path.budget"
    )
    assert hot_path_contract["gate_name"] == "runtime_gpu_hot_path"
    assert hot_path_contract["max_act_time_ratio"] == 1000000.0
    assert "ts1_neural_implementation_contract" in task_packet.candidate_api_contract
    assert metadata["policy_search_representation"] == "centralized_mlp"
    assert metadata["implementation_mechanism"] == "opencode_candidate"
    assert metadata["action_format"] == "raw_representation"

    runtime_gate = next(
        gate
        for gate in result.evaluation_result.score.gates
        if gate.name == "runtime_gpu_hot_path"
    )
    assert runtime_gate.status == "passed"
    assert runtime_gate.details["action_dim"] == 37
    assert runtime_gate.details["candidate_to_baseline_ratio"] >= 0.0

    score = result.evaluation_result.score
    assert "runtime_hot_path_gate" in score.artifacts
    timing_path = Path(score.artifacts["runtime_hot_path_gate"])
    timing_payload = json.loads(timing_path.read_text(encoding="utf-8"))
    assert timing_payload["gate"]["status"] == "passed"
    assert timing_payload["gate"]["details"]["kind"] == "runtime_gpu_hot_path"
    assert Path(score.artifacts["evaluation_diagnosis"]).exists()
    assert result.evaluation_result.candidate_record.policy_search_representation == (
        "centralized_mlp"
    )
    assert result.evaluation_result.candidate_record.action_format == "raw_representation"

    serialized = json.dumps(
        {
            "task_packet": task_packet.model_dump(mode="json"),
            "handoff": json.loads(result.handoff_path.read_text(encoding="utf-8")),
            "score": score.model_dump(mode="json"),
            "runtime_gate": timing_payload,
        },
        sort_keys=True,
    )
    assert ".cursor/skills" not in serialized
    assert "999991" not in serialized
    assert "999992" not in serialized


def test_fixture_opencode_runtime_ratio_failure_writes_repair_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _runtime_hot_path_neural_discovery_config(tmp_path, max_act_time_ratio=2.0)
    run_dir, bundle = _neural_task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)

    def fake_measure_act_latency_ms(
        policy,
        observation,
        context,
        artifact_dir,
        *,
        warmup,
        repeats,
        guard_candidate,
    ) -> tuple[float, str]:
        del policy, observation, context, artifact_dir, warmup, repeats
        return (25.0 if guard_candidate else 5.0), "cuda_event"

    def fake_runtime_sync_evidence(*, device, timing_source, gate) -> dict[str, object]:
        return {
            "runtime_sync_policy": gate.budget.runtime_sync_policy,
            "runtime_category": "cuda_runtime_sync_probe",
            "requested_device": str(device),
            "cuda_available": True,
            "cuda_visible": True,
            "gpu_synchronization_evidence": timing_source == "cuda_event",
            "promotion_claim_gpu_evidence": timing_source == "cuda_event",
        }

    monkeypatch.setattr(
        evaluator_module,
        "_measure_act_latency_ms",
        fake_measure_act_latency_ms,
    )
    monkeypatch.setattr(
        evaluator_module,
        "_runtime_sync_evidence",
        fake_runtime_sync_evidence,
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="runtime_gpu_hot_path",
        cascade=False,
        nat_executor=FakeNatImplementExecutor(),
        opencode_runner=FakeOpenCodeRunner(
            candidate_source=_neural_candidate_source(metadata),
            candidate_metadata=metadata,
        ),
        repo_root=tmp_path,
    )

    assert result.opencode_result.run_record.status == "succeeded"
    assert result.pre_handoff_validation is not None
    assert result.pre_handoff_validation.status == "passed"
    assert result.review_result is not None
    assert result.review_result.review_record.review_status == "accepted"
    assert result.evaluation_result is not None
    assert result.evaluation_result.score.status == "failed"
    assert result.evaluation_result.score.failure_category == "hidden_cpu_sync"

    runtime_gate = next(
        gate
        for gate in result.evaluation_result.score.gates
        if gate.name == "runtime_gpu_hot_path"
    )
    repair_context = runtime_gate.details["repair_context"]
    assert repair_context["diagnostic_kind"] == "runtime_ratio"
    assert repair_context["gate_name"] == "runtime_gpu_hot_path"
    assert repair_context["candidate_latency_ms"] == 25.0
    assert repair_context["baseline_latency_ms"] == 5.0
    assert repair_context["candidate_to_baseline_ratio"] == 5.0
    assert repair_context["max_act_time_ratio"] == 2.0
    assert repair_context["timing_source"] == "cuda_event"
    assert repair_context["device"] == "cpu"
    assert repair_context["runtime_sync_policy"] == "cpu_diagnostic"
    assert repair_context["runtime_category"] == "cuda_runtime_sync_probe"
    assert repair_context["gpu_synchronization_evidence"] is True
    assert repair_context["candidate_source_path"]
    assert repair_context["owning_contract"] == "runtime_gpu_hot_path evaluator gate"
    assert repair_context["redaction"]["hidden_seed_ids_absent"] is True
    assert repair_context["redaction"]["hidden_stress_details_absent"] is True
    assert repair_context["redaction"]["credentials_absent"] is True
    assert repair_context["redaction"]["repo_local_skill_bodies_absent"] is True
    assert repair_context["redaction"]["generated_artifact_dumps_absent"] is True

    timing_path = Path(result.evaluation_result.score.artifacts["runtime_hot_path_gate"])
    timing_payload = json.loads(timing_path.read_text(encoding="utf-8"))
    assert timing_payload["gate"]["details"]["repair_context"] == repair_context
    diagnosis_path = Path(result.evaluation_result.score.artifacts["evaluation_diagnosis"])
    diagnosis = json.loads(diagnosis_path.read_text(encoding="utf-8"))
    assert diagnosis["repair_context"] == repair_context
    handoff = json.loads(result.handoff_path.read_text(encoding="utf-8"))
    assert handoff["evaluation"]["status"] == "failed"
    assert handoff["evaluation"]["failure_category"] == "hidden_cpu_sync"

    serialized = json.dumps(
        {"repair_context": repair_context, "diagnosis": diagnosis, "handoff": handoff},
        sort_keys=True,
    )
    assert ".cursor/skills" not in serialized
    assert "999991" not in serialized
    assert "999992" not in serialized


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


def _neural_task_packet_bundle(tmp_path: Path, config: Path):
    run_dir = tmp_path / "implementation_run"
    baseline_path = _write_baseline_pack(run_dir)
    store = DiscoveryArtifactStore(run_dir)
    idea = _idea(
        "idea_centralized_mlp",
        tag="centralized_mlp",
        state_features=["on-hand inventory I[n,k]", "pipeline inventory P[e,k,tau]"],
    )
    write_idea_records(store, [idea], hidden_seed_ids=[999_991])
    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id],
        idea_budget=1,
        candidate_budget=1,
        combine=False,
        baseline_pack=baseline_path,
        nat_executor=MockNatExecutor(),
    )
    assert result.task_packet_bundle is not None
    return run_dir, result.task_packet_bundle


def _runtime_hot_path_neural_discovery_config(
    tmp_path: Path,
    *,
    max_act_time_ratio: float = 1000000.0,
) -> Path:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["candidate"].update(
        {
            "family": "policy_representation",
            "representations": ["centralized_mlp", "decentralized_mlp", "gnn_policy"],
            "policy_search_representations": [
                "centralized_mlp",
                "decentralized_mlp",
                "gnn_policy",
            ],
            "implementation_mechanisms": ["opencode_candidate"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 37)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config"],
        }
    )
    raw["gates"].append(
        {
            "name": "runtime_gpu_hot_path",
            "kind": "runtime_gpu_hot_path",
            "seed_split": "search",
            "budget": {
                "timeout_sec": 20,
                "memory_bytes": -1,
                "device": "cpu",
                "num_envs": 2,
                "episode_horizon": 2,
                "act_timing_warmup": 1,
                "act_timing_repeats": 2,
                "max_act_time_ratio": max_act_time_ratio,
                "runtime_sync_policy": "cpu_diagnostic",
            },
        }
    )
    neural_path = tmp_path / "phase6_neural_runtime_hot_path.yaml"
    neural_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return neural_path


def _candidate_metadata(task_packet: CodingTaskPacket) -> dict[str, Any]:
    metadata = dict(task_packet.candidate_metadata_template)
    metadata.setdefault("hypothesis", _default_candidate_metadata()["hypothesis"])
    return metadata


def _candidate_source(metadata: dict[str, Any]) -> str:
    return f"CANDIDATE_METADATA = {metadata!r}\n\n{_zero_candidate_body()}"


def _neural_candidate_source(metadata: dict[str, Any]) -> str:
    return (
        "import torch\n\n"
        f"CANDIDATE_METADATA = {metadata!r}\n\n"
        "class CandidatePolicy(torch.nn.Module):\n"
        "    family = 'policy_representation'\n\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.encoder = torch.nn.Sequential(\n"
        "            torch.nn.Linear(4, 8),\n"
        "            torch.nn.Tanh(),\n"
        "            torch.nn.Linear(8, 1),\n"
        "        )\n\n"
        "    def reset(self, *, batch_size, device):\n"
        "        del batch_size\n"
        "        self.to(device)\n\n"
        "    def act(self, observation, context):\n"
        "        features = observation[:, :4]\n"
        "        base_score = self.encoder(features)\n"
        "        offsets = torch.arange(\n"
        "            context.action_dim,\n"
        "            dtype=observation.dtype,\n"
        "            device=observation.device,\n"
        "        ).reshape(1, context.action_dim)\n"
        "        return base_score.expand(-1, context.action_dim) + offsets * 0.0\n"
    )
