"""Discovery runner tests."""

from __future__ import annotations

import ast
import hashlib
import json
import threading
import time
from pathlib import Path

import pytest
import yaml

from inventory_lab.discovery.artifacts import ArtifactRef
from inventory_lab.discovery.constants import (
    TS2_PASS_THROUGH_ACTION_SHAPE,
    TS2_PASS_THROUGH_EXPERIMENT,
    TS2_PASS_THROUGH_GATE_KIND,
    TS2_PASS_THROUGH_GATE_NAME,
    TS2_PASS_THROUGH_MANIFEST_PATH,
    TS2_PASS_THROUGH_OUTPUT_DIR,
    TS2_PASS_THROUGH_RESOLUTION_PATH,
    TS2_PASS_THROUGH_RESULT_PATH,
    TS2_PASS_THROUGH_SCENARIO,
    ts2_pass_through_manifest_relative_path,
)
from inventory_lab.discovery.evaluator import DiscoveryEvaluateResult, load_discovery_config
from inventory_lab.discovery.evidence_memory import _CandidateEvidenceItem, _entry_for_item
from inventory_lab.discovery.models import (
    BaselineComparison,
    CandidateBudgets,
    CandidateHashes,
    CandidateImplementationProvenance,
    CandidateLineage,
    CandidateRecord,
    DiscoveryContextPack,
    DiscoveryScore,
    GateResult,
)
from inventory_lab.discovery.runner import (
    CandidateStore,
    DeterministicSearchController,
    DiversitySelector,
    RunnerNode,
    _write_run_summary,
    _write_runner_manifest,
    build_nn_study_progress,
    build_prompt_context,
    run_discovery_runner,
    run_ts2_pass_through,
)
from inventory_lab.discovery.seed_visibility import find_seed_id_leaks
from inventory_lab.discovery.static_scan import scan_candidate_file
from tests.regression.deep_agents_fixtures import MockAgentExecutor


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _run_artifact_path(run_dir: Path, value: str | None) -> Path:
    assert value is not None
    path = Path(value)
    return path if path.is_absolute() else run_dir / path


def _seed_bundle(
    tmp_path: Path,
    *,
    name: str,
    split: str,
    visible: bool,
    seeds: list[int],
    num_envs: int = 1,
    episode_horizon: int = 1,
) -> Path:
    return _write_yaml(
        tmp_path / f"{name}.yaml",
        {
            "name": name,
            "split": split,
            "candidate_visible": visible,
            "common_random_numbers": True,
            "deterministic_stream_replay": True,
            "seed_ids": seeds,
            "num_envs": num_envs,
            "episode_horizon": episode_horizon,
        },
    )


def _discovery_config(
    tmp_path: Path,
    *,
    scenario: str = "baseline_structure",
    experiment: str = "configs/experiments/baseline_experiment.yaml",
    action_shape: str = "(B, 37)",
    device: str = "cpu",
    promotion_seeds: list[int] | None = None,
    automation: dict | None = None,
    include_promotion_gate: bool = False,
    include_ts2_gate: bool = False,
    candidate: dict | None = None,
) -> Path:
    search = _seed_bundle(
        tmp_path,
        name="search_test",
        split="search",
        visible=True,
        seeds=[11],
    )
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
        seeds=promotion_seeds or [999_991, 999_992],
    )
    candidate_config = candidate or {
        "family": "direct_policy",
        "representations": [
            "no_order",
            "base_stock",
            "dynamic_threshold",
            "ss_policy_adapter",
            "action_scale_probe",
        ],
        "policy_search_representations": ["action_scale_probe"],
        "implementation_mechanisms": ["builtin_policy", "action_scale_probe"],
        "action_formats": ["simulator_action", "raw_representation"],
        "action_shape": action_shape,
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy", "candidate_config"],
    }
    raw = {
        "name": f"discovery_{scenario}_runner_test",
        "schema_version": 1,
        "artifact_root": "artifacts/discovery",
        "target": {
            "scenario": scenario,
            "experiment": experiment,
            "primary_metric": "mean_total_cost",
        },
        "candidate": candidate_config,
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
                "budget": {
                    "timeout_sec": 5,
                    "memory_bytes": -1,
                    "device": "cpu",
                },
            },
            {
                "name": "tiny_invariant_rollout",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 60,
                    "memory_bytes": -1,
                    "device": device,
                    "num_envs": 1,
                    "episode_horizon": 1,
                },
            },
        ],
    }
    if include_promotion_gate:
        raw["gates"].append(
            {
                "name": "held_out_promotion",
                "kind": "held_out_promotion",
                "seed_split": "promotion",
                "budget": {
                    "timeout_sec": 120,
                    "memory_bytes": -1,
                    "device": device,
                    "num_envs": 1,
                    "episode_horizon": 1,
                },
            }
        )
    if include_ts2_gate:
        raw["gates"].append(
            {
                "name": TS2_PASS_THROUGH_GATE_NAME,
                "kind": TS2_PASS_THROUGH_GATE_KIND,
                "seed_split": "search",
                "target": {
                    "scenario": TS2_PASS_THROUGH_SCENARIO,
                    "experiment": TS2_PASS_THROUGH_EXPERIMENT,
                    "primary_metric": "mean_total_cost",
                },
                "budget": {
                    "timeout_sec": 120,
                    "memory_bytes": -1,
                    "device": device,
                    "num_envs": 1,
                    "episode_horizon": 1,
                },
            }
        )
    if automation is not None:
        raw["automation"] = automation
    return _write_yaml(tmp_path / f"discovery_{scenario}_runner.yaml", raw)


def _fake_metrics(sequence: int) -> dict[str, float]:
    value = float(sequence)
    return {
        "mean_total_cost": value,
        "std_total_cost": 0.0,
        "fill_rate": 1.0,
        "service_level": 1.0,
        "lost_sales": 0.0,
        "inventory_turns": 1.0,
        "working_capital": value,
        "runtime_sec": 0.0,
        "peak_memory_bytes": 0.0,
        "var_95": value,
        "cvar_95": value,
    }


def _fake_baseline_comparisons(sequence: int) -> list[BaselineComparison]:
    return [
        BaselineComparison(
            baseline_id="fake_ss_baseline",
            delta_mean_total_cost=float(sequence),
            percent_delta_mean_total_cost=0.0,
            common_random_numbers=True,
        )
    ]


def _assert_no_hidden_seed_leaks(payload: object, seeds: list[int] | None = None) -> None:
    hidden_seeds = seeds or [999_991, 999_992]
    assert find_seed_id_leaks(payload, hidden_seeds) == []


def test_candidate_evidence_entry_preserves_redacted_repair_context() -> None:
    repair_context = {
        "schema_version": 1,
        "failure_category": "hidden_cpu_sync",
        "diagnostic_kind": "runtime_ratio",
        "gate_name": "runtime_gpu_hot_path",
        "gate_kind": "runtime_gpu_hot_path",
        "candidate_latency_ms": 25.0,
        "baseline_latency_ms": 5.0,
        "candidate_to_baseline_ratio": 5.0,
        "max_act_time_ratio": 2.0,
        "timing_source": "cuda_event",
        "device": "cuda:0",
        "runtime_sync_policy": "cuda_required",
        "runtime_category": "cuda_runtime_sync_probe",
        "gpu_synchronization_evidence": True,
        "candidate_source_path": ".cursor/skills/gpu-hot-path-review/SKILL.md",
        "owning_contract": "runtime_gpu_hot_path evaluator gate",
        "synchronization_evidence": {"gpu_synchronization_evidence": True},
        "redaction": {
            "hidden_seed_ids_absent": True,
            "hidden_stress_details_absent": True,
            "credentials_absent": True,
            "repo_local_skill_bodies_absent": True,
            "generated_artifact_dumps_absent": True,
        },
    }
    score = DiscoveryScore(
        candidate_id="eval_repair_context",
        status="failed",
        metrics=_fake_metrics(0),
        baseline_comparisons=_fake_baseline_comparisons(0),
        seed_split="search",
        scenario="test_structure_1",
        failure_category="hidden_cpu_sync",
        failure_reason="candidate act() CUDA timing ratio exceeded configured budget",
        runtime_sec=1.0,
        peak_memory_bytes=0,
        gates=[
            GateResult(
                name="runtime_gpu_hot_path",
                runtime_sec=1.0,
                peak_memory_bytes=0,
                status="failed",
                details={
                    "kind": "runtime_gpu_hot_path",
                    "repair_context": repair_context,
                },
            )
        ],
    )
    item = _CandidateEvidenceItem(
        node=_node("repair_context_candidate", 0, "centralized_mlp", 0.0).model_copy(
            update={
                "status": "failed",
                "failure_category": "hidden_cpu_sync",
                "failure_reason": "runtime ratio exceeded",
            }
        ),
        score_payload=score.model_dump(mode="json"),
        record_payload={"family": "direct_policy", "representation": "centralized_mlp"},
        artifact_refs=(
            ArtifactRef(
                artifact_id="score",
                path="evaluations/repair_context_candidate/score.json",
                kind="score",
                hash="score_hash",
                candidate_visible=True,
            ),
            ArtifactRef(
                artifact_id="candidate_record",
                path="evaluations/repair_context_candidate/candidate_record.json",
                kind="candidate_record",
                hash="record_hash",
                candidate_visible=True,
            ),
        ),
        score_hash="score_hash",
        record_hash="record_hash",
        candidate_visible=True,
    )

    entry = _entry_for_item(item, inclusion_reason="recent repair-worthy visible failure")

    summary = entry["repair_context_summary"]
    assert summary["candidate_latency_ms"] == 25.0
    assert summary["baseline_latency_ms"] == 5.0
    assert summary["candidate_to_baseline_ratio"] == 5.0
    assert summary["max_act_time_ratio"] == 2.0
    assert summary["redaction"]["repo_local_skill_bodies_absent"] is True
    assert ".cursor/skills" not in json.dumps(summary, sort_keys=True)


class _FakeEvaluator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(
        self,
        discovery_config_path: Path,
        *,
        candidate: str,
        output: Path,
        gate_name: str | None = None,
    ) -> DiscoveryEvaluateResult:
        del discovery_config_path, gate_name
        output.mkdir(parents=True, exist_ok=True)
        sequence = len(self.calls)
        self.calls.append(candidate)
        metadata = _candidate_metadata(candidate)
        lineage = metadata.get("lineage") if isinstance(metadata.get("lineage"), dict) else {}
        score_path = output / "score.json"
        record_path = output / "candidate_record.json"
        score = DiscoveryScore(
            candidate_id=f"eval_{sequence:04d}",
            status="passed",
            metrics=_fake_metrics(sequence),
            baseline_comparisons=_fake_baseline_comparisons(sequence),
            seed_split="search",
            scenario="baseline_structure",
            runtime_sec=0.0,
            peak_memory_bytes=0,
        )
        record = CandidateRecord(
            candidate_id=score.candidate_id,
            family="direct_policy",
            representation=str(metadata.get("representation", "stub")),
            policy_search_representation=str(
                metadata.get("policy_search_representation", metadata.get("representation", "stub"))
            ),
            action_format=str(metadata.get("action_format", "simulator_action")),
            implementation_mechanism=str(
                metadata.get("implementation_mechanism", "manual_candidate")
            ),
            hypothesis=str(metadata.get("hypothesis", "fake evaluator record")),
            lineage=CandidateLineage(**lineage),
            hashes=CandidateHashes(
                candidate_code=f"code_{sequence}",
                candidate_config=f"config_{sequence}",
                resolved_config=f"resolved_{sequence}",
            ),
            mdp_declaration={},
            allowed_imports=["torch"],
            mutation_scope=["candidate_policy", "candidate_config"],
            budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
            idea_ids=list(metadata.get("idea_ids", [])),
            selector_decision_id=metadata.get("selector_decision_id"),
            combination_plan_id=metadata.get("combination_plan_id"),
            ablation_arm_id=metadata.get("ablation_arm_id"),
            prompt_summary="Scenario baseline_structure; Promotion seed IDs are withheld.",
            artifact_paths={"score": str(score_path), "run_dir": str(output)},
        )
        score_path.write_text(
            json.dumps(score.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )
        record_path.write_text(
            json.dumps(record.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )
        return DiscoveryEvaluateResult(
            score=score,
            candidate_record=record,
            run_dir=output,
            score_path=score_path,
            candidate_record_path=record_path,
        )


def _with_fake_gate_seed_split(
    result: DiscoveryEvaluateResult,
    *,
    gate_name: str | None,
) -> DiscoveryEvaluateResult:
    seed_split = "promotion" if gate_name == "held_out_promotion" else "search"
    if result.score.seed_split == seed_split:
        return result
    score = result.score.model_copy(update={"seed_split": seed_split})
    result.score_path.write_text(
        json.dumps(score.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    return DiscoveryEvaluateResult(
        score=score,
        candidate_record=result.candidate_record,
        run_dir=result.run_dir,
        score_path=result.score_path,
        candidate_record_path=result.candidate_record_path,
    )


class _GateModeAwareFakeEvaluator(_FakeEvaluator):
    def __init__(self) -> None:
        super().__init__()
        self.gate_execution_modes: list[str | None] = []
        self.cascade_values: list[bool | None] = []
        self.gate_names: list[str | None] = []

    def __call__(
        self,
        discovery_config_path: Path,
        *,
        candidate: str,
        output: Path,
        gate_name: str | None = None,
        gate_execution_mode: str | None = None,
        cascade: bool | None = None,
    ) -> DiscoveryEvaluateResult:
        self.gate_execution_modes.append(gate_execution_mode)
        self.cascade_values.append(cascade)
        self.gate_names.append(gate_name)
        result = super().__call__(
            discovery_config_path,
            candidate=candidate,
            output=output,
            gate_name=gate_name,
        )
        return _with_fake_gate_seed_split(result, gate_name=gate_name)


class _ConcurrentFakeEvaluator:
    def __init__(self, *, delay_sec: float = 0.02) -> None:
        self.calls: list[str] = []
        self.delay_sec = delay_sec
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def __call__(
        self,
        discovery_config_path: Path,
        *,
        candidate: str,
        output: Path,
        gate_name: str | None = None,
    ) -> DiscoveryEvaluateResult:
        del discovery_config_path, gate_name
        with self.lock:
            sequence = len(self.calls)
            self.calls.append(candidate)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay_sec)
            output.mkdir(parents=True, exist_ok=True)
            score_path = output / "score.json"
            record_path = output / "candidate_record.json"
            failed = sequence == 1
            score = DiscoveryScore(
                candidate_id=f"eval_{sequence:04d}",
                status="failed" if failed else "passed",
                metrics=_fake_metrics(sequence),
                baseline_comparisons=_fake_baseline_comparisons(sequence),
                seed_split="search",
                scenario="baseline_structure",
                failure_category="timeout" if failed else None,
                failure_reason="fake timeout" if failed else None,
                runtime_sec=float(sequence + 1),
                peak_memory_bytes=(sequence + 1) * 1024,
            )
            record = CandidateRecord(
                candidate_id=score.candidate_id,
                family="direct_policy",
                representation="stub",
                policy_search_representation="stub",
                hypothesis="concurrent fake evaluator record",
                hashes=CandidateHashes(
                    candidate_code=f"code_{sequence}",
                    candidate_config=f"config_{sequence}",
                    resolved_config=f"resolved_{sequence}",
                ),
                mdp_declaration={},
                allowed_imports=["torch"],
                mutation_scope=["candidate_policy", "candidate_config"],
                budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cuda:0"),
                expected_device="cuda:0",
                prompt_summary="Scenario baseline_structure; Promotion seed IDs are withheld.",
                artifact_paths={"score": str(score_path), "run_dir": str(output)},
            )
            score_path.write_text(
                json.dumps(score.model_dump(mode="json"), sort_keys=True),
                encoding="utf-8",
            )
            record_path.write_text(
                json.dumps(record.model_dump(mode="json"), sort_keys=True),
                encoding="utf-8",
            )
            return DiscoveryEvaluateResult(
                score=score,
                candidate_record=record,
                run_dir=output,
                score_path=score_path,
                candidate_record_path=record_path,
            )
        finally:
            with self.lock:
                self.active -= 1


class _ExceptionThenPassEvaluator(_FakeEvaluator):
    def __init__(self, *, fail_call_indices: set[int]) -> None:
        super().__init__()
        self.fail_call_indices = fail_call_indices

    def __call__(
        self,
        discovery_config_path: Path,
        *,
        candidate: str,
        output: Path,
        gate_name: str | None = None,
    ) -> DiscoveryEvaluateResult:
        call_index = len(self.calls)
        if call_index in self.fail_call_indices:
            del discovery_config_path, output, gate_name
            self.calls.append(candidate)
            raise RuntimeError("synthetic evaluator exception for seed 999991")
        return super().__call__(
            discovery_config_path,
            candidate=candidate,
            output=output,
            gate_name=gate_name,
        )


def test_runner_generates_100_stub_candidates_and_resumes(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    evaluator = _FakeEvaluator()
    run_dir = tmp_path / "runner"

    result = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=100,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert len([node for node in result.nodes if node.evaluated]) == 100
    assert len(evaluator.calls) == 100
    assert result.store_path.exists()
    assert result.summary_path.exists()
    assert result.search_controller_path.exists()
    assert result.idea_paths
    assert result.selector_decision_path is not None
    assert result.selector_decision_path.exists()
    assert result.combination_plan_path is not None
    assert result.combination_plan_path.exists()
    assert result.task_packet_path is not None
    assert result.task_packet_path.exists()
    assert result.prompt_path is not None
    assert result.prompt_path.exists()
    assert result.prompt_metadata_path is not None
    assert result.prompt_metadata_path.exists()
    assert result.candidate_evidence_pack_path is not None
    assert result.candidate_evidence_pack_path.exists()
    assert result.context_pack_path is not None
    assert result.context_pack_path.exists()
    assert result.context_pack_hash is not None
    assert result.analysis_summary_path is not None
    assert result.analysis_summary_path.exists()
    assert result.solution_database_path is not None
    assert result.solution_database_path.exists()
    assert result.solution_database_index_path is not None
    assert result.solution_database_index_path.exists()
    assert result.manifest_path is not None
    assert result.manifest_path.exists()
    assert result.gate_catalog_path is not None
    assert result.gate_catalog_path.exists()

    mutation_kinds = {node.mutation_kind for node in result.nodes}
    assert {"param_mutation", "template_mutation", "config_search", "repair", "llm_edit"} <= (
        mutation_kinds
    )
    generated = [node for node in result.nodes if node.source_kind in {"template", "mutation"}]
    assert generated
    assert {node.policy_search_representation for node in generated} == {"action_scale_probe"}
    assert {node.implementation_mechanism for node in generated} == {"action_scale_probe"}
    generated_metadata = _candidate_metadata(generated[0].candidate_ref)
    assert generated_metadata["preflight_budget"]["gate_name"] == "static_scan"
    assert generated_metadata["execution_budget"]["gate_name"] == "tiny_invariant_rollout"
    assert generated_metadata["device"] == generated_metadata["execution_budget"]["device"]
    assert generated_metadata["budgets"] == {
        "timeout_sec": generated_metadata["execution_budget"]["timeout_sec"],
        "memory_bytes": generated_metadata["execution_budget"]["memory_bytes"],
        "device": generated_metadata["execution_budget"]["device"],
    }

    journal_events = [
        json.loads(line)["event_type"]
        for line in result.journal_path.read_text(encoding="utf-8").splitlines()
    ]
    assert journal_events.count("candidate_evaluated") == 100
    _assert_no_hidden_seed_leaks(result.prompt_context)
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["manifest_path"] == str(result.manifest_path)
    assert summary["gate_catalog_path"] == str(result.gate_catalog_path)
    assert summary["search_controller_path"] == str(result.search_controller_path)
    assert summary["search_controller"]["mode"] == "deterministic_search_controller"
    assert summary["planning_artifacts"]["selected_idea_ids"]
    assert summary["planning_artifacts"]["selector_decision_path"] == str(
        result.selector_decision_path
    )
    assert summary["planning_artifacts"]["candidate_evidence_pack_path"] == str(
        result.candidate_evidence_pack_path
    )
    assert (
        summary["planning_artifacts"]["candidate_evidence_pack_artifact_id"]
        == "candidate_evidence/candidate_evidence_pack.json"
    )
    assert (
        summary["planning_artifacts"]["candidate_evidence_budget_report"][
            "candidate_evidence_pack"
        ]["raw_source_count"]
        == 100
    )
    assert summary["planning_artifacts"]["context_pack_path"] == str(result.context_pack_path)
    assert summary["planning_artifacts"]["context_pack_hash"] == result.context_pack_hash
    context_pack = DiscoveryContextPack.model_validate(
        json.loads(result.context_pack_path.read_text(encoding="utf-8"))
    )
    assert context_pack.context_pack_hash == result.context_pack_hash
    assert summary["planning_artifacts"]["context_pack_id"] == context_pack.context_pack_id
    assert summary["planning_artifacts"]["context_pack_budget_report"]["context_pack"][
        "included_count"
    ] == len(context_pack.source_artifact_refs)
    assert summary["task_packet_artifacts"]["task_packet_path"] == str(result.task_packet_path)
    assert summary["task_packet_artifacts"]["prompt_path"] == str(result.prompt_path)
    assert summary["analysis_artifacts"]["analysis_summary_path"] == str(
        result.analysis_summary_path
    )
    assert summary["analysis_artifacts"]["solution_database_path"] == str(
        result.solution_database_path
    )
    assert summary["automation_controls"]["autonomous_budgets"]["max_candidates"] == 100
    assert summary["automation_controls"]["stop_conditions"]["max_candidates_reached"] is True
    assert "phase3_artifacts" not in summary
    assert "phase4_artifacts" not in summary
    assert "phase4_controls" not in summary
    assert "phase5_artifacts" not in summary
    assert "phase8_artifacts" not in summary
    assert "phase8_controls" not in summary
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["artifact_type"] == "discovery_runner_manifest"
    assert manifest["seeds"]["promotion"]["seed_ids"] == "<hidden>"
    assert manifest["artifacts"]["run_summary"] == str(result.summary_path)
    assert manifest["prompts_traces_reports"]["prompt_path"] == str(result.prompt_path)
    assert manifest["prompts_traces_reports"]["candidate_evidence_pack_path"] == str(
        result.candidate_evidence_pack_path
    )
    assert manifest["prompts_traces_reports"]["context_pack_path"] == str(result.context_pack_path)
    assert manifest["prompts_traces_reports"]["context_pack_hash"] == result.context_pack_hash
    assert manifest["artifacts"]["candidate_evidence_pack"] == str(
        result.candidate_evidence_pack_path
    )
    assert manifest["artifacts"]["context_pack"] == str(result.context_pack_path)
    assert manifest["governance_contract"]["ts1_first_ranking_target"] is True
    assert all("implementation_mechanism" in item for item in manifest["candidates"])
    _assert_no_hidden_seed_leaks(manifest)

    resumed = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=100,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert len([node for node in resumed.nodes if node.evaluated]) == 100
    assert len(evaluator.calls) == 100


def test_runner_manifest_rejects_legacy_summary_artifact_keys(tmp_path: Path) -> None:
    config_path = _discovery_config(tmp_path)
    discovery_config = load_discovery_config(config_path)
    run_dir = tmp_path / "run"
    manifest_path = run_dir / "manifest.json"
    selector_path = run_dir / "selector_decision.json"
    task_packet_path = run_dir / "task_packet.json"
    analysis_path = run_dir / "analysis_summary.json"

    with pytest.raises(ValueError, match="planning_artifacts"):
        _write_runner_manifest(
            manifest_path=manifest_path,
            discovery_config_path=config_path,
            discovery_config=discovery_config,
            run_dir=run_dir,
            summary_payload={
                "automation_controls": {},
                "runtime_sec": 0.0,
                "throughput": {},
                "phase3_artifacts": {
                    "idea_paths": [str(run_dir / "ideas.json")],
                    "selector_decision_path": str(selector_path),
                    "combination_plan_path": None,
                },
                "phase5_artifacts": {
                    "task_packet_path": str(task_packet_path),
                    "prompt_path": str(run_dir / "prompt.md"),
                    "prompt_metadata_path": str(run_dir / "prompt_metadata.json"),
                },
                "phase4_artifacts": {
                    "analysis_summary_path": str(analysis_path),
                    "analysis_report_paths": [str(run_dir / "report.md")],
                },
            },
            nodes=[],
            selected=[],
            prompt_context={},
            artifact_paths={},
        )


def test_runner_search_controller_stops_on_failure_rate_and_redacts_seeds(
    tmp_path: Path,
) -> None:
    config = _discovery_config(
        tmp_path,
        automation={
            "enabled": True,
            "automation_level": "adaptive",
            "candidate_budget": 10,
            "batch_size": 2,
            "max_failure_rate": 0.0,
        },
    )
    evaluator = _ConcurrentFakeEvaluator(delay_sec=0.0)

    result = run_discovery_runner(
        config,
        output=tmp_path / "failure_rate_runner",
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    evaluated = [node for node in result.nodes if node.evaluated]
    assert len(evaluated) == 2
    assert [node.status for node in evaluated] == ["passed", "failed"]

    controller = json.loads(result.search_controller_path.read_text(encoding="utf-8"))
    assert controller["mode"] == "deterministic_search_controller"
    assert controller["stop_decision"]["reason"] == "max_failure_rate_exceeded"
    assert controller["promotion_blocking"]["automated_promotion_gates_blocked"] is True
    assert controller["candidate_decisions"]
    _assert_no_hidden_seed_leaks(controller)

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert (
        summary["automation_controls"]["stop_conditions"]["controller_stop_reason"]
        == "max_failure_rate_exceeded"
    )


def test_runner_records_evaluation_exceptions_without_aborting(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    evaluator = _ExceptionThenPassEvaluator(fail_call_indices={0})

    result = run_discovery_runner(
        config,
        output=tmp_path / "exception_runner",
        max_candidates=3,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    evaluated = [node for node in result.nodes if node.evaluated]
    assert len(evaluated) == 3
    failures = [node for node in evaluated if node.status == "failed"]
    assert len(failures) == 1
    assert failures[0].failure_category == "runner_evaluation_exception"
    assert "synthetic evaluator exception" in (failures[0].failure_reason or "")
    assert "<hidden_promotion_seed>" in (failures[0].failure_reason or "")
    assert "999991" not in (failures[0].failure_reason or "")

    journal_events = [
        json.loads(line)["event_type"]
        for line in result.journal_path.read_text(encoding="utf-8").splitlines()
    ]
    assert "candidate_evaluation_exception" in journal_events
    assert journal_events.count("candidate_evaluated") == 3


def test_runner_records_explicit_hidden_promotion_gate_requests(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path, include_promotion_gate=True)

    result = run_discovery_runner(
        config,
        output=tmp_path / "explicit_promotion_runner",
        max_candidates=1,
        gate_name="held_out_promotion",
        evaluate_fn=_GateModeAwareFakeEvaluator(),
        agent_executor=MockAgentExecutor(),
    )

    controller = json.loads(result.search_controller_path.read_text(encoding="utf-8"))
    gate_decision = controller["candidate_decisions"][0]["gate_decision"]
    assert gate_decision["requested_gate"] == "held_out_promotion"
    assert gate_decision["gate_execution_mode"] == "cascade"
    assert gate_decision["promotion_gate"] is True
    assert gate_decision["promotion_allowed"] is False
    assert controller["promotion_blocking"]["automated_promotion_gates_blocked"] is True


def test_runner_single_gate_promotion_request_stores_promotion_score(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path, include_promotion_gate=True)
    evaluator = _GateModeAwareFakeEvaluator()

    result = run_discovery_runner(
        config,
        output=tmp_path / "explicit_single_gate_promotion_runner",
        max_candidates=1,
        gate_name="held_out_promotion",
        gate_execution_mode="single_gate",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert evaluator.gate_execution_modes == ["single_gate"]
    assert evaluator.cascade_values == [False]
    candidate = result.nodes[0]
    assert candidate.score_path is not None
    score = json.loads(
        _run_artifact_path(result.run_dir, candidate.score_path).read_text(encoding="utf-8")
    )
    assert score["seed_split"] == "promotion"

    controller = json.loads(result.search_controller_path.read_text(encoding="utf-8"))
    gate_decision = controller["candidate_decisions"][0]["gate_decision"]
    assert gate_decision["gate_execution_mode"] == "single_gate"
    assert controller["gate_execution_mode"] == "single_gate"

    tree_path = tmp_path / "explicit_single_gate_promotion_runner" / "experiment_tree.json"
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    aggregation = [node for node in tree["nodes"] if node["node_type"] == "aggregation"]
    assert aggregation
    assert {node["seed_split"] for node in aggregation} == {"promotion"}
    assert {node["status"] for node in aggregation} == {"passed"}
    assert all("mean_total_cost" in node["metrics"] for node in aggregation)


def test_runner_resumed_promotion_gate_ignores_search_budget_count(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path, include_promotion_gate=True)
    run_dir = tmp_path / "resumed_promotion_runner"
    evaluator = _GateModeAwareFakeEvaluator()

    search = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=3,
        gate_name="tiny_invariant_rollout",
        gate_execution_mode="single_gate",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )
    assert len([node for node in search.nodes if node.evaluated]) == 3

    before_promotion_calls = len(evaluator.calls)
    promoted = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=1,
        gate_name="held_out_promotion",
        gate_execution_mode="single_gate",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert len(evaluator.calls) == before_promotion_calls + 1
    assert evaluator.gate_names[-1] == "held_out_promotion"
    assert evaluator.gate_execution_modes[-1] == "single_gate"
    promotion_nodes = []
    for node in promoted.nodes:
        if node.score_path is None:
            continue
        score = json.loads(
            _run_artifact_path(promoted.run_dir, node.score_path).read_text(encoding="utf-8")
        )
        if score["seed_split"] == "promotion":
            promotion_nodes.append(node)
    assert len(promotion_nodes) == 1


def test_runner_no_resume_promotion_gate_ignores_stale_promotion_score(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path, include_promotion_gate=True)
    run_dir = tmp_path / "clean_promotion_runner"
    evaluator = _GateModeAwareFakeEvaluator()

    search = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=1,
        gate_name="tiny_invariant_rollout",
        gate_execution_mode="single_gate",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )
    assert len(search.nodes) == 1
    search_candidate_ref = search.nodes[0].candidate_ref

    promoted = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=1,
        gate_name="held_out_promotion",
        gate_execution_mode="single_gate",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )
    stale_score_path = _run_artifact_path(promoted.run_dir, promoted.nodes[0].score_path)
    stale_score = json.loads(stale_score_path.read_text(encoding="utf-8"))
    assert stale_score["seed_split"] == "promotion"
    assert stale_score["candidate_id"] == "eval_0001"

    before_clean_calls = len(evaluator.calls)
    clean = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=1,
        gate_name="held_out_promotion",
        gate_execution_mode="single_gate",
        resume=False,
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert len(evaluator.calls) == before_clean_calls + 1
    assert evaluator.calls[-1] == search_candidate_ref
    refreshed_score = json.loads(stale_score_path.read_text(encoding="utf-8"))
    assert refreshed_score["seed_split"] == "promotion"
    assert refreshed_score["candidate_id"] == "eval_0002"
    summary = json.loads(clean.summary_path.read_text(encoding="utf-8"))
    controller = json.loads(clean.search_controller_path.read_text(encoding="utf-8"))
    assert summary["clean_promotion_gate_resume"] is True
    assert (
        summary["search_controller"]["promotion_resume_policy"][
            "ignore_existing_promotion_evidence"
        ]
        is True
    )
    assert controller["promotion_resume_policy"]["ignore_existing_promotion_evidence"] is True


def test_runner_default_gate_execution_mode_remains_cascade(tmp_path: Path) -> None:
    evaluator = _GateModeAwareFakeEvaluator()

    result = run_discovery_runner(
        _discovery_config(tmp_path),
        output=tmp_path / "default_cascade_runner",
        max_candidates=1,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert evaluator.gate_execution_modes == ["cascade"]
    assert evaluator.cascade_values == [None]
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["gate_execution_mode"] == "cascade"


def test_runner_forwards_cascade_override_to_evaluator(tmp_path: Path) -> None:
    class CascadeAwareEvaluator(_FakeEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.cascade_values: list[bool | None] = []

        def __call__(
            self,
            discovery_config_path: Path,
            *,
            candidate: str,
            output: Path,
            gate_name: str | None = None,
            cascade: bool | None = None,
        ) -> DiscoveryEvaluateResult:
            self.cascade_values.append(cascade)
            result = super().__call__(
                discovery_config_path,
                candidate=candidate,
                output=output,
                gate_name=gate_name,
            )
            return _with_fake_gate_seed_split(result, gate_name=gate_name)

    evaluator = CascadeAwareEvaluator()

    result = run_discovery_runner(
        _discovery_config(tmp_path, include_promotion_gate=True),
        output=tmp_path / "single_gate_runner",
        max_candidates=1,
        gate_name="held_out_promotion",
        cascade=False,
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert evaluator.cascade_values == [False]
    assert len(evaluator.calls) == 1
    candidate = result.nodes[0]
    assert candidate.score_path is not None
    score = json.loads(
        _run_artifact_path(result.run_dir, candidate.score_path).read_text(encoding="utf-8")
    )
    assert score["seed_split"] == "promotion"


def test_runner_process_pool_carries_single_gate_mode(tmp_path: Path) -> None:
    run_dir = tmp_path / "process_single_gate_runner"

    result = run_discovery_runner(
        _discovery_config(tmp_path, include_promotion_gate=True, promotion_seeds=[2101]),
        output=run_dir,
        max_candidates=1,
        gate_name="held_out_promotion",
        gate_execution_mode="single_gate",
        max_workers=2,
        agent_executor=MockAgentExecutor(),
    )

    throughput = json.loads(result.throughput_path.read_text(encoding="utf-8"))
    assert throughput["execution"]["executor_type"] == "process"
    assert len(result.nodes) == 1
    assert result.nodes[0].score_path is not None
    score = json.loads(
        _run_artifact_path(result.run_dir, result.nodes[0].score_path).read_text(encoding="utf-8")
    )
    assert score["seed_split"] == "promotion"
    manifest_path = Path(result.nodes[0].run_dir or "") / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["gate"]["execution_mode"] == "single_gate"
    journal_events = [
        json.loads(line) for line in result.journal_path.read_text(encoding="utf-8").splitlines()
    ]
    started = [
        event["payload"]
        for event in journal_events
        if event["event_type"] == "candidate_evaluation_started"
    ]
    assert started and started[0]["gate_execution_mode"] == "single_gate"


def test_runner_uses_configured_automation_policy_budget(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        automation={
            "enabled": True,
            "automation_level": "assisted",
            "candidate_budget": 3,
            "batch_size": 2,
            "planning_interval": 2,
            "max_failure_rate": 0.5,
            "max_repeated_failures": 3,
            "max_no_improvement_batches": 4,
        },
    )
    evaluator = _FakeEvaluator()
    run_dir = tmp_path / "automation_policy_runner"

    result = run_discovery_runner(
        config,
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert len([node for node in result.nodes if node.evaluated]) == 3
    assert len(evaluator.calls) == 3
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["max_candidates"] == 3
    assert summary["automation_policy"]["candidate_budget"] == 3
    assert summary["automation_policy"]["automation_level"] == "assisted"
    assert summary["automation_controls"]["automation_budgets"]["candidate_budget"] == 3
    assert summary["automation_controls"]["automation_budgets"]["batch_size"] == 2
    assert summary["automation_controls"]["stop_conditions"]["max_failure_rate"] == 0.5
    assert summary["automation_controls"]["promotion_permissions"] == {
        "allow_hidden_promotion_gates": False,
        "allow_pr_creation": False,
        "allow_champion_status": False,
        "allow_human_decision_synthesis": False,
    }
    assert "phase4_controls" not in summary
    assert "phase8_controls" not in summary


def test_runner_resume_uses_selector_combination_artifacts_for_new_candidates(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    evaluator = _FakeEvaluator()
    run_dir = tmp_path / "planning_resume_runner"

    first = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=8,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert first.selector_decision_path is not None
    assert first.combination_plan_path is not None

    resumed = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=10,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    new_nodes = [node for node in resumed.nodes if node.sequence >= 8]
    assert len(new_nodes) == 2
    assert all(node.idea_ids for node in new_nodes)
    assert all(node.selector_decision_id is not None for node in new_nodes)
    assert all(node.combination_plan_id is not None for node in new_nodes)
    assert all(node.ablation_arm_id is not None for node in new_nodes)
    assert {node.mutation_kind for node in new_nodes} <= {"ablation", "combination"}

    for node in new_nodes:
        assert node.candidate_record_path is not None
        record = CandidateRecord.model_validate(
            json.loads(
                _run_artifact_path(resumed.run_dir, node.candidate_record_path).read_text(
                    encoding="utf-8"
                )
            )
        )
        assert record.idea_ids == node.idea_ids
        assert record.selector_decision_id == node.selector_decision_id
        assert record.combination_plan_id == node.combination_plan_id
        assert record.ablation_arm_id == node.ablation_arm_id
        assert record.lineage.idea_ids == node.idea_ids


def test_runner_local_concurrency_writes_throughput_and_resumes(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    evaluator = _ConcurrentFakeEvaluator()
    run_dir = tmp_path / "concurrent_runner"

    result = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=6,
        gate_name="tiny_invariant_rollout",
        max_workers=3,
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert len([node for node in result.nodes if node.evaluated]) == 6
    assert len(evaluator.calls) == 6
    assert evaluator.max_active > 1
    assert result.throughput_path.exists()

    throughput = json.loads(result.throughput_path.read_text(encoding="utf-8"))
    assert throughput["execution"]["mode"] == "local"
    assert throughput["execution"]["max_workers"] == 3
    assert throughput["execution"]["executor_type"] == "thread"
    assert throughput["evaluated_count"] == 6
    assert throughput["evaluated_this_run"] == 6
    assert throughput["passed_count"] == 5
    assert throughput["failed_count"] == 1
    assert throughput["valid_rate"] == pytest.approx(5 / 6)
    assert throughput["timeout_rate"] == pytest.approx(1 / 6)
    assert throughput["failure_categories"] == {"timeout": 1}
    assert throughput["diversity"]["unique_keys"] >= 1
    assert throughput["candidates_per_hour"] > 0
    assert throughput["gpu_runtime_sec_total"] == pytest.approx(21.0)
    assert throughput["gpu_hours_per_valid_candidate"] == pytest.approx((21.0 / 3600.0) / 5)
    assert throughput["runtime"]["candidate_runtime_sec_total"] == pytest.approx(21.0)
    assert throughput["memory"]["peak_memory_bytes_max"] == 6144
    assert "cuda_available" in throughput["gpu_visibility"]
    assert "device_count" in throughput["gpu_visibility"]

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["throughput_summary_path"] == str(result.throughput_path)
    assert summary["throughput"]["failure_categories"] == {"timeout": 1}

    resumed = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=6,
        gate_name="tiny_invariant_rollout",
        max_workers=3,
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert len([node for node in resumed.nodes if node.evaluated]) == 6
    assert len(evaluator.calls) == 6
    resumed_throughput = json.loads(resumed.throughput_path.read_text(encoding="utf-8"))
    assert resumed_throughput["existing_evaluated"] == 6
    assert resumed_throughput["evaluated_this_run"] == 0


def test_diversity_selector_retains_best_per_representation() -> None:
    nodes = [
        _node("a", 0, "centralized_mlp", 9.0),
        _node("b", 1, "centralized_mlp", 3.0),
        _node("c", 2, "decentralized_mlp", 7.0),
        _node("d", 3, "gnn_policy", 5.0),
        _node("e", 4, "gnn_policy", 11.0),
    ]

    selected = DiversitySelector(retention_limit=3).select(nodes)

    assert {node.diversity_key for node in selected} == {
        "centralized_mlp",
        "decentralized_mlp",
        "gnn_policy",
    }
    assert {node.node_id for node in selected} == {"b", "c", "d"}


def test_runner_ts1_action_scale_probe_template_smoke_rollout(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
    )

    result = run_discovery_runner(
        config,
        output=tmp_path / "ts1_runner",
        max_candidates=5,
        gate_name="tiny_invariant_rollout",
        agent_executor=MockAgentExecutor(),
    )

    template_nodes = [node for node in result.nodes if node.source_kind == "template"]
    assert {node.policy_search_representation for node in template_nodes} == {"action_scale_probe"}
    assert {node.implementation_mechanism for node in template_nodes} == {"action_scale_probe"}
    assert all(node.status == "passed" for node in template_nodes)
    for node in template_nodes:
        assert node.score_path is not None
        score = json.loads(
            _run_artifact_path(result.run_dir, node.score_path).read_text(encoding="utf-8")
        )
        assert score["status"] == "passed"
        assert score["artifacts"]["ts1_readiness"].endswith("ts1_readiness.json")


def test_runner_blocks_non_smoke_ts1_template_generation(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        candidate={
            "family": "direct_policy",
            "representations": ["centralized_mlp", "decentralized_mlp", "gnn_policy"],
            "policy_search_representations": [
                "centralized_mlp",
                "decentralized_mlp",
                "gnn_policy",
            ],
            "implementation_mechanisms": ["trainable_module"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config"],
        },
    )

    with pytest.raises(ValueError, match="cannot generate non-smoke TS1 candidates"):
        run_discovery_runner(
            config,
            output=tmp_path / "non_smoke_ts1_runner",
            max_candidates=5,
            gate_name="tiny_invariant_rollout",
            evaluate_fn=_FakeEvaluator(),
            agent_executor=MockAgentExecutor(),
        )


def test_runner_consumes_multiple_agent_candidate_handoffs_before_templates(
    tmp_path: Path,
) -> None:
    config = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        candidate={
            "family": "direct_policy",
            "representations": ["centralized_mlp"],
            "policy_search_representations": ["centralized_mlp"],
            "implementation_mechanisms": ["agent_candidate"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config"],
        },
    )
    run_dir = tmp_path / "agent_handoff_runner"
    candidate_paths = [
        _write_agent_candidate_handoff_source(run_dir, f"agent_candidate_{index}")
        for index in range(2)
    ]
    evaluator = _FakeEvaluator()

    result = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=2,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert evaluator.calls == [str(path) for path in candidate_paths]
    assert [node.source_kind for node in result.nodes] == ["agent_candidate", "agent_candidate"]
    assert [node.candidate_ref for node in result.nodes] == [str(path) for path in candidate_paths]
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["nn_study_progress"]["completed_count"] == 0
    assert set(summary["nn_study_progress"]["non_counting_node_ids"]) == {
        node.node_id for node in result.nodes
    }


def test_runner_schedules_trainable_checkpoint_workflow_handoff(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        candidate={
            "family": "direct_policy",
            "representations": ["centralized_mlp"],
            "policy_search_representations": ["centralized_mlp"],
            "implementation_mechanisms": ["trainable_module"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config", "training_config"],
        },
    )
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["trainable"] = {
        "enabled": True,
        "default_stage": "ts1_ranking_training",
        "stages": {
            "ts1_ranking_training": {
                "evidence_tier": "ranking",
                "purpose": "TS1 ranking test stage.",
                "gate_name": "tiny_invariant_rollout",
                "ranking_eligible": True,
                "candidate_context_role": "ts1_ranking_training_evidence",
                "min_total_steps": 1,
                "checkpoint_selection_metric": "latest_env_steps",
            }
        },
    }
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    run_dir = tmp_path / "trainable_handoff_runner"
    workflow_dir = run_dir / "trainable_checkpoints" / "node_trainable"
    candidate_dir = run_dir / "candidates" / "node_trainable"
    workflow_dir.mkdir(parents=True)
    candidate_dir.mkdir(parents=True)
    trainable_config = workflow_dir / "trainable_discovery_config.yaml"
    trainable_config.write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
    candidate_path = candidate_dir / "candidate.py"
    candidate_path.write_text(
        "\n".join(
            [
                "CANDIDATE_METADATA = {",
                "  'family': 'trainable_policy',",
                "  'representation': 'centralized_mlp',",
                "  'policy_search_representation': 'centralized_mlp',",
                "  'implementation_mechanism': 'trainable_module',",
                "  'action_format': 'raw_representation',",
                "  'training_evidence_tier': 'ts1_ranking_training',",
                "  'model_class': 'inventory_lab.policies.mlp_policy.MLPPolicy',",
                "  'hypothesis': 'artifact-backed trainable handoff',",
                "  'lineage': {'parent_ids': []},",
                "}",
            ]
        ),
        encoding="utf-8",
    )
    workflow_path = workflow_dir / "workflow.json"
    workflow_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workflow": "trainable_checkpoint",
                "stage": "trainable.ts1_ranking_training",
                "ranking_eligible": True,
                "candidate_node_id": "node_trainable",
                "candidate_path": str(candidate_path),
                "checkpoint_candidate_path": None,
                "trainable_discovery_config_path": str(trainable_config),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    evaluator = _FakeEvaluator()

    result = run_discovery_runner(
        config,
        output=run_dir,
        max_candidates=1,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=evaluator,
        agent_executor=MockAgentExecutor(),
    )

    assert evaluator.calls == [str(candidate_path)]
    node = result.nodes[0]
    assert node.node_id == "node_trainable"
    assert node.source_kind == "trainable"
    assert node.discovery_config_path == str(trainable_config)
    assert node.policy_search_representation == "centralized_mlp"


def test_nn_study_progress_counts_only_completed_neural_artifacts(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        candidate={
            "family": "trainable_policy",
            "representations": [
                "centralized_mlp",
                "decentralized_mlp",
                "gnn_policy",
                "action_scale_probe",
            ],
            "policy_search_representations": [
                "centralized_mlp",
                "decentralized_mlp",
                "gnn_policy",
                "action_scale_probe",
            ],
            "implementation_mechanisms": [
                "builtin_policy",
                "agent_candidate",
                "trainable_module",
                "trained_checkpoint",
                "action_scale_probe",
            ],
            "action_formats": ["simulator_action", "raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config", "training_config"],
        },
    )
    discovery_config = load_discovery_config(config)
    run_dir = tmp_path / "nn_progress"
    completed = [
        _write_progress_node(
            run_dir,
            sequence=idx,
            representation="centralized_mlp",
            source_kind="trainable",
            implementation_mechanism="trainable_module",
            status="passed",
        )
        for idx in range(5)
    ] + [
        _write_progress_node(
            run_dir,
            sequence=idx,
            representation="centralized_mlp",
            source_kind="agent_candidate",
            implementation_mechanism="agent_candidate",
            status="passed",
        )
        for idx in range(5, 10)
    ]
    smoke = _write_progress_node(
        run_dir,
        sequence=10,
        representation="action_scale_probe",
        source_kind="template",
        implementation_mechanism="action_scale_probe",
        status="passed",
    )
    builtin = _write_progress_node(
        run_dir,
        sequence=11,
        representation="no_order",
        source_kind="builtin",
        implementation_mechanism="builtin_policy",
        status="passed",
    )
    failed_training = _write_progress_node(
        run_dir,
        sequence=12,
        representation="centralized_mlp",
        source_kind="trainable",
        implementation_mechanism="trainable_module",
        status="failed",
        failure_category="nan_or_inf",
        include_training_failure=True,
    )

    progress = build_nn_study_progress(
        discovery_config,
        [*completed, smoke, builtin, failed_training],
        run_dir=run_dir,
    )

    assert progress.target_nn_candidates == 10
    assert progress.completed_count == 10
    assert progress.remaining_count == 0
    assert progress.target_satisfied is True
    assert progress.completed_node_ids == [node.node_id for node in completed]
    assert progress.attempted_count == 11
    assert progress.failed_attempt_count == 1
    assert progress.attempted_failed_node_ids == [failed_training.node_id]

    completed_evidence = [item for item in progress.candidates if item.count_status == "completed"]
    assert len(completed_evidence) == 10
    assert all(item.has_configured_baseline_comparison for item in completed_evidence)
    assert all(item.has_trivial_policy_comparison for item in completed_evidence)
    assert all(
        item.checkpoint_hash
        for item in completed_evidence
        if item.implementation_mechanism == "trainable_module"
    )
    assert all(item.terminal_ts1_outcome for item in completed_evidence)

    by_id = {item.node_id: item for item in progress.candidates}
    assert by_id[smoke.node_id].count_status == "non_counting"
    assert by_id[smoke.node_id].reason == "smoke_builtin_or_runner_generated_candidate"
    assert by_id[builtin.node_id].count_status == "non_counting"
    assert by_id[failed_training.node_id].count_status == "attempted_failed"
    assert by_id[failed_training.node_id].attempted_candidate is True
    assert by_id[failed_training.node_id].failure_category == "nan_or_inf"
    assert "training_failure" in by_id[failed_training.node_id].training_artifact_paths


def test_nn_study_progress_requires_agent_candidate_harness_provenance(
    tmp_path: Path,
) -> None:
    config = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        candidate={
            "family": "direct_policy",
            "representations": ["centralized_mlp"],
            "policy_search_representations": ["centralized_mlp"],
            "implementation_mechanisms": ["agent_candidate"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy"],
        },
    )
    discovery_config = load_discovery_config(config)
    run_dir = tmp_path / "agent_candidate_progress"
    node = _write_progress_node(
        run_dir,
        sequence=0,
        representation="centralized_mlp",
        source_kind="agent_candidate",
        implementation_mechanism="agent_candidate",
        status="passed",
    )
    record_path = Path(node.candidate_record_path or "")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["implementation_provenance"] = None
    record_path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")

    progress = build_nn_study_progress(discovery_config, [node], run_dir=run_dir)

    candidate = progress.candidates[0]
    assert candidate.count_status == "non_counting"
    assert candidate.reason == "agent_candidate_missing_accepted_implementation_provenance"
    assert candidate.diagnostics
    assert candidate.diagnostics[0].classification_impact == "blocked_artifact_contract"


def test_search_controller_stops_from_persisted_nn_target_artifacts(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        candidate={
            "family": "trainable_policy",
            "representations": ["centralized_mlp"],
            "policy_search_representations": ["centralized_mlp"],
            "implementation_mechanisms": ["trainable_module", "trained_checkpoint"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config", "training_config"],
        },
    )
    discovery_config = load_discovery_config(config)
    run_dir = tmp_path / "nn_target_stop"
    store = CandidateStore(run_dir, resume=False)
    for idx in range(10):
        store.upsert(
            _write_progress_node(
                run_dir,
                sequence=idx,
                representation="centralized_mlp",
                source_kind="trainable",
                implementation_mechanism="trainable_module",
                status="passed",
            )
        )
    controller = DeterministicSearchController(
        discovery_config=discovery_config,
        automation_policy=discovery_config.automation,
        gate_name=None,
        gate_execution_mode="cascade",
        started_at=time.perf_counter(),
    )

    decision = controller.stop_decision(store)

    assert decision.should_stop is True
    assert decision.reason == "target_nn_candidates_satisfied"
    assert decision.completed_nn_candidates == 10
    assert decision.target_nn_candidates_satisfied is True
    assert decision.budget_remaining > 0


def test_search_controller_reserves_in_flight_nn_target_slot(tmp_path: Path) -> None:
    config = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        candidate={
            "family": "trainable_policy",
            "representations": ["centralized_mlp"],
            "policy_search_representations": ["centralized_mlp"],
            "implementation_mechanisms": ["trainable_module", "trained_checkpoint"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config", "training_config"],
        },
    )
    discovery_config = load_discovery_config(config)
    run_dir = tmp_path / "nn_target_scheduled"
    store = CandidateStore(run_dir, resume=False)
    for idx in range(9):
        store.upsert(
            _write_progress_node(
                run_dir,
                sequence=idx,
                representation="centralized_mlp",
                source_kind="trainable",
                implementation_mechanism="trainable_module",
                status="passed",
            )
        )
    controller = DeterministicSearchController(
        discovery_config=discovery_config,
        automation_policy=discovery_config.automation,
        gate_name=None,
        gate_execution_mode="cascade",
        started_at=time.perf_counter(),
    )

    decision = controller.stop_decision(store, scheduled_count=1)

    assert decision.should_stop is True
    assert decision.reason == "target_nn_candidates_scheduled"
    assert decision.completed_nn_candidates == 9
    assert decision.remaining_nn_candidates == 1
    assert decision.target_nn_candidates_satisfied is False


def test_prompt_context_seed_audit_ignores_metric_digit_substrings(tmp_path: Path) -> None:
    config = load_discovery_config(_discovery_config(tmp_path, promotion_seeds=[2101]))
    selected = _node("metric_substring", 0, "centralized_mlp", 12101.5)

    prompt_context = build_prompt_context(config, [selected], [selected])

    assert prompt_context["selected_candidates"][0]["primary_metric"] == 12101.5


def test_prompt_context_seed_audit_rejects_actual_seed_token(tmp_path: Path) -> None:
    config = load_discovery_config(_discovery_config(tmp_path, promotion_seeds=[2101]))
    selected = _node("candidate", 0, "centralized_mlp", 1.0).model_copy(
        update={"parent_ids": ["2101"]}
    )

    with pytest.raises(ValueError, match="promotion seed IDs"):
        build_prompt_context(config, [selected], [selected])


def test_run_summary_write_rejects_hidden_promotion_seed_ids(tmp_path: Path) -> None:
    config = load_discovery_config(_discovery_config(tmp_path, promotion_seeds=[2101]))
    summary_path = tmp_path / "run_summary.json"

    with pytest.raises(ValueError, match=r"run_summary\.json"):
        _write_run_summary(
            summary_path,
            {"schema_version": 1, "prompt_context": {"leaked_seed": 2101}},
            discovery_config=config,
        )

    assert not summary_path.exists()


def test_stub_engine_generates_static_scan_clean_candidates(tmp_path: Path) -> None:
    config_path = _discovery_config(tmp_path)
    config = load_discovery_config(config_path)

    result = run_discovery_runner(
        config_path,
        output=tmp_path / "static_scan_runner",
        max_candidates=8,
        gate_name="tiny_invariant_rollout",
        agent_executor=MockAgentExecutor(),
    )

    for node in result.nodes:
        if node.source_kind not in {"template", "mutation"}:
            continue
        scan = scan_candidate_file(Path(node.candidate_ref), config.candidate)
        assert scan.passed, scan.failure_reason()


def test_ts2_pass_through_runs_selected_candidates_and_persists_manifest(
    tmp_path: Path,
) -> None:
    config_path = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        include_ts2_gate=True,
        candidate={
            "family": "direct_policy",
            "representations": ["centralized_mlp"],
            "policy_search_representations": ["centralized_mlp"],
            "implementation_mechanisms": ["agent_candidate"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy"],
        },
    )
    run_dir = tmp_path / "ts1_run"
    _write_ts1_nn_candidate_artifacts(run_dir, node_id="candidate_a")
    _write_ts1_nn_candidate_artifacts(run_dir, node_id="candidate_b", append=True)
    evaluator = _TS2PassThroughFakeEvaluator()

    manifest = run_ts2_pass_through(
        config_path,
        run_dir=run_dir,
        output=run_dir / TS2_PASS_THROUGH_OUTPUT_DIR,
        evaluate_fn=evaluator,
    )

    assert evaluator.calls == [
        str(run_dir / "candidates" / "candidate_a.py"),
        str(run_dir / "candidates" / "candidate_b.py"),
    ]
    assert evaluator.gate_names == [TS2_PASS_THROUGH_GATE_NAME, TS2_PASS_THROUGH_GATE_NAME]
    assert evaluator.gate_execution_modes == ["single_gate", "single_gate"]
    assert manifest.counts == {
        "total": 2,
        "selected_by_resolver": 2,
        "resolver_excluded": 0,
        "passed": 2,
        "failed": 0,
        "excluded": 0,
    }
    assert manifest.gate_target["scenario"] == TS2_PASS_THROUGH_SCENARIO
    assert manifest.gate_action_shape == TS2_PASS_THROUGH_ACTION_SHAPE
    assert len(manifest.candidate_results) == 2
    result = next(item for item in manifest.candidate_results if item.node_id == "candidate_a")
    assert result.status == "passed"
    assert result.ts2_score_path == f"{TS2_PASS_THROUGH_OUTPUT_DIR}/candidate_a/score.json"
    assert result.ts2_gate_artifact_path == (
        f"{TS2_PASS_THROUGH_OUTPUT_DIR}/candidate_a/gates/{TS2_PASS_THROUGH_GATE_NAME}.json"
    )
    assert (
        run_dir / TS2_PASS_THROUGH_OUTPUT_DIR / "candidate_a" / TS2_PASS_THROUGH_RESULT_PATH
    ).exists()
    manifest_payload = json.loads(
        (run_dir / ts2_pass_through_manifest_relative_path()).read_text(encoding="utf-8")
    )
    assert manifest_payload["redaction_audit"]["hidden_promotion_seed_ids_visible"] is False
    tree = json.loads((run_dir / "experiment_tree.json").read_text(encoding="utf-8"))
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    ts2_node = nodes["exp_ts2_pass_through_candidate_a"]
    assert ts2_node["status"] == "passed"
    assert ts2_node["gate_name"] == TS2_PASS_THROUGH_GATE_NAME
    assert ts2_node["scenario"] == TS2_PASS_THROUGH_SCENARIO
    assert ts2_node["artifact_paths"]["ts2_pass_through_manifest"].endswith(
        TS2_PASS_THROUGH_MANIFEST_PATH
    )
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["ts2_pass_through"]["counts"]["passed"] == 2
    _assert_no_hidden_seed_leaks(summary)


def test_ts2_pass_through_records_typed_gate_exclusion_without_evaluator(
    tmp_path: Path,
) -> None:
    config_path = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        candidate={
            "family": "direct_policy",
            "representations": ["centralized_mlp"],
            "policy_search_representations": ["centralized_mlp"],
            "implementation_mechanisms": ["agent_candidate"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy"],
        },
    )
    run_dir = tmp_path / "ts1_run"
    _write_ts1_nn_candidate_artifacts(run_dir, node_id="candidate_a")
    evaluator = _TS2PassThroughFakeEvaluator()

    manifest = run_ts2_pass_through(
        config_path,
        run_dir=run_dir,
        output=run_dir / TS2_PASS_THROUGH_OUTPUT_DIR,
        evaluate_fn=evaluator,
    )

    assert evaluator.calls == []
    assert manifest.counts == {
        "total": 1,
        "selected_by_resolver": 1,
        "resolver_excluded": 0,
        "passed": 0,
        "failed": 0,
        "excluded": 1,
    }
    result = manifest.candidate_results[0]
    assert result.status == "excluded"
    assert result.exclusion_reason == "ts2_gate_not_configured"
    assert result.gate_name == TS2_PASS_THROUGH_GATE_NAME
    assert result.gate_kind == "missing"
    assert result.ts2_score_path is None
    result_path = (
        run_dir / TS2_PASS_THROUGH_OUTPUT_DIR / "candidate_a" / TS2_PASS_THROUGH_RESULT_PATH
    )
    result_payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert result_payload["exclusion_reason"] == "ts2_gate_not_configured"
    diagnostic = result_payload["diagnostics"][0]
    assert diagnostic["missing_or_invalid_field"] == f"gates.{TS2_PASS_THROUGH_GATE_NAME}"
    assert diagnostic["producer"] == "configs/discovery/baseline.yaml"
    assert diagnostic["consumer"] == "inventory-lab discover-ts2-pass-through"
    assert diagnostic["owner"] == "TS2 pass-through gate contract"
    assert diagnostic["classification_impact"] == "blocked_artifact_contract"
    assert diagnostic["path_or_command"] == TS2_PASS_THROUGH_GATE_NAME
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["ts2_pass_through"]["counts"]["excluded"] == 1
    _assert_no_hidden_seed_leaks(summary)


def test_ts2_pass_through_rejects_hidden_seed_leaks_before_writing_results(
    tmp_path: Path,
) -> None:
    config_path = _discovery_config(
        tmp_path,
        scenario="test_structure_1",
        experiment="configs/experiments/ts1_experiment.yaml",
        action_shape="(B, 375)",
        promotion_seeds=[2101],
        include_ts2_gate=True,
        candidate={
            "family": "direct_policy",
            "representations": ["centralized_mlp"],
            "policy_search_representations": ["centralized_mlp"],
            "implementation_mechanisms": ["agent_candidate"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 375)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy"],
        },
    )
    run_dir = tmp_path / "ts1_run"
    _write_ts1_nn_candidate_artifacts(run_dir, node_id="candidate_2101")

    with pytest.raises(ValueError, match="ts2_pass_through_resolution"):
        run_ts2_pass_through(
            config_path,
            run_dir=run_dir,
            output=run_dir / TS2_PASS_THROUGH_OUTPUT_DIR,
            evaluate_fn=_TS2PassThroughFakeEvaluator(),
        )

    assert not (run_dir / TS2_PASS_THROUGH_OUTPUT_DIR / TS2_PASS_THROUGH_RESOLUTION_PATH).exists()
    assert not (
        run_dir / TS2_PASS_THROUGH_OUTPUT_DIR / "candidate_2101" / TS2_PASS_THROUGH_RESULT_PATH
    ).exists()


class _TS2PassThroughFakeEvaluator:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.gate_names: list[str | None] = []
        self.gate_execution_modes: list[str | None] = []

    def __call__(
        self,
        discovery_config_path: Path,
        *,
        candidate: str,
        output: Path,
        gate_name: str | None = None,
        gate_execution_mode: str | None = None,
        cascade: bool | None = None,
    ) -> DiscoveryEvaluateResult:
        del discovery_config_path, cascade
        self.calls.append(candidate)
        self.gate_names.append(gate_name)
        self.gate_execution_modes.append(gate_execution_mode)
        output.mkdir(parents=True, exist_ok=True)
        score_path = output / "score.json"
        record_path = output / "candidate_record.json"
        gate_path = output / "gates" / f"{TS2_PASS_THROUGH_GATE_NAME}.json"
        gate_path.parent.mkdir(parents=True, exist_ok=True)
        gate_path.write_text(
            json.dumps(
                {
                    "gate_result_id": "gate_ts2_candidate_a",
                    "gate_name": TS2_PASS_THROUGH_GATE_NAME,
                    "gate_kind": TS2_PASS_THROUGH_GATE_KIND,
                    "pareto_vector": {"mean_total_cost": 8.0},
                    "component_kpis": {},
                    "escalation_decision": None,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        score = DiscoveryScore(
            candidate_id="eval_ts2_candidate_a",
            status="passed",
            metrics={"mean_total_cost": 8.0},
            baseline_comparisons=_fake_baseline_comparisons(0),
            seed_split="search",
            scenario=TS2_PASS_THROUGH_SCENARIO,
            runtime_sec=2.0,
            peak_memory_bytes=256,
            gates=[
                GateResult(
                    name=TS2_PASS_THROUGH_GATE_NAME,
                    runtime_sec=2.0,
                    peak_memory_bytes=256,
                    status="passed",
                    details={"kind": TS2_PASS_THROUGH_GATE_KIND},
                )
            ],
            artifacts={f"evaluation_gate_result_{TS2_PASS_THROUGH_GATE_NAME}": str(gate_path)},
        )
        record = _nn_candidate_record(candidate_id=score.candidate_id)
        score_path.write_text(
            json.dumps(score.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )
        record_path.write_text(
            json.dumps(record.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )
        return DiscoveryEvaluateResult(
            score=score,
            candidate_record=record,
            run_dir=output,
            score_path=score_path,
            candidate_record_path=record_path,
        )


def _write_ts1_nn_candidate_artifacts(
    run_dir: Path,
    *,
    node_id: str,
    append: bool = False,
) -> None:
    candidate_path = run_dir / "candidates" / f"{node_id}.py"
    score_path = run_dir / "evaluations" / node_id / "score.json"
    record_path = run_dir / "evaluations" / node_id / "candidate_record.json"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    score_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text("# artifact-backed NN candidate\n", encoding="utf-8")
    score = DiscoveryScore(
        candidate_id=f"eval_{node_id}",
        status="passed",
        metrics={"mean_total_cost": 9.0},
        baseline_comparisons=[
            *_fake_baseline_comparisons(0),
            BaselineComparison(
                baseline_id="trivial_no_order",
                delta_mean_total_cost=-4.0,
                percent_delta_mean_total_cost=-40.0,
                common_random_numbers=True,
            ),
        ],
        seed_split="search",
        scenario="test_structure_1",
        runtime_sec=1.0,
        peak_memory_bytes=128,
        gates=[
            GateResult(
                name="ts1_search_ranking",
                runtime_sec=1.0,
                peak_memory_bytes=128,
                status="passed",
                details={"kind": "ts1_search_ranking"},
            )
        ],
    )
    record = _nn_candidate_record(
        candidate_id=score.candidate_id,
        implementation_provenance=_write_agent_candidate_harness_fixture(run_dir, node_id),
    )
    score_path.write_text(
        json.dumps(score.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    record_path.write_text(
        json.dumps(record.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    store_path = run_dir / "candidate_store.json"
    existing = (
        json.loads(store_path.read_text(encoding="utf-8")) if append and store_path.exists() else []
    )
    existing.append(
        {
            "schema_version": 1,
            "node_id": node_id,
            "sequence": len(existing),
            "generation": 0,
            "candidate_ref": f"candidates/{node_id}.py",
            "source_kind": "agent_candidate",
            "family": "direct_policy",
            "representation": "centralized_mlp",
            "policy_search_representation": "centralized_mlp",
            "action_format": "raw_representation",
            "implementation_mechanism": "agent_candidate",
            "mutation_kind": "seed",
            "diversity_key": "centralized_mlp",
            "hypothesis": "artifact-backed neural candidate",
            "status": "passed",
            "primary_metric": 9.0,
            "score_path": f"evaluations/{node_id}/score.json",
            "candidate_record_path": f"evaluations/{node_id}/candidate_record.json",
        }
    )
    store_path.write_text(
        json.dumps(existing, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_agent_candidate_handoff_source(run_dir: Path, node_id: str) -> Path:
    candidate_path = run_dir / "candidates" / f"{node_id}.py"
    manifest_path = run_dir / "deep_agents" / "jobs" / f"{node_id}_manifest.json"
    run_record_path = run_dir / "deep_agents" / "runs" / f"{node_id}_run.json"
    output_summary_path = run_dir / "deep_agents" / "runs" / f"{node_id}_outputs.json"
    review_path = run_dir / "reviews" / f"review_{node_id}.json"
    for path in (candidate_path, manifest_path, run_record_path, output_summary_path, review_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    for path in (manifest_path, run_record_path, output_summary_path, review_path):
        path.write_text(
            json.dumps({"schema_version": 1, "artifact_id": path.stem}, sort_keys=True),
            encoding="utf-8",
        )
    output_summary_hash = _sha256_bytes(output_summary_path.read_bytes())
    metadata = {
        "family": "direct_policy",
        "representation": "centralized_mlp",
        "policy_search_representation": "centralized_mlp",
        "implementation_mechanism": "agent_candidate",
        "action_format": "raw_representation",
        "hypothesis": "accepted agent handoff fixture",
        "lineage": {"mutation_kind": "llm_edit"},
        "idea_ids": ["idea_agent_handoff"],
        "implementation_provenance": {
            "task_packet_hash": "task_hash",
            "prompt_hash": "prompt_hash",
            "source_diff_hash": f"diff_hash_{node_id}",
            "output_summary_hash": output_summary_hash,
            "review_status": "accepted",
        },
    }
    candidate_path.write_text(
        f"CANDIDATE_METADATA = {metadata!r}\n",
        encoding="utf-8",
    )
    handoff = {
        "schema_version": 1,
        "implementation_id": f"implement_{node_id}",
        "task_packet_id": f"task_{node_id}",
        "candidate_path": str(candidate_path),
        "candidate_harness": {
            "status": "succeeded",
            "manifest_path": str(manifest_path),
            "run_record_path": str(run_record_path),
            "output_summary_path": str(output_summary_path),
        },
        "review": {
            "status": "accepted",
            "review_path": str(review_path),
        },
    }
    handoff_path = run_dir / "implementation" / f"implement_{node_id}.json"
    handoff_path.parent.mkdir(parents=True, exist_ok=True)
    handoff_path.write_text(json.dumps(handoff, sort_keys=True), encoding="utf-8")
    return candidate_path


def _write_agent_candidate_harness_fixture(
    run_dir: Path,
    node_id: str,
) -> CandidateImplementationProvenance:
    manifest_path = run_dir / "deep_agents" / "jobs" / f"{node_id}_manifest.json"
    run_record_path = run_dir / "deep_agents" / "runs" / f"{node_id}_run.json"
    output_summary_path = run_dir / "deep_agents" / "runs" / f"{node_id}_outputs.json"
    review_path = run_dir / "reviews" / f"review_{node_id}.json"
    for path in (manifest_path, run_record_path, output_summary_path, review_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"schema_version": 1, "artifact_id": path.stem}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return CandidateImplementationProvenance(
        task_packet_hash="task_hash",
        prompt_hash="prompt_hash",
        source_diff_hash="diff_hash",
        output_summary_hash=_sha256_bytes(output_summary_path.read_bytes()),
        review_status="accepted",
        accepted_rejected_reason="review accepted",
        candidate_harness_manifest_path=manifest_path.relative_to(run_dir).as_posix(),
        candidate_harness_run_record_path=run_record_path.relative_to(run_dir).as_posix(),
        candidate_workspace_output_summary_path=(
            output_summary_path.relative_to(run_dir).as_posix()
        ),
        review_record_path=review_path.relative_to(run_dir).as_posix(),
    )


def _nn_candidate_record(
    *,
    candidate_id: str,
    implementation_provenance: CandidateImplementationProvenance | None = None,
) -> CandidateRecord:
    provenance = implementation_provenance or CandidateImplementationProvenance(
        task_packet_hash="task_hash",
        prompt_hash="prompt_hash",
        source_diff_hash="diff_hash",
        output_summary_hash="summary_hash",
        review_status="accepted",
        accepted_rejected_reason="review accepted",
        review_record_path="reviews/review_candidate_a.json",
    )
    return CandidateRecord(
        candidate_id=candidate_id,
        family="direct_policy",
        representation="centralized_mlp",
        policy_search_representation="centralized_mlp",
        action_format="raw_representation",
        implementation_mechanism="agent_candidate",
        hypothesis="artifact-backed neural candidate",
        lineage=CandidateLineage(),
        hashes=CandidateHashes(
            candidate_code="code_hash",
            candidate_config="config_hash",
            resolved_config="resolved_hash",
        ),
        mdp_declaration={},
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
        budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
        implementation_provenance=provenance,
        prompt_summary="Scenario test_structure_1; promotion seed IDs withheld.",
    )


def _write_progress_node(
    run_dir: Path,
    *,
    sequence: int,
    representation: str,
    source_kind: str,
    implementation_mechanism: str,
    status: str,
    failure_category: str | None = None,
    include_training_failure: bool = False,
) -> RunnerNode:
    node_id = f"node_{sequence:02d}_{representation}_{implementation_mechanism}"
    score_dir = run_dir / "scores" / node_id
    record_dir = run_dir / "records" / node_id
    training_dir = run_dir / "training" / node_id
    score_dir.mkdir(parents=True, exist_ok=True)
    record_dir.mkdir(parents=True, exist_ok=True)
    training_dir.mkdir(parents=True, exist_ok=True)
    score_path = score_dir / "score.json"
    record_path = record_dir / "candidate_record.json"

    policy_representation = representation
    action_format = (
        "raw_representation"
        if implementation_mechanism
        in {"agent_candidate", "trainable_module", "trained_checkpoint", "action_scale_probe"}
        else "simulator_action"
    )
    family = (
        "trainable_policy"
        if implementation_mechanism
        in {
            "trainable_module",
            "trained_checkpoint",
        }
        else "direct_policy"
    )
    artifact_paths = {"score": str(score_path), "run_dir": str(score_dir)}
    training_config_snapshot: str | None = None
    training_config_hash: str | None = None
    checkpoint_path: str | None = None
    checkpoint_hash: str | None = None
    training_evidence_tier: str | None = None
    training_ranking_eligible: bool | None = None
    training_budget: dict[str, object] | None = None
    selected_checkpoint_metric: dict[str, object] | None = None
    implementation_provenance: CandidateImplementationProvenance | None = None
    if implementation_mechanism == "agent_candidate":
        harness_dir = run_dir / "deep_agents" / "runs"
        review_dir = run_dir / "reviews"
        harness_dir.mkdir(parents=True, exist_ok=True)
        review_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / "deep_agents" / "jobs" / f"{node_id}_manifest.json"
        run_record_path = harness_dir / f"{node_id}_run.json"
        output_summary_path = harness_dir / f"{node_id}_outputs.json"
        review_path = review_dir / f"review_{node_id}.json"
        for path in (manifest_path, run_record_path, output_summary_path, review_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"schema_version": 1}\n', encoding="utf-8")
        implementation_provenance = CandidateImplementationProvenance(
            task_packet_hash="task_hash",
            prompt_hash="prompt_hash",
            source_diff_hash="diff_hash",
            output_summary_hash=_sha256_bytes(output_summary_path.read_bytes()),
            review_status="accepted",
            accepted_rejected_reason="review accepted",
            candidate_harness_manifest_path=manifest_path.relative_to(run_dir).as_posix(),
            candidate_harness_run_record_path=run_record_path.relative_to(run_dir).as_posix(),
            candidate_workspace_output_summary_path=(
                output_summary_path.relative_to(run_dir).as_posix()
            ),
            review_record_path=review_path.relative_to(run_dir).as_posix(),
        )
    if implementation_mechanism in {"trainable_module", "trained_checkpoint"}:
        snapshot_path = training_dir / "training_config_snapshot.json"
        curve_path = training_dir / "training_curve.json"
        stage_path = training_dir / "training_stage.json"
        snapshot_path.write_text('{"schema_version": 1}\n', encoding="utf-8")
        curve_path.write_text('{"schema_version": 1, "update_metrics": []}\n', encoding="utf-8")
        stage_path.write_text('{"schema_version": 1}\n', encoding="utf-8")
        training_config_snapshot = str(snapshot_path)
        training_config_hash = _sha256_bytes(snapshot_path.read_bytes())
        training_evidence_tier = "ts1_ranking_training"
        training_ranking_eligible = True
        training_budget = {
            "evidence_tier": "ranking",
            "ranking_eligible": True,
            "gate_name": "ts1_search_ranking",
        }
        artifact_paths.update(
            {
                "training_config_snapshot": str(snapshot_path),
                "training_curve": str(curve_path),
                "training_stage": str(stage_path),
            }
        )
        if status == "passed":
            checkpoint = training_dir / "checkpoint_000001.pt"
            checkpoint.write_bytes(f"checkpoint {node_id}".encode())
            checkpoint_path = str(checkpoint)
            checkpoint_hash = _sha256_bytes(checkpoint.read_bytes())
            selected_checkpoint_metric = {
                "name": "latest_env_steps",
                "value": 1,
                "checkpoint_update": 1,
                "checkpoint_env_steps": 1,
            }
            artifact_paths.update(
                {
                    "checkpoint_path": str(checkpoint),
                    "checkpoint_dir": str(training_dir),
                    "evaluation_score_path": str(score_path),
                }
            )
        if include_training_failure:
            failure_path = training_dir / "training_failure.json"
            failure_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "failure_category": failure_category,
                        "failure_reason": "fixture training failure",
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            artifact_paths["training_failure"] = str(failure_path)

    record = CandidateRecord(
        candidate_id=f"candidate_{sequence:02d}",
        family=family,
        representation=representation,
        policy_search_representation=policy_representation,
        action_format=action_format,
        implementation_mechanism=implementation_mechanism,
        hypothesis="artifact-backed progress fixture",
        lineage=CandidateLineage(parent_ids=[], mutation_kind="fixture"),
        hashes=CandidateHashes(
            candidate_code=_sha256_bytes(node_id.encode()),
            candidate_config=_sha256_bytes(f"{node_id}:config".encode()),
            resolved_config=_sha256_bytes(f"{node_id}:resolved".encode()),
        ),
        mdp_declaration={},
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy", "candidate_config", "training_config"],
        budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
        model_class=(
            "inventory_lab.policies.mlp_policy.MLPPolicy" if family == "trainable_policy" else None
        ),
        training_config_snapshot=training_config_snapshot,
        training_config_hash=training_config_hash,
        training_evidence_tier=training_evidence_tier,
        training_ranking_eligible=training_ranking_eligible,
        training_budget=training_budget,
        selected_checkpoint_metric=selected_checkpoint_metric,
        checkpoint_path=checkpoint_path,
        checkpoint_hash=checkpoint_hash,
        evaluation_score_path=str(score_path) if family == "trainable_policy" else None,
        implementation_provenance=implementation_provenance,
        prompt_summary="Fixture candidate; promotion seed IDs are withheld.",
        artifact_paths=artifact_paths,
    )
    score = DiscoveryScore(
        candidate_id=record.candidate_id,
        status=status,  # type: ignore[arg-type]
        metrics=_fake_metrics(sequence) if status == "passed" else {},
        baseline_comparisons=(
            [
                BaselineComparison(
                    baseline_id="ss_baseline_paper",
                    delta_mean_total_cost=0.0,
                    percent_delta_mean_total_cost=0.0,
                    common_random_numbers=True,
                ),
                BaselineComparison(
                    baseline_id="trivial_no_order",
                    delta_mean_total_cost=0.0,
                    percent_delta_mean_total_cost=0.0,
                    common_random_numbers=True,
                ),
            ]
            if status == "passed"
            else []
        ),
        seed_split="search",
        scenario="test_structure_1",
        failure_category=failure_category,  # type: ignore[arg-type]
        failure_reason="fixture training failure" if failure_category else None,
        runtime_sec=1.0,
        peak_memory_bytes=0,
        gates=[
            GateResult(
                name="ts1_search_ranking",
                runtime_sec=1.0,
                peak_memory_bytes=0,
                status=status,  # type: ignore[arg-type]
                details={"kind": "ts1_search_ranking", "seed_split": "search"},
            )
        ],
        artifacts={**artifact_paths, "candidate_record": str(record_path)},
    )
    record_path.write_text(
        json.dumps(record.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    score_path.write_text(
        json.dumps(score.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    return RunnerNode(
        node_id=node_id,
        sequence=sequence,
        generation=0,
        candidate_ref=f"fixture:{node_id}",
        source_kind=source_kind,  # type: ignore[arg-type]
        family=family,
        representation=representation,
        policy_search_representation=policy_representation,
        action_format=action_format,
        implementation_mechanism=implementation_mechanism,
        mutation_kind="fixture",
        diversity_key=representation,
        hypothesis="artifact-backed progress fixture",
        status=status,  # type: ignore[arg-type]
        primary_metric=float(sequence) if status == "passed" else None,
        failure_category=failure_category,
        failure_reason="fixture training failure" if failure_category else None,
        evaluator_candidate_id=record.candidate_id,
        score_path=str(score_path),
        candidate_record_path=str(record_path),
        run_dir=str(score_dir),
        expected_device="cpu",
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _node(node_id: str, sequence: int, representation: str, metric: float) -> RunnerNode:
    return RunnerNode(
        node_id=node_id,
        sequence=sequence,
        generation=0,
        candidate_ref=f"builtin:{node_id}",
        source_kind="builtin",
        family="direct_policy",
        representation=representation,
        policy_search_representation=representation,
        mutation_kind="seed",
        diversity_key=representation,
        hypothesis="selector fixture",
        status="passed",
        primary_metric=metric,
    )


def _candidate_metadata(candidate: str) -> dict:
    path = Path(candidate)
    if not path.exists():
        return {}
    tree = ast.parse(path.read_text(encoding="utf-8"))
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
    return {}
