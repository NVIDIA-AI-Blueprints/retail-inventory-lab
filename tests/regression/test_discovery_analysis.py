"""Analysis report, bounded evidence-pack, and solution-memory tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from langchain_core.messages import AIMessage, ToolMessage

from inventory_lab.discovery import deep_agents_runner
from inventory_lab.discovery.agent_runtime import AgentWorkflowExecutionResult
from inventory_lab.discovery.analysis import (
    generate_final_findings_report,
    run_discover_analyze,
    write_agent_analysis_report_artifacts,
)
from inventory_lab.discovery.artifacts import DiscoveryArtifactRefError
from inventory_lab.discovery.constants import (
    REQUIRED_REVIEW_AGENT_PROFILE,
    TS2_PASS_THROUGH_ACTION_SHAPE,
    TS2_PASS_THROUGH_EXPERIMENT,
    TS2_PASS_THROUGH_GATE_KIND,
    TS2_PASS_THROUGH_GATE_NAME,
    TS2_PASS_THROUGH_MANIFEST_PATH,
    TS2_PASS_THROUGH_OUTPUT_DIR,
    TS2_PASS_THROUGH_RESULT_PATH,
    TS2_PASS_THROUGH_SCENARIO,
    ts2_pass_through_manifest_relative_path,
)
from inventory_lab.discovery.deep_agents_runner import (
    DeepAgentsWorkflowExecutionError,
    DeepAgentsWorkflowExecutor,
)
from inventory_lab.discovery.experiment_tree import ExperimentTreeNode, ExperimentTreeStore
from inventory_lab.discovery.models import (
    BaselineComparison,
    CandidateBudgets,
    CandidateHashes,
    CandidateImplementationProvenance,
    CandidateRecord,
    DiscoveryEvidencePack,
    DiscoveryScore,
    EvaluationGateResult,
    GateResult,
    ReviewRecord,
    SolutionDatabaseRecord,
    TS2PassThroughCandidateResult,
    TS2PassThroughManifest,
    TS2PassThroughResolution,
    TS2PassThroughResolvedCandidate,
)
from inventory_lab.discovery.runner import CandidateStore, RunnerNode
from inventory_lab.discovery.solution_db import (
    append_solution_database_records,
    load_solution_database,
    stable_record_hash,
)
from tests.regression.deep_agents_fixtures import (
    MockAgentExecutor,
    _trace_path,
    _write_succeeded_traces,
)

NOW = "2026-05-07T00:00:00+00:00"
HIDDEN_SEEDS = [999_991, 999_992]


def test_discover_analyze_distinguishes_better_score_from_credible_improvement(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_search_win",
        seed_split="search",
        delta_mean_total_cost=-5.0,
        review_status="accepted",
    )

    result = run_discover_analyze(run_dir, agent_executor=MockAgentExecutor())

    assert len(result.candidate_results) == 1
    report = result.candidate_results[0].report
    assert report.candidate_status == "search_win"
    assert report.baseline_comparison["better_than_baseline"] is True
    assert report.baseline_comparison["better_than_trivial_policy"] is True
    assert report.scientific_diagnosis["category"] == "preliminary_better_score"
    assert report.credible_scientific_improvement is False

    records = load_solution_database(run_dir)
    assert len(records) == 1
    assert records[0].candidate_status == "search_win"
    assert records[0].diagnosis_summary["category"] == "preliminary_better_score"
    assert "better_score_without_promotion_evidence" in records[0].interesting_failure_tags
    index = json.loads(result.solution_database.index_path.read_text(encoding="utf-8"))
    latest = index["latest_records"]["candidate_search_win"]
    assert latest["diagnosis_summary"]["category"] == "preliminary_better_score"
    assert latest["repair_recommendation"]["route"] == "add_missing_evidence_before_claim"
    assert result.summary_path.exists()
    assert result.analysis_evidence_pack_path is not None
    assert result.analysis_evidence_pack_hash
    trace_inputs = {
        artifact_id
        for trace in result.agent_result.traces
        for artifact_id in trace.input_artifact_ids
    }
    assert trace_inputs == {"analysis_evidence/analysis_evidence_pack.json"}
    assert all(
        trace.telemetry["analysis_evidence_pack_hash"] == result.analysis_evidence_pack_hash
        for trace in result.agent_result.traces
    )


def test_discover_analyze_records_every_candidate_attempt(tmp_path: Path) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_evaluated",
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )
    _write_candidate_node(
        run_dir,
        "candidate_generated",
        status="generated",
        score_path=None,
        candidate_record_path=None,
    )

    result = run_discover_analyze(run_dir, agent_executor=MockAgentExecutor())

    assert {item.candidate_id for item in result.candidate_results} == {
        "candidate_evaluated",
        "candidate_generated",
    }
    records = load_solution_database(run_dir)
    assert {record.candidate_status for record in records} == {
        "valid_but_worse",
        "generated",
    }
    assert all(record.analysis_report_ids for record in records)


def test_discover_analyze_live_single_report_executor_records_each_candidate(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_one",
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )
    _write_candidate_attempt(
        run_dir,
        "candidate_two",
        seed_split="search",
        delta_mean_total_cost=3.0,
        review_status="accepted",
    )

    result = run_discover_analyze(run_dir, agent_executor=SingleReportAgentExecutor())

    assert {item.candidate_id for item in result.candidate_results} == {
        "candidate_one",
        "candidate_two",
    }
    assert result.summary_path.exists()
    records = load_solution_database(run_dir)
    assert {record.candidate_id for record in records} == {"candidate_one", "candidate_two"}
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["analyzed_candidate_ids"] == ["candidate_one", "candidate_two"]
    assert result.agent_result is not None
    assert {
        "analysis/candidate_one/analysis_report.json",
        "analysis/candidate_two/analysis_report.json",
        "analysis/candidate_one/report.md",
        "analysis/candidate_two/report.md",
        "analysis_summary.json",
        "solution_database.jsonl",
        "solution_database_index.json",
        "agent_trace",
    } <= set(result.agent_result.output_artifact_ids)


def test_discover_analyze_overrides_contradictory_agent_prose_with_score_status(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_worse_than_ss_baseline",
        seed_split="search",
        delta_mean_total_cost=8.0,
        review_status="accepted",
    )

    result = run_discover_analyze(run_dir, agent_executor=SingleReportAgentExecutor())

    report = result.candidate_results[0].report
    assert report.candidate_status == "valid_but_worse"
    assert report.baseline_comparison["better_than_baseline"] is False
    assert report.credible_scientific_improvement is False
    assert report.agent_analysis_notes is not None
    assert "promotion-ready winner" in report.agent_analysis_notes["prose_summary"]


def test_discover_analyze_marks_credible_promotion_candidate_only_with_full_evidence(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_promotion",
        seed_split="promotion",
        delta_mean_total_cost=-6.0,
        review_status="accepted",
    )
    _write_experiment_evidence(run_dir, "candidate_promotion")

    result = run_discover_analyze(
        run_dir,
        candidate_ids=["candidate_promotion"],
        agent_executor=MockAgentExecutor(),
    )

    report = result.candidate_results[0].report
    assert report.candidate_status == "promotion_candidate"
    assert report.credible_scientific_improvement is True
    assert report.scientific_diagnosis["category"] == "credible_scientific_improvement"
    assert report.scientific_diagnosis["baseline_anchor"] == "configured_and_trivial"
    assert report.failure_modes == []


class SingleReportAgentExecutor:
    """Live-style executor that writes only the requested candidate report."""

    def run(
        self,
        workflow_config_path: Path,
        *,
        run_dir: Path,
        input_artifact_ids: list[str],
        output_artifact_ids: list[str],
        proposed_command_or_task: str,
        hidden_seed_ids: list[int] | None = None,
        workflow_input: dict[str, object] | None = None,
    ) -> AgentWorkflowExecutionResult:
        del hidden_seed_ids
        candidate_ids = list((workflow_input or {}).get("candidate_ids", []))
        assert len(candidate_ids) == 1
        candidate_id = str(candidate_ids[0])
        write_agent_analysis_report_artifacts(
            run_dir,
            candidate_id=candidate_id,
            prose_summary=f"Agent prose claims {candidate_id} is a promotion-ready winner.",
            mechanism_interpretation="Agent-authored mechanism interpretation.",
            risk_wording=["search split only"],
            hidden_seed_ids=[],
            analysis_evidence_pack_ref=(workflow_input or {}).get("analysis_evidence_pack_ref"),
        )
        traces = _write_succeeded_traces(
            workflow_config_path,
            run_dir=run_dir,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            proposed_command_or_task=proposed_command_or_task,
            workflow_input=workflow_input or {},
        )
        return AgentWorkflowExecutionResult(
            workflow_config_path=workflow_config_path,
            run_dir=run_dir,
            output_artifact_ids=output_artifact_ids,
            traces=traces,
            trace_path=_trace_path(run_dir, workflow_config_path),
            agent_runtime="deep_agents",
        )


def test_discover_analyze_deep_agents_fixture_writes_reports_solution_memory_and_trace(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_deep_agents",
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )

    result = run_discover_analyze(
        run_dir,
        candidate_ids=["candidate_deep_agents"],
        agent_executor=DeepAgentsAnalysisFixtureExecutor(),
    )

    assert result.agent_result is not None
    assert result.agent_result.agent_runtime == "deep_agents"
    assert len(result.candidate_results) == 1
    report = result.candidate_results[0].report
    assert report.candidate_status == "valid_but_worse"
    assert report.agent_analysis_notes is not None
    assert report.agent_analysis_notes["source"] == "deep_agents_analysis_prose"
    assert result.analysis_evidence_pack_artifact_id in report.input_score_hashes
    assert result.solution_database.index_path.exists()
    trace_inputs = {
        artifact_id
        for trace in result.agent_result.traces
        for artifact_id in trace.input_artifact_ids
    }
    assert trace_inputs == {"analysis_evidence/analysis_evidence_pack.json"}
    assert all(
        trace.telemetry["analysis_evidence_pack_hash"] == result.analysis_evidence_pack_hash
        for trace in result.agent_result.traces
    )


def test_discover_analyze_deep_agents_derives_concrete_outputs_when_tool_omits_ids(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    candidate_id = "candidate_deep_agents"
    _write_candidate_attempt(
        run_dir,
        candidate_id,
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )

    result = run_discover_analyze(
        run_dir,
        candidate_ids=[candidate_id],
        agent_executor=DeepAgentsAnalysisFixtureExecutor(mode="omitted_output_ids"),
    )

    expected_outputs = {
        f"analysis/{candidate_id}/analysis_report.json",
        f"analysis/{candidate_id}/report.md",
        "analysis_summary.json",
        "solution_database.jsonl",
        "solution_database_index.json",
    }
    write_trace = next(
        trace for trace in result.agent_result.traces if trace.tool_name == "write_analysis_report"
    )
    assert expected_outputs <= set(write_trace.output_artifact_ids)
    assert expected_outputs <= set(result.agent_result.output_artifact_ids)


def test_discover_analyze_model_executor_materializes_report_from_model_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _analysis_run(tmp_path)
    candidate_id = "candidate_model_analysis"
    _write_candidate_attempt(
        run_dir,
        candidate_id,
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )
    monkeypatch.setenv("inf_key", "unit-test-inf-key")
    model_text = "Model-authored analysis cites the bounded simulator evidence."
    observed: dict[str, object] = {}

    def _fake_build_deep_agent_graph(**kwargs: object) -> object:
        observed["built"] = True

        class _FakeGraph:
            def invoke(self, payload: dict[str, object]) -> dict[str, object]:
                observed["invoked"] = True
                observed["payload"] = payload
                return {
                    "messages": [{"role": "assistant", "content": model_text}],
                    "thread_id": "analysis-thread",
                    "run_id": "analysis-run",
                }

        return _FakeGraph()

    monkeypatch.setattr(
        deep_agents_runner,
        "build_deep_agent_graph",
        _fake_build_deep_agent_graph,
    )

    result = run_discover_analyze(run_dir, candidate_ids=[candidate_id])

    assert observed["built"] is True
    assert observed["invoked"] is True
    assert result.analysis_report_paths == [
        run_dir / "analysis" / candidate_id / "analysis_report.json"
    ]
    assert (run_dir / "analysis" / candidate_id / "report.md").exists()
    report = result.candidate_results[0].report
    assert report.agent_analysis_notes is not None
    assert report.agent_analysis_notes["prose_summary"] == model_text
    assert [trace.tool_name for trace in result.agent_result.traces] == [
        "create_deep_agent",
        "read_redacted_artifacts",
        "write_analysis_report",
    ]
    assert {trace.telemetry["execution_mode"] for trace in result.agent_result.traces[1:]} == {
        "model_materialized"
    }
    expected_outputs = {
        f"analysis/{candidate_id}/analysis_report.json",
        f"analysis/{candidate_id}/report.md",
        "analysis_summary.json",
        "solution_database.jsonl",
        "solution_database_index.json",
    }
    write_trace = result.agent_result.traces[-1]
    assert expected_outputs <= set(write_trace.output_artifact_ids)


def test_discover_analyze_model_executor_materializes_report_from_tool_call_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _analysis_run(tmp_path)
    candidate_id = "candidate_model_tool_call_analysis"
    _write_candidate_attempt(
        run_dir,
        candidate_id,
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )
    monkeypatch.setenv("inf_key", "unit-test-inf-key")

    def _fake_build_deep_agent_graph(**_kwargs: object) -> object:
        class _FakeGraph:
            def invoke(self, _payload: dict[str, object]) -> dict[str, object]:
                return {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_analysis_report",
                                    "args": {
                                        "analysis_report": {
                                            "candidate_id": candidate_id,
                                            "prose_summary": "Typed tool-call analysis.",
                                            "mechanism_interpretation": (
                                                "Typed tool-call mechanism."
                                            ),
                                            "risk_wording": ["search split only"],
                                        }
                                    },
                                    "id": "analysis-call",
                                }
                            ],
                        )
                    ],
                    "thread_id": "analysis-thread",
                    "run_id": "analysis-run",
                }

        return _FakeGraph()

    monkeypatch.setattr(
        deep_agents_runner,
        "build_deep_agent_graph",
        _fake_build_deep_agent_graph,
    )

    result = run_discover_analyze(run_dir, candidate_ids=[candidate_id])

    report = result.candidate_results[0].report
    assert report.agent_analysis_notes is not None
    assert report.agent_analysis_notes["prose_summary"] == "Typed tool-call analysis."
    assert report.agent_analysis_notes["mechanism_interpretation"] == ("Typed tool-call mechanism.")
    assert report.agent_analysis_notes["risk_wording"] == ["search split only"]
    assert [trace.tool_name for trace in result.agent_result.traces] == [
        "create_deep_agent",
        "read_redacted_artifacts",
        "write_analysis_report",
    ]


def test_discover_analyze_model_executor_materializes_report_from_analysis_task_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _analysis_run(tmp_path)
    candidate_id = "candidate_model_task_analysis"
    _write_candidate_attempt(
        run_dir,
        candidate_id,
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )
    monkeypatch.setenv("inf_key", "unit-test-inf-key")
    task_text = "Subagent-authored analysis from bounded redacted evidence."

    def _fake_build_deep_agent_graph(**_kwargs: object) -> object:
        class _FakeGraph:
            def invoke(self, _payload: dict[str, object]) -> dict[str, object]:
                return {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "task",
                                    "args": {
                                        "subagent_type": "analysis_agent",
                                        "description": "Draft the analysis report.",
                                    },
                                    "id": "analysis-task",
                                }
                            ],
                        ),
                        ToolMessage(content=task_text, tool_call_id="analysis-task"),
                        AIMessage(content=""),
                    ],
                    "thread_id": "analysis-thread",
                    "run_id": "analysis-run",
                }

        return _FakeGraph()

    monkeypatch.setattr(
        deep_agents_runner,
        "build_deep_agent_graph",
        _fake_build_deep_agent_graph,
    )

    result = run_discover_analyze(run_dir, candidate_ids=[candidate_id])

    report = result.candidate_results[0].report
    assert report.agent_analysis_notes is not None
    assert report.agent_analysis_notes["prose_summary"] == task_text
    assert report.agent_analysis_notes["mechanism_interpretation"] == task_text
    assert [trace.tool_name for trace in result.agent_result.traces] == [
        "create_deep_agent",
        "read_redacted_artifacts",
        "write_analysis_report",
    ]


def test_discover_analyze_ignores_non_analysis_task_tool_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _analysis_run(tmp_path)
    candidate_id = "candidate_model_non_analysis_tool_text"
    _write_candidate_attempt(
        run_dir,
        candidate_id,
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )
    monkeypatch.setenv("inf_key", "unit-test-inf-key")

    def _fake_build_deep_agent_graph(**_kwargs: object) -> object:
        class _FakeGraph:
            def invoke(self, _payload: dict[str, object]) -> dict[str, object]:
                return {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "read_redacted_artifacts",
                                    "args": {
                                        "input_artifacts": [],
                                        "output_artifact_ids": ["redacted_artifact_summary"],
                                        "hidden_seed_ids_redacted": True,
                                    },
                                    "id": "read-call",
                                }
                            ],
                        ),
                        ToolMessage(content="artifact summary", tool_call_id="read-call"),
                    ],
                    "thread_id": "analysis-thread",
                    "run_id": "analysis-run",
                }

        return _FakeGraph()

    monkeypatch.setattr(
        deep_agents_runner,
        "build_deep_agent_graph",
        _fake_build_deep_agent_graph,
    )

    with pytest.raises(DeepAgentsWorkflowExecutionError, match="no model prose"):
        run_discover_analyze(run_dir, candidate_ids=[candidate_id])


def test_discover_analyze_model_tool_call_candidate_mismatch_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _analysis_run(tmp_path)
    candidate_id = "candidate_model_tool_call_mismatch"
    _write_candidate_attempt(
        run_dir,
        candidate_id,
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )
    monkeypatch.setenv("inf_key", "unit-test-inf-key")

    def _fake_build_deep_agent_graph(**_kwargs: object) -> object:
        class _FakeGraph:
            def invoke(self, _payload: dict[str, object]) -> dict[str, object]:
                return {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_analysis_report",
                                    "args": {
                                        "analysis_report": {
                                            "candidate_id": "other_candidate",
                                            "prose_summary": "Typed tool-call analysis.",
                                            "mechanism_interpretation": (
                                                "Typed tool-call mechanism."
                                            ),
                                            "risk_wording": [],
                                        }
                                    },
                                    "id": "analysis-call",
                                }
                            ],
                        )
                    ],
                    "thread_id": "analysis-thread",
                    "run_id": "analysis-run",
                }

        return _FakeGraph()

    monkeypatch.setattr(
        deep_agents_runner,
        "build_deep_agent_graph",
        _fake_build_deep_agent_graph,
    )

    with pytest.raises(DeepAgentsWorkflowExecutionError, match="different candidate"):
        run_discover_analyze(run_dir, candidate_ids=[candidate_id])


def test_deep_agents_analysis_fixture_matches_agent_fixture_contract(
    tmp_path: Path,
) -> None:
    agent_base = tmp_path / "agent"
    deep_base = tmp_path / "deep"
    agent_base.mkdir()
    deep_base.mkdir()
    agent_dir = _analysis_run(agent_base)
    deep_dir = _analysis_run(deep_base)
    for run_dir in (agent_dir, deep_dir):
        _write_candidate_attempt(
            run_dir,
            "candidate_parity",
            seed_split="search",
            delta_mean_total_cost=4.0,
            review_status="accepted",
        )

    agent = run_discover_analyze(
        agent_dir,
        candidate_ids=["candidate_parity"],
        agent_executor=MockAgentExecutor(),
    )
    deep = run_discover_analyze(
        deep_dir,
        candidate_ids=["candidate_parity"],
        agent_executor=DeepAgentsAnalysisFixtureExecutor(),
    )

    agent_report = agent.candidate_results[0].report
    deep_report = deep.candidate_results[0].report
    for field in (
        "candidate_status",
        "baseline_comparison",
        "kpi_movement",
        "credible_scientific_improvement",
    ):
        assert getattr(agent_report, field) == getattr(deep_report, field)
    assert agent_report.input_review_hash
    assert deep_report.input_review_hash
    assert agent_report.candidate_record_hash
    assert deep_report.candidate_record_hash
    assert agent.solution_database.index_path.exists()
    assert deep.solution_database.index_path.exists()


@pytest.mark.parametrize(
    ("mode", "match"),
    [
        ("missing_analysis_report", "analysis_report|Field required"),
        ("hidden_seed", "hidden seed IDs|hidden promotion seed"),
        ("credential", "credential-like content"),
        ("missing_write_trace", "skipped required step trace|did not declare required output"),
        ("undeclared_tool", "workflow has no step for tool"),
    ],
)
def test_deep_agents_analysis_fixture_fail_closed_cases(
    tmp_path: Path,
    mode: str,
    match: str,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_deep_agents_fail",
        seed_split="search",
        delta_mean_total_cost=1.0,
        review_status="accepted",
    )

    with pytest.raises((ValueError, DeepAgentsWorkflowExecutionError), match=match):
        run_discover_analyze(
            run_dir,
            candidate_ids=["candidate_deep_agents_fail"],
            agent_executor=DeepAgentsAnalysisFixtureExecutor(mode=mode),
        )


class DeepAgentsAnalysisFixtureExecutor:
    """Fixture executor for analysis that still uses the Deep Agents executor."""

    agent_runtime = "deep_agents"

    def __init__(self, *, mode: str = "normal") -> None:
        self.mode = mode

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
    ):
        workflow_input = dict(workflow_input or {})
        artifact = _analysis_evidence_artifact(run_dir, workflow_input)
        candidate_id = str(workflow_input["candidate_ids"][0])
        read_payload = {
            "input_artifacts": [artifact],
            "output_artifact_ids": ["redacted_artifact_summary"],
            "hidden_seed_ids_redacted": True,
            "preview_bytes": 2048,
        }
        analysis_report = {
            "candidate_id": candidate_id,
            "prose_summary": f"Deep Agents prose summary for {candidate_id}.",
            "mechanism_interpretation": "Inventory-control mechanism interpretation.",
            "risk_wording": ["search split only"],
        }
        if self.mode == "hidden_seed":
            analysis_report["prose_summary"] = "Deep Agents prose mentions hidden seed 999991."
        if self.mode == "credential":
            analysis_report["prose_summary"] = "Deep Agents prose api_key=sk-abcdefghijklmnop"
        write_payload = {
            "input_artifacts": [artifact],
            "hidden_seed_ids_redacted": True,
            "analysis_report": analysis_report,
        }
        if self.mode != "omitted_output_ids":
            write_payload["output_artifact_ids"] = [
                item for item in output_artifact_ids if item != "agent_trace"
            ]
        if self.mode == "missing_analysis_report":
            write_payload.pop("analysis_report")
        if self.mode == "missing_write_trace":
            fixture_tool_calls = [{"tool_name": "read_redacted_artifacts", "payload": read_payload}]
        elif self.mode == "undeclared_tool":
            fixture_tool_calls = [{"tool_name": "shell", "payload": write_payload}]
        else:
            fixture_tool_calls = [
                {"tool_name": "read_redacted_artifacts", "payload": read_payload},
                {"tool_name": "write_analysis_report", "payload": write_payload},
            ]
        return DeepAgentsWorkflowExecutor().run(
            workflow_config_path,
            run_dir=run_dir,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            proposed_command_or_task=proposed_command_or_task,
            hidden_seed_ids=hidden_seed_ids,
            workflow_input={**workflow_input, "fixture_tool_calls": fixture_tool_calls},
        )


def _analysis_evidence_artifact(run_dir: Path, workflow_input: dict[str, Any]) -> dict[str, Any]:
    artifact_id = str(workflow_input["analysis_evidence_pack_artifact_id"])
    artifact_path = run_dir / artifact_id
    return {
        "artifact_id": artifact_id,
        "artifact_kind": "analysis_evidence_pack",
        "path": artifact_id,
        "hash": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
    }


def test_discover_analyze_requires_trivial_anchor_for_credible_improvement(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_missing_trivial",
        seed_split="promotion",
        delta_mean_total_cost=-6.0,
        review_status="accepted",
        include_trivial_baseline=False,
    )
    _write_experiment_evidence(run_dir, "candidate_missing_trivial")

    result = run_discover_analyze(
        run_dir,
        candidate_ids=["candidate_missing_trivial"],
        agent_executor=MockAgentExecutor(),
    )

    report = result.candidate_results[0].report
    assert report.credible_scientific_improvement is False
    assert report.scientific_diagnosis["category"] == "better_score_missing_trivial_anchor"
    records = load_solution_database(run_dir)
    assert "missing_trivial_policy_anchor" in records[0].interesting_failure_tags


def test_discover_analyze_fails_closed_when_source_artifact_leaks_hidden_seed(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_seed_leak_input",
        seed_split="search",
        delta_mean_total_cost=0.0,
        review_status="accepted",
        failure_category="timeout",
        failure_reason=(
            f"input artifact mentioned hidden seed {HIDDEN_SEEDS[0]} at "
            f"hidden_stress/scenario.yaml and hidden_promotion_{HIDDEN_SEEDS[0]}"
        ),
    )

    with pytest.raises(ValueError, match="source artifact leaked hidden promotion seed IDs"):
        run_discover_analyze(run_dir, agent_executor=MockAgentExecutor())


def test_discover_analyze_large_archives_use_bounded_analysis_evidence_pack(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    for idx in range(80):
        _write_candidate_attempt(
            run_dir,
            f"candidate_{idx:03d}",
            seed_split="search" if idx % 3 else "validation",
            delta_mean_total_cost=float(idx % 11) - 6.0,
            review_status="accepted",
            failure_category="timeout" if idx % 10 == 0 else None,
            failure_reason=(
                "timeout while preserving simulator-owned semantics " * 10
                if idx % 10 == 0
                else None
            ),
        )
    append_solution_database_records(
        run_dir,
        [_historical_solution_record(idx) for idx in range(75)],
        hidden_seed_ids=HIDDEN_SEEDS,
    )

    result = run_discover_analyze(
        run_dir,
        all_evaluated=True,
        agent_executor=MockAgentExecutor(),
    )

    assert result.analysis_evidence_pack_path is not None
    pack = DiscoveryEvidencePack.model_validate(
        json.loads(result.analysis_evidence_pack_path.read_text(encoding="utf-8"))
    )
    pack_report = pack.budget_report["analysis_evidence_pack"]
    assert pack_report.raw_source_count >= 150
    assert pack_report.included_count <= pack_report.max_items
    assert pack_report.emitted_chars <= pack_report.max_total_chars
    assert pack_report.emitted_bytes <= pack_report.max_bytes
    assert pack.budget_report["analysis_findings"].included_count <= 16
    assert pack.budget_report["analysis_findings"].omitted_count > 0
    assert pack.budget_report["recent_attempts"].included_count <= 16
    assert pack.budget_report["recent_attempts"].omitted_count > 0
    assert all(
        trace.input_artifact_ids == ["analysis_evidence/analysis_evidence_pack.json"]
        for trace in result.agent_result.traces
    )
    trace_payload = json.dumps(
        [trace.model_dump(mode="json") for trace in result.agent_result.traces],
        sort_keys=True,
    )
    assert pack.evidence_pack_hash in trace_payload
    assert "score.json" not in trace_payload
    assert "candidate_record.json" not in trace_payload


def test_analysis_evidence_legacy_artifact_paths_normalize_to_run_relative_refs(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_legacy",
        seed_split="search",
        delta_mean_total_cost=-3.0,
        review_status="accepted",
    )
    _rewrite_candidate_paths_as_legacy(run_dir, "candidate_legacy")

    result = run_discover_analyze(run_dir, agent_executor=MockAgentExecutor())

    assert result.analysis_evidence_pack_path is not None
    pack = DiscoveryEvidencePack.model_validate(
        json.loads(result.analysis_evidence_pack_path.read_text(encoding="utf-8"))
    )
    entry = _analysis_entry_for_candidate(pack, "candidate_legacy")
    assert entry["source_score_path"] == "evaluations/candidate_legacy/score.json"
    assert entry["source_record_path"] == "evaluations/candidate_legacy/candidate_record.json"
    assert entry["source_score_hash"]
    assert entry["source_record_hash"]
    assert entry["baseline_delta"] == -3.0
    assert entry["baseline_percent_delta"] == -3.0
    assert entry["kpi_metrics"]["fill_rate"] == 0.99
    assert set(pack.redaction_audit.scanned_artifact_paths) == {
        ref.path for ref in pack.source_artifact_refs
    }
    assert all(not ref.path.startswith("artifacts/discovery/") for ref in pack.source_artifact_refs)


def test_analysis_evidence_missing_baseline_anchor_fails_closed(tmp_path: Path) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_missing_anchor",
        seed_split="search",
        delta_mean_total_cost=2.0,
        review_status="accepted",
    )
    score_path = run_dir / "evaluations" / "candidate_missing_anchor" / "score.json"
    payload = json.loads(score_path.read_text(encoding="utf-8"))
    payload["baseline_comparisons"] = []
    score_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required score/KPI/source anchors"):
        run_discover_analyze(run_dir, agent_executor=MockAgentExecutor())


def test_analysis_evidence_directory_artifact_ref_fails_closed(tmp_path: Path) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_directory_ref",
        seed_split="search",
        delta_mean_total_cost=-2.0,
        review_status="accepted",
    )
    record_path = run_dir / "evaluations" / "candidate_directory_ref" / "candidate_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["artifact_paths"]["cascade_final_gate_run_dir"] = str(record_path.parent)
    record_path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")

    with pytest.raises(DiscoveryArtifactRefError) as exc_info:
        run_discover_analyze(run_dir, agent_executor=MockAgentExecutor())

    assert exc_info.value.finding["code"] == "artifact_ref_is_directory"
    assert exc_info.value.finding["kind"] == "cascade_final_gate_run_dir"


def test_solution_database_index_supersedes_stale_win_status_from_latest_score(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    _write_candidate_attempt(
        run_dir,
        "candidate_stale_memory",
        seed_split="search",
        delta_mean_total_cost=12.0,
        review_status="accepted",
    )
    score_path = run_dir / "evaluations" / "candidate_stale_memory" / "score.json"
    record = _solution_record_for_status(
        "candidate_stale_memory",
        "search_win",
        score_path=score_path,
    )

    result = append_solution_database_records(run_dir, [record], hidden_seed_ids=HIDDEN_SEEDS)

    index = json.loads(result.index_path.read_text(encoding="utf-8"))
    latest = index["latest_records"]["candidate_stale_memory"]
    assert latest["candidate_status"] == "valid_but_worse"
    assert latest["record_candidate_status"] == "search_win"
    assert latest["status_superseded_by_score"] is True
    assert "search_win" not in index["status_counts"]
    assert index["status_counts"]["valid_but_worse"] == 1


def test_final_findings_report_classifies_completed_no_winner_from_artifacts(
    tmp_path: Path,
) -> None:
    run_dir, config_path = _final_report_run(
        tmp_path,
        ts1_status="passed",
        ts2_status="passed",
        configured_delta=4.0,
    )

    result = generate_final_findings_report(config_path, run_dir)

    assert result.report_path.exists()
    assert result.markdown_path.exists()
    report = result.report
    assert report.classification == "completed_no_winner"
    assert report.summary["target_nn_candidates_satisfied"] is True
    assert report.summary["completed_nn_candidates"] == 5
    assert len(report.candidates) == 5
    assert all(not candidate.beat_configured_ss for candidate in report.candidates)
    assert all(not candidate.beat_trivial_policy for candidate in report.candidates)
    assert {report.promotion_package.status} == {"not_applicable"}
    assert report.redaction_audit.status == "passed"
    assert "999991" not in result.report_path.read_text(encoding="utf-8")

    for candidate in report.candidates:
        assert candidate.artifact_refs
        comparison_kinds = {
            comparison.comparison_kind for comparison in candidate.baseline_comparisons
        }
        assert comparison_kinds == {"configured_ss", "trivial_policy"}
        assert all(
            comparison.source_artifact_paths for comparison in candidate.baseline_comparisons
        )
        assert all(comparison.source_hashes for comparison in candidate.baseline_comparisons)
    for ref in report.source_artifact_refs:
        path = run_dir / ref.path
        if path.exists() and path.is_file():
            assert ref.hash and len(ref.hash) == 64


def test_final_findings_report_cites_agent_trace_and_candidate_harness_artifacts(
    tmp_path: Path,
) -> None:
    run_dir, config_path = _final_report_run(
        tmp_path,
        ts1_status="passed",
        ts2_status="passed",
        configured_delta=4.0,
    )
    _write_final_report_agent_trace(run_dir)
    _attach_candidate_harness_provenance(run_dir, "candidate_nn_00")

    result = generate_final_findings_report(config_path, run_dir)

    source_kinds = {ref.kind for ref in result.report.source_artifact_refs}
    assert "agent_trace" in source_kinds
    candidate = next(item for item in result.report.candidates if item.node_id == "candidate_nn_00")
    artifact_kinds = {ref.kind for ref in candidate.artifact_refs}
    assert {
        "candidate_harness_manifest",
        "candidate_harness_run_record",
        "candidate_workspace_output_summary",
        "candidate_harness_review_record",
    }.issubset(artifact_kinds)
    cited_json = result.report_path.read_text(encoding="utf-8")
    assert "deep_agents/traces/discovery_loop.jsonl" in cited_json
    assert "deep_agents/jobs/candidate_nn_00_manifest.json" in cited_json


def test_final_findings_report_fails_closed_on_external_source_ref(
    tmp_path: Path,
) -> None:
    run_dir, config_path = _final_report_run(
        tmp_path,
        ts1_status="passed",
        ts2_status="passed",
        configured_delta=4.0,
    )
    candidate_store_path = run_dir / "candidate_store.json"
    candidate_store = json.loads(candidate_store_path.read_text(encoding="utf-8"))
    original_record_path = Path(candidate_store[0]["candidate_record_path"])
    if not original_record_path.is_absolute():
        original_record_path = run_dir / original_record_path
    external_record_path = tmp_path / "external_records" / "candidate_record.json"
    external_record_path.parent.mkdir()
    record_payload = json.loads(original_record_path.read_text(encoding="utf-8"))
    record_payload["prompt_summary"] = f"leaked hidden seed {HIDDEN_SEEDS[0]}"
    external_record_path.write_text(
        json.dumps(record_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    candidate_store[0]["candidate_record_path"] = str(external_record_path)
    candidate_store_path.write_text(
        json.dumps(candidate_store, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    result = generate_final_findings_report(config_path, run_dir)

    assert result.report.classification == "blocked_artifact_contract"
    assert result.report.redaction_audit.status == "failed"
    assert {finding["category"] for finding in result.report.redaction_audit.findings} >= {
        "unscannable_artifact_ref"
    }
    assert all(
        str(HIDDEN_SEEDS[0]) not in item.model_dump_json() for item in result.report.diagnostics
    )
    assert any(ref.path.startswith("external/") for ref in result.report.source_artifact_refs)
    assert str(HIDDEN_SEEDS[0]) not in result.report_path.read_text(encoding="utf-8")


def test_final_findings_report_classifies_no_ts2_passers(tmp_path: Path) -> None:
    run_dir, config_path = _final_report_run(
        tmp_path,
        ts1_status="passed",
        ts2_status="failed",
        configured_delta=4.0,
    )

    result = generate_final_findings_report(config_path, run_dir)

    assert result.report.classification == "completed_no_ts2_passers"
    assert result.report.summary["ts2_counts"]["failed"] == 5
    assert all(candidate.ts2_status["status"] == "failed" for candidate in result.report.candidates)


def test_final_findings_report_classifies_no_ts1_passers(tmp_path: Path) -> None:
    run_dir, config_path = _final_report_run(
        tmp_path,
        ts1_status="failed",
        ts2_status=None,
        configured_delta=4.0,
    )

    result = generate_final_findings_report(config_path, run_dir)

    assert result.report.classification == "completed_no_ts1_passers"
    assert result.report.summary["ts1_passing_candidates"] == []
    assert all(
        candidate.ts2_status["status"] == "not_attempted" for candidate in result.report.candidates
    )


def test_final_findings_report_classifies_blocked_artifact_contract(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    config_path = Path(
        json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))["discovery_config"]
    )

    result = generate_final_findings_report(config_path, run_dir)

    assert result.report.classification == "blocked_artifact_contract"
    assert result.report.candidates == []
    assert {blocker["category"] for blocker in result.report.blockers} >= {
        "missing_candidate_store"
    }
    diagnostic = next(
        item
        for item in result.report.diagnostics
        if item.code == "FINAL_REPORT_MISSING_CANDIDATE_STORE"
    )
    assert diagnostic.missing_or_invalid_field == "candidate_store.json"
    assert diagnostic.producer == "discover-run candidate store and NN progress resolver"
    assert diagnostic.consumer == "inventory-lab discover-final-report"
    assert diagnostic.owner == "Final report candidate store contract"
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert diagnostic.path_or_command == "candidate_store.json"


def _final_report_run(
    tmp_path: Path,
    *,
    ts1_status: str,
    ts2_status: str | None,
    configured_delta: float,
) -> tuple[Path, Path]:
    run_dir = tmp_path / "final_report_run"
    run_dir.mkdir()
    config_path = _final_report_discovery_config(tmp_path)
    run_summary: dict[str, object] = {
        "schema_version": 1,
        "discovery_config": str(config_path),
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    for index in range(5):
        _write_final_report_candidate(
            run_dir,
            node_id=f"candidate_nn_{index:02d}",
            sequence=index,
            ts1_status=ts1_status,
            configured_delta=configured_delta,
        )
    if ts2_status is not None:
        manifest = _write_final_report_ts2_manifest(
            run_dir,
            config_path=config_path,
            status=ts2_status,
            configured_delta=configured_delta,
        )
        run_summary["ts2_pass_through"] = {
            "manifest_path": manifest.artifact_paths["manifest"],
            "counts": manifest.counts,
        }
        (run_dir / "run_summary.json").write_text(
            json.dumps(run_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return run_dir, config_path


def _final_report_discovery_config(tmp_path: Path) -> Path:
    search = _seed_bundle(tmp_path, "final_search", "search", True, [101])
    validation = _seed_bundle(tmp_path, "final_validation", "validation", True, [202])
    promotion = _seed_bundle(
        tmp_path,
        "final_hidden_promotion",
        "promotion",
        False,
        HIDDEN_SEEDS,
    )
    return _write_yaml(
        tmp_path / "discovery_final_report.yaml",
        {
            "name": "discovery_final_report_test",
            "schema_version": 1,
            "artifact_root": "artifacts/discovery",
            "target": {
                "scenario": "test_structure_1",
                "experiment": "configs/experiments/ts1_experiment.yaml",
                "primary_metric": "mean_total_cost",
            },
            "candidate": {
                "family": "trainable_policy",
                "representations": ["centralized_mlp"],
                "policy_search_representations": ["centralized_mlp"],
                "implementation_mechanisms": ["agent_candidate", "trained_checkpoint"],
                "action_formats": ["raw_representation"],
                "action_shape": "(B, 375)",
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
                    "name": "ts1_search_ranking",
                    "kind": "ts1_search_ranking",
                    "seed_split": "search",
                    "budget": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
                },
                {
                    "name": TS2_PASS_THROUGH_GATE_NAME,
                    "kind": TS2_PASS_THROUGH_GATE_KIND,
                    "seed_split": "search",
                    "target": {
                        "scenario": TS2_PASS_THROUGH_SCENARIO,
                        "experiment": TS2_PASS_THROUGH_EXPERIMENT,
                        "primary_metric": "mean_total_cost",
                    },
                    "budget": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
                },
            ],
            "workflow": {"target_nn_candidates": 5},
        },
    )


def _write_final_report_candidate(
    run_dir: Path,
    *,
    node_id: str,
    sequence: int,
    ts1_status: str,
    configured_delta: float,
) -> None:
    output = run_dir / "evaluations" / node_id
    output.mkdir(parents=True, exist_ok=True)
    training_dir = run_dir / "training" / node_id
    training_dir.mkdir(parents=True, exist_ok=True)
    training_config_path = training_dir / "training_experiment_snapshot.yaml"
    training_curve_path = training_dir / "training_curve.json"
    training_stage_path = training_dir / "training_stage.json"
    checkpoint_path = training_dir / "checkpoint.pt"
    training_config_path.write_text("metadata:\n  name: final-report-fixture\n", encoding="utf-8")
    training_curve_path.write_text('{"mean_total_cost": [110.0, 104.0]}', encoding="utf-8")
    training_stage_path.write_text('{"stage": "ts1_ranking_training"}', encoding="utf-8")
    checkpoint_path.write_bytes(f"checkpoint:{node_id}".encode())
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    record = CandidateRecord(
        candidate_id=f"eval_{node_id}",
        family="trainable_policy",
        representation="centralized_mlp",
        policy_search_representation="centralized_mlp",
        action_format="raw_representation",
        implementation_mechanism="trained_checkpoint",
        hypothesis=f"{node_id} trained checkpoint hypothesis",
        hashes=CandidateHashes(
            candidate_code=f"code_hash_{node_id}",
            candidate_config=f"config_hash_{node_id}",
            resolved_config=f"resolved_hash_{node_id}",
        ),
        mdp_declaration={
            "state_variables": {"reads": ["inventory", "pipeline"], "changes": []},
            "decision_variables": {"reads": ["raw_replenishment_actions"], "changes": []},
            "exogenous_information": {"reads": ["demand", "lead_time"], "changes": []},
            "transition_function": {"reads": [], "changes": []},
            "objective_function": {"final_metric": "mean_total_cost", "changes": []},
        },
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy", "candidate_config"],
        budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
        expected_device="cpu",
        model_class="MLPPolicy",
        training_config_snapshot=_rel(run_dir, training_config_path),
        training_config_hash=hashlib.sha256(training_config_path.read_bytes()).hexdigest(),
        training_evidence_tier="ranking",
        training_ranking_eligible=True,
        checkpoint_path=_rel(run_dir, checkpoint_path),
        checkpoint_hash=checkpoint_hash,
        prompt_summary="Promotion seed IDs are withheld.",
        artifact_paths={
            "training_stage": _rel(run_dir, training_stage_path),
            "training_curve": _rel(run_dir, training_curve_path),
            "checkpoint_path": _rel(run_dir, checkpoint_path),
            "training_config_snapshot": _rel(run_dir, training_config_path),
        },
    )
    record_path = output / "candidate_record.json"
    record_path.write_text(
        json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    failure_category = "timeout" if ts1_status == "failed" else None
    score = _final_report_score(
        node_id,
        status=ts1_status,
        scenario="test_structure_1",
        seed_split="search",
        gate_name="ts1_search_ranking",
        gate_kind="ts1_search_ranking",
        configured_delta=configured_delta,
        score_path=output / "score.json",
        record_path=record_path,
        failure_category=failure_category,
    )
    score_path = output / "score.json"
    score_path.write_text(
        json.dumps(score.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    CandidateStore(run_dir).upsert(
        RunnerNode(
            node_id=node_id,
            sequence=sequence,
            generation=0,
            candidate_ref=f"trained_checkpoint:{_rel(run_dir, checkpoint_path)}",
            discovery_config_path=None,
            source_kind="trainable",
            family="trainable_policy",
            representation="centralized_mlp",
            policy_search_representation="centralized_mlp",
            action_format="raw_representation",
            implementation_mechanism="trained_checkpoint",
            mutation_kind="seed",
            parent_ids=[],
            diversity_key=f"centralized_mlp:{sequence}",
            hypothesis=f"{node_id} trained checkpoint hypothesis",
            status=ts1_status,
            primary_metric=104.0,
            failure_category=failure_category,
            evaluator_candidate_id=f"eval_{node_id}",
            score_path=str(score_path),
            candidate_record_path=str(record_path),
            run_dir=str(output),
            prompt_summary="Promotion seed IDs are withheld.",
            runtime_sec=1.0,
            peak_memory_bytes=2048,
            expected_device="cpu",
        )
    )


def _write_final_report_agent_trace(run_dir: Path) -> None:
    trace_dir = run_dir / "deep_agents" / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / "discovery_loop.jsonl"
    trace_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "trace_id": "agent_trace_candidate_harness_001",
                "agent_runtime": "deep_agents",
                "runtime_compatibility": "native_deep_agents",
                "agent_role": "analysis_agent",
                "model_profile": "analysis_agent",
                "model_name": "nvidia/nvidia/nemotron-3-super-v3",
                "endpoint_class": "nvidia_inference_api",
                "workflow_config_path": "configs/discovery/deep_agents/discovery_loop.yaml",
                "graph_id": "discovery_deep_agents_loop",
                "tool_name": "write_analysis_report",
                "tool_calls": ["write_analysis_report"],
                "input_artifact_ids": ["analysis_evidence/analysis_evidence_pack.json"],
                "output_artifact_ids": ["analysis_report"],
                "permissions": ["write_artifacts", "write_analysis", "write_trace"],
                "status": "succeeded",
                "timestamp": NOW,
                "prompt_hash": "prompt-hash",
                "response_hash": "response-hash",
                "redaction_status": "passed",
                "telemetry": {"execution_mode": "fixture"},
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _attach_candidate_harness_provenance(run_dir: Path, node_id: str) -> None:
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
    record_path = run_dir / "evaluations" / node_id / "candidate_record.json"
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    payload["implementation_mechanism"] = "agent_candidate"
    payload["implementation_provenance"] = CandidateImplementationProvenance(
        task_packet_hash="task-hash",
        prompt_hash="prompt-hash",
        source_diff_hash="source-diff-hash",
        output_summary_hash=hashlib.sha256(output_summary_path.read_bytes()).hexdigest(),
        review_status="accepted",
        accepted_rejected_reason="accepted",
        candidate_harness_manifest_path=_rel(run_dir, manifest_path),
        candidate_harness_run_record_path=_rel(run_dir, run_record_path),
        candidate_workspace_output_summary_path=_rel(run_dir, output_summary_path),
        review_record_path=_rel(run_dir, review_path),
    ).model_dump(mode="json")
    record_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    store_path = run_dir / "candidate_store.json"
    store_payload = json.loads(store_path.read_text(encoding="utf-8"))
    for node in store_payload:
        if node.get("node_id") == node_id:
            node["source_kind"] = "agent_candidate"
            node["implementation_mechanism"] = "agent_candidate"
            break
    store_path.write_text(
        json.dumps(store_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_final_report_ts2_manifest(
    run_dir: Path,
    *,
    config_path: Path,
    status: str,
    configured_delta: float,
) -> TS2PassThroughManifest:
    store = CandidateStore(run_dir)
    output_dir = run_dir / TS2_PASS_THROUGH_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_candidates: list[TS2PassThroughResolvedCandidate] = []
    candidate_results: list[TS2PassThroughCandidateResult] = []
    result_paths: dict[str, str] = {}
    for node in store.nodes:
        ts2_dir = output_dir / node.node_id
        ts2_dir.mkdir(parents=True, exist_ok=True)
        score_path = ts2_dir / "score.json"
        result_path = ts2_dir / TS2_PASS_THROUGH_RESULT_PATH
        failure_category = "timeout" if status == "failed" else None
        score = _final_report_score(
            node.node_id,
            status=status,
            scenario=TS2_PASS_THROUGH_SCENARIO,
            seed_split="validation",
            gate_name=TS2_PASS_THROUGH_GATE_NAME,
            gate_kind=TS2_PASS_THROUGH_GATE_KIND,
            configured_delta=configured_delta,
            score_path=score_path,
            record_path=Path(node.candidate_record_path or ""),
            failure_category=failure_category,
        )
        score_path.write_text(
            json.dumps(score.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        resolved_candidates.append(
            TS2PassThroughResolvedCandidate(
                node_id=node.node_id,
                candidate_id=node.evaluator_candidate_id,
                resolver_status="selected",
                candidate_ref=node.candidate_ref,
                candidate_ref_for_cli=node.candidate_ref,
                source_kind=node.source_kind,
                family=node.family,
                representation=node.representation,
                policy_search_representation=node.policy_search_representation,
                action_format=node.action_format,
                implementation_mechanism=node.implementation_mechanism,
                runner_status=node.status,
                ts1_score_status="passed",
                ts1_seed_split="search",
                ts1_scenario="test_structure_1",
                primary_metric=node.primary_metric,
                baseline_comparison_ids=["ss_policy_ts1", "trivial_no_order"],
                score_path=_rel(run_dir, Path(node.score_path or "")),
                candidate_record_path=_rel(run_dir, Path(node.candidate_record_path or "")),
            )
        )
        result = TS2PassThroughCandidateResult(
            node_id=node.node_id,
            candidate_id=node.evaluator_candidate_id,
            status=status,
            gate_name=TS2_PASS_THROUGH_GATE_NAME,
            gate_kind=TS2_PASS_THROUGH_GATE_KIND,
            gate_target={"scenario": TS2_PASS_THROUGH_SCENARIO},
            gate_action_shape=TS2_PASS_THROUGH_ACTION_SHAPE,
            candidate_ref=node.candidate_ref,
            ts1_score_path=_rel(run_dir, Path(node.score_path or "")),
            ts1_candidate_record_path=_rel(run_dir, Path(node.candidate_record_path or "")),
            ts2_score_path=_rel(run_dir, score_path),
            ts2_candidate_record_path=_rel(run_dir, Path(node.candidate_record_path or "")),
            ts2_run_dir=_rel(run_dir, ts2_dir),
            primary_metric=104.0,
            runtime_sec=2.0,
            peak_memory_bytes=4096,
        )
        result_path.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        candidate_results.append(result)
        result_paths[node.node_id] = _rel(run_dir, result_path)
    manifest = TS2PassThroughManifest(
        created_at=NOW,
        discovery_config_path=str(config_path),
        run_dir=str(run_dir),
        output_dir=str(output_dir),
        gate_name=TS2_PASS_THROUGH_GATE_NAME,
        gate_kind=TS2_PASS_THROUGH_GATE_KIND,
        gate_target={"scenario": TS2_PASS_THROUGH_SCENARIO},
        gate_action_shape=TS2_PASS_THROUGH_ACTION_SHAPE,
        candidate_store_path="candidate_store.json",
        resolver=TS2PassThroughResolution(
            run_dir=str(run_dir),
            candidate_store_path="candidate_store.json",
            selected_count=len(candidate_results),
            excluded_count=0,
            candidates=resolved_candidates,
        ),
        candidate_results=candidate_results,
        counts={
            "total": len(candidate_results),
            "selected_by_resolver": len(candidate_results),
            "resolver_excluded": 0,
            "passed": sum(1 for result in candidate_results if result.status == "passed"),
            "failed": sum(1 for result in candidate_results if result.status == "failed"),
            "excluded": 0,
        },
        redaction_audit={"hidden_promotion_seed_ids_visible": False},
        artifact_paths={
            "manifest": ts2_pass_through_manifest_relative_path(),
            "candidate_results": result_paths,
        },
    )
    manifest_path = output_dir / TS2_PASS_THROUGH_MANIFEST_PATH
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def _final_report_score(
    node_id: str,
    *,
    status: str,
    scenario: str,
    seed_split: str,
    gate_name: str,
    gate_kind: str,
    configured_delta: float,
    score_path: Path,
    record_path: Path,
    failure_category: str | None,
) -> DiscoveryScore:
    return DiscoveryScore(
        candidate_id=f"eval_{node_id}",
        status=status,
        metrics={"mean_total_cost": 104.0, "fill_rate": 0.97},
        baseline_comparisons=[
            BaselineComparison(
                baseline_id="ss_policy_ts1",
                delta_mean_total_cost=configured_delta,
                percent_delta_mean_total_cost=configured_delta,
                common_random_numbers=True,
            ),
            BaselineComparison(
                baseline_id="trivial_no_order",
                delta_mean_total_cost=configured_delta + 1.0,
                percent_delta_mean_total_cost=configured_delta + 1.0,
                common_random_numbers=True,
            ),
        ],
        seed_split=seed_split,
        scenario=scenario,
        failure_category=failure_category,
        failure_reason="fixture failure" if failure_category else None,
        runtime_sec=1.0,
        peak_memory_bytes=2048,
        gates=[
            GateResult(
                name=gate_name,
                runtime_sec=1.0,
                peak_memory_bytes=2048,
                status=status,
                details={"kind": gate_kind},
            )
        ],
        hardware={"device": "cpu", "gpu_name": "not_available_in_unit_test"},
        artifacts={
            "score": str(score_path),
            "candidate_record": str(record_path),
        },
    )


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _analysis_run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = _discovery_config(tmp_path)
    (run_dir / "run_summary.json").write_text(
        json.dumps({"schema_version": 1, "discovery_config": str(config_path)}),
        encoding="utf-8",
    )
    return run_dir


def _discovery_config(tmp_path: Path) -> Path:
    search = _seed_bundle(tmp_path, "search_test", "search", True, [11])
    validation = _seed_bundle(tmp_path, "validation_test", "validation", True, [33])
    promotion = _seed_bundle(
        tmp_path,
        "hidden_promotion_test",
        "promotion",
        False,
        HIDDEN_SEEDS,
    )
    return _write_yaml(
        tmp_path / "discovery_analysis.yaml",
        {
            "name": "discovery_analysis_test",
            "schema_version": 1,
            "artifact_root": "artifacts/discovery",
            "target": {
                "scenario": "baseline_structure",
                "experiment": "configs/experiments/baseline_experiment.yaml",
                "primary_metric": "mean_total_cost",
            },
            "candidate": {
                "family": "direct_policy",
                "representations": ["no_order"],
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
            "workflow": {"target_nn_candidates": 5},
            "context_budgets": {
                "analysis_findings": {
                    "max_items": 16,
                    "max_chars_per_item": 1500,
                    "max_total_chars": 12000,
                    "max_bytes": 65536,
                },
                "recent_attempts": {
                    "max_items": 16,
                    "max_chars_per_item": 2000,
                    "max_total_chars": 12000,
                    "max_bytes": 65536,
                },
            },
            "gates": [
                {
                    "name": "search",
                    "kind": "ts1_search_ranking",
                    "seed_split": "search",
                    "budget": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
                },
                {
                    "name": "held_out_promotion",
                    "kind": "held_out_promotion",
                    "seed_split": "promotion",
                    "budget": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
                },
            ],
        },
    )


def _seed_bundle(
    tmp_path: Path,
    name: str,
    split: str,
    visible: bool,
    seeds: list[int],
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
            "num_envs": 1,
            "episode_horizon": 1,
        },
    )


def _write_candidate_attempt(
    run_dir: Path,
    candidate_id: str,
    *,
    seed_split: str,
    delta_mean_total_cost: float,
    review_status: str,
    failure_category: str | None = None,
    failure_reason: str | None = None,
    include_trivial_baseline: bool = True,
) -> None:
    output = run_dir / "evaluations" / candidate_id
    output.mkdir(parents=True, exist_ok=True)
    record_path = _write_candidate_record(output, candidate_id)
    review_path = _write_review_record(output, candidate_id, review_status=review_status)
    gate_path = _write_gate_result(
        output,
        candidate_id,
        seed_split=seed_split,
        delta_mean_total_cost=delta_mean_total_cost,
        failure_category=failure_category,
        failure_reason=failure_reason,
        include_trivial_baseline=include_trivial_baseline,
    )
    score_path = _write_score(
        output,
        candidate_id,
        seed_split=seed_split,
        delta_mean_total_cost=delta_mean_total_cost,
        review_path=review_path,
        record_path=record_path,
        gate_path=gate_path,
        failure_category=failure_category,
        failure_reason=failure_reason,
        include_trivial_baseline=include_trivial_baseline,
    )
    _write_candidate_node(
        run_dir,
        candidate_id,
        status="failed" if failure_category else "passed",
        score_path=score_path,
        candidate_record_path=record_path,
    )


def _write_candidate_record(output: Path, candidate_id: str) -> Path:
    record = CandidateRecord(
        candidate_id=f"eval_{candidate_id}",
        family="direct_policy",
        representation="no_order",
        policy_search_representation="direct_policy",
        hypothesis=f"{candidate_id} hypothesis",
        hashes=CandidateHashes(
            candidate_code=f"code_hash_{candidate_id}",
            candidate_config=f"config_hash_{candidate_id}",
            resolved_config=f"resolved_hash_{candidate_id}",
        ),
        mdp_declaration={
            "state_variables": {"reads": ["inventory"], "changes": []},
            "decision_variables": {"reads": [], "changes": []},
            "exogenous_information": {"reads": [], "changes": []},
            "transition_function": {"reads": [], "changes": []},
            "objective_function": {"final_metric": "mean_total_cost", "changes": []},
        },
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy", "candidate_config"],
        budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
        prompt_summary="Promotion seed IDs are withheld.",
        artifact_paths={"run_dir": str(output)},
    )
    path = output / "candidate_record.json"
    path.write_text(
        json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _write_review_record(output: Path, candidate_id: str, *, review_status: str) -> Path:
    review = ReviewRecord(
        review_id=f"review_{candidate_id}",
        created_at=NOW,
        candidate_id=f"eval_{candidate_id}",
        task_packet_id=f"task_{candidate_id}",
        review_status=review_status,
        check_results={"static_scan": review_status},
        failure_categories=[] if review_status == "accepted" else ["static_check_failed"],
        candidate_metadata_complete=True,
        no_simulator_semantic_changes=True,
        no_evaluator_loopholes=True,
        no_hidden_seed_access=True,
        no_hidden_cpu_sync=True,
        side_effect_boundary_status="candidate_artifact_dir_only",
        reviewed_artifact_paths={"candidate_record": str(output / "candidate_record.json")},
        candidate_code_hash=f"code_hash_{candidate_id}",
        candidate_config_hash=f"config_hash_{candidate_id}",
        metadata_hash=f"metadata_hash_{candidate_id}",
        review_hash=f"review_hash_{candidate_id}",
        review_agent_profile=REQUIRED_REVIEW_AGENT_PROFILE,
    )
    path = output / "review_record.json"
    path.write_text(
        json.dumps(review.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _write_gate_result(
    output: Path,
    candidate_id: str,
    *,
    seed_split: str,
    delta_mean_total_cost: float,
    failure_category: str | None,
    failure_reason: str | None,
    include_trivial_baseline: bool,
) -> Path:
    baseline_comparisons = _baseline_comparisons(
        delta_mean_total_cost,
        include_trivial_baseline=include_trivial_baseline,
    )
    gate = EvaluationGateResult(
        gate_result_id=f"gate_{candidate_id}",
        candidate_id=f"eval_{candidate_id}",
        gate_name="held_out_promotion" if seed_split == "promotion" else "search",
        gate_kind="held_out_promotion" if seed_split == "promotion" else "ts1_search",
        status="failed" if failure_category else "passed",
        seed_split=seed_split,
        scenario="baseline_structure",
        primary_metric="mean_total_cost",
        metrics={"mean_total_cost": 95.0},
        component_kpis={"fill_rate": 0.99},
        baseline_comparisons=baseline_comparisons,
        failure_category=failure_category,
        failure_reason=failure_reason,
        runtime_sec=1.0,
        peak_memory_bytes=1024,
        hardware={"device": "cpu"},
        artifact_paths={"score": str(output / "score.json")},
        gate_config_hash=f"gate_config_hash_{candidate_id}",
        resolved_config_hash=f"resolved_hash_{candidate_id}",
        score_hash=f"score_hash_{candidate_id}",
        candidate_record_hash=f"record_hash_{candidate_id}",
        common_random_numbers=True,
    )
    path = output / "gates" / f"{gate.gate_name}.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(gate.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _write_score(
    output: Path,
    candidate_id: str,
    *,
    seed_split: str,
    delta_mean_total_cost: float,
    review_path: Path,
    record_path: Path,
    gate_path: Path,
    failure_category: str | None,
    failure_reason: str | None,
    include_trivial_baseline: bool,
) -> Path:
    baseline_comparisons = _baseline_comparisons(
        delta_mean_total_cost,
        include_trivial_baseline=include_trivial_baseline,
    )
    score = DiscoveryScore(
        candidate_id=f"eval_{candidate_id}",
        status="failed" if failure_category else "passed",
        metrics={"mean_total_cost": 95.0, "fill_rate": 0.99},
        baseline_comparisons=baseline_comparisons,
        seed_split=seed_split,
        scenario="baseline_structure",
        failure_category=failure_category,
        failure_reason=failure_reason,
        runtime_sec=1.0,
        peak_memory_bytes=2048,
        gates=[
            GateResult(
                name="held_out_promotion" if seed_split == "promotion" else "search",
                runtime_sec=1.0,
                peak_memory_bytes=2048,
                status="failed" if failure_category else "passed",
            )
        ],
        hardware={"device": "cpu"},
        artifacts={
            "score": str(output / "score.json"),
            "candidate_record": str(record_path),
            "review_record": str(review_path),
            "evaluation_gate_result_search": str(gate_path),
        },
    )
    path = output / "score.json"
    path.write_text(
        json.dumps(score.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _baseline_comparisons(
    delta_mean_total_cost: float,
    *,
    include_trivial_baseline: bool,
) -> list[BaselineComparison]:
    comparisons = [
        BaselineComparison(
            baseline_id="ss_policy_baseline",
            delta_mean_total_cost=delta_mean_total_cost,
            percent_delta_mean_total_cost=delta_mean_total_cost,
            common_random_numbers=True,
        )
    ]
    if include_trivial_baseline:
        comparisons.append(
            BaselineComparison(
                baseline_id="trivial_no_order",
                delta_mean_total_cost=delta_mean_total_cost - 1.0,
                percent_delta_mean_total_cost=delta_mean_total_cost - 1.0,
                common_random_numbers=True,
            )
        )
    return comparisons


def _write_candidate_node(
    run_dir: Path,
    candidate_id: str,
    *,
    status: str,
    score_path: Path | None,
    candidate_record_path: Path | None,
) -> None:
    store = CandidateStore(run_dir)
    store.upsert(
        RunnerNode(
            node_id=candidate_id,
            sequence=len(store.nodes),
            generation=0,
            candidate_ref="builtin:no_order",
            source_kind="builtin",
            family="direct_policy",
            representation="no_order",
            policy_search_representation="direct_policy",
            mutation_kind="seed",
            diversity_key="direct_policy:no_order",
            hypothesis=f"{candidate_id} hypothesis",
            status=status,
            primary_metric=95.0 if score_path is not None else None,
            failure_category="timeout" if status == "failed" else None,
            evaluator_candidate_id=f"eval_{candidate_id}" if score_path is not None else None,
            score_path=str(score_path) if score_path is not None else None,
            candidate_record_path=(
                str(candidate_record_path) if candidate_record_path is not None else None
            ),
            run_dir=str(score_path.parent) if score_path is not None else None,
            prompt_summary="Promotion seed IDs are withheld.",
            runtime_sec=1.0 if score_path is not None else None,
            peak_memory_bytes=2048 if score_path is not None else None,
            expected_device="cpu",
        )
    )


def _rewrite_candidate_paths_as_legacy(run_dir: Path, candidate_id: str) -> None:
    output = run_dir / "evaluations" / candidate_id
    score_path = output / "score.json"
    record_path = output / "candidate_record.json"
    review_path = output / "review_record.json"
    gate_path = output / "gates" / "search.json"
    score = json.loads(score_path.read_text(encoding="utf-8"))
    score["artifacts"]["score"] = _legacy_artifact_ref(run_dir, score_path)
    score["artifacts"]["candidate_record"] = _legacy_artifact_ref(run_dir, record_path)
    score["artifacts"]["review_record"] = _legacy_artifact_ref(run_dir, review_path)
    score["artifacts"]["evaluation_gate_result_search"] = _legacy_artifact_ref(
        run_dir,
        gate_path,
    )
    score_path.write_text(json.dumps(score, sort_keys=True), encoding="utf-8")

    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["artifact_paths"]["score"] = _legacy_artifact_ref(run_dir, score_path)
    record_path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")

    candidate_store = json.loads((run_dir / "candidate_store.json").read_text(encoding="utf-8"))
    for node in candidate_store:
        if node.get("node_id") == candidate_id:
            node["score_path"] = _legacy_artifact_ref(run_dir, score_path)
            node["candidate_record_path"] = _legacy_artifact_ref(run_dir, record_path)
            node["run_dir"] = _legacy_artifact_ref(run_dir, output)
    (run_dir / "candidate_store.json").write_text(
        json.dumps(candidate_store, sort_keys=True),
        encoding="utf-8",
    )


def _legacy_artifact_ref(run_dir: Path, path: Path) -> str:
    return f"artifacts/discovery/{run_dir.name}/{path.relative_to(run_dir).as_posix()}"


def _analysis_entry_for_candidate(pack: DiscoveryEvidencePack, candidate_id: str) -> dict:
    payload = pack.model_dump(mode="json")
    for section in payload["sections"]:
        for entry in section["entries"]:
            if entry.get("candidate_id") == candidate_id:
                return entry
    raise AssertionError(f"missing analysis evidence entry for {candidate_id}")


def _historical_solution_record(idx: int) -> SolutionDatabaseRecord:
    payload = {
        "solution_record_id": f"solution_historical_{idx:03d}",
        "candidate_id": f"historical_{idx:03d}",
        "candidate_status": "valid_but_worse",
        "family": "direct_policy",
        "representation": "no_order",
        "hypothesis": "historical retained negative evidence " * 8,
        "idea_ids": [f"idea_{idx:03d}"],
        "lineage": {"parent_ids": [], "mutation_kind": "seed", "idea_ids": []},
        "prompt_ids": [],
        "task_packet_id": f"task_historical_{idx:03d}",
        "review_record_ids": [],
        "evaluation_gate_result_ids": [],
        "analysis_report_ids": [f"analysis_historical_{idx:03d}"],
        "code_config_hashes": {"candidate_code": f"code_{idx}", "candidate_config": f"cfg_{idx}"},
        "artifact_paths": {"analysis_report": f"analysis/historical_{idx:03d}/analysis.json"},
        "seed_redacted_summary": {
            "promotion_seed_ids_visible": False,
            "hidden_stress_paths_visible": False,
            "seed_splits_observed": ["search"],
        },
        "diagnosis_summary": {
            "analysis_report_id": f"analysis_historical_{idx:03d}",
            "category": "valid_but_worse",
            "repair_route": "retain_negative_evidence",
        },
        "created_at": f"2026-05-07T00:{idx % 60:02d}:00+00:00",
        "updated_at": f"2026-05-07T00:{idx % 60:02d}:30+00:00",
        "record_hash": "pending",
        "failure_category": None,
        "interesting_failure_tags": ["negative_evidence"],
    }
    payload["record_hash"] = stable_record_hash(
        {key: value for key, value in payload.items() if key != "record_hash"}
    )
    return SolutionDatabaseRecord.model_validate(payload)


def _solution_record_for_status(
    candidate_id: str,
    candidate_status: str,
    *,
    score_path: Path,
) -> SolutionDatabaseRecord:
    payload = {
        "solution_record_id": f"solution_{candidate_id}",
        "candidate_id": candidate_id,
        "candidate_status": candidate_status,
        "family": "direct_policy",
        "representation": "no_order",
        "hypothesis": f"{candidate_id} stale solution-memory status",
        "idea_ids": [],
        "lineage": {"parent_ids": [], "mutation_kind": "seed", "idea_ids": []},
        "prompt_ids": [],
        "task_packet_id": f"task_{candidate_id}",
        "review_record_ids": [],
        "evaluation_gate_result_ids": [],
        "analysis_report_ids": [f"analysis_{candidate_id}"],
        "code_config_hashes": {"candidate_code": "code", "candidate_config": "cfg"},
        "artifact_paths": {"score": str(score_path)},
        "seed_redacted_summary": {
            "promotion_seed_ids_visible": False,
            "hidden_stress_paths_visible": False,
            "seed_splits_observed": ["search"],
        },
        "diagnosis_summary": {"category": "stale"},
        "created_at": NOW,
        "updated_at": NOW,
        "record_hash": "pending",
        "failure_category": None,
        "interesting_failure_tags": [],
    }
    payload["record_hash"] = stable_record_hash(
        {key: value for key, value in payload.items() if key != "record_hash"}
    )
    return SolutionDatabaseRecord.model_validate(payload)


def _write_experiment_evidence(run_dir: Path, candidate_id: str) -> None:
    store = ExperimentTreeStore(run_dir, resume=False)
    for node_type, seed_split in (
        ("ablation", "validation"),
        ("replication", "promotion"),
        ("aggregation", "promotion"),
    ):
        store.upsert(
            ExperimentTreeNode(
                node_id=f"exp_{node_type}_{candidate_id}",
                node_type=node_type,
                status="passed",
                candidate_node_id=candidate_id,
                evaluator_candidate_id=f"eval_{candidate_id}",
                candidate_ref="builtin:no_order",
                hypothesis=f"{node_type} evidence",
                gate_name="held_out_promotion" if seed_split == "promotion" else "validation",
                seed_split=seed_split,
                scenario="baseline_structure",
                metrics={"mean_total_cost": 95.0},
                baseline_comparisons=[
                    {
                        "baseline_id": "ss_policy_baseline",
                        "delta_mean_total_cost": -6.0,
                        "percent_delta_mean_total_cost": -6.0,
                        "common_random_numbers": True,
                    },
                    {
                        "baseline_id": "trivial_no_order",
                        "delta_mean_total_cost": -7.0,
                        "percent_delta_mean_total_cost": -7.0,
                        "common_random_numbers": True,
                    },
                ],
                kpi_guardrails={"fill_rate": {"status": "preserved"}},
            )
        )


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path
