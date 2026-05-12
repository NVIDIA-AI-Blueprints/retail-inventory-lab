"""Mandatory live-NAT config, trace, and executor-boundary tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from inventory_lab.config.discovery import DiscoveryConfig
from inventory_lab.discovery.artifacts import (
    DiscoveryArtifactSeedLeakError,
    DiscoveryArtifactStore,
)
from inventory_lab.discovery.combination import plan_idea_combination, write_combination_plan
from inventory_lab.discovery.ideas import (
    create_idea_record,
    run_discover_suggest,
    write_idea_records,
)
from inventory_lab.discovery.models import NatTraceRecord
from inventory_lab.discovery.nat_register import _read_redacted_artifacts_for_payload
from inventory_lab.discovery.nat_runner import (
    NatWorkflowExecutionError,
    NatWorkflowExecutionResult,
    NatWorkflowExecutor,
    collect_validated_nat_result,
)
from inventory_lab.discovery.nat_tools import (
    NAT_HIDDEN_SEED_IDS_ENV,
    NatReadRedactedArtifactsInput,
    create_nat_trace_record,
    load_nat_workflow_config,
    nat_trace_log_path,
    read_redacted_artifacts,
    validate_nat_permissions,
    write_nat_trace_record,
)
from inventory_lab.discovery.planning import run_discover_plan_candidates
from inventory_lab.discovery.selector import EvidenceBackedSelector, write_selector_decision
from inventory_lab.discovery.task_packets import write_task_packet_for_selector_decision

REPO_ROOT = Path(__file__).resolve().parents[2]
NAT_CONFIG_DIR = REPO_ROOT / "configs" / "discovery" / "nat"
BASELINE_DISCOVERY_CONFIG = REPO_ROOT / "configs" / "discovery" / "baseline.yaml"


class MockNatExecutor:
    """Schema-valid NAT executor mock used only by regression tests."""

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
        config = load_nat_workflow_config(workflow_config_path)
        hidden = hidden_seed_ids or []
        if config.purpose == "suggest":
            idea_budget = int((workflow_input or {}).get("idea_budget", 2))
            store = DiscoveryArtifactStore(run_dir)
            ideas = [
                create_idea_record(
                    idea_id=f"idea_mock_{idx}",
                    created_at="2026-05-06T00:00:00+00:00",
                    source="mock_nat",
                    mechanism=f"mock NAT idea {idx}",
                    expected_kpi_impact={"mean_total_cost": "decrease"},
                    novelty_diversity_tag=f"tag_{idx}",
                    risk="low",
                    mutation_surface=["candidate_policy"],
                    evaluation_cost_estimate={"gate": "search"},
                    prior_evidence_artifact_ids=input_artifact_ids,
                )
                for idx in range(idea_budget)
            ]
            write_idea_records(store, ideas, hidden_seed_ids=hidden)
        elif config.purpose == "plan_candidates":
            from inventory_lab.discovery.ideas import load_idea_records

            store = DiscoveryArtifactStore(run_dir)
            ideas = load_idea_records(run_dir)
            requested = set((workflow_input or {}).get("idea_ids", []))
            if requested:
                ideas = [idea for idea in ideas if idea.idea_id in requested]
            user_preferences: dict[str, Any] = {
                "prefer_tags": (workflow_input or {}).get("user_preference_tags", [])
            }
            if (workflow_input or {}).get("interactive"):
                user_preferences.update(
                    {
                        "interactive": True,
                        "interactive_selected_idea_ids": [idea.idea_id for idea in ideas],
                        "selection_source": "human_cli",
                    }
                )
            decision = EvidenceBackedSelector(
                idea_budget=int((workflow_input or {}).get("idea_budget", 2)),
                candidate_budget=int((workflow_input or {}).get("candidate_budget", 1)),
            ).select(
                ideas=ideas,
                input_artifact_ids=input_artifact_ids,
                user_preferences=user_preferences,
            )
            if (workflow_input or {}).get("combine") and len(ideas) >= 2:
                combination = plan_idea_combination(
                    ideas,
                    allowed_mutation_surface=["candidate_policy", "candidate_config"],
                    created_at=decision.created_at,
                )
                write_combination_plan(store, combination, hidden_seed_ids=hidden)
                decision = EvidenceBackedSelector(
                    idea_budget=int((workflow_input or {}).get("idea_budget", 2)),
                    candidate_budget=int((workflow_input or {}).get("candidate_budget", 1)),
                ).select(
                    ideas=ideas,
                    input_artifact_ids=input_artifact_ids,
                    user_preferences=user_preferences,
                    combination_plan_id=combination.combination_plan_id,
                    ablation_plan=combination.ablation_plan,
                    created_at=decision.created_at,
                )
            write_selector_decision(store, decision, hidden_seed_ids=hidden)
            discovery_config_path = Path(
                (workflow_input or {}).get(
                    "discovery_config_path",
                    BASELINE_DISCOVERY_CONFIG,
                )
            )
            write_task_packet_for_selector_decision(
                discovery_config_path,
                run_dir=run_dir,
                selector_decision=decision,
                ideas=ideas,
            )
        elif config.purpose == "analyze":
            from inventory_lab.discovery.analysis import _write_analysis_artifacts_for_mock

            _write_analysis_artifacts_for_mock(
                run_dir,
                candidate_ids=(workflow_input or {}).get("candidate_ids", []),
                all_evaluated=bool((workflow_input or {}).get("all_evaluated", False)),
                human_notes=(workflow_input or {}).get("human_notes"),
            )
        elif config.purpose == "promote":
            from inventory_lab.discovery.promotion import (
                _write_champion_promotion_artifacts_for_mock,
            )

            output_dir = (workflow_input or {}).get("output_dir")
            _write_champion_promotion_artifacts_for_mock(
                run_dir,
                candidate_node_id=str((workflow_input or {})["candidate_node_id"]),
                output=Path(output_dir) if output_dir is not None else None,
                validation_commands=list((workflow_input or {}).get("validation_commands", [])),
                risks=list((workflow_input or {}).get("risks", [])),
            )
        _write_succeeded_traces(
            workflow_config_path,
            run_dir=run_dir,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            proposed_command_or_task=proposed_command_or_task,
            hidden_seed_ids=hidden,
        )
        return collect_validated_nat_result(
            config,
            workflow_config_path=workflow_config_path,
            run_dir=run_dir,
            output_artifact_ids=output_artifact_ids,
            hidden_seed_ids=hidden,
        )


def _write_succeeded_traces(
    workflow_config_path: Path,
    *,
    run_dir: Path,
    input_artifact_ids: list[str],
    output_artifact_ids: list[str],
    proposed_command_or_task: str,
    hidden_seed_ids: list[int],
) -> list[NatTraceRecord]:
    config = load_nat_workflow_config(workflow_config_path)
    store = DiscoveryArtifactStore(run_dir)
    traces: list[NatTraceRecord] = []
    for step in config.workflow.steps:
        function_config = config.functions[step.function]
        profile = config.llms.get(step.llm or "")
        trace = create_nat_trace_record(
            config,
            workflow_config_path=workflow_config_path,
            agent_role=step.agent_role,
            function_name=step.function,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            proposed_command_or_task=proposed_command_or_task,
            status="succeeded",
            timestamp="2026-05-06T00:00:00+00:00",
            model_profile=profile.model_name if profile is not None else None,
            endpoint_class=profile.endpoint_class if profile is not None else "nat",
            permissions=function_config.permissions,
            redaction_status="passed",
        )
        write_nat_trace_record(store, config, trace, hidden_seed_ids=hidden_seed_ids)
        traces.append(trace)
    return traces


def test_nat_workflow_configs_validate_registered_functions_and_fail_closed() -> None:
    configs = {
        path.name: load_nat_workflow_config(path) for path in sorted(NAT_CONFIG_DIR.glob("*.yaml"))
    }

    assert set(configs) == {
        "analyze.yaml",
        "base_models.yaml",
        "discovery_loop.yaml",
        "plan_candidates.yaml",
        "promote.yaml",
        "suggest.yaml",
    }
    base = configs["base_models.yaml"]
    assert base.llms["super"].model_name == "nvidia/nvidia/nemotron-3-super-v3"
    assert base.llms["nano"].model_name == "nvidia/nvidia/Nemotron-3-Nano-30B-A3B"
    assert base.llms["chatgpt"].model_name == "openai/openai/gpt-5.5"
    for config in configs.values():
        assert config.phase == 8
        assert config.fail_closed is True
        assert config.telemetry_mode == "metadata_only"
        for function in config.functions.values():
            assert function.input_model.startswith("Nat")
            assert function.output_model.startswith("Nat")
        for profile in config.llms.values():
            assert profile.credential_env in {None, "inf_key"}
            assert "secret" not in json.dumps(profile.model_dump(mode="json"), sort_keys=True)


def test_nat_permission_validation_fails_closed() -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")

    validate_nat_permissions(config, ["read_artifacts", "write_ideas"])
    with pytest.raises(ValueError, match="missing required permission"):
        validate_nat_permissions(config, ["write_task_packets"])


def test_nat_trace_record_round_trips_and_seed_scan_fails_closed(tmp_path: Path) -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")
    store = DiscoveryArtifactStore(tmp_path)
    trace = create_nat_trace_record(
        config,
        workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
        agent_role="hypothesis_agent",
        function_name="write_idea_record",
        input_artifact_ids=["baseline/baseline_evidence_pack.json"],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        proposed_command_or_task="discover-suggest",
        status="succeeded",
        timestamp="2026-05-06T00:00:00+00:00",
    )

    path = write_nat_trace_record(store, config, trace, hidden_seed_ids=[999_991])
    loaded = store.read_jsonl(nat_trace_log_path(config), NatTraceRecord)

    assert path == store.path_for(nat_trace_log_path(config))
    assert [item.model_dump(mode="json") for item in loaded] == [trace.model_dump(mode="json")]

    leaked = trace.model_copy(
        update={"proposed_command_or_task": "do not expose hidden seed 999991"}
    )
    with pytest.raises(DiscoveryArtifactSeedLeakError):
        write_nat_trace_record(store, config, leaked, hidden_seed_ids=[999_991])


def test_live_nat_executor_fails_closed_when_runtime_command_missing(tmp_path: Path) -> None:
    executor = NatWorkflowExecutor(nat_command="inventory-lab-missing-nat-command")

    with pytest.raises(NatWorkflowExecutionError, match="NAT CLI command is unavailable"):
        executor.run(
            NAT_CONFIG_DIR / "suggest.yaml",
            run_dir=tmp_path,
            input_artifact_ids=["baseline/baseline_evidence_pack.json"],
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            proposed_command_or_task="discover-suggest",
        )


def test_collect_validated_nat_result_rejects_planned_fallback_or_failed_traces(
    tmp_path: Path,
) -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")
    store = DiscoveryArtifactStore(tmp_path)
    trace = create_nat_trace_record(
        config,
        workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
        agent_role="hypothesis_agent",
        function_name="write_idea_record",
        input_artifact_ids=["baseline/baseline_evidence_pack.json"],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        proposed_command_or_task="discover-suggest",
        status="planned",
        timestamp="2026-05-06T00:00:00+00:00",
    )
    write_nat_trace_record(store, config, trace)

    with pytest.raises(NatWorkflowExecutionError, match="non-succeeded"):
        collect_validated_nat_result(
            config,
            workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
            run_dir=tmp_path,
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            hidden_seed_ids=[],
        )


def test_collect_validated_nat_result_requires_declared_trace_outputs(
    tmp_path: Path,
) -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")
    _write_succeeded_traces(
        NAT_CONFIG_DIR / "suggest.yaml",
        run_dir=tmp_path,
        input_artifact_ids=["baseline/baseline_evidence_pack.json"],
        output_artifact_ids=["nat_trace"],
        proposed_command_or_task="discover-suggest",
        hidden_seed_ids=[],
    )

    with pytest.raises(NatWorkflowExecutionError, match="required output artifact ID"):
        collect_validated_nat_result(
            config,
            workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
            run_dir=tmp_path,
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            hidden_seed_ids=[],
        )


def test_collect_validated_nat_result_rejects_undeclared_trace_permissions(
    tmp_path: Path,
) -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")
    store = DiscoveryArtifactStore(tmp_path)
    for step in config.workflow.steps:
        function_config = config.functions[step.function]
        profile = config.llms.get(step.llm or "")
        permissions = list(function_config.permissions)
        if step.function == "write_idea_record":
            permissions.append("draft_promotion")
        trace = create_nat_trace_record(
            config,
            workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
            agent_role=step.agent_role,
            function_name=step.function,
            input_artifact_ids=["baseline/baseline_evidence_pack.json"],
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            proposed_command_or_task="discover-suggest",
            status="succeeded",
            timestamp="2026-05-06T00:00:00+00:00",
            model_profile=profile.model_name if profile is not None else None,
            endpoint_class=profile.endpoint_class if profile is not None else "nat",
            permissions=permissions,
            redaction_status="passed",
        )
        write_nat_trace_record(store, config, trace)

    with pytest.raises(NatWorkflowExecutionError, match="undeclared permission"):
        collect_validated_nat_result(
            config,
            workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
            run_dir=tmp_path,
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            hidden_seed_ids=[],
        )


def test_discover_suggest_and_plan_candidates_require_executor_artifacts(
    tmp_path: Path,
) -> None:
    executor = MockNatExecutor()
    suggest = run_discover_suggest(
        BASELINE_DISCOVERY_CONFIG,
        output=tmp_path / "run",
        idea_budget=2,
        nat_executor=executor,
    )
    plan = run_discover_plan_candidates(
        BASELINE_DISCOVERY_CONFIG,
        run_dir=suggest.run_dir,
        idea_budget=2,
        candidate_budget=1,
        nat_executor=executor,
    )

    assert suggest.nat_result.trace_path.name == "discovery_nat_suggest.jsonl"
    assert all(trace.status == "succeeded" for trace in suggest.nat_result.traces)
    assert plan.nat_result.trace_path.name == "discovery_nat_plan_candidates.jsonl"
    assert all(trace.status == "succeeded" for trace in plan.nat_result.traces)
    assert plan.selector_decision_path.exists()
    assert plan.task_packet_bundle is not None


def test_discovery_config_accepts_mandatory_nat_and_rejects_forbidden_permission() -> None:
    raw = yaml.safe_load(BASELINE_DISCOVERY_CONFIG.read_text(encoding="utf-8"))
    config = DiscoveryConfig.model_validate(raw)

    assert config.nat is not None
    assert config.nat.workflow_config == Path("configs/discovery/nat/discovery_loop.yaml")

    raw["nat"]["permissions"].append("change_simulator")
    with pytest.raises(ValueError, match="forbidden NAT permission"):
        DiscoveryConfig.model_validate(raw)


def test_read_redacted_artifacts_hides_hidden_seed_and_paths(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    hidden_path = "summaries/hidden_promotion_999991/summary.json"
    store.write_json(
        hidden_path,
        {
            "seed": 999_991,
            "path": "artifacts/discovery/run/hidden_promotion/999991.pt",
            "stress": "hidden_stress/scenario.yaml",
        },
    )

    summaries = read_redacted_artifacts(
        store,
        [hidden_path],
        hidden_seed_ids=[999_991],
    )
    rendered = json.dumps(summaries, sort_keys=True)

    assert summaries[0]["redacted"] is True
    assert "999991" not in rendered
    assert "hidden_promotion" not in rendered
    assert "hidden_stress" not in rendered


def test_registered_read_redacted_artifacts_uses_trusted_hidden_seed_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    artifact_path = "summaries/promotion_summary.json"
    store.write_json(
        artifact_path,
        {"seed": 2101, "note": "promotion evidence for seed 2101"},
    )
    monkeypatch.setenv(NAT_HIDDEN_SEED_IDS_ENV, json.dumps([2101]))

    payload = NatReadRedactedArtifactsInput(
        run_dir=str(tmp_path),
        input_artifacts=[
            {
                "artifact_id": artifact_path,
                "artifact_kind": "score",
            }
        ],
    )
    summaries = _read_redacted_artifacts_for_payload(payload)
    rendered = json.dumps(summaries, sort_keys=True)

    assert summaries[0]["redacted"] is True
    assert "2101" not in rendered
