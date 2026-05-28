"""Mandatory live-NAT config, trace, and executor-boundary tests."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError, model_validator

import inventory_lab.discovery.nat_register as nat_register
import inventory_lab.discovery.planning as discovery_planning
from inventory_lab.config.discovery import DiscoveryConfig
from inventory_lab.discovery import context_pack as discovery_context_pack
from inventory_lab.discovery.artifacts import (
    DiscoveryArtifactSeedLeakError,
    DiscoveryArtifactStore,
)
from inventory_lab.discovery.combination import plan_idea_combination, write_combination_plan
from inventory_lab.discovery.constants import OPENCODE_REQUIRED_CODING_PROFILE
from inventory_lab.discovery.ideas import (
    _build_nat_suggest_input_artifacts,
    create_idea_record,
    run_discover_suggest,
    write_idea_records,
)
from inventory_lab.discovery.models import (
    AgentTraceRecord,
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    DiscoveryContextPack,
    NatTraceRecord,
    OpenCodeJobManifest,
    OpenCodeRunRecord,
    SelectorDecision,
)
from inventory_lab.discovery.nat_register import (
    _analysis_report_from_nat_payload,
    _artifact_refs,
    _bind_runtime_owned_promotion_output_dir,
    _build_model_prompt,
    _extract_json_object,
    _idea_records_from_nat_payload,
    _opencode_manifest_from_nat_payload,
    _read_redacted_artifacts_for_payload,
    _review_record_from_nat_payload,
    _selector_decision_from_nat_payload,
    _task_packet_from_nat_payload,
    _trace_record_from_nat_payload,
    _validate_step_payload_against_runtime_context,
    _validation_error_summary,
    _validation_feedback,
)
from inventory_lab.discovery.nat_runner import (
    NatWorkflowExecutionError,
    NatWorkflowExecutionResult,
    NatWorkflowExecutor,
    collect_validated_nat_result,
    materialize_native_nat_config,
)
from inventory_lab.discovery.nat_tools import (
    NAT_HIDDEN_SEED_IDS_ENV,
    NatAnalysisReportInput,
    NatEvaluationCommandIntent,
    NatEvaluationIntentInput,
    NatOpenCodeJobManifestInput,
    NatPromotionDraftInput,
    NatPromptArtifactInput,
    NatReadRedactedArtifactsInput,
    NatReviewRecordInput,
    NatSelectorDecisionInput,
    NatTaskPacketInput,
    NatTraceWriteInput,
    NatWorkflowConfig,
    NatWriteIdeaRecordInput,
    create_nat_trace_record,
    load_nat_workflow_config,
    nat_trace_log_path,
    read_redacted_artifacts,
    validate_nat_permissions,
    write_nat_trace_record,
)
from inventory_lab.discovery.opencode_contract import OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH
from inventory_lab.discovery.planning import run_discover_plan_candidates
from inventory_lab.discovery.seed_visibility import find_seed_id_leaks
from inventory_lab.discovery.selector import EvidenceBackedSelector, write_selector_decision
from inventory_lab.discovery.task_packets import write_task_packet_for_selector_decision

REPO_ROOT = Path(__file__).resolve().parents[2]
NAT_CONFIG_DIR = REPO_ROOT / "configs" / "discovery" / "nat"
BASELINE_DISCOVERY_CONFIG = REPO_ROOT / "configs" / "discovery" / "baseline.yaml"
NOW = "2026-05-06T00:00:00+00:00"


def _runtime_hot_path_contract(max_ratio: float = 17.5) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "contract_name": "runtime_gpu_hot_path",
        "budget_source": "validated DiscoveryConfig.runtime_gpu_hot_path.budget",
        "gate_name": "runtime_gpu_hot_path",
        "gate_kind": "runtime_gpu_hot_path",
        "seed_split": "search",
        "timeout_sec": 12,
        "memory_bytes": -1,
        "device": "cpu",
        "device_source": None,
        "num_envs": 2,
        "episode_horizon": 1,
        "max_act_time_ratio": max_ratio,
        "act_timing_warmup": 2,
        "act_timing_repeats": 4,
        "runtime_sync_policy": "cpu_diagnostic",
        "ratio_budget_metric": "candidate_to_baseline_ratio",
        "timing_source": "cuda_event_or_cpu_perf_counter",
        "cuda_timing_source": "cuda_event",
        "cpu_timing_source": "cpu_perf_counter",
        "cuda_runtime_category": "cuda_runtime_sync_probe",
        "cpu_runtime_category": "cpu_runtime_diagnostic",
        "gpu_synchronization_evidence_required": True,
        "cpu_timing_is_diagnostic_only": True,
        "gpu_claim_requires_cuda_event": True,
        "enforced_failure_category": "hidden_cpu_sync",
    }


def _concrete_opencode_prompt_markdown(prefix: str = "# Candidate Implementation") -> str:
    return (
        f"{prefix}\n\n"
        "Implement candidate.py and candidate_metadata.json. Define CandidatePolicy "
        "and CANDIDATE_METADATA. Read task_packet.json and "
        "candidate_metadata_template.json before writing outputs. Implement "
        "metadata using task_packet.json expected_outputs.required_metadata_fields. "
        "reset(*, batch_size: int, device: str). act(observation, context). "
        "The observation is a flat 2-D torch.Tensor. "
        "Use context.action_dim as the action-width source of truth. "
        "runtime_gpu_hot_path budget from validated "
        "DiscoveryConfig.runtime_gpu_hot_path.budget: max_act_time_ratio=17.5, "
        "act_timing_warmup=2, act_timing_repeats=4, "
        "runtime_sync_policy=cpu_diagnostic. CUDA-visible timing uses "
        "cuda_event and gpu_synchronization_evidence=true; "
        "CPU timing is diagnostic only and records cpu_runtime_diagnostic. "
        "If the metadata template names a neural "
        "policy-search representation, use a torch.nn.Module-backed policy. "
        "Do not use .cpu(), .numpy(), .item(), "
        "tolist(), tensor truthiness, tensor-to-Python conversion, "
        "per-environment Python loops, filesystem, network, subprocess, or "
        "agent calls in act()."
    )


def _nat_test_task_packet(task_packet_id: str = "task_001") -> CodingTaskPacket:
    return CodingTaskPacket(
        task_packet_id=task_packet_id,
        created_at=NOW,
        prompt_id="prompt_001",
        idea_ids=["idea_001"],
        selector_decision_id="selector_001",
        baseline_pack_id="baseline_pack_001",
        allowed_mutation_surface=["candidate_policy"],
        candidate_api_contract={"action_shape": "(B, |F|)"},
        candidate_metadata_template={"family": "direct_policy"},
        expected_outputs={
            "candidate_file": "candidate.py",
            "candidate_metadata_file": "candidate_metadata.json",
        },
        artifact_output_dir=f"candidates/{task_packet_id}",
        review_gate_requirements={"static_scan": True},
        evaluation_plan={"gate": "static_scan"},
        governance_constraints={"no_simulator_semantic_changes": True},
        task_packet_hash="hash-task",
        prompt_hash="hash-prompt",
        input_artifact_hashes={f"task_packets/{task_packet_id}.json": "hash-task"},
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
    )


def _nat_test_manifest(run_dir: Path, task_packet_id: str = "task_001") -> OpenCodeJobManifest:
    required_outputs = {
        "candidate_module": "candidate.py",
        "candidate_metadata": "candidate_metadata.json",
        "run_log": "run/opencode.log",
        "file_hash_manifest": "run/file_hashes.json",
    }
    return OpenCodeJobManifest(
        manifest_id=f"opencode_job_{task_packet_id}",
        created_at=NOW,
        task_packet_id=task_packet_id,
        prompt_hash="hash-prompt",
        input_artifact_hashes={f"task_packets/{task_packet_id}.json": "hash-task"},
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
        run_dir=str(run_dir),
        workspace_path=str(run_dir / "opencode" / task_packet_id),
        timeout_sec=300,
        command_template_hash="hash-command-template",
        redaction_status="not_scanned",
        required_outputs=required_outputs,
        allowed_output_paths=[*required_outputs.values(), "notes.md"],
        validation_intent={"review": "discover-review", "evaluation": "discover-evaluate"},
    )


def _nat_test_output_summary(
    manifest: OpenCodeJobManifest,
) -> CandidateWorkspaceOutputSummary:
    output_hashes = {
        "candidate.py": "hash-candidate",
        "candidate_metadata.json": "hash-metadata",
        "run/opencode.log": "hash-log",
        "run/file_hashes.json": "hash-manifest",
    }
    return CandidateWorkspaceOutputSummary(
        output_summary_id=f"{manifest.manifest_id}_outputs",
        task_packet_id=manifest.task_packet_id,
        prompt_hash=manifest.prompt_hash,
        input_artifact_hashes=manifest.input_artifact_hashes,
        coding_agent_profile=manifest.coding_agent_profile,
        run_dir=manifest.run_dir,
        workspace_path=manifest.workspace_path,
        timeout_sec=manifest.timeout_sec,
        command_template_hash=manifest.command_template_hash,
        redaction_status="passed",
        candidate_module_path="candidate.py",
        candidate_metadata_path="candidate_metadata.json",
        run_log_path="run/opencode.log",
        file_hash_manifest_path="run/file_hashes.json",
        opencode_session_output_reference="run/opencode_session.jsonl",
        opencode_session_output_hash="hash-session",
        validation_intent=manifest.validation_intent,
        accepted_output_paths=sorted(output_hashes),
        output_hashes=output_hashes,
    )


def _nat_test_run_record(
    manifest: OpenCodeJobManifest,
    output_summary: CandidateWorkspaceOutputSummary,
) -> OpenCodeRunRecord:
    return OpenCodeRunRecord(
        run_record_id=f"{manifest.manifest_id}_run",
        manifest_id=manifest.manifest_id,
        task_packet_id=manifest.task_packet_id,
        prompt_hash=manifest.prompt_hash,
        input_artifact_hashes=manifest.input_artifact_hashes,
        coding_agent_profile=manifest.coding_agent_profile,
        run_dir=manifest.run_dir,
        workspace_path=manifest.workspace_path,
        timeout_sec=manifest.timeout_sec,
        command_template_hash=manifest.command_template_hash,
        redaction_status="passed",
        status="succeeded",
        started_at=NOW,
        completed_at=NOW,
        exit_code=0,
        timeout_exceeded=False,
        run_log_path=output_summary.run_log_path,
        file_hash_manifest_path=output_summary.file_hash_manifest_path,
        opencode_session_output_reference=output_summary.opencode_session_output_reference,
        opencode_session_output_hash=output_summary.opencode_session_output_hash,
        validation_intent=manifest.validation_intent,
        accepted_output_paths=output_summary.accepted_output_paths,
        output_hashes=output_summary.output_hashes,
        output_summary=output_summary,
    )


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
        store = DiscoveryArtifactStore(run_dir)
        trace_path = store.path_for(nat_trace_log_path(config))
        trace_start_index = (
            sum(1 for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip())
            if trace_path.exists()
            else 0
        )
        if config.purpose == "suggest":
            idea_budget = int((workflow_input or {}).get("idea_budget", 2))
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
            from inventory_lab.discovery.ideas import IdeaCatalog

            context_pack_artifact_id = str(
                (workflow_input or {}).get("context_pack_artifact_id") or input_artifact_ids[0]
            )
            context_pack = store.read_json(context_pack_artifact_id, DiscoveryContextPack)
            requested = list(
                (workflow_input or {}).get("idea_ids")
                or [entry.idea_id for entry in context_pack.idea_catalog]
            )
            catalog = IdeaCatalog(run_dir)
            selected_ids = requested[: int((workflow_input or {}).get("idea_budget", 2))]
            ideas = catalog.records_for_ids(
                selected_ids,
                max_items=max(1, len(selected_ids)),
            ).ideas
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
            )
        elif config.purpose == "analyze":
            from inventory_lab.discovery.analysis import _write_analysis_artifacts_for_mock

            _write_analysis_artifacts_for_mock(
                run_dir,
                candidate_ids=(workflow_input or {}).get("candidate_ids", []),
                all_evaluated=bool((workflow_input or {}).get("all_evaluated", False)),
                human_notes=(workflow_input or {}).get("human_notes"),
                analysis_evidence_pack_ref=(workflow_input or {}).get("analysis_evidence_pack_ref"),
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
            workflow_input=workflow_input or {},
        )
        return collect_validated_nat_result(
            config,
            workflow_config_path=workflow_config_path,
            run_dir=run_dir,
            output_artifact_ids=output_artifact_ids,
            hidden_seed_ids=hidden,
            trace_start_index=trace_start_index,
        )


def _write_succeeded_traces(
    workflow_config_path: Path,
    *,
    run_dir: Path,
    input_artifact_ids: list[str],
    output_artifact_ids: list[str],
    proposed_command_or_task: str,
    hidden_seed_ids: list[int],
    workflow_input: dict[str, Any] | None = None,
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
            telemetry=_context_pack_trace_telemetry(workflow_input or {}),
        )
        write_nat_trace_record(store, config, trace, hidden_seed_ids=hidden_seed_ids)
        traces.append(trace)
    return traces


def _context_pack_trace_telemetry(workflow_input: dict[str, Any]) -> dict[str, Any]:
    telemetry: dict[str, Any] = {}
    context_pack_id = workflow_input.get("context_pack_id")
    context_pack_hash = workflow_input.get("context_pack_hash")
    if isinstance(context_pack_id, str) and isinstance(context_pack_hash, str):
        telemetry.update(
            {
                "context_pack_id": context_pack_id,
                "context_pack_hash": context_pack_hash,
                "input_hash": context_pack_hash,
            }
        )
    analysis_evidence_pack_id = workflow_input.get("analysis_evidence_pack_id")
    analysis_evidence_pack_hash = workflow_input.get("analysis_evidence_pack_hash")
    if isinstance(analysis_evidence_pack_id, str) and isinstance(
        analysis_evidence_pack_hash,
        str,
    ):
        telemetry.update(
            {
                "analysis_evidence_pack_id": analysis_evidence_pack_id,
                "analysis_evidence_pack_hash": analysis_evidence_pack_hash,
                "evidence_pack_hash": analysis_evidence_pack_hash,
                "input_hash": telemetry.get("input_hash", analysis_evidence_pack_hash),
            }
        )
    promotion_input_artifacts = workflow_input.get("promotion_input_artifacts")
    if isinstance(promotion_input_artifacts, list):
        normalized = [
            {
                "artifact_id": item.get("artifact_id"),
                "hash": item.get("hash"),
                "hash_basis": item.get("hash_basis"),
                "artifact_kind": item.get("artifact_kind"),
                "candidate_visible": item.get("candidate_visible"),
            }
            for item in promotion_input_artifacts
            if isinstance(item, dict) and isinstance(item.get("artifact_id"), str)
        ]
        if normalized:
            telemetry["promotion_input_artifacts"] = normalized
            telemetry["input_artifact_hashes"] = {
                item["artifact_id"]: item["hash"]
                for item in normalized
                if isinstance(item.get("hash"), str)
            }
    return telemetry


def test_nat_workflow_configs_validate_registered_functions_and_fail_closed() -> None:
    configs = {
        path.name: load_nat_workflow_config(path) for path in sorted(NAT_CONFIG_DIR.glob("*.yaml"))
    }

    assert set(configs) == {
        "analyze.yaml",
        "base_models.yaml",
        "discovery_loop.yaml",
        "implement_candidate.yaml",
        "plan_candidates.yaml",
        "promote.yaml",
        "suggest.yaml",
    }
    base = configs["base_models.yaml"]
    assert base.llms["super"].model_name == "nvidia/nvidia/nemotron-3-super-v3"
    assert base.llms["nano"].model_name == "nvidia/nvidia/Nemotron-3-Nano-30B-A3B"
    assert base.llms["chatgpt"].model_name == "openai/openai/gpt-5.5"
    implement = configs["implement_candidate.yaml"]
    assert (
        implement.llms["candidate_implementation_agent"].model_name
        == OPENCODE_REQUIRED_CODING_PROFILE
    )
    assert "prepare_opencode_job_manifest" in implement.functions
    plan = configs["plan_candidates.yaml"]
    # No NAT profile pins `max_tokens`; the inference endpoint's default budget
    # is used so structured outputs are never truncated by a low repo cap.
    for profile in plan.llms.values():
        assert profile.max_tokens is None
    assert plan.input_artifacts == ["context_pack"]
    assert plan.llms["coding_task_packet_agent"].model_name == "nvidia/nvidia/nemotron-3-super-v3"
    assert plan.llms["coding_task_packet_agent"].timeout_sec == 240
    assert plan.functions["read_redacted_artifacts"].input_artifact_kinds == ["context_pack"]
    assert "idea_record" not in plan.input_artifacts
    assert "candidate_evidence_pack" not in plan.input_artifacts
    analyze = configs["analyze.yaml"]
    assert analyze.input_artifacts == ["analysis_evidence_pack"]
    assert analyze.functions["read_redacted_artifacts"].input_artifact_kinds == [
        "analysis_evidence_pack"
    ]
    assert "score" not in analyze.input_artifacts
    assert "review_record" not in analyze.input_artifacts
    loop = configs["discovery_loop.yaml"]
    assert "context_pack" in loop.input_artifacts
    assert loop.llms["coding_task_packet_agent"].model_name == "nvidia/nvidia/nemotron-3-super-v3"
    assert loop.llms["coding_task_packet_agent"].timeout_sec == 240
    assert "analysis_evidence_pack" in loop.input_artifacts
    assert "candidate_evidence_pack" not in loop.input_artifacts
    assert "score" not in loop.input_artifacts
    assert loop.functions["write_analysis_report"].input_artifact_kinds == [
        "analysis_evidence_pack"
    ]
    # All `nemotron-3-super-v3` (super) profiles are pinned to the longer 240s
    # timeout so heavy structured-output decodes (select_hypotheses,
    # write_prompt_artifact, write_task_packet, write_analysis_report,
    # draft_promotion_package) don't hit the urllib transport timeout while the
    # generation is still in flight.
    super_profiles_240s = [
        configs["base_models.yaml"].llms["super"],
        configs["suggest.yaml"].llms["hypothesis_agent"],
        configs["analyze.yaml"].llms["analysis_agent"],
        configs["promote.yaml"].llms["promotion_drafter"],
        configs["plan_candidates.yaml"].llms["selector_agent"],
        configs["plan_candidates.yaml"].llms["prompt_agent"],
        configs["plan_candidates.yaml"].llms["coding_task_packet_agent"],
        configs["discovery_loop.yaml"].llms["selector"],
        configs["discovery_loop.yaml"].llms["prompt_agent"],
        configs["discovery_loop.yaml"].llms["coding_task_packet_agent"],
        configs["discovery_loop.yaml"].llms["analysis_agent"],
    ]
    for profile in super_profiles_240s:
        assert profile.model_name == "nvidia/nvidia/nemotron-3-super-v3"
        assert profile.timeout_sec == 240
    for config in configs.values():
        assert config.phase == 8
        assert config.fail_closed is True
        assert config.telemetry_mode == "metadata_only"
        for function in config.functions.values():
            assert function.input_model.startswith("Nat")
            assert function.output_model.startswith("Nat")
        for profile in config.llms.values():
            assert profile.credential_env in {None, "inf_key"}
            if profile.endpoint_class in {"nvidia_inference_api", "nim"}:
                assert profile.structured_output == "guided_json"
            else:
                assert profile.structured_output == "json_schema"
            assert "secret" not in json.dumps(profile.model_dump(mode="json"), sort_keys=True)


def test_selector_payload_context_validation_rejects_ids_outside_context_pack() -> None:
    with pytest.raises(ValueError, match="outside the bounded context pack"):
        _validate_step_payload_against_runtime_context(
            input_model_name="NatSelectorDecisionInput",
            runtime_inputs={"idea_ids": ["idea_current_a", "idea_current_b"]},
            payload={
                "selector_decision": {
                    "selected_idea_ids": ["idea_current_a", "idea_stale"],
                    "rejected_alternatives": ["idea_current_b"],
                }
            },
        )


def test_extract_json_object_rejects_invalid_top_level_json_before_nested_object() -> None:
    with pytest.raises(ValueError, match="invalid JSON object"):
        _extract_json_object(
            '{"analysis_report": {"input_review_hash": "a" * 64}, '
            '"input_artifacts": [{"artifact_id": "ctx", "artifact_kind": "context"}]}'
        )


def test_nat_permission_validation_fails_closed() -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")

    validate_nat_permissions(config, ["read_artifacts", "write_ideas"])
    with pytest.raises(ValueError, match="missing required permission"):
        validate_nat_permissions(config, ["write_task_packets"])


def test_nat_runtime_config_materializes_native_schema(tmp_path: Path) -> None:
    config_path = NAT_CONFIG_DIR / "suggest.yaml"
    config = load_nat_workflow_config(config_path)

    native_path = materialize_native_nat_config(
        config,
        workflow_config_path=config_path,
        run_dir=tmp_path,
    )
    native = yaml.safe_load(native_path.read_text(encoding="utf-8"))

    assert native_path == tmp_path / "nat" / "runtime" / "discovery_nat_suggest.yaml"
    assert set(native) == {"functions", "llms", "workflow"}
    assert native["functions"]["read_redacted_artifacts"]["_type"] == "read_redacted_artifacts"
    assert native["functions"]["write_idea_record"]["_type"] == "write_idea_record"
    assert native["llms"]["hypothesis_agent"]["_type"] == "nim"
    assert native["llms"]["hypothesis_agent"]["base_url"] == "https://inference-api.nvidia.com/v1"
    assert native["llms"]["hypothesis_agent"]["api_key"] == "${inf_key}"
    assert native["workflow"] == {
        "_type": "inventory_lab_discovery_workflow",
        "workflow_config_path": str(config_path.resolve()),
    }

    from nat.data_models.config import Config
    from nat.runtime.loader import PluginTypes, discover_and_register_plugins
    from nat.utils.data_models.schema_validator import validate_schema

    discover_and_register_plugins(PluginTypes.CONFIG_OBJECT)
    validate_schema(native, Config)
    for path in sorted(NAT_CONFIG_DIR.glob("*.yaml")):
        materialized = materialize_native_nat_config(
            load_nat_workflow_config(path),
            workflow_config_path=path,
            run_dir=tmp_path / path.stem,
        )
        validate_schema(yaml.safe_load(materialized.read_text(encoding="utf-8")), Config)


def test_suggest_runtime_artifact_refs_use_readable_run_relative_paths(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    baseline_dir = run_dir / "baseline"
    baseline_dir.mkdir(parents=True)
    baseline_pack = baseline_dir / "baseline_evidence_pack.json"
    resolved_config = baseline_dir / "resolved_discovery_config.json"
    baseline_pack.write_text('{"baseline_pack_id": "baseline_pack_001"}\n', encoding="utf-8")
    resolved_config.write_text('{"name": "resolved_discovery_config"}\n', encoding="utf-8")

    input_artifact_ids = _build_nat_suggest_input_artifacts(
        discovery_config_path=BASELINE_DISCOVERY_CONFIG,
        output=run_dir,
        baseline_pack=baseline_pack,
    )
    refs = _artifact_refs(
        [str(run_dir / artifact_id) for artifact_id in input_artifact_ids],
        ["baseline_evidence_pack", "discovery_config"],
        run_dir=run_dir,
    )
    payload = NatReadRedactedArtifactsInput(
        run_dir=str(run_dir),
        input_artifacts=refs,
    )

    summaries = _read_redacted_artifacts_for_payload(payload)

    assert input_artifact_ids == [
        "baseline/baseline_evidence_pack.json",
        "baseline/resolved_discovery_config.json",
    ]
    assert [ref["artifact_kind"] for ref in refs] == [
        "baseline_evidence_pack",
        "discovery_config",
    ]
    assert [ref["path"] for ref in refs] == input_artifact_ids
    assert [summary["artifact_id"] for summary in summaries] == input_artifact_ids


def test_nat_idea_proposals_materialize_repo_owned_record_metadata(tmp_path: Path) -> None:
    payload = NatWriteIdeaRecordInput(
        run_dir=str(tmp_path),
        input_artifacts=[
            {
                "artifact_id": "baseline/baseline_evidence_pack.json",
                "artifact_kind": "baseline_evidence_pack",
                "path": "baseline/baseline_evidence_pack.json",
            },
            {
                "artifact_id": "baseline/resolved_discovery_config.json",
                "artifact_kind": "discovery_config",
                "path": "baseline/resolved_discovery_config.json",
            },
        ],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        idea_records=[
            {
                "mechanism": (
                    "prioritize constrained downstream edges with candidate-local capacity context"
                ),
                "expected_kpi_impact": {"mean_total_cost": "decrease"},
                "novelty_diversity_tag": "centralized_mlp",
                "risk": "medium",
                "mutation_surface": ["candidate_policy"],
                "evaluation_cost_estimate": {"gate": "search"},
                "state_features": [
                    "on-hand inventory I[n,k]",
                    "pipeline inventory P[e,k,tau]",
                    "time within episode",
                ],
                "action_mapping": (
                    "score each eligible edge-SKU pair and emit nonnegative "
                    "shipment requests with shape (B, |F|)"
                ),
                "objective_kpi_hypothesis": {
                    "mean_total_cost": "decrease",
                    "fill_rate": "preserve_or_improve",
                },
                "evaluation_plan": [
                    "run static scan",
                    "compare TS1 search gate against configured sS baseline",
                    "ablate pipeline inventory features",
                ],
            }
        ],
    )

    ideas = _idea_records_from_nat_payload(payload)

    assert len(ideas) == 1
    idea = ideas[0]
    assert idea.status == "proposed"
    assert idea.created_at
    assert idea.idea_id.startswith("idea_centralized_mlp_")
    assert idea.idea_hash
    assert idea.source == (
        "nat:baseline/baseline_evidence_pack.json,baseline/resolved_discovery_config.json"
    )
    assert idea.prior_evidence_artifact_ids == [
        "baseline/baseline_evidence_pack.json",
        "baseline/resolved_discovery_config.json",
    ]
    assert idea.mdp_grounding is not None
    assert idea.mdp_grounding.state_features == [
        "on-hand inventory I[n,k]",
        "pipeline inventory P[e,k,tau]",
        "time within episode",
    ]
    assert "(B, |F|)" in idea.mdp_grounding.action_mapping


def test_nat_idea_record_input_rejects_untyped_legacy_payload_shape(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        NatWriteIdeaRecordInput(
            run_dir=str(tmp_path),
            input_artifacts=[
                {
                    "artifact_id": "baseline/baseline_evidence_pack.json",
                    "artifact_kind": "baseline_evidence_pack",
                    "path": "baseline/baseline_evidence_pack.json",
                }
            ],
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            idea_records=[
                {
                    "idea_id": "idea_1",
                    "mutation_target": "policy",
                    "description": "increase order quantity under local capacity",
                    "rationale": "baseline shows stockout pressure",
                    "tags": [],
                }
            ],
        )


def test_nat_idea_record_input_allows_multi_agent_training_vocabulary(
    tmp_path: Path,
) -> None:
    """RL training vocabulary in ``evaluation_plan`` must not block proposals.

    The simulator owns the single-policy MDP and the joint ``(B, |F|)`` action
    contract regardless of how the candidate is trained internally. Standard RL
    phrasing such as "PPO agent" or "multi-agent PPO" describes the training
    recipe, not the MDP, so it is allowed; see
    ``docs/algorithmic-discovery/inventory-mdp-policy-discovery.md``. This case
    is the recorded failure mode that previously stopped ``discover-suggest``
    after two LLM repair attempts.
    """
    payload = NatWriteIdeaRecordInput(
        run_dir=str(tmp_path),
        input_artifacts=[
            {
                "artifact_id": "baseline/baseline_evidence_pack.json",
                "artifact_kind": "baseline_evidence_pack",
                "path": "baseline/baseline_evidence_pack.json",
            }
        ],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        idea_records=[
            {
                "mechanism": (
                    "decentralized MLP per edge-SKU emitting nonnegative shipment "
                    "requests a[e,k] from local node features"
                ),
                "expected_kpi_impact": {"mean_total_cost": "decrease"},
                "novelty_diversity_tag": "decentralized_mlp",
                "risk": "may miss global optima",
                "mutation_surface": ["candidate_policy"],
                "evaluation_cost_estimate": {"gate": "search"},
                "state_features": ["on-hand inventory I[n,k]"],
                "action_mapping": (
                    "emit nonnegative edge-SKU shipment requests a[e,k] with shape (B, |F|)"
                ),
                "objective_kpi_hypothesis": {"mean_total_cost": "decrease"},
                "evaluation_plan": [
                    "fine-tune with independent PPO agents using simulator cost as reward",
                    "fine-tune with multi-agent PPO (critic shared, actors decentralized)",
                    "compare against configured sS baseline",
                ],
            }
        ],
    )

    plan = payload.idea_records[0].evaluation_plan
    assert any("PPO agents" in item for item in plan)
    assert any("multi-agent PPO" in item for item in plan)


def test_nat_idea_record_input_allows_inventory_node_coordination_risk(
    tmp_path: Path,
) -> None:
    payload = NatWriteIdeaRecordInput(
        run_dir=str(tmp_path),
        input_artifacts=[
            {
                "artifact_id": "baseline/baseline_evidence_pack.json",
                "artifact_kind": "baseline_evidence_pack",
                "path": "baseline/baseline_evidence_pack.json",
            }
        ],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        idea_records=[
            {
                "mechanism": (
                    "let each warehouse MLP emit nonnegative edge-SKU shipment requests "
                    "from on-hand inventory and pipeline features"
                ),
                "expected_kpi_impact": {"mean_total_cost": "decrease"},
                "novelty_diversity_tag": "decentralized_mlp",
                "risk": (
                    "The lack of explicit coordination between nodes may lead to "
                    "suboptimal replenishment under high demand variability."
                ),
                "mutation_surface": ["candidate_policy"],
                "evaluation_cost_estimate": {"gate": "search"},
                "state_features": ["on-hand inventory I[n,k]", "pipeline inventory P[e,k,tau]"],
                "action_mapping": (
                    "emit nonnegative edge-SKU shipment requests a[e,k] over eligible "
                    "pairs F with shape (B, |F|)"
                ),
                "objective_kpi_hypothesis": {"objective": "minimize simulator total cost"},
                "evaluation_plan": ["compare against configured sS baseline"],
            }
        ],
    )

    assert "coordination between nodes" in payload.idea_records[0].risk


def test_nat_idea_record_input_allows_agent_coordination_risk_language(
    tmp_path: Path,
) -> None:
    """Risk text that mentions agent coordination is allowed.

    Whether the candidate's *training* uses agent-coordination language does
    not redefine the simulator MDP, so the validator should not block it. The
    surviving guardrail in ``_FORBIDDEN_INVENTORY_SEMANTICS`` only targets
    backorder-state contamination of the lost-sales-only simulator.
    """
    payload = NatWriteIdeaRecordInput(
        run_dir=str(tmp_path),
        input_artifacts=[
            {
                "artifact_id": "baseline/baseline_evidence_pack.json",
                "artifact_kind": "baseline_evidence_pack",
                "path": "baseline/baseline_evidence_pack.json",
            }
        ],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        idea_records=[
            {
                "mechanism": "prioritize edge-SKU replenishment from inventory position",
                "expected_kpi_impact": {"mean_total_cost": "decrease"},
                "novelty_diversity_tag": "centralized_mlp",
                "risk": "agent coordination may be brittle under stochastic demand",
                "mutation_surface": ["candidate_policy"],
                "evaluation_cost_estimate": {"gate": "search"},
                "state_features": ["on-hand inventory I[n,k]"],
                "action_mapping": "emit nonnegative edge-SKU shipment requests",
                "objective_kpi_hypothesis": {"mean_total_cost": "decrease"},
                "evaluation_plan": ["compare against sS baseline"],
            }
        ],
    )

    assert "agent coordination" in payload.idea_records[0].risk


def test_nat_idea_record_input_rejects_unsupported_backorder_state(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="lost-sales-only semantics"):
        NatWriteIdeaRecordInput(
            run_dir=str(tmp_path),
            input_artifacts=[
                {
                    "artifact_id": "baseline/baseline_evidence_pack.json",
                    "artifact_kind": "baseline_evidence_pack",
                    "path": "baseline/baseline_evidence_pack.json",
                }
            ],
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            idea_records=[
                {
                    "mechanism": "subtract candidate-owned backorders from inventory position",
                    "expected_kpi_impact": {"mean_total_cost": "decrease"},
                    "novelty_diversity_tag": "centralized_mlp",
                    "risk": "medium",
                    "mutation_surface": ["candidate_policy"],
                    "evaluation_cost_estimate": {"gate": "search"},
                    "state_features": ["on-hand inventory I[n,k]"],
                    "action_mapping": "emit nonnegative edge-SKU shipment requests",
                    "objective_kpi_hypothesis": {"mean_total_cost": "decrease"},
                    "evaluation_plan": ["compare against sS baseline"],
                }
            ],
        )


def test_nat_idea_record_schema_exposes_proposal_contract() -> None:
    schema = NatWriteIdeaRecordInput.model_json_schema()
    proposal = schema["$defs"]["NatIdeaProposal"]["properties"]

    assert "mechanism" in proposal
    assert "expected_kpi_impact" in proposal
    assert "evaluation_cost_estimate" in proposal
    assert "state_features" in proposal
    assert "action_mapping" in proposal
    assert "objective_kpi_hypothesis" in proposal
    assert "evaluation_plan" in proposal
    assert "idea_hash" not in proposal
    assert "created_at" not in proposal
    assert "status" not in proposal


def _nat_selector_proposal_payload() -> dict[str, Any]:
    """Return a minimal valid LLM-authored selector proposal payload."""
    return {
        "exploration_weight": 0.4,
        "exploitation_weight": 0.6,
        "selected_idea_ids": ["idea_alpha", "idea_beta"],
        "selected_candidate_ids": [],
        "rationale": "diversify novelty buckets while exploiting the prior near-miss baseline",
        "diversity_coverage": {"idea_tags": {"centralized_mlp": 1, "gnn_policy": 1}},
        "pareto_context": {"candidate_ids": [], "basis": "no scored candidates yet"},
        "near_miss_context": {"candidate_ids": [], "tolerance": 0.1},
        "interesting_failure_context": {"candidate_ids": [], "failure_categories": {}},
        "user_preferences": {"prefer_tags": ["centralized_mlp"]},
        "next_actions": ["write_task_packet"],
        "rejected_alternatives": ["idea_gamma"],
        "combination_plan_id": None,
        "ablation_plan": None,
        "stop_condition_status": "continue",
    }


def test_nat_selector_proposals_materialize_repo_owned_decision_metadata(
    tmp_path: Path,
) -> None:
    """The repo, not the LLM, must produce SelectorDecision IDs/hashes/timestamps.

    Regression for the discover-plan-candidates failure where
    ``NatSelectorDecisionInput.selector_decision`` was typed as ``dict[str, Any]``,
    so the LLM produced a free-form dict (``selected_hypotheses`` / ``combination_plan``)
    that escaped the prompt-repair loop and exploded inside ``_run`` against the
    strict ``SelectorDecision`` contract. Pinning the proposal shape here ensures
    the audit metadata is computed deterministically by inventory-lab.
    """
    payload = NatSelectorDecisionInput(
        run_dir=str(tmp_path),
        input_artifacts=[
            {
                "artifact_id": "summaries/redacted_artifact_summary.json",
                "artifact_kind": "redacted_artifact_summary",
                "path": "summaries/redacted_artifact_summary.json",
            }
        ],
        output_artifact_ids=["selector/latest", "nat_trace"],
        selector_decision=_nat_selector_proposal_payload(),
    )

    decision = _selector_decision_from_nat_payload(payload)

    assert decision.selector_decision_id.startswith("selector_")
    assert decision.candidate_pool_snapshot_id.startswith("pool_")
    assert decision.input_pool_hash and len(decision.input_pool_hash) == 64
    assert decision.decision_hash and len(decision.decision_hash) == 64
    assert decision.input_artifact_ids == ["summaries/redacted_artifact_summary.json"]
    assert decision.created_at
    assert decision.selected_idea_ids == ["idea_alpha", "idea_beta"]
    assert decision.rationale.startswith("diversify novelty buckets")
    assert decision.next_actions == ["write_task_packet"]
    assert decision.exploration_weight == 0.4
    assert decision.exploitation_weight == 0.6
    assert decision.stop_condition_status == "continue"


def test_nat_selector_decision_input_rejects_legacy_dict_payload_shape(
    tmp_path: Path,
) -> None:
    """The exact LLM payload from the failing terminal must now fail upfront.

    Before the proposal model was introduced, ``selector_decision: dict[str, Any]``
    accepted ``{"selected_hypotheses": [...], "combination_plan": None}`` and
    only crashed deep inside ``register_select_hypotheses._run``. Strict typing
    routes that mismatch through the prompt-repair loop instead.
    """
    with pytest.raises(ValidationError) as excinfo:
        NatSelectorDecisionInput(
            run_dir=str(tmp_path),
            input_artifacts=[
                {
                    "artifact_id": "summaries/redacted_artifact_summary.json",
                    "artifact_kind": "redacted_artifact_summary",
                    "path": "summaries/redacted_artifact_summary.json",
                }
            ],
            output_artifact_ids=["selector/latest", "nat_trace"],
            selector_decision={
                "selected_hypotheses": ["idea_base_stock_policy_76d1f69f387d"],
                "combination_plan": None,
            },
        )
    rendered = str(excinfo.value)
    assert "selector_decision" in rendered
    assert "exploration_weight" in rendered or "rationale" in rendered


def test_nat_selector_decision_input_rejects_extra_keys_on_proposal(
    tmp_path: Path,
) -> None:
    """``NatSelectorDecisionProposal`` is ``extra='forbid'`` — typos must fail."""
    payload = _nat_selector_proposal_payload()
    payload["selected_hypotheses"] = ["idea_alpha"]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        NatSelectorDecisionInput(
            run_dir=str(tmp_path),
            input_artifacts=[
                {
                    "artifact_id": "summaries/redacted_artifact_summary.json",
                    "artifact_kind": "redacted_artifact_summary",
                    "path": "summaries/redacted_artifact_summary.json",
                }
            ],
            output_artifact_ids=["selector/latest", "nat_trace"],
            selector_decision=payload,
        )


# ---------------------------------------------------------------------------
# Type-erasure follow-up: every NAT input that previously typed an artifact
# field as ``dict[str, Any]`` now binds the strict artifact model. These
# regressions pin both halves of the contract: (a) the prompt schema for the
# LLM exposes the real artifact's required fields, and (b) the legacy untyped
# dict payload that bypassed the prompt-repair loop is rejected upfront. See
# the SelectorDecision regressions above for the original failure pattern.
# ---------------------------------------------------------------------------


def _nat_input_artifact_refs() -> list[dict[str, Any]]:
    return [
        {
            "artifact_id": "summaries/redacted_artifact_summary.json",
            "artifact_kind": "redacted_artifact_summary",
            "path": "summaries/redacted_artifact_summary.json",
        }
    ]


def _write_nat_context_pack(store: DiscoveryArtifactStore) -> DiscoveryContextPack:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "context_pack_id": "context_pack_test",
        "context_pack_hash": "pending",
        "created_at": NOW,
        "hash_basis": "canonical_json",
        "source_artifact_refs": [
            {
                "artifact_id": "ideas/idea_alpha.json",
                "path": "ideas/idea_alpha.json",
                "kind": "idea_record",
                "hash": "hash-idea",
                "candidate_visible": True,
                "hash_basis": "persisted_bytes",
            }
        ],
        "idea_catalog": [
            {
                "idea_id": "idea_alpha",
                "lifecycle_status": "proposed",
                "catalog_visibility": "active",
                "inclusion_reason": "active idea from live index",
                "omitted_count": 0,
                "full_record_hash": "hash-idea",
                "full_record_path": "ideas/idea_alpha.json",
                "compact_summary_hash": "hash-summary",
            }
        ],
        "candidate_evidence": [],
        "budget_report": {
            "idea_catalog": {
                "max_items": 4,
                "max_chars_per_item": 1200,
                "max_total_chars": 12000,
                "max_bytes": 65536,
                "raw_source_count": 1,
                "included_count": 1,
                "omitted_count": 0,
                "emitted_chars": 100,
                "emitted_bytes": 100,
                "truncation_reason": None,
                "inclusion_reason": "test context pack",
            }
        },
        "redaction_audit": {
            "hidden_seed_ids_absent": True,
            "hidden_stress_paths_absent": True,
            "promotion_per_seed_traces_absent": True,
            "scanned_artifact_paths": ["ideas/idea_alpha.json"],
        },
        "consumer_contract": {
            "allowed_consumers": ["discover-plan-candidates"],
            "fail_closed_requirements": ["missing_context_pack"],
            "required_downstream_citation_fields": ["context_pack_hash"],
        },
    }
    payload["context_pack_hash"] = discovery_context_pack._stable_hash(
        discovery_context_pack._hash_payload(payload, "context_pack_hash")
    )
    pack = DiscoveryContextPack.model_validate(payload)
    store.write_json("context/context_pack.json", pack)
    return pack


def test_nat_task_packet_input_rejects_untyped_legacy_payload(tmp_path: Path) -> None:
    """``NatTaskPacketInput.task_packet`` must enforce the proposal contract upfront."""
    with pytest.raises(ValidationError):
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet={"task_packet_id": "task_001", "freeform": True},
        )


def test_nat_task_packet_input_schema_exposes_proposal_contract() -> None:
    """The prompt schema must surface LLM-author-able task-packet fields only.

    Mirrors the SelectorDecision regression: typing ``task_packet`` as the
    strict ``CodingTaskPacket`` model would force the LLM to author repo-owned
    audit metadata (``task_packet_id``, ``created_at``, ``task_packet_hash``)
    that the repo must own. Promoting to ``NatCodingTaskPacketProposal``
    exposes only the operational content while keeping audit metadata in
    ``_task_packet_from_nat_payload``.
    """
    schema = NatTaskPacketInput.model_json_schema()
    proposal = schema["$defs"]["NatCodingTaskPacketProposal"]["properties"]
    required = set(schema["$defs"]["NatCodingTaskPacketProposal"].get("required", []))

    for field in (
        "prompt_id",
        "idea_ids",
        "selector_decision_id",
        "baseline_pack_id",
        "allowed_mutation_surface",
        "candidate_api_contract",
        "candidate_metadata_template",
        "expected_outputs",
        "artifact_output_dir",
        "review_gate_requirements",
        "evaluation_plan",
        "governance_constraints",
        "prompt_hash",
        "input_artifact_hashes",
    ):
        assert field in proposal, f"task packet proposal must advertise {field!r}"
        assert field in required, f"{field!r} must be required for the LLM to produce"
    for repo_owned in ("task_packet_id", "created_at", "task_packet_hash", "budget_report"):
        assert repo_owned not in proposal, (
            f"{repo_owned!r} is repo-owned artifact metadata and must not be exposed to the LLM"
        )
    serialized_schema = json.dumps(schema, sort_keys=True)
    assert "runtime_hot_path_contract" in serialized_schema
    assert "validated DiscoveryConfig.runtime_gpu_hot_path.budget" in serialized_schema
    assert "max_act_time_ratio" in serialized_schema
    assert "act_timing_warmup" in serialized_schema
    assert "act_timing_repeats" in serialized_schema
    assert "runtime_sync_policy" in serialized_schema
    assert "preflight_budget" in serialized_schema
    assert "execution_budget" in serialized_schema
    assert "cpu_runtime_diagnostic" in serialized_schema
    assert "gpu_synchronization_evidence" in serialized_schema
    assert ".cursor/skills" not in serialized_schema


def test_nat_prompt_artifact_input_rejects_plan_only_output_json_prompt(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        NatPromptArtifactInput(
            run_dir=str(tmp_path),
            output_artifact_ids=["prompts/latest", "nat_trace"],
            prompt_id="candidate_prompt_v1",
            prompt_markdown=(
                "Generate candidate plans based on the provided context pack and "
                "write the result to output.json."
            ),
            prompt_metadata={},
        )

    message = str(exc_info.value)
    assert "candidate.py" in message
    assert "candidate_metadata.json" in message


def test_nat_prompt_artifact_input_requires_task_packet_and_hot_path_contract(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        NatPromptArtifactInput(
            run_dir=str(tmp_path),
            output_artifact_ids=["prompts/latest", "nat_trace"],
            prompt_id="candidate_prompt_v1",
            prompt_markdown=(
                "# Candidate Implementation\n\n"
                "Implement candidate.py and candidate_metadata.json with "
                "CandidatePolicy and CANDIDATE_METADATA."
            ),
            prompt_metadata={},
        )

    message = str(exc_info.value)
    assert "task_packet.json" in message
    assert "candidate_metadata_template.json" in message
    assert "reset(*, batch_size: int, device: str)" in message
    assert "act(observation, context)" in message
    assert "flat 2-D torch.Tensor" in message
    assert "context.action_dim" in message
    assert "expected_outputs.required_metadata_fields" in message
    assert "torch.nn.Module" in message
    assert "per-environment python loops" in message
    assert "runtime_gpu_hot_path" in message
    assert "budget source" in message
    assert "max_act_time_ratio" in message
    assert "cpu_runtime_diagnostic" in message


def test_nat_prompt_artifact_input_accepts_documented_class_method_signature(
    tmp_path: Path,
) -> None:
    payload = NatPromptArtifactInput(
        run_dir=str(tmp_path),
        output_artifact_ids=["prompts/latest", "nat_trace"],
        prompt_id="candidate_prompt_v1",
        prompt_markdown=(
            "# Candidate Implementation\n\n"
            "Implement candidate.py and candidate_metadata.json. Define "
            "CandidatePolicy and CANDIDATE_METADATA. Read task_packet.json and "
            "candidate_metadata_template.json before writing outputs. Define "
            "metadata using task_packet.json expected_outputs.required_metadata_fields. "
            "the CandidatePolicy method exactly as a class method:\n\n"
            "```python\n"
            "def reset(self, *, batch_size: int, device: str) -> None:\n"
            "    ...\n\n"
            "def act(self, observation, context):\n"
            "    ...\n"
            "```\n\n"
            "The observation is a flat 2-D torch.Tensor.\n\n"
            "Use context.action_dim as the action-width source of truth.\n\n"
            "runtime_gpu_hot_path budget from validated "
            "DiscoveryConfig.runtime_gpu_hot_path.budget: max_act_time_ratio=17.5, "
            "act_timing_warmup=2, act_timing_repeats=4, "
            "runtime_sync_policy=cpu_diagnostic. CUDA-visible timing uses "
            "cuda_event and gpu_synchronization_evidence=true; "
            "CPU timing is diagnostic only and records cpu_runtime_diagnostic.\n\n"
            "If the metadata template names a neural policy-search representation, "
            "use a torch.nn.Module-backed policy.\n\n"
            "Do not use .cpu(), .numpy(), .item(), tolist(), tensor truthiness, "
            "tensor-to-Python conversion, per-environment Python loops, "
            "filesystem, network, subprocess, or agent calls in act()."
        ),
        prompt_metadata={},
    )

    assert "def reset(self, *, batch_size: int, device: str)" in payload.prompt_markdown
    assert "def act(self, observation, context)" in payload.prompt_markdown


def test_nat_prompt_artifact_input_accepts_typed_act_constraints_section(
    tmp_path: Path,
) -> None:
    payload = NatPromptArtifactInput(
        run_dir=str(tmp_path),
        output_artifact_ids=["prompts/latest", "nat_trace"],
        prompt_id="candidate_prompt_v1",
        prompt_markdown=(
            "# Candidate Policy Implementation\n\n"
            "## Files to Create\n"
            "- `candidate.py`: Define class `CandidatePolicy`.\n"
            "- `candidate_metadata.json`: Expose `CANDIDATE_METADATA`.\n\n"
            "## Class Definition\n"
            "- `__init__(self, task_packet, metadata_template)`\n"
            "- `reset(self, *, batch_size: int, device: str) -> None`\n"
            "- `act(self, observation: torch.Tensor, context) -> torch.Tensor`\n\n"
            "## act() Requirements\n"
            "- The observation is a flat 2-D torch.Tensor.\n"
            "- Return tensor of shape (B, |F|), nonnegative, same device as observation.\n"
            "- Use context.action_dim as the action-width source of truth.\n"
            "- runtime_gpu_hot_path budget from validated "
            "DiscoveryConfig.runtime_gpu_hot_path.budget: max_act_time_ratio=17.5, "
            "act_timing_warmup=2, act_timing_repeats=4, "
            "runtime_sync_policy=cpu_diagnostic; CUDA-visible timing uses cuda_event "
            "with gpu_synchronization_evidence=true, while CPU timing is diagnostic only "
            "as cpu_runtime_diagnostic.\n"
            "- If the metadata template names a neural policy-search representation, "
            "use a torch.nn.Module-backed policy.\n"
            "- **Constraints in act()**:\n"
            "  - No .cpu(), .numpy(), .item(), tolist(), tensor-to-Python conversion.\n"
            "  - No tensor truthiness.\n"
            "  - No per-environment Python loops.\n"
            "  - No filesystem, network, subprocess, or agent calls in act().\n\n"
            "## Using Templates\n"
            "- Read `task_packet.json` and `candidate_metadata_template.json` from "
            "the workspace before writing outputs.\n"
            "- Preserve `task_packet.json` "
            "`expected_outputs.required_metadata_fields` in candidate_metadata.json."
        ),
        prompt_metadata={},
    )

    assert "reset(self, *, batch_size: int, device: str)" in payload.prompt_markdown
    assert "act(self, observation: torch.Tensor, context)" in payload.prompt_markdown


def test_nat_prompt_artifact_input_accepts_observation_contract_scoped_to_act(
    tmp_path: Path,
) -> None:
    prompt_markdown = _concrete_opencode_prompt_markdown().replace(
        "The observation is a flat 2-D torch.Tensor.",
        "The `observation` in `act` is a flat 2-D torch.tensor.",
    )

    payload = NatPromptArtifactInput(
        run_dir=str(tmp_path),
        output_artifact_ids=["prompts/latest", "nat_trace"],
        prompt_id="candidate_prompt_v1",
        prompt_markdown=prompt_markdown,
        prompt_metadata={},
    )

    assert "`observation` in `act` is a flat 2-D torch.tensor" in payload.prompt_markdown


def test_nat_prompt_artifact_input_accepts_observation_argument_scoped_to_act(
    tmp_path: Path,
) -> None:
    prompt_markdown = _concrete_opencode_prompt_markdown().replace(
        "The observation is a flat 2-D torch.Tensor.",
        "The `observation` argument in `act` is a flat 2-d torch.tensor.",
    )

    payload = NatPromptArtifactInput(
        run_dir=str(tmp_path),
        output_artifact_ids=["prompts/latest", "nat_trace"],
        prompt_id="candidate_prompt_v1",
        prompt_markdown=prompt_markdown,
        prompt_metadata={},
    )

    assert "`observation` argument in `act` is a flat 2-d torch.tensor" in (payload.prompt_markdown)


def test_nat_prompt_artifact_input_rejects_candidate_invisible_artifact_paths(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        NatPromptArtifactInput(
            run_dir=str(tmp_path),
            output_artifact_ids=["prompts/latest", "nat_trace"],
            prompt_id="candidate_prompt_v1",
            prompt_markdown=(
                _concrete_opencode_prompt_markdown()
                + "\n\nRead context/context_pack.json relative to the run directory, "
                "then inspect ideas/idea_base_stock_dynamic_ss.json before writing "
                "the workspace outputs."
            ),
            prompt_metadata={},
        )

    message = str(exc_info.value)
    assert "candidate-invisible run-dir artifact paths" in message
    assert "context/context_pack.json" in message
    assert "ideas/*.json" in message


def test_nat_prompt_artifact_input_rejects_repo_local_skill_paths(tmp_path: Path) -> None:
    with pytest.raises(ValidationError) as exc_info:
        NatPromptArtifactInput(
            run_dir=str(tmp_path),
            output_artifact_ids=["prompts/latest", "nat_trace"],
            prompt_id="candidate_prompt_v1",
            prompt_markdown=(
                _concrete_opencode_prompt_markdown()
                + "\n\nRead .cursor/skills/gpu-hot-path-review/SKILL.md before coding."
            ),
            prompt_metadata={},
        )

    message = str(exc_info.value)
    assert "candidate-invisible run-dir artifact paths" in message
    assert ".cursor/skills/*" in message


def test_nat_prompt_artifact_input_rejects_prompt_generation_meta_prompt(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        NatPromptArtifactInput(
            run_dir=str(tmp_path),
            output_artifact_ids=["prompts/latest", "nat_trace"],
            prompt_id="write_candidate_prompt",
            prompt_markdown=(
                _concrete_opencode_prompt_markdown("# OpenCode Candidate Prompt Generation")
                + "\n\n"
                "You are tasked with generating candidate prompts that require "
                "candidate.py, candidate_metadata.json, CandidatePolicy, and "
                "CANDIDATE_METADATA.\n\n"
                "Output each candidate prompt as a separate section.\n"
                "Proceed to generate the prompts."
            ),
            prompt_metadata={},
        )

    assert "prompt-generation meta prompt" in str(exc_info.value)


def test_nat_prompt_artifact_input_rejects_candidate_plan_prompt(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        NatPromptArtifactInput(
            run_dir=str(tmp_path),
            output_artifact_ids=["prompts/latest", "nat_trace"],
            prompt_id="write_candidate_prompt",
            prompt_markdown=(
                _concrete_opencode_prompt_markdown() + "\n\n"
                "Generate up to 4 candidate plans for implementing the selected idea. "
                "Output each candidate plan as a separate section, then mention "
                "candidate.py, candidate_metadata.json, CandidatePolicy, and "
                "CANDIDATE_METADATA."
            ),
            prompt_metadata={},
        )

    assert "prompt-generation meta prompt" in str(exc_info.value)


def _nat_task_packet_proposal_payload() -> dict[str, Any]:
    """Return a minimal valid LLM-authored task-packet proposal payload."""
    return {
        "prompt_id": "prompt_xyz",
        "idea_ids": ["idea_alpha", "idea_beta"],
        "selector_decision_id": "selector_zzz",
        "baseline_pack_id": "baseline_pack_001",
        "allowed_mutation_surface": ["candidate_policy"],
        "candidate_api_contract": {"action_shape": "(B, |F|)"},
        "candidate_metadata_template": {
            "family": "direct_policy",
            "representation": "direct_policy",
            "policy_search_representation": "direct_policy",
            "hypothesis": "NAT-authored candidate task packet fixture",
            "mdp_declaration": {
                "state_variables": {"reads": ["observation"], "changes": []},
                "decision_variables": {
                    "emits": "(B, |F|) nonnegative shipment quantities",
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
            "budgets": {"timeout_sec": 30, "memory_bytes": -1, "device": "cpu"},
        },
        "expected_outputs": {
            "candidate_file": "candidate.py",
            "candidate_metadata_file": "candidate_metadata.json",
        },
        "artifact_output_dir": "candidates/task_xyz",
        "review_gate_requirements": {"static_scan": True},
        "evaluation_plan": {
            "gate": "static_scan",
            "runtime_hot_path_contract": _runtime_hot_path_contract(),
        },
        "governance_constraints": {"no_simulator_semantic_changes": True},
        "prompt_hash": "abc123",
        "input_artifact_hashes": {"task_packets/task_xyz.json": "hash-x"},
        "coding_agent_profile": OPENCODE_REQUIRED_CODING_PROFILE,
    }


def test_nat_task_packet_input_rejects_plan_style_output_contract(
    tmp_path: Path,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["expected_outputs"] = {"result": "output.json"}

    with pytest.raises(ValidationError) as exc_info:
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )

    assert "forbidden generic JSON outputs" in str(exc_info.value)


def test_nat_task_packet_input_rejects_nested_workspace_candidate_outputs(
    tmp_path: Path,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["expected_outputs"] = {
        "candidate_file": "candidates/task_xyz/candidate.py",
        "candidate_metadata_file": "candidates/task_xyz/candidate_metadata.json",
    }

    with pytest.raises(ValidationError) as exc_info:
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )

    message = str(exc_info.value)
    assert "OpenCode workspace path" in message
    assert "accepted_artifacts_after_harness_copy" in message


def test_nat_task_packet_input_rejects_incomplete_candidate_metadata_template(
    tmp_path: Path,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["candidate_metadata_template"] = {"description": "generated metadata"}

    with pytest.raises(ValidationError) as exc_info:
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )

    assert "candidate_metadata_template" in str(exc_info.value)
    assert "family" in str(exc_info.value)


def test_nat_task_packet_input_rejects_prompt_generator_candidate_contract(
    tmp_path: Path,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["candidate_api_contract"] = {"api_version": "1.0", "methods": ["POST"]}
    payload["candidate_metadata_template"] = {
        "allowed_imports": ["json", "os"],
        "budgets": {"compute_units": 4, "memory_mb": 512},
        "device": "cpu",
        "family": "openai",
        "hypothesis": "Generate candidate code from prompt",
        "mdp_declaration": "Standard MDP",
        "mutation_scope": ["candidate_config"],
        "policy_search_representation": "gpt-5.5",
        "representation": "gpt-5.5",
    }

    with pytest.raises(ValidationError) as exc_info:
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )

    message = str(exc_info.value)
    assert "action_shape" in message
    assert "candidate_metadata_template" in message


def test_nat_task_packet_input_rejects_missing_runtime_hot_path_contract(
    tmp_path: Path,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["evaluation_plan"].pop("runtime_hot_path_contract")

    with pytest.raises(ValidationError) as exc_info:
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )

    assert "runtime_hot_path_contract" in str(exc_info.value)


def test_nat_task_packet_input_rejects_runtime_hot_path_source_drift(
    tmp_path: Path,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["evaluation_plan"]["runtime_hot_path_contract"] = {
        **_runtime_hot_path_contract(),
        "budget_source": "hardcoded prompt prose",
    }

    with pytest.raises(ValidationError) as exc_info:
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )

    assert "budget_source" in str(exc_info.value)


def test_nat_task_packet_input_rejects_cpu_cuda_evidence_semantics_drift(
    tmp_path: Path,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["evaluation_plan"]["runtime_hot_path_contract"] = {
        **_runtime_hot_path_contract(),
        "cpu_timing_is_diagnostic_only": False,
    }

    with pytest.raises(ValidationError) as exc_info:
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )

    assert "cpu_timing_is_diagnostic_only" in str(exc_info.value)


def test_nat_task_packet_input_rejects_model_profile_metadata_template(
    tmp_path: Path,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["candidate_metadata_template"]["representation"] = "gpt-5.5"
    payload["candidate_metadata_template"]["policy_search_representation"] = "gpt-5.5"

    with pytest.raises(ValidationError) as exc_info:
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )

    assert "agent/model profile" in str(exc_info.value)


@pytest.mark.parametrize(
    "field",
    ["candidate_api_contract", "evaluation_plan", "governance_constraints"],
)
def test_nat_task_packet_input_rejects_empty_contract_maps(
    tmp_path: Path,
    field: str,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload[field] = {}

    with pytest.raises(ValidationError, match="task packet contract maps"):
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )


def test_nat_task_packet_input_rejects_llm_authored_budget_report(
    tmp_path: Path,
) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["budget_report"] = {"budget_used": 4096}

    with pytest.raises(ValidationError) as exc_info:
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )

    message = str(exc_info.value)
    assert "budget_report" in message
    assert "Extra inputs are not permitted" in message


def test_nat_task_packet_materializer_owns_contract_refs(tmp_path: Path) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["contract_refs"] = {
        "candidate_api_contract": "dummy_ref",
        "evaluation_plan": "dummy_ref",
        "governance_constraints": "dummy_ref",
    }
    nat_input = NatTaskPacketInput(
        run_dir=str(tmp_path),
        input_artifacts=_nat_input_artifact_refs(),
        output_artifact_ids=["task_packets/latest", "nat_trace"],
        task_packet=payload,
    )

    task_packet = _task_packet_from_nat_payload(nat_input)

    assert task_packet.contract_refs == {
        "candidate_api_contract": {
            "version": "candidate_api_contract.v1",
            "hash": nat_register._stable_nat_hash(task_packet.candidate_api_contract),
        },
        "governance_constraints": {
            "version": "governance_constraints.v1",
            "hash": nat_register._stable_nat_hash(task_packet.governance_constraints),
        },
        "evaluation_plan": {
            "version": "evaluation_plan.v1",
            "hash": nat_register._stable_nat_hash(task_packet.evaluation_plan),
        },
    }


def test_nat_task_packet_proposals_materialize_repo_owned_metadata(
    tmp_path: Path,
) -> None:
    """The repo, not the LLM, must produce CodingTaskPacket IDs/hashes/timestamps.

    Mirrors ``test_nat_selector_proposals_materialize_repo_owned_decision_metadata``:
    pinning the proposal shape here ensures the audit metadata is computed
    deterministically by ``_task_packet_from_nat_payload`` instead of asking
    the model to invent it alongside content.
    """
    payload = NatTaskPacketInput(
        run_dir=str(tmp_path),
        input_artifacts=_nat_input_artifact_refs(),
        output_artifact_ids=["task_packets/latest", "nat_trace"],
        task_packet=_nat_task_packet_proposal_payload(),
    )

    task_packet = _task_packet_from_nat_payload(payload)

    assert task_packet.task_packet_id.startswith("task_")
    assert task_packet.created_at
    assert task_packet.task_packet_hash and len(task_packet.task_packet_hash) == 64
    assert task_packet.prompt_id == "prompt_xyz"
    assert task_packet.idea_ids == ["idea_alpha", "idea_beta"]
    assert task_packet.selector_decision_id == "selector_zzz"
    assert task_packet.coding_agent_profile == OPENCODE_REQUIRED_CODING_PROFILE
    assert task_packet.prompt_hash == "abc123"
    assert task_packet.input_artifact_hashes == {"task_packets/task_xyz.json": "hash-x"}
    assert task_packet.candidate_metadata_template["task_packet_id"] == (task_packet.task_packet_id)
    assert task_packet.candidate_metadata_template["idea_ids"] == task_packet.idea_ids
    assert task_packet.candidate_metadata_template["selector_decision_id"] == (
        task_packet.selector_decision_id
    )
    assert task_packet.candidate_metadata_template["artifact_output_dir"] == (
        task_packet.artifact_output_dir
    )
    assert set(task_packet.budget_report) == {"task_packet"}
    assert task_packet.budget_report["task_packet"].inclusion_reason == (
        "compact_nat_task_packet_context_pack_and_contract_refs"
    )


def test_nat_task_packet_overwrites_context_pack_file_hash_with_canonical_hash(
    tmp_path: Path,
) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    context_pack = _write_nat_context_pack(store)
    payload = _nat_task_packet_proposal_payload()
    payload["context_pack_ref"] = {
        "context_pack_artifact_id": "context/proposal_supplied_context_pack.json",
        "context_pack_id": "proposal_supplied_context_pack_id",
        "context_pack_hash": "proposal-supplied-context-pack-hash",
    }
    payload["input_artifact_hashes"] = {
        "context/context_pack.json": "persisted-file-byte-hash",
        "task_packets/task_xyz.json": "hash-x",
    }
    nat_input = NatTaskPacketInput(
        run_dir=str(tmp_path),
        input_artifacts=[
            {
                "artifact_id": "context/context_pack.json",
                "artifact_kind": "context_pack",
                "path": "context/context_pack.json",
            }
        ],
        output_artifact_ids=["task_packets/latest", "nat_trace"],
        task_packet=payload,
    )

    task_packet = _task_packet_from_nat_payload(nat_input)

    assert task_packet.context_pack_ref["context_pack_artifact_id"] == "context/context_pack.json"
    assert task_packet.context_pack_ref["context_pack_id"] == context_pack.context_pack_id
    assert task_packet.context_pack_ref["context_pack_hash"] == context_pack.context_pack_hash
    assert (
        task_packet.input_artifact_hashes["context/context_pack.json"]
        == context_pack.context_pack_hash
    )
    assert "context/proposal_supplied_context_pack.json" not in task_packet.input_artifact_hashes


def test_nat_prompt_metadata_overwrites_proposal_context_pack_ref_with_canonical_ref(
    tmp_path: Path,
) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    context_pack = _write_nat_context_pack(store)
    canonical_ref = {
        "context_pack_artifact_id": "context/context_pack.json",
        "context_pack_id": context_pack.context_pack_id,
        "context_pack_hash": context_pack.context_pack_hash,
        "hash_basis": context_pack.hash_basis,
    }

    metadata = nat_register._finalize_nat_prompt_metadata(
        prompt_text="candidate-visible prompt\n",
        prompt_metadata={
            "context_pack_ref": {
                "context_pack_artifact_id": "context/proposal_supplied_context_pack.json",
                "context_pack_id": "proposal_supplied_context_pack_id",
                "context_pack_hash": "proposal-supplied-context-pack-hash",
            }
        },
        context_pack_ref=canonical_ref,
        context_pack_budget_report={
            section: report.model_dump(mode="json")
            for section, report in context_pack.budget_report.items()
        },
    )

    assert metadata["context_pack_ref"] == canonical_ref


def test_nat_task_packet_input_rejects_null_coding_agent_profile(tmp_path: Path) -> None:
    payload = _nat_task_packet_proposal_payload()
    payload["coding_agent_profile"] = None

    with pytest.raises(ValidationError, match=r"openai/openai/gpt-5\.5"):
        NatTaskPacketInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["task_packets/latest", "nat_trace"],
            task_packet=payload,
        )


def test_nat_review_record_input_rejects_untyped_legacy_payload(tmp_path: Path) -> None:
    """``NatReviewRecordInput.review_record`` must enforce the proposal contract upfront."""
    with pytest.raises(ValidationError):
        NatReviewRecordInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["reviews/latest", "nat_trace"],
            review_record={"review_id": "rev_1", "approved": True},
        )


def test_nat_review_record_input_schema_exposes_proposal_contract() -> None:
    """The prompt schema must surface LLM-author-able review fields only."""
    schema = NatReviewRecordInput.model_json_schema()
    proposal = schema["$defs"]["NatReviewRecordProposal"]["properties"]
    required = set(schema["$defs"]["NatReviewRecordProposal"].get("required", []))

    for field in (
        "candidate_id",
        "task_packet_id",
        "review_status",
        "check_results",
        "candidate_metadata_complete",
        "no_simulator_semantic_changes",
        "no_evaluator_loopholes",
        "no_hidden_seed_access",
        "no_hidden_cpu_sync",
        "side_effect_boundary_status",
        "reviewed_artifact_paths",
        "candidate_code_hash",
        "candidate_config_hash",
        "metadata_hash",
    ):
        assert field in proposal, f"review proposal must advertise {field!r}"
        assert field in required, f"{field!r} must be required for the LLM to produce"
    for repo_owned in ("review_id", "created_at", "review_hash"):
        assert repo_owned not in proposal, (
            f"{repo_owned!r} is repo-owned audit metadata and must not be exposed to the LLM"
        )


def _nat_review_proposal_payload() -> dict[str, Any]:
    return {
        "candidate_id": "candidate_xyz",
        "task_packet_id": "task_xyz",
        "review_status": "accepted",
        "check_results": {"static_scan": "passed"},
        "candidate_metadata_complete": True,
        "no_simulator_semantic_changes": True,
        "no_evaluator_loopholes": True,
        "no_hidden_seed_access": True,
        "no_hidden_cpu_sync": True,
        "side_effect_boundary_status": "passed",
        "reviewed_artifact_paths": {"candidate": "candidates/task_xyz/candidate.py"},
        "candidate_code_hash": "hash-code",
        "candidate_config_hash": "hash-config",
        "metadata_hash": "hash-metadata",
    }


def test_nat_review_record_proposals_materialize_repo_owned_metadata(
    tmp_path: Path,
) -> None:
    """The repo must produce ReviewRecord IDs/hashes/timestamps, not the LLM."""
    payload = NatReviewRecordInput(
        run_dir=str(tmp_path),
        input_artifacts=_nat_input_artifact_refs(),
        output_artifact_ids=["reviews/latest", "nat_trace"],
        review_record=_nat_review_proposal_payload(),
    )

    review = _review_record_from_nat_payload(payload)

    assert review.review_id.startswith("review_")
    assert review.created_at
    assert review.review_hash and len(review.review_hash) == 64
    assert review.candidate_id == "candidate_xyz"
    assert review.task_packet_id == "task_xyz"
    assert review.review_status == "accepted"
    assert review.candidate_code_hash == "hash-code"


def test_nat_analysis_report_input_rejects_untyped_legacy_payload(tmp_path: Path) -> None:
    """``NatAnalysisReportInput.analysis_report`` must enforce the proposal contract upfront."""
    with pytest.raises(ValidationError):
        NatAnalysisReportInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["analysis/latest", "nat_trace"],
            analysis_report={"analysis_report_id": "ar_1", "summary": "looks ok"},
        )


def test_nat_analysis_report_input_schema_exposes_proposal_contract() -> None:
    """The prompt schema must surface LLM-author-able analysis fields only."""
    schema = NatAnalysisReportInput.model_json_schema()
    proposal = schema["$defs"]["NatAnalysisReportProposal"]["properties"]
    required = set(schema["$defs"]["NatAnalysisReportProposal"].get("required", []))

    for field in ("candidate_id", "prose_summary", "mechanism_interpretation"):
        assert field in proposal, f"analysis proposal must advertise {field!r}"
        assert field in required, f"{field!r} must be required for the LLM to produce"
    assert "risk_wording" in proposal
    for repo_owned in (
        "analysis_report_id",
        "created_at",
        "analysis_hash",
        "baseline_comparison",
        "kpi_movement",
        "candidate_status",
        "credible_scientific_improvement",
        "input_score_hashes",
        "input_review_hash",
        "candidate_record_hash",
    ):
        assert repo_owned not in proposal, (
            f"{repo_owned!r} is deterministic repo-owned analysis authority and "
            "must not be exposed to the LLM"
        )


def _nat_analysis_proposal_payload() -> dict[str, Any]:
    return {
        "candidate_id": "candidate_xyz",
        "prose_summary": "demand-buffer policy may reduce stockout risk",
        "mechanism_interpretation": "scale base-stock target by recent demand variance",
        "risk_wording": ["search split evidence only"],
    }


def test_nat_analysis_report_proposals_require_deterministic_candidate_artifacts(
    tmp_path: Path,
) -> None:
    """The repo reconstructs reports from candidate artifacts, not NAT-only text."""
    payload = NatAnalysisReportInput(
        run_dir=str(tmp_path),
        input_artifacts=_nat_input_artifact_refs(),
        output_artifact_ids=["analysis/latest", "nat_trace"],
        analysis_report=_nat_analysis_proposal_payload(),
    )

    with pytest.raises(ValueError, match="unknown candidate"):
        _analysis_report_from_nat_payload(payload)


def test_nat_promotion_draft_input_rejects_untyped_legacy_payload(tmp_path: Path) -> None:
    """``NatPromotionDraftInput.draft`` must enforce the prose-only contract upfront."""
    with pytest.raises(ValidationError):
        NatPromotionDraftInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["promotion/promotion_draft.json", "nat_trace"],
            champion_review={
                "promotion_review_id": "promo_1",
                "approve": True,
            },
            champion_pr_markdown="# Champion PR draft",
        )


def test_nat_promotion_draft_input_schema_exposes_proposal_contract() -> None:
    """The prompt schema must surface LLM-author-able promotion fields only."""
    schema = NatPromotionDraftInput.model_json_schema()
    proposal = schema["$defs"]["NatPromotionDraftProse"]["properties"]
    required = set(schema["$defs"]["NatPromotionDraftProse"].get("required", []))

    for field in (
        "review_summary",
        "risk_wording",
        "pr_body_markdown",
    ):
        assert field in proposal, f"promotion draft must advertise {field!r}"
    for field in ("review_summary", "pr_body_markdown"):
        assert field in required, f"{field!r} must be required for the LLM to produce"
    for repo_owned in (
        "status",
        "candidate_node_id",
        "evaluator_candidate_id",
        "algorithm_summary",
        "mdp_effects",
        "seed_policy",
        "kpi_decomposition",
        "baseline_comparisons",
        "runtime_memory",
        "evidence",
        "validation_commands",
        "failure_modes",
        "risks",
        "promotion_findings",
        "automated_review",
        "source_artifacts",
        "run_dir",
        "output_dir",
        "human_review_required",
        "human_decision_required",
        "approval_authority",
        "automation_approval_allowed",
    ):
        assert repo_owned not in proposal, (
            f"{repo_owned!r} is repo-owned audit metadata and must not be exposed to the LLM"
        )


def _nat_promotion_draft_payload() -> dict[str, Any]:
    return {
        "review_summary": "Draft review summary for a deterministic promotion package.",
        "risk_wording": ["Reviewer should inspect deterministic findings."],
        "pr_body_markdown": "# Champion PR draft\n\nDraft prose only.",
    }


def test_nat_promotion_draft_payload_is_prose_only(
    tmp_path: Path,
) -> None:
    payload = NatPromotionDraftInput(
        run_dir=str(tmp_path),
        input_artifacts=_nat_input_artifact_refs(),
        output_artifact_ids=["promotion/promotion_draft.json", "nat_trace"],
        draft=_nat_promotion_draft_payload(),
        output_dir=str(tmp_path / "promotion"),
    )

    assert payload.draft.review_summary.startswith("Draft review summary")
    assert "status" not in payload.draft.model_dump(mode="json")
    assert "source_artifacts" not in payload.draft.model_dump(mode="json")


def test_promotion_output_dir_is_runtime_owned_not_model_owned() -> None:
    payload = _bind_runtime_owned_promotion_output_dir(
        {"output_dir": "wrong"},
        {"output_dir": "run/candidate_champion"},
    )

    assert payload["output_dir"] == "run/candidate_champion"


def test_nat_evaluation_intent_input_rejects_untyped_legacy_payload(tmp_path: Path) -> None:
    """``NatEvaluationIntentInput.command_intent`` must enforce the strict intent upfront."""
    with pytest.raises(ValidationError):
        NatEvaluationIntentInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["evaluation/command_intent.json", "nat_trace"],
            command_intent={"freeform_command": "evaluate everything"},
        )


def test_nat_evaluation_command_intent_pins_repo_evaluator_authority(
    tmp_path: Path,
) -> None:
    """The intent must always declare ``discover-evaluate`` and ``repo_evaluator``."""
    intent = NatEvaluationCommandIntent(
        command_name="discover-evaluate",
        discovery_config_path="configs/discovery/baseline.yaml",
        candidate_id_or_path="candidates/task_001",
        candidate_record_artifact_id="candidates/task_001/candidate.json",
        selector_decision_artifact_id="selector/selector_xyz.json",
        rationale="needs gate run on configured TS1 search seeds",
    )
    payload = NatEvaluationIntentInput(
        run_dir=str(tmp_path),
        input_artifacts=_nat_input_artifact_refs(),
        output_artifact_ids=["evaluation/command_intent.json", "nat_trace"],
        command_intent=intent,
    )

    assert payload.command_intent.authority == "repo_evaluator"
    assert payload.command_intent.command_name == "discover-evaluate"
    with pytest.raises(ValidationError):
        NatEvaluationCommandIntent(
            command_name="discover-promote",  # type: ignore[arg-type]
            discovery_config_path="configs/discovery/baseline.yaml",
            candidate_id_or_path="candidates/task_001",
            candidate_record_artifact_id="candidates/task_001/candidate.json",
            selector_decision_artifact_id="selector/selector_xyz.json",
            rationale="should fail because command is not discover-evaluate",
        )


def test_nat_trace_write_input_rejects_untyped_legacy_payload(tmp_path: Path) -> None:
    """``NatTraceWriteInput.trace_record`` must enforce the proposal contract upfront."""
    with pytest.raises(ValidationError):
        NatTraceWriteInput(
            run_dir=str(tmp_path),
            input_artifacts=_nat_input_artifact_refs(),
            output_artifact_ids=["nat_trace"],
            trace_record={"trace_id": "t_1"},
        )


def test_nat_trace_write_input_schema_exposes_proposal_contract() -> None:
    """The prompt schema must surface LLM-author-able trace fields only."""
    schema = NatTraceWriteInput.model_json_schema()
    proposal = schema["$defs"]["NatTraceRecordProposal"]["properties"]
    required = set(schema["$defs"]["NatTraceRecordProposal"].get("required", []))

    for field in (
        "agent_role",
        "endpoint_class",
        "workflow_config_path",
        "function_name",
        "input_artifact_ids",
        "proposed_command_or_task",
        "permissions",
        "status",
    ):
        assert field in proposal, f"trace proposal must advertise {field!r}"
        assert field in required, f"{field!r} must be required for the LLM to produce"
    for repo_owned in ("trace_id", "timestamp", "prompt_hash", "response_hash"):
        assert repo_owned not in proposal, (
            f"{repo_owned!r} is repo-owned audit metadata and must not be exposed to the LLM"
        )


def _nat_trace_proposal_payload() -> dict[str, Any]:
    return {
        "agent_role": "hypothesis_agent",
        "endpoint_class": "nim",
        "workflow_config_path": "configs/discovery/nat/suggest.yaml",
        "function_name": "write_idea_record",
        "input_artifact_ids": ["baseline/baseline_evidence_pack.json"],
        "output_artifact_ids": ["ideas/index.jsonl", "nat_trace"],
        "proposed_command_or_task": "discover-suggest",
        "permissions": ["write_artifacts", "write_ideas", "write_trace"],
        "status": "succeeded",
        "redaction_status": "passed",
        "telemetry": {"hint": "diagnostic-only"},
    }


def test_nat_trace_record_proposals_materialize_repo_owned_metadata(
    tmp_path: Path,
) -> None:
    """The repo must produce NatTraceRecord IDs/hashes/timestamps, not the LLM."""
    payload = NatTraceWriteInput(
        run_dir=str(tmp_path),
        input_artifacts=_nat_input_artifact_refs(),
        output_artifact_ids=["nat_trace"],
        trace_record=_nat_trace_proposal_payload(),
    )

    trace = _trace_record_from_nat_payload(payload)

    assert trace.trace_id.startswith("nat_trace_")
    assert trace.timestamp
    assert trace.prompt_hash and len(trace.prompt_hash) == 64
    assert trace.response_hash and len(trace.response_hash) == 64
    assert trace.agent_role == "hypothesis_agent"
    assert trace.function_name == "write_idea_record"
    assert trace.status == "succeeded"


def test_nat_selector_decision_schema_exposes_proposal_contract() -> None:
    """The prompt schema must surface the LLM-authored fields, not opaque object.

    This is the precondition that the original ``dict[str, Any]`` typing
    violated: ``model_json_schema()`` reduced ``selector_decision`` to
    ``{"type": "object"}``, hiding the contract from the prompt and the
    repair loop. Promoting it to a Pydantic model surfaces the real shape
    while keeping repo-owned audit fields out of the LLM's hands.
    """
    schema = NatSelectorDecisionInput.model_json_schema()
    proposal = schema["$defs"]["NatSelectorDecisionProposal"]["properties"]
    required = set(schema["$defs"]["NatSelectorDecisionProposal"].get("required", []))

    for field in (
        "exploration_weight",
        "exploitation_weight",
        "rationale",
        "diversity_coverage",
        "pareto_context",
        "near_miss_context",
        "interesting_failure_context",
        "user_preferences",
        "next_actions",
    ):
        assert field in proposal, f"proposal must advertise {field!r}"
        assert field in required, f"{field!r} must be required for the LLM to produce"
    for repo_owned in (
        "selector_decision_id",
        "created_at",
        "candidate_pool_snapshot_id",
        "input_pool_hash",
        "decision_hash",
        "input_artifact_ids",
    ):
        assert repo_owned not in proposal, (
            f"{repo_owned!r} is repo-owned audit metadata and must not be exposed to the LLM"
        )


def test_prepare_opencode_manifest_uses_explicit_task_packet_and_required_profile(
    tmp_path: Path,
) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    task_packet = _nat_test_task_packet()
    store.write_json("task_packets/task_001.json", task_packet)
    payload = NatOpenCodeJobManifestInput(
        run_dir=str(tmp_path),
        input_artifacts=[
            {
                "artifact_id": "task_packets/task_001.json",
                "artifact_kind": "coding_task_packet",
                "path": "task_packets/task_001.json",
            }
        ],
        output_artifact_ids=["opencode/jobs/opencode_job_task_001.json", "nat_trace"],
    )

    manifest, manifest_artifact_id = _opencode_manifest_from_nat_payload(payload)

    assert manifest_artifact_id == "opencode/jobs/opencode_job_task_001.json"
    assert manifest.task_packet_id == task_packet.task_packet_id
    assert manifest.prompt_hash == task_packet.prompt_hash
    assert manifest.input_artifact_hashes == task_packet.input_artifact_hashes
    assert manifest.coding_agent_profile == OPENCODE_REQUIRED_CODING_PROFILE
    assert manifest.redaction_status == "not_scanned"
    assert manifest.output_hashes == {}
    assert manifest.required_outputs["candidate_module"] == "candidate.py"
    assert manifest.workspace_path == str(tmp_path / "opencode" / "task_001")


def test_opencode_manifest_step_payload_is_deterministic_without_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = load_nat_workflow_config(NAT_CONFIG_DIR / "implement_candidate.yaml").llms[
        "candidate_implementation_agent"
    ]

    def _unexpected_model_call(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("manifest payload preparation must not invoke the model")

    monkeypatch.setattr(nat_register, "_invoke_model_profile", _unexpected_model_call)

    payload = asyncio.run(
        nat_register._build_step_payload(
            builder=object(),  # type: ignore[arg-type]
            llm_profile=profile,
            workflow_name="discovery_nat_implement_candidate",
            workflow_purpose="implement_candidate",
            step_name="prepare_candidate_implementation_manifest",
            agent_role="candidate_implementation_agent",
            function_name="prepare_opencode_job_manifest",
            input_model_name="NatOpenCodeJobManifestInput",
            base_payload={
                "schema_version": 1,
                "run_dir": str(tmp_path),
                "input_artifacts": [
                    {
                        "artifact_id": "task_packets/task_001.json",
                        "artifact_kind": "coding_task_packet",
                        "path": "task_packets/task_001.json",
                    },
                    {
                        "artifact_id": "prompts/prompt_001.md",
                        "artifact_kind": "prompt",
                        "path": "prompts/prompt_001.md",
                    },
                ],
                "output_artifact_ids": [
                    "opencode/jobs/opencode_job_task_001.json",
                    "nat_trace",
                ],
                "hidden_seed_ids_redacted": True,
            },
            runtime_inputs={"timeout_sec": 123},
            previous_outputs={},
        )
    )

    assert payload["manifest_artifact_id"] == "opencode/jobs/opencode_job_task_001.json"
    assert payload["timeout_sec"] == 123
    assert payload["required_outputs"]["candidate_module"] == "candidate.py"
    assert payload["allowed_output_paths"] == [
        "candidate.py",
        "candidate_metadata.json",
        "run/opencode.log",
        "run/file_hashes.json",
        "notes.md",
    ]
    assert payload["validation_intent"]["authority"] == "repo_evaluator"


def test_opencode_implementation_config_rejects_wrong_coding_model() -> None:
    raw = yaml.safe_load((NAT_CONFIG_DIR / "implement_candidate.yaml").read_text(encoding="utf-8"))
    raw["llms"]["candidate_implementation_agent"]["model_name"] = "openai/gpt-5.5"

    with pytest.raises(ValidationError, match="OpenCode candidate implementation"):
        NatWorkflowConfig.model_validate(raw)


def test_suggest_prompt_grounds_ideas_in_inventory_mdp_policy() -> None:
    prompt = _build_model_prompt(
        workflow_name="discovery_nat_suggest",
        workflow_purpose="suggest",
        step_name="propose_ideas",
        agent_role="hypothesis_agent",
        function_name="write_idea_record",
        input_model="NatWriteIdeaRecordInput",
        input_schema=NatWriteIdeaRecordInput.model_json_schema(),
        base_payload={
            "schema_version": 1,
            "run_dir": "artifacts/discovery/ts1_run",
            "input_artifacts": [],
            "output_artifact_ids": ["ideas/index.jsonl", "nat_trace"],
            "hidden_seed_ids_redacted": True,
        },
        runtime_inputs={"idea_budget": 4},
        previous_outputs={},
    )

    assert "optimal MDP policy" in prompt
    assert "inventory-mdp-policy-discovery.md" in prompt
    assert "state_features" in prompt
    assert "action_mapping" in prompt
    assert "objective_kpi_hypothesis" in prompt
    assert "evaluation_plan" in prompt
    assert "return no more than that many idea_records" in prompt
    assert "a[e,k] over eligible edge-SKU pairs" in prompt
    # The simulator MDP and joint action contract stay invariant even when the
    # candidate's training internally uses multi-agent RL vocabulary.
    assert "(B, |F|)" in prompt
    assert "multi-agent training" in prompt
    assert "lost-sales-only semantics" in prompt
    assert "candidate-owned backorders" in prompt
    assert "NAT workflow role: hypothesis_agent" in prompt
    assert "Agent role:" not in prompt


def test_plan_candidates_prompt_artifact_guides_concrete_opencode_prompt() -> None:
    prompt = _build_model_prompt(
        workflow_name="discovery_nat_plan_candidates",
        workflow_purpose="plan_candidates",
        step_name="write_candidate_prompt",
        agent_role="prompt_agent",
        function_name="write_prompt_artifact",
        input_model="NatPromptArtifactInput",
        input_schema=NatPromptArtifactInput.model_json_schema(),
        base_payload={
            "schema_version": 1,
            "run_dir": "artifacts/discovery/ts1_run",
            "input_artifacts": _nat_input_artifact_refs(),
            "output_artifact_ids": ["prompts/latest", "nat_trace"],
            "hidden_seed_ids_redacted": True,
        },
        runtime_inputs={
            "candidate_budget": 4,
            "idea_budget": 4,
            "idea_ids": ["idea_centralized_mlp_c9d7186154a4"],
        },
        previous_outputs={
            "select_candidate_plan": {
                "selector_decision_id": "selector_001",
                "selector_decision": {"selected_idea_ids": ["idea_centralized_mlp_c9d7186154a4"]},
            }
        },
    )

    guidance_index = prompt.index("OpenCode prompt artifact guidance")
    schema_index = prompt.index("Target input schema JSON:")
    assert guidance_index < schema_index
    for phrase in (
        "directly to OpenCode for one concrete candidate implementation",
        "not a prompt asking another model to generate candidate plans",
        "not the number of prompts or plans to generate",
        "candidate.py",
        "candidate_metadata.json",
        "CandidatePolicy",
        "CANDIDATE_METADATA",
        "task_packet.json",
        "candidate_metadata_template.json",
        "reset(*, batch_size: int, device: str)",
        "act(observation, context)",
        "observation is a flat 2-D torch.Tensor",
        "context.action_dim",
        "torch.nn.Module-backed",
        "per-environment Python loops",
        "no agent calls in act()",
        "Do not ask for generic single-result JSON output files",
        "write_task_packet and the OpenCode harness",
    ):
        assert phrase in prompt
    assert OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH not in prompt


def test_prompt_artifact_repair_prompt_does_not_reinject_forbidden_output_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = load_nat_workflow_config(NAT_CONFIG_DIR / "plan_candidates.yaml").llms["prompt_agent"]
    calls: list[str] = []
    invalid_response = json.dumps(
        {
            "prompt_id": "candidate_prompt_v1",
            "prompt_markdown": (
                _concrete_opencode_prompt_markdown()
                + f" Do not write {OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH}."
            ),
            "prompt_metadata": {"idea_ids": ["idea_centralized_mlp_c9d7186154a4"]},
        }
    )
    repaired_response = json.dumps(
        {
            "prompt_id": "candidate_prompt_v1",
            "prompt_markdown": _concrete_opencode_prompt_markdown(),
            "prompt_metadata": {"idea_ids": ["idea_centralized_mlp_c9d7186154a4"]},
        }
    )

    def _fake_invoke(_profile: Any, prompt: str, **kwargs: Any) -> str:
        calls.append(prompt)
        assert kwargs["response_schema_name"] == "NatPromptArtifactInput"
        assert kwargs["response_schema"]["title"] == "NatPromptArtifactInput"
        assert OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH not in prompt
        return invalid_response if len(calls) == 1 else repaired_response

    monkeypatch.setattr(nat_register, "_invoke_model_profile", _fake_invoke)

    payload = asyncio.run(
        nat_register._build_step_payload(
            builder=object(),  # type: ignore[arg-type]
            llm_profile=profile,
            workflow_name="discovery_nat_plan_candidates",
            workflow_purpose="plan_candidates",
            step_name="write_candidate_prompt",
            agent_role="prompt_agent",
            function_name="write_prompt_artifact",
            input_model_name="NatPromptArtifactInput",
            base_payload={
                "schema_version": 1,
                "run_dir": "artifacts/discovery/ts1_run",
                "input_artifacts": _nat_input_artifact_refs(),
                "output_artifact_ids": ["prompts/latest", "nat_trace"],
                "hidden_seed_ids_redacted": True,
            },
            runtime_inputs={
                "candidate_budget": 4,
                "idea_budget": 4,
                "idea_ids": ["idea_centralized_mlp_c9d7186154a4"],
            },
            previous_outputs={
                "select_candidate_plan": {
                    "selector_decision_id": "selector_001",
                    "selector_decision": {
                        "selected_idea_ids": ["idea_centralized_mlp_c9d7186154a4"]
                    },
                }
            },
        )
    )

    assert len(calls) == 2
    assert "Previous response validation error" in calls[1]
    assert OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH not in calls[1]
    assert payload["prompt_markdown"] == _concrete_opencode_prompt_markdown()


def test_nat_prompt_artifact_writer_redacts_hidden_seed_fields_and_prompt_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(NAT_HIDDEN_SEED_IDS_ENV, json.dumps([999_991]))
    payload = NatPromptArtifactInput(
        run_dir=str(tmp_path),
        output_artifact_ids=["prompts/latest", "nat_trace"],
        prompt_id="prompt_hidden_999991",
        prompt_markdown=(
            _concrete_opencode_prompt_markdown() + "\n\nDo not expose hidden promotion seed 999991."
        ),
        prompt_metadata={
            "idea_ids": ["idea_gnn_priority_faedcb24c072"],
            "debug_seed": 999_991,
            "nested": {"note": "model repeated seed 999991"},
        },
    )

    output = nat_register._write_nat_prompt_artifact_payload(payload)

    assert output.prompt_id.startswith("prompt_gnn_priority_faedcb24c072_")
    assert "999991" not in output.prompt_id
    prompt_path = tmp_path / "prompts" / f"{output.prompt_id}.md"
    metadata_path = tmp_path / "prompts" / f"{output.prompt_id}.json"
    prompt_text = prompt_path.read_text(encoding="utf-8")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert find_seed_id_leaks(prompt_text, [999_991]) == []
    assert find_seed_id_leaks(metadata, [999_991]) == []
    assert "999991" not in prompt_path.name
    assert "999991" not in metadata_path.name
    assert metadata["prompt_id"] == output.prompt_id
    assert metadata["prompt_hash"] == output.prompt_hash
    assert metadata["seed_redaction"]["hidden_seed_ids_visible"] is False
    assert metadata["seed_redaction"]["hidden_seed_tokens_redacted"] is True
    assert metadata["seed_redaction"]["llm_prompt_id_discarded"] is True


def test_step_payload_failure_diagnostic_redacts_hidden_seed_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = load_nat_workflow_config(NAT_CONFIG_DIR / "plan_candidates.yaml").llms["prompt_agent"]
    invalid_response = json.dumps(
        {
            "prompt_id": "prompt_hidden_999991",
            "prompt_metadata": {"debug_seed": 999_991},
        }
    )

    def _fake_invoke(_profile: Any, _prompt: str, **_kwargs: Any) -> str:
        return invalid_response

    monkeypatch.setattr(nat_register, "_invoke_model_profile", _fake_invoke)

    with pytest.raises(ValueError) as exc_info:
        asyncio.run(
            nat_register._build_step_payload(
                builder=object(),  # type: ignore[arg-type]
                llm_profile=profile,
                workflow_name="discovery_nat_plan_candidates",
                workflow_purpose="plan_candidates",
                step_name="write_candidate_prompt",
                agent_role="prompt_agent",
                function_name="write_prompt_artifact",
                input_model_name="NatPromptArtifactInput",
                base_payload={
                    "schema_version": 1,
                    "run_dir": str(tmp_path),
                    "input_artifacts": [],
                    "output_artifact_ids": ["prompts/latest", "nat_trace"],
                    "hidden_seed_ids_redacted": True,
                },
                runtime_inputs={},
                previous_outputs={},
                hidden_seed_ids=[999_991],
            )
        )

    failure_paths = sorted((tmp_path / "nat" / "failures").glob("*.json"))
    assert failure_paths
    diagnostic_text = failure_paths[-1].read_text(encoding="utf-8")
    assert "999991" not in str(exc_info.value)
    assert "999991" not in diagnostic_text
    assert "[REDACTED_HIDDEN_PROMOTION_SEED]" in diagnostic_text


def test_step_payload_repairs_invalid_mdp_proposal_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml").llms["hypothesis_agent"]
    calls: list[str] = []

    invalid_response = json.dumps(
        {
            "idea_records": [
                {
                    "mechanism": "prioritize edge-SKU replenishment from inventory position",
                    "expected_kpi_impact": {"mean_total_cost": "decrease"},
                    "novelty_diversity_tag": "centralized_mlp",
                    "risk": "medium",
                    "mutation_surface": ["candidate_policy"],
                    "evaluation_cost_estimate": {"gate": "search"},
                    "state_features": ["on-hand inventory I[n,k]"],
                    "action_mapping": "emit nonnegative edge-SKU shipment requests",
                    "objective_kpi_hypothesis": {"mean_total_cost": "decrease"},
                }
            ]
        }
    )
    repaired_response = json.dumps(
        {
            "idea_records": [
                {
                    "mechanism": "prioritize edge-SKU replenishment from inventory position",
                    "expected_kpi_impact": {"mean_total_cost": "decrease"},
                    "novelty_diversity_tag": "centralized_mlp",
                    "risk": "medium",
                    "mutation_surface": ["candidate_policy"],
                    "evaluation_cost_estimate": {"gate": "search"},
                    "state_features": ["on-hand inventory I[n,k]"],
                    "action_mapping": "emit nonnegative edge-SKU shipment requests",
                    "objective_kpi_hypothesis": {"mean_total_cost": "decrease"},
                    "evaluation_plan": ["compare against configured sS baseline"],
                }
            ]
        }
    )

    def _fake_invoke(_profile: Any, prompt: str, **kwargs: Any) -> str:
        calls.append(prompt)
        assert kwargs["response_schema_name"] == "NatWriteIdeaRecordInput"
        assert kwargs["response_schema"]["title"] == "NatWriteIdeaRecordInput"
        return invalid_response if len(calls) == 1 else repaired_response

    monkeypatch.setattr(nat_register, "_invoke_model_profile", _fake_invoke)

    payload = asyncio.run(
        nat_register._build_step_payload(
            builder=object(),  # type: ignore[arg-type]
            llm_profile=profile,
            workflow_name="discovery_nat_suggest",
            workflow_purpose="suggest",
            step_name="propose_ideas",
            agent_role="hypothesis_agent",
            function_name="write_idea_record",
            input_model_name="NatWriteIdeaRecordInput",
            base_payload={
                "schema_version": 1,
                "run_dir": "artifacts/discovery/ts1_run",
                "input_artifacts": [],
                "output_artifact_ids": ["ideas/index.jsonl", "nat_trace"],
                "hidden_seed_ids_redacted": True,
            },
            runtime_inputs={"idea_budget": 4},
            previous_outputs={},
        )
    )

    assert len(calls) == 2
    assert "Previous response validation error" in calls[1]
    assert payload["idea_records"][0]["evaluation_plan"] == [
        "compare against configured sS baseline"
    ]


def test_task_packet_step_binds_prompt_reference_from_previous_prompt_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = load_nat_workflow_config(NAT_CONFIG_DIR / "plan_candidates.yaml").llms[
        "coding_task_packet_agent"
    ]
    prompt_text = "candidate-visible prompt\n"
    prompt_hash = nat_register._prompt_markdown_artifact_hash(prompt_text)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    (prompt_dir / "prompt_real.md").write_text(prompt_text, encoding="utf-8")
    (prompt_dir / "prompt_real.json").write_text(
        json.dumps({"prompt_id": "prompt_real", "prompt_hash": prompt_hash}),
        encoding="utf-8",
    )
    model_response = json.dumps(
        {
            "task_packet": {
                **_nat_task_packet_proposal_payload(),
                "prompt_id": "prompt_invented_by_model",
                "prompt_hash": "hash-invented-by-model",
            }
        }
    )

    def _fake_invoke(_profile: Any, _prompt: str, **_kwargs: Any) -> str:
        return model_response

    monkeypatch.setattr(nat_register, "_invoke_model_profile", _fake_invoke)

    payload = asyncio.run(
        nat_register._build_step_payload(
            builder=object(),  # type: ignore[arg-type]
            llm_profile=profile,
            workflow_name="discovery_nat_plan_candidates",
            workflow_purpose="plan_candidates",
            step_name="write_coding_task_packet",
            agent_role="coding_task_packet_agent",
            function_name="write_task_packet",
            input_model_name="NatTaskPacketInput",
            base_payload={
                "schema_version": 1,
                "run_dir": str(tmp_path),
                "input_artifacts": _nat_input_artifact_refs(),
                "output_artifact_ids": ["task_packets/latest", "nat_trace"],
                "hidden_seed_ids_redacted": True,
            },
            runtime_inputs={},
            previous_outputs={
                "write_candidate_prompt": {
                    "schema_version": 1,
                    "prompt_id": "prompt_real",
                    "prompt_hash": prompt_hash,
                    "output_artifact_ids": ["prompts/latest", "nat_trace"],
                    "redaction_status": "passed",
                }
            },
        )
    )

    assert payload["task_packet"]["prompt_id"] == "prompt_real"
    assert payload["task_packet"]["prompt_hash"] == prompt_hash


def test_task_packet_step_rebinds_repo_owned_candidate_contracts_from_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The model may cite a plan envelope, but not define simulator contracts."""
    store = DiscoveryArtifactStore(tmp_path)
    idea = create_idea_record(
        source="nat",
        mechanism="Use base-stock inventory-position buffers for replenishment.",
        expected_kpi_impact={"mean_total_cost": "decrease"},
        novelty_diversity_tag="action_scale_probe",
        risk="low",
        mutation_surface=["candidate_policy"],
        evaluation_cost_estimate={"gate": "static_scan"},
        mdp_grounding={
            "state_features": ["on-hand inventory and pipeline inventory"],
            "action_mapping": "emit nonnegative edge-SKU shipment quantities",
            "objective_kpi_hypothesis": {"mean_total_cost": "decrease"},
            "evaluation_plan": ["static scan before simulator gates"],
        },
        idea_id="idea_heuristic_base_stock_48bc573629dc",
        created_at=NOW,
    )
    write_idea_records(store, [idea])
    selector = SelectorDecision(
        selector_decision_id="selector_94a46c43da62",
        created_at=NOW,
        input_artifact_ids=["context/context_pack.json"],
        candidate_pool_snapshot_id="pool_94a46c43da62",
        exploration_weight=1.0,
        exploitation_weight=0.0,
        selected_idea_ids=[idea.idea_id],
        selected_candidate_ids=[],
        rationale="Select the visible idea.",
        diversity_coverage={},
        pareto_context={},
        near_miss_context={},
        interesting_failure_context={},
        user_preferences={},
        next_actions=["write_task_packet"],
        input_pool_hash="pool-hash",
        decision_hash="decision-hash",
        rejected_alternatives=[],
    )
    write_selector_decision(store, selector)

    prompt_text = "candidate-visible prompt\n"
    prompt_hash = nat_register._prompt_markdown_artifact_hash(prompt_text)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    (prompt_dir / "prompt_write_candidate_prompt_001.md").write_text(
        prompt_text,
        encoding="utf-8",
    )
    (prompt_dir / "prompt_write_candidate_prompt_001.json").write_text(
        json.dumps(
            {
                "prompt_id": "prompt_write_candidate_prompt_001",
                "prompt_hash": prompt_hash,
            }
        ),
        encoding="utf-8",
    )
    model_response = json.dumps(
        {
            "task_packet": {
                "prompt_id": "prompt_write_candidate_prompt_001",
                "idea_ids": [idea.idea_id],
                "selector_decision_id": selector.selector_decision_id,
                "baseline_pack_id": (
                    "artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json"
                ),
                "allowed_mutation_surface": ["candidate_config"],
                "candidate_api_contract": {"simulator_candidate_action_shape": "simulation"},
                "candidate_metadata_template": {
                    "family": "openai",
                    "representation": "json",
                    "policy_search_representation": "search_policy",
                    "hypothesis": "testable",
                    "mdp_declaration": True,
                    "allowed_imports": ["numpy"],
                    "mutation_scope": ["candidate_config"],
                    "device": "cpu",
                    "budgets": {"max_calls": 100, "max_episodes": 10},
                },
                "expected_outputs": {
                    "files": ["candidate.py", "candidate_metadata.json"],
                    "metadata_file": "candidate_metadata.json",
                },
                "artifact_output_dir": "artifacts/discovery/ts1_run/task_packets/latest",
                "review_gate_requirements": {"requires_human_approval": False},
                "evaluation_plan": {"gate": "simulation", "budget": 4},
                "governance_constraints": {"audit": True},
                "prompt_hash": "hash-invented-by-model",
                "input_artifact_hashes": {"context/context_pack.json": "persisted-file-byte-hash"},
            }
        }
    )

    def _fake_invoke(_profile: Any, _prompt: str, **_kwargs: Any) -> str:
        return model_response

    monkeypatch.setattr(nat_register, "_invoke_model_profile", _fake_invoke)
    profile = load_nat_workflow_config(NAT_CONFIG_DIR / "plan_candidates.yaml").llms[
        "coding_task_packet_agent"
    ]

    payload = asyncio.run(
        nat_register._build_step_payload(
            builder=object(),  # type: ignore[arg-type]
            llm_profile=profile,
            workflow_name="discovery_nat_plan_candidates",
            workflow_purpose="plan_candidates",
            step_name="write_coding_task_packet",
            agent_role="coding_task_packet_agent",
            function_name="write_task_packet",
            input_model_name="NatTaskPacketInput",
            base_payload={
                "schema_version": 1,
                "run_dir": str(tmp_path),
                "input_artifacts": _nat_input_artifact_refs(),
                "output_artifact_ids": ["task_packets/latest", "nat_trace"],
                "hidden_seed_ids_redacted": True,
            },
            runtime_inputs={
                "discovery_config_path": str(BASELINE_DISCOVERY_CONFIG),
                "context_pack_artifact_id": "context/context_pack.json",
                "context_pack_hash": "context-pack-hash",
            },
            previous_outputs={
                "select_candidate_plan": {
                    "schema_version": 1,
                    "selector_decision_id": selector.selector_decision_id,
                    "output_artifact_ids": ["selector/latest", "nat_trace"],
                    "redaction_status": "passed",
                },
                "write_candidate_prompt": {
                    "schema_version": 1,
                    "prompt_id": "prompt_write_candidate_prompt_001",
                    "prompt_hash": prompt_hash,
                    "output_artifact_ids": ["prompts/latest", "nat_trace"],
                    "redaction_status": "passed",
                },
            },
        )
    )

    task_packet = payload["task_packet"]
    assert task_packet["candidate_api_contract"]["action_shape"] == "(B, 375)"
    hot_path = task_packet["evaluation_plan"]["runtime_hot_path_contract"]
    assert "runtime_hot_path_contract" not in task_packet["candidate_api_contract"]
    assert hot_path["max_act_time_ratio"] == 25.0
    assert hot_path["act_timing_warmup"] == 3
    assert hot_path["act_timing_repeats"] == 10
    assert hot_path["runtime_sync_policy"] == "cpu_diagnostic"
    assert hot_path["cuda_timing_source"] == "cuda_event"
    assert hot_path["cpu_runtime_category"] == "cpu_runtime_diagnostic"
    assert isinstance(task_packet["candidate_metadata_template"]["mdp_declaration"], dict)
    assert task_packet["candidate_metadata_template"]["allowed_imports"] == ["torch"]
    assert task_packet["candidate_metadata_template"]["mutation_scope"] == [
        "candidate_policy",
        "candidate_config",
    ]
    assert task_packet["candidate_metadata_template"]["representation"] == ("action_scale_probe")
    assert task_packet["artifact_output_dir"].startswith("candidates/task_")
    assert task_packet["expected_outputs"]["candidate_file"] == "candidate.py"
    assert task_packet["expected_outputs"]["candidate_metadata_file"] == "candidate_metadata.json"
    assert task_packet["expected_outputs"]["accepted_artifact_output_dir"].startswith(
        "candidates/task_"
    )
    assert task_packet["governance_constraints"]["simulator_source_of_truth"] is True


def test_step_payload_reports_schema_paths_after_failed_repairs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml").llms["hypothesis_agent"]
    invalid_response = json.dumps(
        {
            "idea_records": [
                {
                    "mechanism": "prioritize edge-SKU replenishment from inventory position",
                    "expected_kpi_impact": {"mean_total_cost": "decrease"},
                    "novelty_diversity_tag": "centralized_mlp",
                    "risk": "medium",
                    "mutation_surface": ["candidate_policy"],
                    "evaluation_cost_estimate": {"gate": "search"},
                    "state_features": ["on-hand inventory I[n,k]"],
                    "action_mapping": "emit nonnegative edge-SKU shipment requests",
                    "objective_kpi_hypothesis": {"mean_total_cost": "decrease"},
                }
            ]
        }
    )

    def _fake_invoke(_profile: Any, _prompt: str, **_kwargs: Any) -> str:
        return invalid_response

    monkeypatch.setattr(nat_register, "_invoke_model_profile", _fake_invoke)

    run_dir = tmp_path / "ts1_run"
    with pytest.raises(ValueError, match="evaluation_plan"):
        asyncio.run(
            nat_register._build_step_payload(
                builder=object(),  # type: ignore[arg-type]
                llm_profile=profile,
                workflow_name="discovery_nat_suggest",
                workflow_purpose="suggest",
                step_name="propose_ideas",
                agent_role="hypothesis_agent",
                function_name="write_idea_record",
                input_model_name="NatWriteIdeaRecordInput",
                base_payload={
                    "schema_version": 1,
                    "run_dir": str(run_dir),
                    "input_artifacts": [],
                    "output_artifact_ids": ["ideas/index.jsonl", "nat_trace"],
                    "hidden_seed_ids_redacted": True,
                },
                runtime_inputs={"idea_budget": 4},
                previous_outputs={},
            )
        )

    failures_dir = run_dir / "nat" / "failures"
    diagnostics = sorted(failures_dir.glob("*.json"))
    assert diagnostics, "expected a forensic diagnostic JSON to be written on failure"
    diagnostic = json.loads(diagnostics[0].read_text(encoding="utf-8"))
    assert diagnostic["workflow_name"] == "discovery_nat_suggest"
    assert diagnostic["step_name"] == "propose_ideas"
    assert diagnostic["input_model_name"] == "NatWriteIdeaRecordInput"
    assert "idea_records[0].evaluation_plan" in diagnostic["missing_required_paths_union"]
    assert diagnostic["attempt_count"] == profile.retries + 1
    assert diagnostic["attempt_history"]
    assert (
        "evaluation_plan"
        in diagnostic["attempt_history"][0]["raw_response_text"]
        + diagnostic["attempt_history"][0]["error_summary"]
    )


# ---------------------------------------------------------------------------
# Senior-dev regressions: focus the model on missing required fields and
# preserve diagnostics even when NAT's framework logger crashes on
# ``json.dumps(<ValueError>)``. These tests pin in the behaviors that resolve
# the original ``discover-suggest`` failure where the NVIDIA inference API
# ``guided_json`` mode advisedly produced records missing
# ``evaluation_cost_estimate`` on every attempt.
# ---------------------------------------------------------------------------


def _invalid_idea_record_response_missing(missing_field: str) -> str:
    """Build a fake LLM response that omits ``missing_field`` from one idea_record."""
    record: dict[str, Any] = {
        "mechanism": "prioritize edge-SKU replenishment from inventory position",
        "expected_kpi_impact": {"mean_total_cost": "decrease"},
        "novelty_diversity_tag": "centralized_mlp",
        "risk": "medium",
        "mutation_surface": ["candidate_policy"],
        "evaluation_cost_estimate": {"gate": "search"},
        "state_features": ["on-hand inventory I[n,k]"],
        "action_mapping": "emit nonnegative edge-SKU shipment requests",
        "objective_kpi_hypothesis": {"mean_total_cost": "decrease"},
        "evaluation_plan": ["compare against configured sS baseline"],
    }
    record.pop(missing_field, None)
    return json.dumps({"idea_records": [record]})


def test_validation_feedback_enumerates_missing_required_field_paths_first() -> None:
    response_text = _invalid_idea_record_response_missing("evaluation_cost_estimate")
    try:
        NatWriteIdeaRecordInput.model_validate(
            {
                "schema_version": 1,
                "run_dir": "artifacts/discovery/ts1_run",
                "input_artifacts": [],
                "output_artifact_ids": ["ideas/index.jsonl", "nat_trace"],
                "hidden_seed_ids_redacted": True,
                **json.loads(response_text),
            }
        )
    except ValidationError as exc:
        feedback = _validation_feedback(response_text, exc)
    else:  # pragma: no cover - guarded fixture
        pytest.fail("expected ValidationError for omitted evaluation_cost_estimate")

    preamble_header = (
        "REQUIRED FIELDS YOU OMITTED (you must include ALL of these in the next response"
    )
    assert preamble_header in feedback
    missing_index = feedback.index(preamble_header)
    validation_error_index = feedback.index("Validation error:")
    assert missing_index < validation_error_index, (
        "missing-field preamble must appear before the verbose pydantic dump so the "
        "repair shot is focused on the specific omissions"
    )
    assert "- idea_records[0].evaluation_cost_estimate" in feedback


def test_validation_feedback_omits_preamble_when_no_fields_are_missing() -> None:
    feedback = _validation_feedback("not relevant", ValueError("manual schema rejection"))
    assert "REQUIRED FIELDS YOU OMITTED" not in feedback
    assert "Validation error: ValueError: manual schema rejection" in feedback


def test_validation_feedback_enumerates_wrong_type_field_paths_first() -> None:
    response_text = json.dumps(
        {
            "idea_records": [
                {
                    "mechanism": "prioritize edge-SKU replenishment from inventory position",
                    "expected_kpi_impact": {"mean_total_cost": "decrease"},
                    "novelty_diversity_tag": "centralized_mlp",
                    "risk": "medium",
                    "mutation_surface": ["candidate_policy"],
                    "evaluation_cost_estimate": {"gate": "search"},
                    "state_features": ["on-hand inventory I[n,k]"],
                    "action_mapping": "emit nonnegative edge-SKU shipment requests",
                    "objective_kpi_hypothesis": "lower expected simulator total cost",
                    "evaluation_plan": ["compare against configured sS baseline"],
                }
            ]
        }
    )
    try:
        NatWriteIdeaRecordInput.model_validate(
            {
                "schema_version": 1,
                "run_dir": "artifacts/discovery/ts1_run",
                "input_artifacts": [],
                "output_artifact_ids": ["ideas/index.jsonl", "nat_trace"],
                "hidden_seed_ids_redacted": True,
                **json.loads(response_text),
            }
        )
    except ValidationError as exc:
        feedback = _validation_feedback(response_text, exc)
    else:  # pragma: no cover - guarded fixture
        pytest.fail("expected ValidationError for string objective_kpi_hypothesis")

    preamble_header = "FIELDS WITH WRONG JSON TYPES"
    assert preamble_header in feedback
    type_index = feedback.index(preamble_header)
    validation_error_index = feedback.index("Validation error:")
    assert type_index < validation_error_index, (
        "wrong-type preamble must appear before the verbose pydantic dump so the "
        "repair shot focuses on the exact malformed path"
    )
    assert (
        "- idea_records[0].objective_kpi_hypothesis: expected a JSON "
        "object/dictionary; return {...}, not a string"
    ) in feedback


def test_validation_feedback_tells_prompt_artifact_repairs_not_to_paraphrase_tokens(
    tmp_path: Path,
) -> None:
    response_text = json.dumps(
        {
            "prompt_id": "candidate_prompt_v1",
            "prompt_markdown": _concrete_opencode_prompt_markdown().replace(
                "filesystem, network, subprocess, or agent calls in act().",
                "filesystem, network, subprocess, or agent calls.",
            ),
            "prompt_metadata": {},
        }
    )
    try:
        NatPromptArtifactInput.model_validate(
            {
                "schema_version": 1,
                "run_dir": str(tmp_path),
                "output_artifact_ids": ["prompts/latest", "nat_trace"],
                **json.loads(response_text),
            }
        )
    except ValidationError as exc:
        feedback = _validation_feedback(
            response_text,
            exc,
            forbidden_literals=(OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH,),
        )
    else:  # pragma: no cover - guarded fixture
        pytest.fail("expected ValidationError for paraphrased agent-call constraint")

    assert "MISSING CONTRACT TOKENS" in feedback
    assert "do not paraphrase or merge" in feedback
    assert "agent calls in act" in feedback
    assert OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH not in feedback


def test_build_model_prompt_enumerates_top_level_and_per_def_required_fields() -> None:
    input_schema = NatWriteIdeaRecordInput.model_json_schema()
    prompt = _build_model_prompt(
        workflow_name="discovery_nat_suggest",
        workflow_purpose="suggest",
        step_name="propose_ideas",
        agent_role="hypothesis_agent",
        function_name="write_idea_record",
        input_model="NatWriteIdeaRecordInput",
        input_schema=input_schema,
        base_payload={
            "schema_version": 1,
            "run_dir": "artifacts/discovery/ts1_run",
            "input_artifacts": [],
            "output_artifact_ids": ["ideas/index.jsonl", "nat_trace"],
            "hidden_seed_ids_redacted": True,
        },
        runtime_inputs={"idea_budget": 2},
        previous_outputs={},
    )

    required_section_header = "Required schema fields"
    assert required_section_header in prompt
    required_section_idx = prompt.index(required_section_header)
    target_schema_idx = prompt.index("Target input schema JSON:")
    assert required_section_idx < target_schema_idx, (
        "required-field summary must appear before the verbose schema dump"
    )
    required_block = prompt[required_section_idx:target_schema_idx]
    assert "NatWriteIdeaRecordInput" in required_block
    assert "NatIdeaProposal" in required_block
    for required_field in (
        "mechanism",
        "expected_kpi_impact",
        "evaluation_cost_estimate",
        "objective_kpi_hypothesis",
        "evaluation_plan",
    ):
        assert required_field in required_block, (
            f"required field {required_field!r} must be listed under NatIdeaProposal"
        )
    assert "objective_kpi_hypothesis (object)" in required_block
    assert "evaluation_plan (array[string])" in required_block


def test_record_step_payload_failure_is_best_effort_on_filesystem_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Diagnostic capture must never mask the original modeling failure."""
    target_dir = tmp_path / "ro_run"
    target_dir.mkdir()

    def _boom(self: Path, *args: object, **kwargs: object) -> None:
        raise OSError("simulated filesystem failure")

    monkeypatch.setattr(Path, "mkdir", _boom)
    caplog.set_level("ERROR", logger="inventory_lab.discovery.nat_register")
    nat_register._record_step_payload_failure(
        run_dir=str(target_dir),
        workflow_name="discovery_nat_suggest",
        workflow_purpose="suggest",
        step_name="propose_ideas",
        function_name="write_idea_record",
        input_model_name="NatWriteIdeaRecordInput",
        input_schema=NatWriteIdeaRecordInput.model_json_schema(),
        attempt_history=[
            {
                "attempt": 0,
                "error_type": "ValidationError",
                "error_summary": "fake summary",
                "missing_required_paths": ["idea_records[0].evaluation_cost_estimate"],
                "raw_response_text": "{}",
            }
        ],
        final_error_summary="fake final summary",
    )
    assert any("could not be persisted" in record.getMessage() for record in caplog.records), (
        "best-effort diagnostic must log filesystem failure rather than raising"
    )


def test_nat_model_profile_invocation_uses_configured_endpoint_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml").llms["hypothesis_agent"]
    captured: dict[str, Any] = {}

    class _Response:
        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"idea_records": [], "redaction_status": "passed"}'
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def _fake_urlopen(request: Any, *, timeout: float) -> _Response:
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _Response()

    monkeypatch.setenv("inf_key", "nvapi-test-token")
    monkeypatch.setattr(nat_register.urllib.request, "urlopen", _fake_urlopen)

    content = nat_register._invoke_model_profile(
        profile,
        "prompt text",
        response_schema=NatWriteIdeaRecordInput.model_json_schema(),
        response_schema_name="NatWriteIdeaRecordInput",
    )

    assert json.loads(content)["redaction_status"] == "passed"
    assert captured["url"] == profile.endpoint_url
    assert captured["headers"]["Authorization"] == "Bearer nvapi-test-token"
    assert captured["payload"]["model"] == profile.model_name
    assert captured["payload"]["messages"] == [{"role": "user", "content": "prompt text"}]
    assert captured["payload"]["guided_json"]["title"] == "NatWriteIdeaRecordInput"
    assert "response_format" not in captured["payload"]
    assert captured["timeout"] == profile.timeout_sec


def test_json_schema_structured_output_is_openai_strict_without_mutating_source() -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "implement_candidate.yaml")
    profile = config.llms["candidate_implementation_agent"]
    source_schema = NatOpenCodeJobManifestInput.model_json_schema()

    request_fields = nat_register._structured_output_request_fields(
        profile,
        response_schema=source_schema,
        response_schema_name="NatOpenCodeJobManifestInput",
    )
    strict_schema = request_fields["response_format"]["json_schema"]["schema"]

    assert "manifest_artifact_id" not in source_schema.get("required", [])
    _assert_all_object_properties_are_required(strict_schema)


def _assert_all_object_properties_are_required(schema: Any) -> None:
    if isinstance(schema, list):
        for item in schema:
            _assert_all_object_properties_are_required(item)
        return
    if not isinstance(schema, dict):
        return
    properties = schema.get("properties")
    if isinstance(properties, dict):
        assert set(schema.get("required", [])) == set(properties)
    for value in schema.values():
        _assert_all_object_properties_are_required(value)


def test_live_nat_executor_invokes_materialized_native_config(tmp_path: Path) -> None:
    capture_path = tmp_path / "argv.json"
    fake_nat = tmp_path / "nat"
    fake_nat.write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['INVENTORY_LAB_TEST_CAPTURE']).write_text(json.dumps(sys.argv))\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )
    fake_nat.chmod(0o755)
    executor = NatWorkflowExecutor(
        nat_command=str(fake_nat),
        env={"INVENTORY_LAB_TEST_CAPTURE": str(capture_path)},
    )

    with pytest.raises(NatWorkflowExecutionError, match="exit code 7"):
        executor.run(
            NAT_CONFIG_DIR / "suggest.yaml",
            run_dir=tmp_path / "run",
            input_artifact_ids=["baseline/baseline_evidence_pack.json"],
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            proposed_command_or_task="discover-suggest",
        )

    argv = json.loads(capture_path.read_text(encoding="utf-8"))
    native_config_path = Path(argv[argv.index("--config_file") + 1])
    native = yaml.safe_load(native_config_path.read_text(encoding="utf-8"))

    assert native_config_path.name == "discovery_nat_suggest.yaml"
    assert native_config_path.parent == tmp_path / "run" / "nat" / "runtime"
    assert native_config_path != NAT_CONFIG_DIR / "suggest.yaml"
    assert native["workflow"]["_type"] == "inventory_lab_discovery_workflow"


def test_live_nat_executor_redacts_hidden_seed_failure_output(tmp_path: Path) -> None:
    fake_nat = tmp_path / "nat"
    fake_nat.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "print('prompt artifact leaked hidden promotion seed 999991', file=sys.stderr)\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )
    fake_nat.chmod(0o755)
    executor = NatWorkflowExecutor(nat_command=str(fake_nat))

    with pytest.raises(NatWorkflowExecutionError) as exc_info:
        executor.run(
            NAT_CONFIG_DIR / "suggest.yaml",
            run_dir=tmp_path / "run",
            input_artifact_ids=["baseline/baseline_evidence_pack.json"],
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            proposed_command_or_task="discover-suggest",
            hidden_seed_ids=[999_991],
        )

    message = str(exc_info.value)
    assert "999991" not in message
    assert "[REDACTED_HIDDEN_PROMOTION_SEED]" in message


def test_live_nat_executor_loads_dotenv_credentials_without_serializing_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("inf_key", raising=False)
    secret_value = "nvapi-dotenv-secret"
    env_file = tmp_path / ".env"
    env_file.write_text(f"inf_key={secret_value}\n", encoding="utf-8")
    capture_path = tmp_path / "capture.json"
    fake_nat = tmp_path / "nat"
    fake_nat.write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['INVENTORY_LAB_TEST_CAPTURE']).write_text(json.dumps({\n"
        "    'argv': sys.argv,\n"
        "    'credential_loaded': os.environ.get('inf_key') == 'nvapi-dotenv-secret',\n"
        "}))\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )
    fake_nat.chmod(0o755)
    executor = NatWorkflowExecutor(
        nat_command=str(fake_nat),
        env={"INVENTORY_LAB_TEST_CAPTURE": str(capture_path)},
        credential_env_file=env_file,
    )

    with pytest.raises(NatWorkflowExecutionError) as exc_info:
        executor.run(
            NAT_CONFIG_DIR / "suggest.yaml",
            run_dir=tmp_path / "run",
            input_artifact_ids=["baseline/baseline_evidence_pack.json"],
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            proposed_command_or_task="discover-suggest",
        )

    captured = json.loads(capture_path.read_text(encoding="utf-8"))
    argv = captured["argv"]
    native_config_path = Path(argv[argv.index("--config_file") + 1])
    native_text = native_config_path.read_text(encoding="utf-8")
    native = yaml.safe_load(native_text)

    assert captured["credential_loaded"] is True
    assert native["llms"]["hypothesis_agent"]["api_key"] == "${inf_key}"
    assert secret_value not in native_text
    assert secret_value not in json.dumps(argv)
    assert secret_value not in str(exc_info.value)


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


def test_collect_validated_nat_result_can_validate_retry_trace_window(
    tmp_path: Path,
) -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")
    store = DiscoveryArtifactStore(tmp_path)
    failed_trace = create_nat_trace_record(
        config,
        workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
        agent_role="baseline_steward",
        function_name="read_redacted_artifacts",
        input_artifact_ids=["baseline/baseline_evidence_pack.json"],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        proposed_command_or_task="discover-suggest",
        status="failed",
        timestamp="2026-05-06T00:00:00+00:00",
        redaction_status="not_scanned",
    )
    write_nat_trace_record(store, config, failed_trace)
    write_idea_records(
        store,
        [
            create_idea_record(
                idea_id="idea_retry",
                created_at="2026-05-06T00:00:00+00:00",
                source="mock_nat",
                mechanism="retry-safe NAT idea",
                expected_kpi_impact={"mean_total_cost": "decrease"},
                novelty_diversity_tag="retry",
                risk="low",
                mutation_surface=["candidate_policy"],
                evaluation_cost_estimate={"gate": "search"},
            )
        ],
    )
    _write_succeeded_traces(
        NAT_CONFIG_DIR / "suggest.yaml",
        run_dir=tmp_path,
        input_artifact_ids=["baseline/baseline_evidence_pack.json"],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        proposed_command_or_task="discover-suggest",
        hidden_seed_ids=[],
    )

    result = collect_validated_nat_result(
        config,
        workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
        run_dir=tmp_path,
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        hidden_seed_ids=[],
        trace_start_index=1,
    )

    assert len(result.traces) == len(config.workflow.steps)
    assert all(trace.status == "succeeded" for trace in result.traces)


def test_collect_validated_nat_result_returns_runtime_neutral_agent_traces(
    tmp_path: Path,
) -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")
    store = DiscoveryArtifactStore(tmp_path)
    write_idea_records(
        store,
        [
            create_idea_record(
                idea_id="idea_agent_trace",
                created_at=NOW,
                source="mock_nat",
                mechanism="runtime-neutral trace mapping",
                expected_kpi_impact={"mean_total_cost": "decrease"},
                novelty_diversity_tag="agent_runtime",
                risk="low",
                mutation_surface=["candidate_policy"],
                evaluation_cost_estimate={"gate": "search"},
            )
        ],
    )
    _write_succeeded_traces(
        NAT_CONFIG_DIR / "suggest.yaml",
        run_dir=tmp_path,
        input_artifact_ids=["baseline/baseline_evidence_pack.json"],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        proposed_command_or_task="discover-suggest",
        hidden_seed_ids=[],
    )

    result = collect_validated_nat_result(
        config,
        workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
        run_dir=tmp_path,
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        hidden_seed_ids=[],
    )

    assert result.agent_runtime == "nat_legacy"
    assert result.traces
    assert all(isinstance(trace, AgentTraceRecord) for trace in result.traces)
    first = result.traces[0]
    assert first.agent_runtime == "nat_legacy"
    assert first.runtime_compatibility == "legacy_nat_adapter"
    assert first.tool_name == first.function_name
    assert first.legacy_function_name == first.tool_name
    assert first.timestamp == first.completed_at
    assert first.tool_call_hash


def test_agent_trace_record_rejects_malformed_legacy_nat_trace() -> None:
    with pytest.raises(ValidationError, match="legacy_function_name"):
        AgentTraceRecord(
            trace_id="trace_bad",
            agent_runtime="nat_legacy",
            agent_role="hypothesis_agent",
            model_profile="mock-model",
            model_name="mock-model",
            endpoint_class="nat",
            workflow_config_path="configs/discovery/nat/suggest.yaml",
            tool_name="write_idea_record",
            input_artifact_ids=["baseline/baseline_evidence_pack.json"],
            output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
            permissions=["read_artifacts", "write_ideas", "write_trace"],
            status="succeeded",
            started_at=NOW,
            completed_at=NOW,
            prompt_hash="hash-prompt",
            response_hash="hash-response",
            tool_call_hash="hash-tool-call",
            redaction_status="passed",
            runtime_compatibility="legacy_nat_adapter",
            legacy_function_name=None,
            legacy_proposed_command_or_task="discover-suggest",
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


def test_collect_validated_nat_result_accepts_opencode_manifest_output(
    tmp_path: Path,
) -> None:
    config_path = NAT_CONFIG_DIR / "implement_candidate.yaml"
    config = load_nat_workflow_config(config_path)
    store = DiscoveryArtifactStore(tmp_path)
    manifest = _nat_test_manifest(tmp_path)
    store.write_json("opencode/jobs/opencode_job_task_001.json", manifest)
    _write_succeeded_traces(
        config_path,
        run_dir=tmp_path,
        input_artifact_ids=["task_packets/task_001.json"],
        output_artifact_ids=["opencode/jobs/opencode_job_task_001.json", "nat_trace"],
        proposed_command_or_task="discover-implement-candidate",
        hidden_seed_ids=[],
    )

    result = collect_validated_nat_result(
        config,
        workflow_config_path=config_path,
        run_dir=tmp_path,
        output_artifact_ids=["opencode/jobs/opencode_job_task_001.json", "nat_trace"],
        hidden_seed_ids=[],
    )

    assert result.trace_path.name == "discovery_nat_implement_candidate.jsonl"
    assert len(result.traces) == len(config.workflow.steps)


def test_collect_validated_nat_result_rejects_missing_opencode_manifest(
    tmp_path: Path,
) -> None:
    config_path = NAT_CONFIG_DIR / "implement_candidate.yaml"
    config = load_nat_workflow_config(config_path)
    _write_succeeded_traces(
        config_path,
        run_dir=tmp_path,
        input_artifact_ids=["task_packets/task_001.json"],
        output_artifact_ids=["opencode/jobs/opencode_job_task_001.json", "nat_trace"],
        proposed_command_or_task="discover-implement-candidate",
        hidden_seed_ids=[],
    )

    with pytest.raises(NatWorkflowExecutionError, match="OpenCode job manifest"):
        collect_validated_nat_result(
            config,
            workflow_config_path=config_path,
            run_dir=tmp_path,
            output_artifact_ids=["opencode/jobs/opencode_job_task_001.json", "nat_trace"],
            hidden_seed_ids=[],
        )


def test_collect_validated_nat_result_rejects_missing_opencode_candidate_outputs(
    tmp_path: Path,
) -> None:
    config_path = NAT_CONFIG_DIR / "implement_candidate.yaml"
    config = load_nat_workflow_config(config_path)
    store = DiscoveryArtifactStore(tmp_path)
    manifest = _nat_test_manifest(tmp_path)
    summary = _nat_test_output_summary(manifest)
    run_record = _nat_test_run_record(manifest, summary)
    store.write_json("opencode/jobs/opencode_job_task_001.json", manifest)
    store.write_json("opencode/runs/opencode_job_task_001_run.json", run_record)
    store.write_json("opencode/runs/opencode_job_task_001_outputs.json", summary)
    _write_succeeded_traces(
        config_path,
        run_dir=tmp_path,
        input_artifact_ids=["task_packets/task_001.json"],
        output_artifact_ids=[
            "opencode/jobs/opencode_job_task_001.json",
            "opencode/runs/opencode_job_task_001_run.json",
            "opencode/runs/opencode_job_task_001_outputs.json",
            "candidates/task_001",
            "nat_trace",
        ],
        proposed_command_or_task="discover-implement-candidate",
        hidden_seed_ids=[],
    )

    with pytest.raises(NatWorkflowExecutionError, match="accepted candidate output"):
        collect_validated_nat_result(
            config,
            workflow_config_path=config_path,
            run_dir=tmp_path,
            output_artifact_ids=[
                "opencode/jobs/opencode_job_task_001.json",
                "opencode/runs/opencode_job_task_001_run.json",
                "opencode/runs/opencode_job_task_001_outputs.json",
                "candidates/task_001",
                "nat_trace",
            ],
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


def test_discover_suggest_budget_counts_refreshed_index_not_stale_idea_files(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    store = DiscoveryArtifactStore(run_dir)
    stale = create_idea_record(
        idea_id="idea_stale_from_previous_attempt",
        created_at=NOW,
        source="stale_previous_attempt",
        mechanism="old edge-SKU priority idea from a previous suggest attempt",
        expected_kpi_impact={"mean_total_cost": "decrease"},
        novelty_diversity_tag="stale_priority",
        risk="low",
        mutation_surface=["candidate_policy"],
        evaluation_cost_estimate={"gate": "search"},
    )
    write_idea_records(store, [stale])

    suggest = run_discover_suggest(
        BASELINE_DISCOVERY_CONFIG,
        output=run_dir,
        idea_budget=2,
        nat_executor=MockNatExecutor(),
    )

    assert (run_dir / "ideas" / "idea_stale_from_previous_attempt.json").exists()
    assert [idea.idea_id for idea in suggest.ideas] == ["idea_mock_0", "idea_mock_1"]
    assert len(suggest.idea_paths) == 2


def test_plan_candidates_loads_newest_task_packet_not_lexicographic_last(
    tmp_path: Path,
) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "prompt_001.md").write_text("prompt\n", encoding="utf-8")
    (prompt_dir / "prompt_001.json").write_text('{"prompt_id":"prompt_001"}\n', encoding="utf-8")

    stale_path = store.write_json(
        "task_packets/task_zzzz_stale.json",
        _nat_test_task_packet("task_zzzz_stale"),
    )
    fresh_path = store.write_json(
        "task_packets/task_1111_fresh.json",
        _nat_test_task_packet("task_1111_fresh"),
    )
    os.utime(stale_path, ns=(1, 1))
    os.utime(fresh_path, ns=(2, 2))

    bundle = discovery_planning._load_latest_task_packet_bundle(tmp_path)

    assert bundle.task_packet.task_packet_id == "task_1111_fresh"
    assert bundle.task_packet_path == fresh_path


def test_collect_plan_candidates_validates_newest_task_packet_not_lexicographic_last(
    tmp_path: Path,
) -> None:
    config_path = NAT_CONFIG_DIR / "plan_candidates.yaml"
    config = load_nat_workflow_config(config_path)
    store = DiscoveryArtifactStore(tmp_path)
    selector_payload = NatSelectorDecisionInput(
        run_dir=str(tmp_path),
        input_artifacts=_nat_input_artifact_refs(),
        output_artifact_ids=["selector/latest", "nat_trace"],
        selector_decision=_nat_selector_proposal_payload(),
    )
    write_selector_decision(store, _selector_decision_from_nat_payload(selector_payload))
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "prompt_001.md").write_text("prompt\n", encoding="utf-8")
    (prompt_dir / "prompt_001.json").write_text(
        '{"prompt_hash":"hash-prompt","prompt_id":"prompt_001"}\n',
        encoding="utf-8",
    )
    stale = _nat_test_task_packet("task_zzzz_stale").model_copy(
        update={"prompt_id": "prompt_stale", "prompt_hash": "hash-stale"}
    )
    fresh = _nat_test_task_packet("task_1111_fresh")
    stale_path = store.write_json("task_packets/task_zzzz_stale.json", stale)
    fresh_path = store.write_json("task_packets/task_1111_fresh.json", fresh)
    os.utime(stale_path, ns=(1, 1))
    os.utime(fresh_path, ns=(2, 2))
    _write_succeeded_traces(
        config_path,
        run_dir=tmp_path,
        input_artifact_ids=["summaries/redacted_artifact_summary.json"],
        output_artifact_ids=[
            "selector/latest",
            "prompts/latest",
            "task_packets/latest",
            "nat_trace",
        ],
        proposed_command_or_task="discover-plan-candidates",
        hidden_seed_ids=[],
    )

    result = collect_validated_nat_result(
        config,
        workflow_config_path=config_path,
        run_dir=tmp_path,
        output_artifact_ids=[
            "selector/latest",
            "prompts/latest",
            "task_packets/latest",
            "nat_trace",
        ],
        hidden_seed_ids=[],
    )

    assert result.trace_path.name == "discovery_nat_plan_candidates.jsonl"


def test_discovery_config_accepts_mandatory_nat_and_rejects_forbidden_permission() -> None:
    raw = yaml.safe_load(BASELINE_DISCOVERY_CONFIG.read_text(encoding="utf-8"))
    config = DiscoveryConfig.model_validate(raw)

    assert config.nat is not None
    assert config.nat.workflow_config == Path("configs/discovery/nat/discovery_loop.yaml")
    assert config.agent_runtime is not None
    assert config.agent_runtime.runtime == "nat_legacy"
    assert config.agent_runtime.workflow.workflow_config == config.nat.workflow_config
    assert config.agent_runtime.workflow.trace_dir == config.nat.trace_dir
    assert config.agent_runtime.permissions == config.nat.permissions
    assert config.agent_runtime.legacy_compatibility_adapter == "nat"

    raw["nat"]["permissions"].append("change_simulator")
    with pytest.raises(ValueError, match="forbidden NAT permission"):
        DiscoveryConfig.model_validate(raw)

    raw = yaml.safe_load(BASELINE_DISCOVERY_CONFIG.read_text(encoding="utf-8"))
    raw["agent_runtime"]["permissions"].append("change_simulator")
    with pytest.raises(ValueError, match="forbidden agent runtime permission"):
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


def test_read_redacted_artifacts_caps_total_preview_context_for_large_runs(
    tmp_path: Path,
) -> None:
    """Many evaluated candidates must not make downstream NAT prompts unbounded."""
    store = DiscoveryArtifactStore(tmp_path)
    artifact_paths: list[str] = []
    for idx in range(25):
        artifact_path = f"evaluations/cand_{idx:04d}/score.json"
        store.write_json(
            artifact_path,
            {
                "candidate_id": f"cand_{idx:04d}",
                "metric_blob": "x" * 1000,
            },
        )
        artifact_paths.append(artifact_path)

    summaries = read_redacted_artifacts(
        store,
        artifact_paths,
        hidden_seed_ids=[],
        max_chars=1200,
        max_total_chars=2500,
    )

    preview_chars = sum(len(summary["content_preview"]) for summary in summaries)

    assert len(summaries) == len(artifact_paths)
    assert preview_chars <= 2500
    assert all(summary["content_preview"] for summary in summaries)
    assert all(summary["content_truncated"] for summary in summaries)


def test_read_redacted_artifacts_never_exceeds_tiny_total_preview_budget(
    tmp_path: Path,
) -> None:
    """Total preview cap is strict even when smaller than artifact count."""
    store = DiscoveryArtifactStore(tmp_path)
    artifact_paths: list[str] = []
    for idx in range(5):
        artifact_path = f"evaluations/cand_{idx:04d}/score.json"
        store.write_json(artifact_path, {"metric_blob": "x" * 100})
        artifact_paths.append(artifact_path)

    summaries = read_redacted_artifacts(
        store,
        artifact_paths,
        hidden_seed_ids=[],
        max_chars=1200,
        max_total_chars=3,
    )

    preview_chars = sum(len(summary["content_preview"]) for summary in summaries)

    assert len(summaries) == len(artifact_paths)
    assert preview_chars <= 3
    assert any(summary["content_preview"] == "" for summary in summaries)
    assert all(summary["content_truncated"] for summary in summaries)


def _write_hidden_seed_run_artifacts(run_dir: Path, seed_ids: list[int]) -> None:
    seed_bundle = run_dir / "seeds" / "hidden_promotion.yaml"
    seed_bundle.parent.mkdir(parents=True, exist_ok=True)
    seed_bundle.write_text(yaml.safe_dump({"seed_ids": seed_ids}), encoding="utf-8")
    discovery_config = run_dir / "resolved_discovery_config.yaml"
    discovery_config.write_text(
        yaml.safe_dump({"seeds": {"promotion": str(seed_bundle)}}),
        encoding="utf-8",
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps({"resolved_discovery_config": str(discovery_config)}),
        encoding="utf-8",
    )


def test_registered_read_redacted_artifacts_uses_trusted_hidden_seed_context(
    tmp_path: Path,
) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    hidden_seed = 2101
    _write_hidden_seed_run_artifacts(tmp_path, [hidden_seed])
    artifact_path = "summaries/promotion_summary.json"
    store.write_json(
        artifact_path,
        {"seed": hidden_seed, "note": f"promotion evidence for seed {hidden_seed}"},
    )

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
    assert str(hidden_seed) not in rendered


def test_registered_read_redacted_artifacts_rejects_stale_env_seed_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    artifact_seed = 2101
    stale_env_seed = 2202
    _write_hidden_seed_run_artifacts(tmp_path, [artifact_seed])
    artifact_path = "summaries/promotion_summary.json"
    store.write_json(
        artifact_path,
        {"seed": artifact_seed, "note": f"promotion evidence for seed {artifact_seed}"},
    )
    monkeypatch.setenv(NAT_HIDDEN_SEED_IDS_ENV, json.dumps([stale_env_seed]))

    payload = NatReadRedactedArtifactsInput(
        run_dir=str(tmp_path),
        input_artifacts=[
            {
                "artifact_id": artifact_path,
                "artifact_kind": "score",
            }
        ],
    )

    with pytest.raises(ValueError, match="does not match hidden promotion seeds"):
        _read_redacted_artifacts_for_payload(payload)


def test_registered_read_redacted_artifacts_rejects_unreadable_or_tampered_refs(
    tmp_path: Path,
) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    store.write_json("summaries/ok.json", {"metric": 1.0})
    (tmp_path / "summaries" / "directory").mkdir()

    with pytest.raises(IsADirectoryError, match="NAT input artifact is a directory"):
        _read_redacted_artifacts_for_payload(
            NatReadRedactedArtifactsInput(
                run_dir=str(tmp_path),
                input_artifacts=[
                    {
                        "artifact_id": "summaries/directory",
                        "artifact_kind": "gate_summary",
                        "path": "summaries/directory",
                        "artifact_type": "file",
                        "candidate_visible": False,
                        "hash_basis": "persisted_bytes",
                    }
                ],
            )
        )

    with pytest.raises(ValueError, match="hash mismatch"):
        _read_redacted_artifacts_for_payload(
            NatReadRedactedArtifactsInput(
                run_dir=str(tmp_path),
                input_artifacts=[
                    {
                        "artifact_id": "summaries/ok.json",
                        "artifact_kind": "gate_summary",
                        "path": "summaries/ok.json",
                        "artifact_type": "file",
                        "candidate_visible": False,
                        "hash_basis": "persisted_bytes",
                        "hash": "0" * 64,
                    }
                ],
            )
        )


# ---------------------------------------------------------------------------
# Regression: NAT validation-summary serialization must survive Pydantic
# ``ValidationError`` whose ``ctx`` holds a live ``ValueError`` instance.
# Previously this path called ``json.dumps(error.errors(include_input=False))``
# which raised ``TypeError: Object of type ValueError is not JSON serializable``
# and killed the entire NAT workflow before the retry loop could run.
# See ``_validation_error_summary`` / ``_validation_feedback`` in
# ``src/inventory_lab/discovery/nat_register.py``.
# ---------------------------------------------------------------------------


class _ModelWithValidatorRaisingValueError(BaseModel):
    """Test model whose ``@model_validator`` raises ``ValueError``.

    Pydantic v2 places the originating ``ValueError`` in
    ``errors()[i]["ctx"]["error"]``. The stdlib ``json`` encoder cannot
    serialize that, so any code that does ``json.dumps(error.errors(...))``
    will crash. This fixture lets the regression tests reproduce that exact
    shape.
    """

    x: int

    @model_validator(mode="after")
    def _x_must_be_nonneg(self) -> _ModelWithValidatorRaisingValueError:
        if self.x < 0:
            raise ValueError("x must be nonneg")
        return self


def _validation_error_with_value_error_ctx() -> ValidationError:
    try:
        _ModelWithValidatorRaisingValueError.model_validate({"x": -1})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected ValidationError")


def test_validation_error_summary_survives_validator_value_error_ctx() -> None:
    error = _validation_error_with_value_error_ctx()

    raw_errors = error.errors(include_input=False)
    assert raw_errors and isinstance(raw_errors[0].get("ctx", {}).get("error"), ValueError), (
        "regression precondition: Pydantic must still place a live ValueError "
        "instance in errors()[0]['ctx']['error']"
    )

    summary = _validation_error_summary(error)

    parsed = json.loads(summary)
    assert isinstance(parsed, list) and parsed
    assert parsed[0]["type"] == "value_error"
    assert "x must be nonneg" in parsed[0]["msg"]
    ctx_error = parsed[0].get("ctx", {}).get("error")
    assert isinstance(ctx_error, str)
    assert "x must be nonneg" in ctx_error


def test_validation_error_summary_passes_through_non_validation_errors() -> None:
    assert _validation_error_summary(ValueError("boom")) == "boom"
    assert _validation_error_summary(RuntimeError("nope")) == "nope"


def test_validation_feedback_never_breaks_when_summary_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _explode(_error: Exception) -> str:
        raise RuntimeError("summarizer regressed")

    monkeypatch.setattr(nat_register, "_validation_error_summary", _explode)

    feedback = _validation_feedback("invalid response body", ValueError("upstream"))

    assert "Validation error: ValueError" in feedback
    assert "summarizer regressed" in feedback
    assert "upstream" in feedback
    assert "invalid response body" in feedback


def test_validation_feedback_uses_canonical_summary_on_validation_error() -> None:
    error = _validation_error_with_value_error_ctx()
    feedback = _validation_feedback("the offending llm json", error)

    assert feedback.startswith("Validation error: ValidationError:")
    assert "x must be nonneg" in feedback
    assert "the offending llm json" in feedback
    assert "summary unavailable" not in feedback
