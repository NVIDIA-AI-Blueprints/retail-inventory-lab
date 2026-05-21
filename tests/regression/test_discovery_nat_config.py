"""Mandatory live-NAT config, trace, and executor-boundary tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError, model_validator

import inventory_lab.discovery.nat_register as nat_register
from inventory_lab.config.discovery import DiscoveryConfig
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
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    NatTraceRecord,
    OpenCodeJobManifest,
    OpenCodeRunRecord,
)
from inventory_lab.discovery.nat_register import (
    _artifact_refs,
    _build_model_prompt,
    _idea_records_from_nat_payload,
    _opencode_manifest_from_nat_payload,
    _read_redacted_artifacts_for_payload,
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
    NatOpenCodeJobManifestInput,
    NatReadRedactedArtifactsInput,
    NatWorkflowConfig,
    NatWriteIdeaRecordInput,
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
NOW = "2026-05-06T00:00:00+00:00"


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
        expected_outputs={"candidate_file": "candidate.py"},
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


def test_nat_idea_record_input_rejects_policy_agent_contamination(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="inventory-control MDP policies"):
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
                    "mechanism": (
                        "add attention over agent interactions to improve multi-agent coordination"
                    ),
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


def test_nat_idea_record_input_rejects_unsupported_backorder_state(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="unsupported backorder state"):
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
    assert "not ideas about software agents" in prompt
    assert "multi-agent reinforcement learning" in prompt
    assert "NAT workflow role: hypothesis_agent" in prompt
    assert "Agent role:" not in prompt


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


def test_step_payload_reports_schema_paths_after_failed_repairs(
    monkeypatch: pytest.MonkeyPatch,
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
                    "run_dir": "artifacts/discovery/ts1_run",
                    "input_artifacts": [],
                    "output_artifact_ids": ["ideas/index.jsonl", "nat_trace"],
                    "hidden_seed_ids_redacted": True,
                },
                runtime_inputs={"idea_budget": 4},
                previous_outputs={},
            )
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
