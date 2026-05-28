"""NAT runtime registrations for inventory-lab discovery functions.

These functions are narrow artifact IO boundaries. They validate structured
inputs and write/read explicit artifacts; they do not invent agent decisions or
replace live model reasoning.
"""

import asyncio
import copy
import hashlib
import json
import logging
import os
import re
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from pydantic import ConfigDict, ValidationError

from inventory_lab.config.discovery import DiscoveryContextBudgetConfig

from .artifacts import DiscoveryArtifactStore, read_json_artifact
from .constants import OPENCODE_REQUIRED_CODING_PROFILE
from .context_pack import assert_context_pack_redacted, validate_context_pack_hash
from .ideas import IdeaCatalog, create_idea_record, write_idea_records
from .models import (
    AnalysisReport,
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    DiscoveryContextBudgetReport,
    DiscoveryContextPack,
    DiscoveryEvidencePack,
    IdeaRecord,
    NatTraceRecord,
    OpenCodeJobManifest,
    OpenCodeRunRecord,
    ReviewRecord,
    SelectorDecision,
)
from .nat_tools import (
    NAT_HIDDEN_SEED_IDS_ENV,
    NatAnalysisReportInput,
    NatAnalysisReportOutput,
    NatEvaluationIntentInput,
    NatEvaluationIntentOutput,
    NatModelProfile,
    NatOpenCodeHarnessResultInput,
    NatOpenCodeHarnessResultOutput,
    NatOpenCodeJobManifestInput,
    NatOpenCodeJobManifestOutput,
    NatPromotionDraftInput,
    NatPromotionDraftOutput,
    NatPromptArtifactInput,
    NatPromptArtifactOutput,
    NatReadRedactedArtifactsInput,
    NatRedactedArtifactsOutput,
    NatReviewRecordInput,
    NatReviewRecordOutput,
    NatSelectorDecisionInput,
    NatSelectorDecisionOutput,
    NatTaskPacketInput,
    NatTaskPacketOutput,
    NatToolInputBase,
    NatTraceWriteInput,
    NatTraceWriteOutput,
    NatWriteIdeaRecordInput,
    NatWriteIdeaRecordOutput,
    create_nat_trace_record,
    load_nat_workflow_config,
    nat_function_model_registry,
    read_redacted_artifact_refs,
    resolve_hidden_seed_ids_for_nat_payload,
    write_nat_trace_record,
)
from .opencode_contract import (
    OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH,
    candidate_artifact_output_dir,
    task_packet_expected_outputs,
)
from .opencode_harness import OpenCodeHarnessConfig, opencode_command_template_hash
from .prompts import (
    candidate_api_contract,
    candidate_metadata_template,
    governance_constraints,
    prompt_contract_refs,
    prompt_evaluation_plan,
)
from .seed_visibility import find_seed_id_leaks, redact_seed_id_tokens
from .selector import write_selector_decision

logger = logging.getLogger(__name__)

_DEFAULT_NAT_TASK_PACKET_BUDGET = DiscoveryContextBudgetConfig(
    max_items=16,
    max_chars_per_item=1500,
    max_total_chars=12000,
    max_bytes=64 * 1024,
)
_DEFAULT_NAT_PROMPT_MARKDOWN_BUDGET = DiscoveryContextBudgetConfig(
    max_items=16,
    max_chars_per_item=1500,
    max_total_chars=12000,
    max_bytes=48 * 1024,
)
_DEFAULT_NAT_PROMPT_METADATA_BUDGET = DiscoveryContextBudgetConfig(
    max_items=16,
    max_chars_per_item=1200,
    max_total_chars=8000,
    max_bytes=48 * 1024,
)
_FORBIDDEN_PROMPT_METADATA_CONTEXT_KEYS = frozenset(
    {"context", "idea_catalog", "candidate_evidence"}
)
_REDACTED_HIDDEN_PROMOTION_SEED = "[REDACTED_HIDDEN_PROMOTION_SEED]"


class _StrictFunctionConfig(FunctionBaseConfig):
    """Strict NAT function config base for inventory-lab tools."""

    model_config = ConfigDict(extra="forbid")


class ReadRedactedArtifactsConfig(_StrictFunctionConfig, name="read_redacted_artifacts"):
    """Read artifact previews with hidden promotion details redacted."""


class WriteIdeaRecordConfig(_StrictFunctionConfig, name="write_idea_record"):
    """Materialize NAT idea proposals into IdeaRecord artifacts."""


class SelectHypothesesConfig(_StrictFunctionConfig, name="select_hypotheses"):
    """Write a SelectorDecision artifact supplied by a NAT agent."""


class WritePromptArtifactConfig(_StrictFunctionConfig, name="write_prompt_artifact"):
    """Write prompt markdown and metadata artifacts supplied by a NAT agent."""


class WriteTaskPacketConfig(_StrictFunctionConfig, name="write_task_packet"):
    """Write a CodingTaskPacket artifact supplied by a NAT agent."""


class PrepareOpenCodeJobManifestConfig(
    _StrictFunctionConfig,
    name="prepare_opencode_job_manifest",
):
    """Prepare a pre-run OpenCode job manifest from an explicit task packet."""


class RecordOpenCodeHarnessResultConfig(
    _StrictFunctionConfig,
    name="record_opencode_harness_result",
):
    """Record a local OpenCode harness result after repo validation."""


class WriteReviewRecordConfig(_StrictFunctionConfig, name="write_review_record"):
    """Write a ReviewRecord artifact supplied by a NAT agent."""


class ScheduleEvaluationCommandConfig(
    _StrictFunctionConfig,
    name="schedule_evaluation_command",
):
    """Write evaluator command-intent artifacts supplied by a NAT agent."""


class WriteAnalysisReportConfig(_StrictFunctionConfig, name="write_analysis_report"):
    """Write an AnalysisReport artifact supplied by a NAT agent."""


class DraftPromotionPackageConfig(_StrictFunctionConfig, name="draft_promotion_package"):
    """Write promotion draft artifacts supplied by a NAT agent."""


class WriteNatTraceConfig(_StrictFunctionConfig, name="write_nat_trace"):
    """Write a NatTraceRecord artifact supplied by a NAT workflow."""


class InventoryLabDiscoveryWorkflowConfig(
    _StrictFunctionConfig,
    name="inventory_lab_discovery_workflow",
):
    """NAT-native root function for inventory-lab workflow YAML."""

    workflow_config_path: str


def _hidden_seed_ids_for_payload(payload: NatToolInputBase) -> list[int]:
    return resolve_hidden_seed_ids_for_nat_payload(
        Path(payload.run_dir),
        payload.input_artifacts,
    )


def _read_redacted_artifacts_for_payload(
    payload: NatReadRedactedArtifactsInput,
) -> list[dict[str, Any]]:
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    return read_redacted_artifact_refs(
        store,
        payload.input_artifacts,
        hidden_seed_ids=_hidden_seed_ids_for_payload(payload),
        max_chars=payload.max_chars,
        max_total_chars=payload.max_total_chars,
    )


def _selector_decision_from_nat_payload(
    payload: NatSelectorDecisionInput,
    *,
    now_utc: datetime | None = None,
) -> SelectorDecision:
    """Materialize a strict ``SelectorDecision`` from a NAT proposal payload.

    Mirrors ``_idea_records_from_nat_payload`` for ideas: the LLM authors only
    ``NatSelectorDecisionProposal`` content; the repo owns audit metadata
    (``selector_decision_id``, ``created_at``, ``candidate_pool_snapshot_id``,
    ``input_pool_hash``, ``decision_hash``). Centralizing this here keeps the
    LLM payload schema-aligned with what ``register_select_hypotheses`` will
    actually persist, instead of failing later inside ``_run`` against a
    ``dict[str, Any]`` that bypasses the prompt's repair loop.
    """
    proposal = payload.selector_decision
    input_artifact_ids = [
        artifact.path or artifact.artifact_id for artifact in payload.input_artifacts
    ]
    if not input_artifact_ids:
        raise ValueError(
            "select_hypotheses requires input artifacts to anchor the selector decision"
        )
    pool_payload = {
        "selected_idea_ids": list(proposal.selected_idea_ids),
        "selected_candidate_ids": list(proposal.selected_candidate_ids),
        "input_artifact_ids": list(input_artifact_ids),
        "user_preferences": dict(proposal.user_preferences),
        "exploration_weight": proposal.exploration_weight,
        "exploitation_weight": proposal.exploitation_weight,
        "rejected_alternatives": list(proposal.rejected_alternatives),
        "combination_plan_id": proposal.combination_plan_id,
    }
    pool_hash = _stable_nat_hash(pool_payload)
    created_at = (now_utc or datetime.now(UTC)).isoformat()
    decision_payload: dict[str, Any] = {
        "selector_decision_id": f"selector_{pool_hash[:12]}",
        "created_at": created_at,
        "input_artifact_ids": list(input_artifact_ids),
        "candidate_pool_snapshot_id": f"pool_{pool_hash[:12]}",
        "exploration_weight": proposal.exploration_weight,
        "exploitation_weight": proposal.exploitation_weight,
        "selected_idea_ids": list(proposal.selected_idea_ids),
        "selected_candidate_ids": list(proposal.selected_candidate_ids),
        "rationale": proposal.rationale,
        "diversity_coverage": dict(proposal.diversity_coverage),
        "pareto_context": dict(proposal.pareto_context),
        "near_miss_context": dict(proposal.near_miss_context),
        "interesting_failure_context": dict(proposal.interesting_failure_context),
        "user_preferences": dict(proposal.user_preferences),
        "next_actions": list(proposal.next_actions),
        "input_pool_hash": pool_hash,
        "decision_hash": "pending",
        "rejected_alternatives": list(proposal.rejected_alternatives),
        "combination_plan_id": proposal.combination_plan_id,
        "ablation_plan": (
            dict(proposal.ablation_plan) if proposal.ablation_plan is not None else None
        ),
        "stop_condition_status": proposal.stop_condition_status,
    }
    decision_payload["decision_hash"] = _stable_nat_hash(decision_payload)
    return SelectorDecision.model_validate(decision_payload)


def _task_packet_from_nat_payload(
    payload: NatTaskPacketInput,
    *,
    now_utc: datetime | None = None,
) -> CodingTaskPacket:
    """Materialize a strict ``CodingTaskPacket`` from a NAT proposal payload.

    Mirrors ``_selector_decision_from_nat_payload`` for task packets: the LLM
    authors only ``NatCodingTaskPacketProposal`` content; repo-owned audit
    metadata (``task_packet_id``, ``created_at``, ``task_packet_hash``) is
    computed deterministically. This keeps the LLM-authorable surface aligned
    with what ``register_write_task_packet`` persists and routes shape drift
    through ``_build_step_payload``'s repair loop instead of letting it
    explode inside ``_run`` against the strict ``CodingTaskPacket`` validator.
    """
    proposal = payload.task_packet
    created_at = (now_utc or datetime.now(UTC)).isoformat()
    id_payload = {
        "prompt_id": proposal.prompt_id,
        "idea_ids": list(proposal.idea_ids),
        "selector_decision_id": proposal.selector_decision_id,
        "baseline_pack_id": proposal.baseline_pack_id,
    }
    id_hash = _stable_nat_hash(id_payload)
    task_packet_id = f"task_{id_hash[:12]}"
    context_pack_ref, context_pack_budget_report = _nat_context_pack_reference(payload)
    resolved_context_pack_ref = (
        dict(context_pack_ref) if context_pack_ref else dict(proposal.context_pack_ref)
    )
    resolved_context_pack_budget_report = (
        dict(context_pack_budget_report)
        if context_pack_budget_report
        else dict(proposal.context_pack_budget_report)
    )
    resolved_contract_refs = _nat_contract_refs(
        candidate_api=proposal.candidate_api_contract,
        governance=proposal.governance_constraints,
        evaluation=proposal.evaluation_plan,
    )
    input_artifact_hashes = dict(sorted(proposal.input_artifact_hashes.items()))
    context_artifact_id = str(
        resolved_context_pack_ref.get("context_pack_artifact_id") or "context/context_pack.json"
    )
    context_hash = resolved_context_pack_ref.get("context_pack_hash")
    if isinstance(context_hash, str) and context_hash.strip():
        input_artifact_hashes[context_artifact_id] = context_hash.strip()
    candidate_metadata_template = dict(proposal.candidate_metadata_template)
    candidate_metadata_template.update(
        {
            "task_packet_id": task_packet_id,
            "idea_ids": list(proposal.idea_ids),
            "selector_decision_id": proposal.selector_decision_id,
            "artifact_output_dir": proposal.artifact_output_dir,
        }
    )
    task_packet_payload: dict[str, Any] = {
        "task_packet_id": task_packet_id,
        "created_at": created_at,
        "prompt_id": proposal.prompt_id,
        "idea_ids": list(proposal.idea_ids),
        "selector_decision_id": proposal.selector_decision_id,
        "baseline_pack_id": proposal.baseline_pack_id,
        "allowed_mutation_surface": list(proposal.allowed_mutation_surface),
        "candidate_api_contract": dict(proposal.candidate_api_contract),
        "candidate_metadata_template": candidate_metadata_template,
        "expected_outputs": dict(proposal.expected_outputs),
        "artifact_output_dir": proposal.artifact_output_dir,
        "review_gate_requirements": dict(proposal.review_gate_requirements),
        "evaluation_plan": dict(proposal.evaluation_plan),
        "governance_constraints": dict(proposal.governance_constraints),
        "task_packet_hash": "pending",
        "prompt_hash": proposal.prompt_hash,
        "input_artifact_hashes": input_artifact_hashes,
        "context_pack_ref": resolved_context_pack_ref,
        "context_pack_budget_report": resolved_context_pack_budget_report,
        "contract_refs": resolved_contract_refs,
        "budget_report": {},
        "human_approval_id": proposal.human_approval_id,
        "coding_agent_profile": proposal.coding_agent_profile,
        "repair_context": (
            dict(proposal.repair_context) if proposal.repair_context is not None else None
        ),
        "ablation_plan_id": proposal.ablation_plan_id,
        "combination_parent_ids": list(proposal.combination_parent_ids),
    }
    task_packet_payload = _finalize_nat_task_packet_budget(task_packet_payload)
    return CodingTaskPacket.model_validate(task_packet_payload)


def _nat_context_pack_reference(
    payload: NatToolInputBase,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        artifact_path = _first_artifact_ref_path(payload, "context_pack")
    except ValueError:
        return {}, {}
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    pack = store.read_json(artifact_path, DiscoveryContextPack)
    validate_context_pack_hash(pack)
    assert_context_pack_redacted(
        pack,
        hidden_seed_ids=_hidden_seed_ids_for_payload(payload),
    )
    context_ref = {
        "context_pack_artifact_id": artifact_path,
        "context_pack_id": pack.context_pack_id,
        "context_pack_hash": pack.context_pack_hash,
        "hash_basis": pack.hash_basis,
        "selected_idea_ids": [entry.idea_id for entry in pack.idea_catalog],
        "candidate_evidence_pack_hashes": sorted(
            {ref.evidence_pack_hash for ref in pack.candidate_evidence}
        ),
        "candidate_evidence_section_count": len(pack.candidate_evidence),
    }
    budget_report = {
        section: report.model_dump(mode="json") for section, report in pack.budget_report.items()
    }
    return context_ref, budget_report


def _nat_contract_refs(
    *,
    candidate_api: dict[str, Any],
    governance: dict[str, Any],
    evaluation: dict[str, Any],
) -> dict[str, dict[str, str]]:
    return {
        "candidate_api_contract": {
            "version": "candidate_api_contract.v1",
            "hash": _stable_nat_hash(candidate_api),
        },
        "governance_constraints": {
            "version": "governance_constraints.v1",
            "hash": _stable_nat_hash(governance),
        },
        "evaluation_plan": {
            "version": "evaluation_plan.v1",
            "hash": _stable_nat_hash(evaluation),
        },
    }


def _finalize_nat_task_packet_budget(payload: dict[str, Any]) -> dict[str, Any]:
    finalized = dict(payload)
    source_count = (
        len(finalized.get("idea_ids", []))
        + (1 if finalized.get("context_pack_ref") else 0)
        + len(finalized.get("contract_refs", {}))
    )
    source_count = max(1, source_count)
    for _ in range(3):
        report = _nat_budget_report_for_json(
            finalized,
            budget=_DEFAULT_NAT_TASK_PACKET_BUDGET,
            raw_source_count=source_count,
            included_count=source_count,
            omitted_count=0,
            inclusion_reason="compact_nat_task_packet_context_pack_and_contract_refs",
        )
        finalized["budget_report"] = {"task_packet": report.model_dump(mode="json")}
        hash_payload = dict(finalized)
        hash_payload["task_packet_hash"] = "pending"
        finalized["task_packet_hash"] = _stable_nat_hash(hash_payload)
    _assert_nat_budget_within_limits(
        "task_packet",
        DiscoveryContextBudgetReport.model_validate(finalized["budget_report"]["task_packet"]),
    )
    return finalized


def _nat_budget_report_for_json(
    payload: Any,
    *,
    budget: DiscoveryContextBudgetConfig,
    raw_source_count: int,
    included_count: int,
    omitted_count: int,
    inclusion_reason: str,
) -> DiscoveryContextBudgetReport:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return _nat_budget_report(
        emitted_chars=len(rendered),
        emitted_bytes=len(rendered.encode("utf-8")),
        budget=budget,
        raw_source_count=raw_source_count,
        included_count=included_count,
        omitted_count=omitted_count,
        inclusion_reason=inclusion_reason,
    )


def _nat_budget_report_for_text(
    text: str,
    *,
    budget: DiscoveryContextBudgetConfig,
    raw_source_count: int,
    included_count: int,
    omitted_count: int,
    inclusion_reason: str,
) -> DiscoveryContextBudgetReport:
    return _nat_budget_report(
        emitted_chars=len(text),
        emitted_bytes=len(text.encode("utf-8")),
        budget=budget,
        raw_source_count=raw_source_count,
        included_count=included_count,
        omitted_count=omitted_count,
        inclusion_reason=inclusion_reason,
    )


def _nat_budget_report(
    *,
    emitted_chars: int,
    emitted_bytes: int,
    budget: DiscoveryContextBudgetConfig,
    raw_source_count: int,
    included_count: int,
    omitted_count: int,
    inclusion_reason: str,
) -> DiscoveryContextBudgetReport:
    truncation_reason: str | None = None
    if included_count > budget.max_items:
        truncation_reason = _append_nat_budget_reason(truncation_reason, "max_items")
    if emitted_chars > budget.max_total_chars:
        truncation_reason = _append_nat_budget_reason(truncation_reason, "max_total_chars")
    max_bytes = budget.max_bytes
    if max_bytes is not None and emitted_bytes > max_bytes:
        truncation_reason = _append_nat_budget_reason(truncation_reason, "max_bytes")
    return DiscoveryContextBudgetReport(
        max_items=budget.max_items,
        max_chars_per_item=budget.max_chars_per_item,
        max_total_chars=budget.max_total_chars,
        max_bytes=max_bytes,
        raw_source_count=raw_source_count,
        included_count=included_count,
        omitted_count=omitted_count,
        emitted_chars=emitted_chars,
        emitted_bytes=emitted_bytes,
        truncation_reason=truncation_reason,
        inclusion_reason=inclusion_reason,
    )


def _append_nat_budget_reason(existing: str | None, reason: str) -> str:
    if existing is None:
        return reason
    if reason in existing.split("+"):
        return existing
    return f"{existing}+{reason}"


def _finalize_nat_prompt_metadata(
    *,
    prompt_text: str,
    prompt_metadata: dict[str, Any],
    context_pack_ref: dict[str, Any],
    context_pack_budget_report: dict[str, Any],
) -> dict[str, Any]:
    forbidden = sorted(_FORBIDDEN_PROMPT_METADATA_CONTEXT_KEYS.intersection(prompt_metadata))
    if forbidden:
        raise ValueError(
            "prompt metadata must cite compact context-pack refs instead of full context keys: "
            f"{forbidden}"
        )
    finalized = dict(prompt_metadata)
    finalized.setdefault("candidate_visible", True)
    finalized["context_pack_ref"] = dict(
        context_pack_ref or finalized.get("context_pack_ref") or {}
    )
    finalized["context_pack_budget_report"] = dict(
        context_pack_budget_report or finalized.get("context_pack_budget_report") or {}
    )
    budget_report = dict(finalized.get("budget_report") or {})
    budget_report["prompt_markdown"] = _nat_budget_report_for_text(
        prompt_text,
        budget=_DEFAULT_NAT_PROMPT_MARKDOWN_BUDGET,
        raw_source_count=1,
        included_count=1,
        omitted_count=0,
        inclusion_reason="nat_prompt_markdown",
    ).model_dump(mode="json")
    finalized["budget_report"] = budget_report
    for _ in range(3):
        report = _nat_budget_report_for_json(
            finalized,
            budget=_DEFAULT_NAT_PROMPT_METADATA_BUDGET,
            raw_source_count=max(1, len(finalized)),
            included_count=max(1, len(finalized)),
            omitted_count=0,
            inclusion_reason="nat_prompt_metadata_context_pack_and_contract_refs",
        )
        finalized["budget_report"] = {
            **dict(finalized.get("budget_report") or {}),
            "prompt_metadata": report.model_dump(mode="json"),
        }
    _assert_nat_budget_within_limits(
        "prompt_markdown",
        DiscoveryContextBudgetReport.model_validate(finalized["budget_report"]["prompt_markdown"]),
    )
    _assert_nat_budget_within_limits(
        "prompt_metadata",
        DiscoveryContextBudgetReport.model_validate(finalized["budget_report"]["prompt_metadata"]),
    )
    return finalized


def _sanitize_hidden_seed_text(text: str, hidden_seed_ids: list[int]) -> str:
    return redact_seed_id_tokens(text, hidden_seed_ids)


def _sanitize_hidden_seed_substrings(text: str, hidden_seed_ids: list[int]) -> str:
    redacted = _sanitize_hidden_seed_text(text, hidden_seed_ids)
    for seed_id in hidden_seed_ids:
        redacted = redacted.replace(str(seed_id), _REDACTED_HIDDEN_PROMOTION_SEED)
    return redacted


def _sanitize_hidden_seed_payload(value: Any, hidden_seed_ids: list[int]) -> Any:
    hidden = {int(seed_id) for seed_id in hidden_seed_ids}
    if isinstance(value, str):
        return _sanitize_hidden_seed_substrings(value, hidden_seed_ids)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return _REDACTED_HIDDEN_PROMOTION_SEED if value in hidden else value
    if isinstance(value, list):
        return [_sanitize_hidden_seed_payload(item, hidden_seed_ids) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_hidden_seed_payload(item, hidden_seed_ids) for item in value]
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            sanitized_key = _sanitize_hidden_seed_text(str(key), hidden_seed_ids)
            sanitized[sanitized_key] = _sanitize_hidden_seed_payload(item, hidden_seed_ids)
        return sanitized
    return value


def _sanitize_prompt_id_component(value: str, hidden_seed_ids: list[int]) -> str:
    redacted = _sanitize_hidden_seed_substrings(value.lower(), hidden_seed_ids)
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", redacted)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
    return cleaned[:48] or "candidate"


def _repo_owned_prompt_id(
    payload: NatPromptArtifactInput,
    *,
    context_pack_ref: dict[str, Any],
    prompt_hash: str,
    hidden_seed_ids: list[int],
) -> str:
    idea_ids_raw = context_pack_ref.get("selected_idea_ids")
    if not isinstance(idea_ids_raw, list) or not idea_ids_raw:
        idea_ids_raw = payload.prompt_metadata.get("idea_ids")
    idea_ids = [str(item) for item in idea_ids_raw] if isinstance(idea_ids_raw, list) else []
    visible_slug_source = idea_ids[0] if idea_ids else payload.prompt_id
    if visible_slug_source.startswith("idea_"):
        visible_slug_source = visible_slug_source.removeprefix("idea_")
    slug = _sanitize_prompt_id_component(visible_slug_source, hidden_seed_ids)
    id_hash = _stable_nat_hash(
        {
            "context_pack_hash": context_pack_ref.get("context_pack_hash"),
            "idea_ids": idea_ids,
            "prompt_hash": prompt_hash,
        }
    )
    return f"prompt_{slug}_{id_hash[:12]}"


def _write_nat_prompt_artifact_payload(
    payload: NatPromptArtifactInput,
) -> NatPromptArtifactOutput:
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
    context_pack_ref, context_pack_budget_report = _nat_context_pack_reference(payload)
    sanitized_markdown = _sanitize_hidden_seed_text(payload.prompt_markdown, hidden_seed_ids)
    prompt_text = sanitized_markdown + "\n"
    prompt_hash = _prompt_markdown_artifact_hash(prompt_text)
    prompt_id = _repo_owned_prompt_id(
        payload,
        context_pack_ref=context_pack_ref,
        prompt_hash=prompt_hash,
        hidden_seed_ids=hidden_seed_ids,
    )
    _assert_nat_text_has_no_hidden_seed_leaks(
        prompt_text,
        hidden_seed_ids=hidden_seed_ids,
        artifact_name=f"{prompt_id}.md",
    )
    sanitized_metadata = _sanitize_hidden_seed_payload(payload.prompt_metadata, hidden_seed_ids)
    if not isinstance(sanitized_metadata, dict):
        sanitized_metadata = {}
    hidden_seed_redaction_applied = (
        sanitized_markdown != payload.prompt_markdown
        or sanitized_metadata != payload.prompt_metadata
    )
    prompt_metadata = _finalize_nat_prompt_metadata(
        prompt_text=prompt_text,
        prompt_metadata={
            **sanitized_metadata,
            "prompt_id": prompt_id,
            "prompt_hash": prompt_hash,
            "seed_redaction": {
                "hidden_seed_ids_visible": False,
                "hidden_seed_tokens_redacted": hidden_seed_redaction_applied,
                "repo_owned_prompt_id": True,
                "llm_prompt_id_discarded": payload.prompt_id != prompt_id,
            },
        },
        context_pack_ref=context_pack_ref,
        context_pack_budget_report=context_pack_budget_report,
    )
    prompt_path = store.path_for(Path("prompts") / f"{prompt_id}.md")
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(prompt_text, encoding="utf-8")
    store.write_json(
        Path("prompts") / f"{prompt_id}.json",
        prompt_metadata,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return NatPromptArtifactOutput(
        prompt_id=prompt_id,
        prompt_hash=prompt_hash,
        output_artifact_ids=payload.output_artifact_ids,
        redaction_status="passed",
    )


def _assert_nat_text_has_no_hidden_seed_leaks(
    text: str,
    *,
    hidden_seed_ids: list[int],
    artifact_name: str,
) -> None:
    leaked = find_seed_id_leaks(text, hidden_seed_ids)
    if leaked:
        raise ValueError(
            f"{artifact_name} leaked hidden promotion seed IDs; "
            f"{len(leaked)} token(s) were redacted from diagnostics"
        )


def _assert_nat_budget_within_limits(
    section_name: str,
    report: DiscoveryContextBudgetReport,
) -> None:
    failures: list[str] = []
    if report.included_count > report.max_items:
        failures.append(f"items {report.included_count} > {report.max_items}")
    if report.emitted_chars > report.max_total_chars:
        failures.append(f"chars {report.emitted_chars} > {report.max_total_chars}")
    if report.max_bytes is not None and report.emitted_bytes > report.max_bytes:
        failures.append(f"bytes {report.emitted_bytes} > {report.max_bytes}")
    if failures:
        raise ValueError(f"{section_name} exceeds configured NAT artifact budget: {failures}")


def _review_record_from_nat_payload(
    payload: NatReviewRecordInput,
    *,
    now_utc: datetime | None = None,
) -> ReviewRecord:
    """Materialize a strict ``ReviewRecord`` from a NAT proposal payload.

    Repo-owned audit metadata (``review_id``, ``created_at``,
    ``review_hash``) is computed deterministically from the proposal's
    candidate-input hashes; the LLM authors only the verdict and supporting
    references.
    """
    proposal = payload.review_record
    created_at = (now_utc or datetime.now(UTC)).isoformat()
    id_payload = {
        "candidate_id": proposal.candidate_id,
        "task_packet_id": proposal.task_packet_id,
        "candidate_code_hash": proposal.candidate_code_hash,
        "candidate_config_hash": proposal.candidate_config_hash,
        "metadata_hash": proposal.metadata_hash,
        "review_agent_profile": proposal.review_agent_profile,
    }
    id_hash = _stable_nat_hash(id_payload)
    review_id = f"review_{id_hash[:12]}"
    review_payload: dict[str, Any] = {
        "review_id": review_id,
        "created_at": created_at,
        "candidate_id": proposal.candidate_id,
        "task_packet_id": proposal.task_packet_id,
        "review_status": proposal.review_status,
        "check_results": dict(proposal.check_results),
        "failure_categories": list(proposal.failure_categories),
        "candidate_metadata_complete": proposal.candidate_metadata_complete,
        "no_simulator_semantic_changes": proposal.no_simulator_semantic_changes,
        "no_evaluator_loopholes": proposal.no_evaluator_loopholes,
        "no_hidden_seed_access": proposal.no_hidden_seed_access,
        "no_hidden_cpu_sync": proposal.no_hidden_cpu_sync,
        "side_effect_boundary_status": proposal.side_effect_boundary_status,
        "reviewed_artifact_paths": dict(proposal.reviewed_artifact_paths),
        "candidate_code_hash": proposal.candidate_code_hash,
        "candidate_config_hash": proposal.candidate_config_hash,
        "metadata_hash": proposal.metadata_hash,
        "review_hash": "pending",
        "review_agent_profile": proposal.review_agent_profile,
        "static_findings": [dict(item) for item in proposal.static_findings],
        "human_notes": proposal.human_notes,
        "repair_recommendation": (
            dict(proposal.repair_recommendation)
            if proposal.repair_recommendation is not None
            else None
        ),
        "waiver_request_id": proposal.waiver_request_id,
    }
    review_payload["review_hash"] = _stable_nat_hash(review_payload)
    return ReviewRecord.model_validate(review_payload)


def _analysis_report_from_nat_payload(
    payload: NatAnalysisReportInput,
    *,
    now_utc: datetime | None = None,
) -> AnalysisReport:
    """Materialize an ``AnalysisReport`` from deterministic source artifacts.

    NAT supplies prose-only analysis notes. Repo code reconstructs status,
    baseline truth, KPI movement, hashes, and credible-improvement flags from
    evaluator, review, and experiment-tree artifacts.
    """
    from .analysis import (
        _build_analysis_report,
        _load_candidate_artifacts,
    )
    from .experiment_tree import ExperimentTreeStore
    from .runner import CandidateStore

    proposal = payload.analysis_report
    created_at = (now_utc or datetime.now(UTC)).isoformat()
    run_dir = Path(payload.run_dir)
    node = CandidateStore(run_dir).get(proposal.candidate_id)
    if node is None:
        raise ValueError(f"NAT analysis referenced unknown candidate: {proposal.candidate_id}")
    tree_store = (
        ExperimentTreeStore(run_dir) if (run_dir / "experiment_tree.json").exists() else None
    )
    loaded = _load_candidate_artifacts(node, run_dir=run_dir, tree_store=tree_store)
    return _build_analysis_report(
        loaded,
        created_at=created_at,
        hidden_seed_ids=_hidden_seed_ids_for_payload(payload),
        human_notes=None,
        analysis_evidence_pack_ref=_analysis_evidence_pack_ref_from_payload(payload),
        agent_analysis_notes=_agent_analysis_notes_from_nat_payload(payload),
    )


def _agent_analysis_notes_from_nat_payload(
    payload: NatAnalysisReportInput,
) -> dict[str, Any]:
    proposal = payload.analysis_report
    return {
        "source": "nat_analysis_prose",
        "prose_summary": proposal.prose_summary,
        "mechanism_interpretation": proposal.mechanism_interpretation,
        "risk_wording": list(proposal.risk_wording),
    }


def _analysis_evidence_pack_ref_from_payload(
    payload: NatAnalysisReportInput,
) -> dict[str, Any]:
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    for artifact in payload.input_artifacts:
        artifact_id = artifact.path or artifact.artifact_id
        if artifact.artifact_kind != "analysis_evidence_pack" and (
            not artifact_id or Path(artifact_id).name != "analysis_evidence_pack.json"
        ):
            continue
        if not artifact_id:
            continue
        pack = store.read_json(artifact_id, DiscoveryEvidencePack)
        return {
            "analysis_evidence_pack_artifact_id": artifact_id,
            "evidence_pack_id": pack.evidence_pack_id,
            "evidence_pack_hash": pack.evidence_pack_hash,
            "hash_basis": pack.hash_basis,
            "section_count": len(pack.sections),
            "budget_report": {
                key: value.model_dump(mode="json") for key, value in pack.budget_report.items()
            },
        }
    return {}


def _write_nat_analysis_report_artifacts(
    payload: NatAnalysisReportInput,
) -> AnalysisReport:
    """Materialize one deterministic analysis report plus NAT-authored notes."""
    from .analysis import (
        _build_solution_record,
        _load_candidate_artifacts,
        _render_markdown_report,
        _safe_path_id,
        _write_analysis_summary,
    )
    from .experiment_tree import ExperimentTreeStore
    from .runner import CandidateStore
    from .solution_db import append_solution_database_records

    run_dir = Path(payload.run_dir)
    store = DiscoveryArtifactStore(run_dir)
    hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
    report = _analysis_report_from_nat_payload(payload)
    relative_dir = Path("analysis") / _safe_path_id(report.candidate_id)
    analysis_report_path = store.write_json(
        relative_dir / "analysis_report.json",
        report,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    markdown = _render_markdown_report(report)
    _assert_nat_text_has_no_hidden_seed_leaks(
        markdown,
        hidden_seed_ids=hidden_seed_ids,
        artifact_name=f"{relative_dir}/report.md",
    )
    markdown_report_path = run_dir / relative_dir / "report.md"
    markdown_report_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_report_path.write_text(markdown, encoding="utf-8")

    node = CandidateStore(run_dir).get(report.candidate_id)
    if node is None:
        raise ValueError(f"NAT analysis referenced unknown candidate: {report.candidate_id}")
    tree_store = (
        ExperimentTreeStore(run_dir) if (run_dir / "experiment_tree.json").exists() else None
    )
    loaded = _load_candidate_artifacts(node, run_dir=run_dir, tree_store=tree_store)
    analysis_evidence_pack_ref = _analysis_evidence_pack_ref_from_payload(payload)
    solution_record = _build_solution_record(
        loaded,
        report=report,
        created_at=report.created_at,
        analysis_report_path=analysis_report_path,
        markdown_report_path=markdown_report_path,
        hidden_seed_ids=hidden_seed_ids,
        analysis_evidence_pack_ref=analysis_evidence_pack_ref,
    )
    solution_database = append_solution_database_records(
        run_dir,
        [solution_record],
        hidden_seed_ids=hidden_seed_ids,
    )
    candidate_results = _nat_analysis_candidate_results_from_reports(
        run_dir,
        solution_records=solution_database.all_records,
    )
    _write_analysis_summary(
        run_dir,
        candidate_results,
        solution_database,
        hidden_seed_ids=hidden_seed_ids,
        analysis_evidence_pack_ref=analysis_evidence_pack_ref,
    )
    return report


def _nat_analysis_candidate_results_from_reports(
    run_dir: Path,
    *,
    solution_records: list[Any],
) -> list[Any]:
    from .analysis import DiscoveryAnalysisCandidateResult

    store = DiscoveryArtifactStore(run_dir)
    by_report: dict[tuple[str, str], Any] = {}
    for record in solution_records:
        for report_id in record.analysis_report_ids:
            by_report[(record.candidate_id, report_id)] = record

    results: list[Any] = []
    for report_path in sorted((run_dir / "analysis").glob("*/analysis_report.json")):
        report = store.read_json(report_path.relative_to(run_dir), AnalysisReport)
        record = by_report.get((report.candidate_id, report.analysis_report_id))
        if record is None:
            continue
        markdown_report_path = report_path.parent / "report.md"
        if not markdown_report_path.exists():
            continue
        results.append(
            DiscoveryAnalysisCandidateResult(
                candidate_id=report.candidate_id,
                report=report,
                analysis_report_path=report_path,
                markdown_report_path=markdown_report_path,
                solution_record=record,
            )
        )
    return results


def _trace_record_from_nat_payload(
    payload: NatTraceWriteInput,
    *,
    now_utc: datetime | None = None,
) -> NatTraceRecord:
    """Materialize a strict ``NatTraceRecord`` from a NAT proposal payload.

    Repo-owned audit metadata (``trace_id``, ``timestamp``, ``prompt_hash``,
    ``response_hash``) is computed deterministically; the LLM authors only
    the trace context. The production runner uses ``create_nat_trace_record``
    directly — this helper handles direct NAT-callable trace writes.
    """
    proposal = payload.trace_record
    timestamp = (now_utc or datetime.now(UTC)).isoformat()
    hash_payload = {
        "agent_role": proposal.agent_role,
        "function_name": proposal.function_name,
        "input_artifact_ids": list(proposal.input_artifact_ids),
        "output_artifact_ids": list(proposal.output_artifact_ids),
        "proposed_command_or_task": proposal.proposed_command_or_task,
        "status": proposal.status,
        "timestamp": timestamp,
    }
    trace_hash = _stable_nat_hash(hash_payload)
    compact_ts = timestamp.replace("-", "").replace(":", "").replace(".", "").replace("+", "Z")
    return NatTraceRecord(
        trace_id=f"nat_trace_{compact_ts}_{trace_hash[:12]}",
        agent_role=proposal.agent_role,
        model_profile=proposal.model_profile,
        endpoint_class=proposal.endpoint_class,
        workflow_config_path=proposal.workflow_config_path,
        function_name=proposal.function_name,
        input_artifact_ids=list(proposal.input_artifact_ids),
        output_artifact_ids=list(proposal.output_artifact_ids),
        proposed_command_or_task=proposal.proposed_command_or_task,
        permissions=list(proposal.permissions),
        status=proposal.status,
        timestamp=timestamp,
        prompt_hash=_stable_nat_hash({"prompt": hash_payload}),
        response_hash=_stable_nat_hash({"response": hash_payload}),
        redaction_status=proposal.redaction_status,
        telemetry=dict(proposal.telemetry),
    )


def _stable_nat_hash(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 over a JSON-compatible NAT payload."""
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _prompt_markdown_artifact_hash(markdown_text: str) -> str:
    """Hash the exact prompt markdown artifact text persisted for NAT handoff."""
    return _stable_nat_hash({"markdown": markdown_text})


def _idea_records_from_nat_payload(payload: NatWriteIdeaRecordInput) -> list[IdeaRecord]:
    """Materialize strict NAT proposals into repo-owned IdeaRecord artifacts."""
    input_artifact_ids = [
        artifact.path or artifact.artifact_id for artifact in payload.input_artifacts
    ]
    source = _idea_source_from_artifacts(input_artifact_ids)
    ideas: list[IdeaRecord] = []
    for proposal in payload.idea_records:
        prior_evidence_artifact_ids = list(
            dict.fromkeys([*input_artifact_ids, *proposal.prior_evidence_artifact_ids])
        )
        ideas.append(
            create_idea_record(
                source=proposal.source or source,
                mechanism=proposal.mechanism,
                expected_kpi_impact=proposal.expected_kpi_impact,
                novelty_diversity_tag=proposal.novelty_diversity_tag,
                risk=proposal.risk,
                mutation_surface=proposal.mutation_surface,
                evaluation_cost_estimate=proposal.evaluation_cost_estimate,
                prior_evidence_artifact_ids=prior_evidence_artifact_ids,
                parent_idea_ids=proposal.parent_idea_ids,
                compatible_idea_ids=proposal.compatible_idea_ids,
                conflicting_idea_ids=proposal.conflicting_idea_ids,
                ablation_requirements=proposal.ablation_requirements,
                user_preference_tags=proposal.user_preference_tags,
                selector_notes=proposal.selector_notes,
                mdp_grounding={
                    "state_features": proposal.state_features,
                    "action_mapping": proposal.action_mapping,
                    "objective_kpi_hypothesis": proposal.objective_kpi_hypothesis,
                    "evaluation_plan": proposal.evaluation_plan,
                },
            )
        )
    return ideas


def _idea_source_from_artifacts(input_artifact_ids: list[str]) -> str:
    if not input_artifact_ids:
        raise ValueError("write_idea_record requires input artifacts to derive idea source")
    return "nat:" + ",".join(input_artifact_ids)


def _artifact_path_from_ref(ref: Any) -> str:
    path = getattr(ref, "path", None)
    artifact_id = getattr(ref, "artifact_id", None)
    return str(path or artifact_id)


def _first_artifact_ref_path(payload: NatToolInputBase, artifact_kind: str) -> str:
    for artifact in payload.input_artifacts:
        if artifact.artifact_kind == artifact_kind:
            return _artifact_path_from_ref(artifact)
    raise ValueError(f"NAT payload requires an input artifact of kind {artifact_kind!r}")


def _read_payload_artifact(
    store: DiscoveryArtifactStore,
    payload: NatToolInputBase,
    artifact_kind: str,
    model_type: type[Any],
) -> Any:
    artifact_path = _first_artifact_ref_path(payload, artifact_kind)
    return store.read_json(artifact_path, model_type)


def _manifest_artifact_id(
    payload: NatOpenCodeJobManifestInput,
    task_packet: CodingTaskPacket,
) -> str:
    return payload.manifest_artifact_id or (
        f"opencode/jobs/opencode_job_{task_packet.task_packet_id}.json"
    )


def _opencode_manifest_from_nat_payload(
    payload: NatOpenCodeJobManifestInput,
) -> tuple[OpenCodeJobManifest, str]:
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    task_packet = _read_payload_artifact(
        store,
        payload,
        "coding_task_packet",
        CodingTaskPacket,
    )
    if task_packet.coding_agent_profile != OPENCODE_REQUIRED_CODING_PROFILE:
        raise ValueError(
            "CodingTaskPacket must preserve "
            f"coding_agent_profile={OPENCODE_REQUIRED_CODING_PROFILE!r}"
        )
    manifest_artifact_id = _manifest_artifact_id(payload, task_packet)
    manifest = OpenCodeJobManifest(
        manifest_id=Path(manifest_artifact_id).stem,
        created_at=datetime.now(UTC).isoformat(),
        task_packet_id=task_packet.task_packet_id,
        prompt_hash=task_packet.prompt_hash,
        input_artifact_hashes=task_packet.input_artifact_hashes,
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
        run_dir=str(Path(payload.run_dir)),
        workspace_path=str(Path(payload.run_dir) / "opencode" / task_packet.task_packet_id),
        timeout_sec=payload.timeout_sec,
        command_template_hash=opencode_command_template_hash(OpenCodeHarnessConfig()),
        redaction_status="not_scanned",
        required_outputs=payload.required_outputs,
        allowed_output_paths=payload.allowed_output_paths,
        output_hashes={},
        validation_intent=payload.validation_intent,
    )
    return manifest, manifest_artifact_id


def _opencode_result_record_payload(
    payload: NatOpenCodeHarnessResultInput,
) -> tuple[dict[str, Any], str, OpenCodeRunRecord]:
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    manifest = store.read_json(payload.manifest_artifact_id, OpenCodeJobManifest)
    run_record = store.read_json(payload.run_record_artifact_id, OpenCodeRunRecord)
    if run_record.manifest_id != manifest.manifest_id:
        raise ValueError("OpenCode run record manifest_id does not match manifest")
    output_summary: CandidateWorkspaceOutputSummary | None = None
    if payload.output_summary_artifact_id is not None:
        output_summary = store.read_json(
            payload.output_summary_artifact_id,
            CandidateWorkspaceOutputSummary,
        )
        if output_summary.task_packet_id != run_record.task_packet_id:
            raise ValueError("OpenCode output summary task_packet_id does not match run record")
    if run_record.status == "succeeded" and output_summary is None:
        raise ValueError("succeeded OpenCode harness results require an output summary")

    candidate_artifact_dir = payload.candidate_artifact_dir
    if run_record.status == "succeeded":
        candidate_artifact_dir = candidate_artifact_dir or f"candidates/{run_record.task_packet_id}"
        _validate_candidate_artifact_dir(
            Path(payload.run_dir),
            candidate_artifact_dir,
            run_record,
        )

    result_artifact_id = payload.result_artifact_id or (
        f"opencode/results/{run_record.run_record_id}.json"
    )
    result_payload = {
        "schema_version": 1,
        "run_record_id": run_record.run_record_id,
        "manifest_id": manifest.manifest_id,
        "task_packet_id": run_record.task_packet_id,
        "status": run_record.status,
        "coding_agent_profile": run_record.coding_agent_profile,
        "redaction_status": run_record.redaction_status,
        "manifest_artifact_id": payload.manifest_artifact_id,
        "run_record_artifact_id": payload.run_record_artifact_id,
        "output_summary_artifact_id": payload.output_summary_artifact_id,
        "candidate_artifact_dir": candidate_artifact_dir,
        "failure_category": run_record.failure_category,
        "failure_reason": run_record.failure_reason,
        "accepted_output_paths": run_record.accepted_output_paths,
        "output_hashes": run_record.output_hashes,
    }
    return result_payload, result_artifact_id, run_record


def _validate_candidate_artifact_dir(
    run_dir: Path,
    candidate_artifact_dir: str,
    run_record: OpenCodeRunRecord,
) -> None:
    artifact_dir = run_dir / candidate_artifact_dir
    if not artifact_dir.exists():
        raise ValueError(f"candidate artifact directory is missing: {artifact_dir}")
    missing = [
        relative
        for relative in run_record.accepted_output_paths
        if not (artifact_dir / relative).exists()
    ]
    if missing:
        raise ValueError(f"candidate artifact directory is missing output(s): {missing}")


def _load_runtime_payload(payload_json: str) -> dict[str, Any]:
    try:
        payload = json.loads(payload_json)
    except json.JSONDecodeError as exc:
        raise ValueError("inventory-lab NAT runtime input must be JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("inventory-lab NAT runtime input must be a JSON object")
    required = {
        "run_dir",
        "input_artifact_ids",
        "output_artifact_ids",
        "proposed_command_or_task",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"inventory-lab NAT runtime input missing field(s): {missing}")
    return payload


def _artifact_refs(
    artifact_ids: list[str],
    artifact_kinds: list[str],
    *,
    run_dir: Path,
    candidate_visible: bool = True,
) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for idx, artifact_id in enumerate(artifact_ids):
        artifact_path = _artifact_path_for_run_dir(artifact_id, run_dir)
        resolved_path = run_dir / artifact_path
        artifact_type = "directory" if resolved_path.is_dir() else "file"
        artifact_hash = _file_sha256(resolved_path) if resolved_path.is_file() else None
        refs.append(
            {
                "artifact_id": artifact_path,
                "artifact_kind": _artifact_kind_for_id(artifact_id, artifact_kinds, idx),
                "path": artifact_path,
                "artifact_type": artifact_type,
                "candidate_visible": candidate_visible,
                "hash_basis": "persisted_bytes",
                "hash": artifact_hash,
            }
        )
    return refs


def _artifact_kind_for_id(
    artifact_id: str,
    artifact_kinds: list[str],
    idx: int,
) -> str:
    inferred = _infer_artifact_kind(artifact_id)
    if inferred in artifact_kinds:
        return inferred
    if len(artifact_kinds) == 1:
        return artifact_kinds[0]
    if idx < len(artifact_kinds):
        return artifact_kinds[idx]
    return "artifact"


def _infer_artifact_kind(artifact_id: str) -> str | None:
    path = Path(artifact_id)
    name = path.name
    path_text = str(path)
    if name == "context_pack.json":
        return "context_pack"
    if name == "analysis_evidence_pack.json":
        return "analysis_evidence_pack"
    if name == "baseline_evidence_pack.json":
        return "baseline_evidence_pack"
    if name == "resolved_discovery_config.json" or (
        path.suffix in {".yaml", ".yml"} and "configs/discovery" in path_text
    ):
        return "discovery_config"
    if "ideas" in path.parts and path.suffix == ".json":
        return "idea_record"
    if name in {"score.json", "candidate_summary.json"}:
        return "candidate_score_summary"
    if name == "candidate_store.json":
        return "selector_context"
    return None


def _context_pack_trace_telemetry(runtime_inputs: dict[str, Any]) -> dict[str, Any]:
    telemetry: dict[str, Any] = {}
    context_pack_id = runtime_inputs.get("context_pack_id")
    context_pack_hash = runtime_inputs.get("context_pack_hash")
    if (
        isinstance(context_pack_id, str)
        and context_pack_id.strip()
        and isinstance(context_pack_hash, str)
        and context_pack_hash.strip()
    ):
        telemetry.update(
            {
                "context_pack_id": context_pack_id,
                "context_pack_hash": context_pack_hash,
                "input_hash": context_pack_hash,
            }
        )
    analysis_evidence_pack_id = runtime_inputs.get("analysis_evidence_pack_id")
    analysis_evidence_pack_hash = runtime_inputs.get("analysis_evidence_pack_hash")
    if (
        isinstance(analysis_evidence_pack_id, str)
        and analysis_evidence_pack_id.strip()
        and isinstance(analysis_evidence_pack_hash, str)
        and analysis_evidence_pack_hash.strip()
    ):
        telemetry.update(
            {
                "analysis_evidence_pack_id": analysis_evidence_pack_id,
                "analysis_evidence_pack_hash": analysis_evidence_pack_hash,
                "evidence_pack_hash": analysis_evidence_pack_hash,
                "input_hash": telemetry.get("input_hash", analysis_evidence_pack_hash),
            }
        )
    promotion_input_artifacts = runtime_inputs.get("promotion_input_artifacts")
    if isinstance(promotion_input_artifacts, list):
        normalized: list[dict[str, Any]] = []
        for item in promotion_input_artifacts:
            if not isinstance(item, dict):
                continue
            artifact_id = item.get("artifact_id")
            artifact_hash = item.get("hash")
            if isinstance(artifact_id, str) and artifact_id.strip():
                normalized.append(
                    {
                        "artifact_id": artifact_id,
                        "hash": artifact_hash if isinstance(artifact_hash, str) else None,
                        "hash_basis": item.get("hash_basis"),
                        "artifact_kind": item.get("artifact_kind"),
                        "candidate_visible": item.get("candidate_visible"),
                    }
                )
        if normalized:
            telemetry["promotion_input_artifacts"] = normalized
            telemetry["input_artifact_hashes"] = {
                item["artifact_id"]: item["hash"]
                for item in normalized
                if isinstance(item.get("hash"), str)
            }
    return telemetry


def _artifact_path_for_run_dir(artifact_id: str, run_dir: Path) -> str:
    raw_path = Path(artifact_id)
    if not raw_path.is_absolute():
        try:
            return str(raw_path.relative_to(run_dir))
        except ValueError:
            pass
        candidate = run_dir / raw_path
        if candidate.exists():
            return str(raw_path)
    try:
        return str(raw_path.resolve().relative_to(run_dir.resolve()))
    except ValueError:
        return artifact_id


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_hidden_seed_ids_from_env() -> list[int]:
    raw = os.environ.get(NAT_HIDDEN_SEED_IDS_ENV)
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{NAT_HIDDEN_SEED_IDS_ENV} must be JSON") from exc
    if not isinstance(payload, list) or not all(isinstance(seed, int) for seed in payload):
        raise ValueError(f"{NAT_HIDDEN_SEED_IDS_ENV} must be a JSON list of integers")
    return payload


def _extract_json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    if stripped.startswith("{"):
        try:
            value, end = decoder.raw_decode(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"NAT LLM response started with an invalid JSON object: {exc.msg}"
            ) from exc
        if stripped[end:].strip():
            raise ValueError("NAT LLM response contained trailing text after the JSON object")
        if isinstance(value, dict):
            return value
        raise ValueError("NAT LLM response top-level JSON value must be an object")
    starts = [0] if stripped.startswith("{") else []
    starts.extend(idx for idx, char in enumerate(stripped) if char == "{")
    for start in starts:
        try:
            value, _ = decoder.raw_decode(stripped[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("NAT LLM response did not contain a JSON object")


def _stringify_llm_response(response: Any) -> str:
    content = getattr(response, "content", None)
    if content is not None:
        return str(content)
    text_method = getattr(response, "text", None)
    if callable(text_method):
        return str(text_method())
    return str(response)


def _domain_guidance_for_step(
    *,
    workflow_purpose: str,
    function_name: str,
    input_model: str,
) -> str:
    if (
        workflow_purpose in {"suggest", "discovery_loop"}
        and function_name == "write_idea_record"
        and input_model == "NatWriteIdeaRecordInput"
    ):
        return (
            "Inventory-control MDP guidance for idea proposals:\n"
            "- Follow docs/algorithmic-discovery/inventory-mdp-policy-discovery.md; "
            "this prompt distills that guidance and docs/math_appendix.md.\n"
            "- You are proposing candidate-local policy ideas for a multi-echelon, "
            "multi-SKU inventory-control policy that the simulator owns. The "
            "candidate's `act()` must still emit a single joint nonnegative "
            "shipment-request tensor of shape (B, |F|); any internal use of "
            "multi-agent training (e.g. independent PPO, shared-critic actors) is "
            "an implementation detail and does not change the simulator MDP.\n"
            "- The policy should approximate the optimal MDP policy pi*(S_t): map "
            "simulator-owned state or observations to nonnegative shipment actions "
            "a[e,k] over eligible edge-SKU pairs F.\n"
            "- State variables include on-hand inventory I[n,k], pipeline inventory "
            "P[e,k,tau], and time. Exogenous information includes stochastic demand "
            "at retailer nodes and stochastic lead times on edges.\n"
            "- The simulator owns transition, feasibility projection, proportional "
            "rationing, costs, rewards, KPIs, demand, lead times, and graph semantics. "
            "Ideas may only change candidate-local policy code or candidate config.\n"
            "- The objective is lower expected simulator total cost while respecting "
            "fill-rate, service-level, lost-sales, inventory-turns, working-capital, "
            "runtime, and memory guardrails.\n"
            "- Every idea_records item must include MDP grounding: state_features, "
            "action_mapping, objective_kpi_hypothesis, and evaluation_plan. These "
            "fields must be specific to the inventory-control MDP and simulator "
            "validation path.\n"
            "- If runtime_inputs.idea_budget is set, return no more than that many "
            "idea_records. Prefer diverse mechanisms and novelty_diversity_tag values "
            "when proposing more than one idea.\n"
            "- Use inventory language: suppliers, warehouses, retailers, nodes, edges, "
            "SKUs, inventory position, pipeline arrivals, demand forecasts, lead-time "
            "risk, stockouts, shipment quantities, replenishment, service level, and "
            "cost trade-offs.\n"
            "- Do not introduce state variables absent from the MDP, such as "
            "candidate-owned backorders. The simulator implements lost-sales-only "
            "semantics; current inventory position is on-hand plus pipeline "
            "inventory unless a simulator-owned artifact says otherwise.\n"
            "- Workflow roles such as hypothesis_agent are NAT orchestration "
            "labels only and are not inventory-domain entities. Standard RL "
            "training vocabulary (e.g. `PPO agent`, `actor`, `critic`, "
            "`multi-agent PPO`) is allowed when describing the training or "
            "evaluation procedure, but the simulator MDP and the (B, |F|) joint "
            "action contract must remain unchanged.\n"
            "- Good proposal mechanisms include edge-SKU prioritization, base-stock "
            "or inventory-position features, demand/lead-time uncertainty buffers, "
            "graph message passing over supply-chain nodes and edges, and SKU-level "
            "allocation heuristics that still emit simulator-compatible actions.\n"
        )
    if (
        workflow_purpose in {"plan_candidates", "discovery_loop"}
        and function_name == "select_hypotheses"
        and input_model == "NatSelectorDecisionInput"
    ):
        return (
            "Context-pack selector guidance:\n"
            "- The bounded context pack is the complete idea universe for this "
            "selector step. Use only IDs listed in runtime_inputs.idea_ids for "
            "selected_idea_ids and rejected_alternatives.\n"
            "- Do not reuse idea IDs from previous runs, old selector artifacts, "
            "historical traces, or filenames unless that exact ID appears in "
            "runtime_inputs.idea_ids.\n"
            "- If fewer ideas are useful than runtime_inputs.idea_budget, select "
            "a smaller subset from runtime_inputs.idea_ids; never invent or "
            "recover omitted IDs.\n"
            "- Tie selected_candidate_ids only to candidate evidence visible in "
            "the context pack and keep simulator/evaluator semantics unchanged.\n"
        )
    if (
        workflow_purpose in {"plan_candidates", "discovery_loop"}
        and function_name == "write_prompt_artifact"
        and input_model == "NatPromptArtifactInput"
    ):
        return (
            "OpenCode prompt artifact guidance:\n"
            "- prompt_markdown is the complete markdown prompt that will be handed "
            "directly to OpenCode for one concrete candidate implementation; it is "
            "not a prompt asking another model to generate candidate plans or "
            "candidate prompts.\n"
            "- Write instructions for implementing one candidate selected from "
            "previous_outputs selector_decision and runtime_inputs.idea_ids. "
            "runtime_inputs.candidate_budget and idea_budget are upstream planning "
            "limits, not the number of prompts or plans to generate.\n"
            "- The prompt must explicitly require OpenCode to write candidate.py "
            "and candidate_metadata.json in the workspace, define class "
            "CandidatePolicy, and expose CANDIDATE_METADATA.\n"
            "- The prompt must tell OpenCode to read task_packet.json and "
            "candidate_metadata_template.json from the workspace, treat them as "
            "the source of truth for representation, action format, allowed "
            "imports, mutation scope, budgets, and metadata fields, and keep "
            "candidate_metadata.json aligned with CANDIDATE_METADATA.\n"
            "- Do not tell OpenCode to read context packs, idea records, "
            "candidate evidence packs, run-dir-relative artifacts, or "
            "artifacts/discovery paths. Required idea and metadata details must "
            "already be present in workspace-local task_packet.json and "
            "candidate_metadata_template.json.\n"
            "- The prompt must require the exact reset(*, batch_size: int, "
            "device: str) API, the exact act(observation, context) API, "
            "state that observation is a flat 2-D torch.Tensor rather than a "
            "dict or struct, state that context.action_dim is the action-width source of truth, "
            "state the runtime_gpu_hot_path budget exactly from the task packet "
            "contract, including budget_source=validated "
            "DiscoveryConfig.runtime_gpu_hot_path.budget, max_act_time_ratio, "
            "act_timing_warmup, act_timing_repeats, runtime_sync_policy, "
            "cuda_event timing, cpu_runtime_diagnostic semantics, and that "
            "hidden_cpu_sync enforcement requires gpu_synchronization_evidence=true, "
            "and repeat the rollout-facing hot-path constraints without "
            "paraphrasing or merging them: no .cpu(), no .numpy(), no .item(), "
            "no tolist(), no tensor truthiness, no tensor-to-Python conversion, "
            "no per-environment Python loops, no filesystem calls in act(), "
            "no network calls in act(), no subprocess calls in act(), and no "
            "agent calls in act().\n"
            "- The prompt must state that if candidate_metadata_template.json "
            "names centralized_mlp, decentralized_mlp, or gnn_policy as the "
            "policy_search_representation, CandidatePolicy must be "
            "torch.nn.Module-backed.\n"
            "- The candidate must emit a simulator-compatible nonnegative action "
            "tensor with shape (B, |F|) over eligible edge-SKU pairs; the simulator "
            "and evaluator own transition, feasibility, costs, KPIs, seeds, and "
            "ranking.\n"
            "- Do not ask for generic single-result JSON output files, numbered "
            "lists of candidate plans, multiple candidate prompts, or prose-only "
            "plans. This artifact is "
            "consumed by write_task_packet and the OpenCode harness as "
            "implementation instructions.\n"
            "- Keep hidden promotion seeds, hidden stress details, ambient "
            "credential values, and candidate-invisible paths out of "
            "prompt_markdown and prompt_metadata.\n"
        )
    if (
        workflow_purpose in {"plan_candidates", "discovery_loop"}
        and function_name == "write_task_packet"
        and input_model == "NatTaskPacketInput"
    ):
        return (
            "Coding task-packet guidance:\n"
            "- Return a top-level NatTaskPacketInput JSON object with a task_packet "
            "object containing only the LLM-authorable operational fields from "
            "the schema.\n"
            "- Do not include task_packet_id, created_at, task_packet_hash, or "
            "budget_report inside task_packet; inventory-lab computes those "
            "repo-owned artifact fields after validation.\n"
            "- Use previous_outputs.prompt_artifact for prompt_id and prompt_hash "
            "provenance, and previous_outputs.selector_decision for selected "
            "idea IDs and selector_decision_id.\n"
            "- Keep expected_outputs anchored to OpenCode workspace files "
            "candidate.py and candidate_metadata.json. The simulator and evaluator "
            "own transition, feasibility, costs, KPIs, seeds, and ranking.\n"
            "- Preserve the config-sourced runtime_hot_path_contract inside "
            "evaluation_plan; candidate_api_contract must still carry the "
            "action_shape/API surface separately. The hot-path contract must carry "
            "budget_source=validated DiscoveryConfig.runtime_gpu_hot_path.budget, "
            "max_act_time_ratio, act_timing_warmup, act_timing_repeats, "
            "runtime_sync_policy, cuda_event, cpu_runtime_diagnostic, and "
            "gpu_synchronization_evidence semantics without referencing repo-local "
            "skill files.\n"
            "- Keep hidden promotion seeds, hidden stress details, ambient "
            "credential values, and candidate-invisible paths out of task_packet.\n"
        )
    if (
        workflow_purpose in {"analyze", "discovery_loop"}
        and function_name == "write_analysis_report"
        and input_model == "NatAnalysisReportInput"
    ):
        return (
            "Analysis report guidance:\n"
            "- Return a top-level NatAnalysisReportInput JSON object with an "
            "analysis_report object. Do not return an artifact reference by itself.\n"
            "- Analyze only the candidate ID listed in runtime_inputs.candidate_ids. "
            "If there is exactly one ID, analysis_report.candidate_id must equal it.\n"
            "- Cite simulator-backed evidence from the bounded analysis evidence "
            "pack only; do not invent rollout metrics, seeds, hidden stress paths, "
            "or simulator semantics.\n"
            "- NAT analysis output is prose-only. Do not author candidate_status, "
            "baseline_comparison, kpi_movement, score hashes, candidate-record "
            "hashes, credible_scientific_improvement, promotion eligibility, or "
            "approval flags. inventory-lab reconstructs those fields from score, "
            "review, and experiment-tree artifacts after this step.\n"
            "- Use the analysis_report fields prose_summary, "
            "mechanism_interpretation, and optional risk_wording only for narrative "
            "interpretation. Keep risk wording in inventory-control language and "
            "avoid wrong-domain KPIs such as edit accuracy, parameter efficiency, "
            "or generic compute-overhead claims.\n"
        )
    if workflow_purpose == "promote" and input_model == "NatPromotionDraftInput":
        return (
            "Promotion draft guidance:\n"
            "- Return prose only in draft.review_summary, draft.risk_wording, and "
            "draft.pr_body_markdown. Do not author deterministic status, approval "
            "status, promotion criteria status, blocker findings, source artifact "
            "refs, hashes, baseline comparisons, KPI deltas, or seed policy.\n"
            "- The input promotion_state artifact is the repo-owned source of truth "
            "for deterministic blockers and source hashes. If it is blocked, write "
            "prose that preserves the blocked state; never convert blocked evidence "
            "into review eligibility.\n"
            "- Keep hidden promotion seed IDs and per-seed traces out of prose.\n"
        )
    if function_name == "prepare_opencode_job_manifest":
        return (
            "OpenCode implementation boundary guidance:\n"
            "- Prepare only a pre-run OpenCode job manifest from the explicit "
            "CodingTaskPacket input artifact.\n"
            "- Preserve coding_agent_profile exactly as openai/openai/gpt-5.5; "
            "do not substitute aliases or fallback models.\n"
            "- OpenCode may edit only allowlisted candidate-local workspace outputs. "
            "It must not edit simulator, evaluator, rollout, graph/config, demand, "
            "lead-time, cost, reward, KPI, seed, or promotion logic.\n"
            "- The evaluator remains responsible for simulator construction, reset, "
            "rollout, baseline comparison, scoring, seeds, artifacts, and promotion "
            "evidence.\n"
            "- Do not include hidden promotion seed IDs, hidden stress details, "
            "ambient credential values, or candidate-invisible paths in any field.\n"
            "- The manifest is execution intent only. It must not contain output "
            "hashes before the local harness finalizes accepted candidate outputs.\n"
        )
    return (
        "General workflow note: role names are NAT orchestration labels only; do not "
        "treat them as inventory-domain entities.\n"
    )


def _build_model_prompt(
    *,
    workflow_name: str,
    workflow_purpose: str,
    step_name: str,
    agent_role: str,
    function_name: str,
    input_model: str,
    input_schema: dict[str, Any],
    base_payload: dict[str, Any],
    runtime_inputs: dict[str, Any],
    previous_outputs: dict[str, Any],
    validation_feedback: str | None = None,
) -> str:
    domain_guidance = _domain_guidance_for_step(
        workflow_purpose=workflow_purpose,
        function_name=function_name,
        input_model=input_model,
    )
    required_summary = _summarize_required_schema_fields(input_schema)
    required_section = f"{required_summary}\n" if required_summary else ""
    feedback_section = (
        "Previous response validation error:\n"
        f"{validation_feedback}\n"
        "Return a corrected complete JSON object that preserves the base payload "
        "and satisfies every required schema field.\n\n"
        if validation_feedback is not None
        else ""
    )
    return (
        "You are executing an inventory-lab discovery workflow step.\n"
        "The simulator and evaluator remain the only authority for inventory "
        "dynamics, cost, reward, KPI, feasibility, and ranking semantics.\n"
        "Return exactly one JSON object and no markdown. The object must validate "
        f"as {input_model}. Preserve the supplied base fields and add only the "
        "function-specific fields needed for this step.\n\n"
        f"{domain_guidance}\n"
        f"{required_section}"
        f"{feedback_section}"
        f"Workflow: {workflow_name}\n"
        f"Purpose: {workflow_purpose}\n"
        f"Step: {step_name}\n"
        f"NAT workflow role: {agent_role}\n"
        f"Function: {function_name}\n\n"
        "Base payload JSON:\n"
        f"{json.dumps(base_payload, indent=2, sort_keys=True)}\n\n"
        "Runtime inputs JSON:\n"
        f"{json.dumps(runtime_inputs, indent=2, sort_keys=True)}\n\n"
        "Previous step outputs JSON:\n"
        f"{json.dumps(previous_outputs, indent=2, sort_keys=True)}\n\n"
        "Target input schema JSON:\n"
        f"{json.dumps(input_schema, indent=2, sort_keys=True)}\n"
    )


def _format_validation_error_loc(loc: tuple[Any, ...] | list[Any]) -> str:
    """Render a Pydantic ValidationError ``loc`` tuple as a JSON-pointer-ish path.

    The model's repair shot is much more likely to succeed when missing fields
    are named explicitly (e.g., ``idea_records[0].evaluation_cost_estimate``)
    rather than buried inside the verbose ``ValidationError.json()`` dump.
    """
    parts: list[str] = []
    for token in loc:
        if isinstance(token, int):
            parts.append(f"[{token}]")
        else:
            text = str(token)
            parts.append(text if not parts else f".{text}")
    return "".join(parts) or "<root>"


def _extract_missing_required_field_paths(error: Exception) -> list[str]:
    """Return sorted unique paths of fields the model omitted from its response.

    Returns an empty list for non-``ValidationError`` failures or when the
    pydantic error list cannot be safely introspected. ``include_input=False``
    keeps any non-serializable validator context (see ``_validation_error_summary``
    for the original ``Object of type ValueError is not JSON serializable``
    bug) out of the surface returned to callers.
    """
    if not isinstance(error, ValidationError):
        return []
    try:
        raw_errors = error.errors(include_input=False, include_url=False)
    except Exception:
        return []
    seen: set[str] = set()
    paths: list[str] = []
    for entry in raw_errors:
        if not isinstance(entry, dict) or entry.get("type") != "missing":
            continue
        loc = entry.get("loc")
        if not isinstance(loc, (tuple, list)):
            continue
        path = _format_validation_error_loc(loc)
        if path not in seen:
            seen.add(path)
            paths.append(path)
    paths.sort()
    return paths


def _type_mismatch_hint(error_type: str, message: str) -> str | None:
    hints = {
        "dict_type": "expected a JSON object/dictionary; return {...}, not a string",
        "list_type": "expected a JSON array/list; return [...], not a string",
        "string_type": "expected a JSON string",
        "bool_type": "expected a JSON boolean",
        "int_type": "expected a JSON integer",
        "float_type": "expected a JSON number",
    }
    if error_type in hints:
        return hints[error_type]
    if error_type.endswith("_type") and message:
        return message
    return None


def _extract_type_mismatch_field_paths(error: Exception) -> list[str]:
    """Return sorted unique paths whose supplied values have the wrong JSON type."""
    if not isinstance(error, ValidationError):
        return []
    try:
        raw_errors = error.errors(include_input=False, include_url=False)
    except Exception:
        return []
    seen: set[str] = set()
    paths: list[str] = []
    for entry in raw_errors:
        if not isinstance(entry, dict):
            continue
        error_type = str(entry.get("type") or "")
        hint = _type_mismatch_hint(error_type, str(entry.get("msg") or ""))
        if hint is None:
            continue
        loc = entry.get("loc")
        if not isinstance(loc, (tuple, list)):
            continue
        path = _format_validation_error_loc(loc)
        line = f"{path}: {hint}"
        if line not in seen:
            seen.add(line)
            paths.append(line)
    paths.sort()
    return paths


def _sanitize_validation_feedback_text(
    text: str,
    *,
    forbidden_literals: tuple[str, ...],
    hidden_seed_ids: list[int] | None = None,
) -> str:
    sanitized = _sanitize_hidden_seed_substrings(text, hidden_seed_ids or [])
    for literal in forbidden_literals:
        sanitized = re.sub(
            re.escape(literal),
            "the forbidden generic JSON output path",
            sanitized,
            flags=re.IGNORECASE,
        )
    return sanitized


def _validation_feedback(
    response_text: str,
    error: Exception,
    *,
    forbidden_literals: tuple[str, ...] = (),
    hidden_seed_ids: list[int] | None = None,
) -> str:
    # The retry loop in ``_build_step_payload`` only catches
    # ``(ValueError, ValidationError)``. If summarizing the error itself raises
    # (e.g., a future regression in ``_validation_error_summary``), that
    # ``TypeError``/``Exception`` would bubble out of the loop and kill the
    # entire workflow instead of feeding the model a repair prompt. Guarding
    # here keeps the feedback path exception-free by contract.
    try:
        summary = _validation_error_summary(error)
    except Exception as summary_exc:
        summary = f"{error!s} (summary unavailable: {summary_exc!r})"
    summary = _sanitize_validation_feedback_text(
        summary,
        forbidden_literals=forbidden_literals,
        hidden_seed_ids=hidden_seed_ids,
    )
    missing_paths = _extract_missing_required_field_paths(error)
    if missing_paths:
        missing_preamble = (
            "REQUIRED FIELDS YOU OMITTED (you must include ALL of these in the "
            "next response, populated with non-empty values that satisfy the schema):\n"
            + "\n".join(f"- {path}" for path in missing_paths)
            + "\n"
        )
    else:
        missing_preamble = ""
    type_mismatch_paths = _extract_type_mismatch_field_paths(error)
    if type_mismatch_paths:
        type_mismatch_preamble = (
            "FIELDS WITH WRONG JSON TYPES (you must rewrite these paths with the "
            "listed JSON type in the next response):\n"
            + "\n".join(f"- {path}" for path in type_mismatch_paths)
            + "\n"
        )
    else:
        type_mismatch_preamble = ""
    contract_token_preamble = (
        "MISSING CONTRACT TOKENS (include each listed missing token exactly as "
        "written in the corrected response; do not paraphrase or merge it into "
        "a broader sentence):\n"
        if "missing tokens:" in summary
        else ""
    )
    invalid_response_text = _sanitize_validation_feedback_text(
        response_text.strip()[:4000],
        forbidden_literals=forbidden_literals,
        hidden_seed_ids=hidden_seed_ids,
    )
    return (
        f"{missing_preamble}"
        f"{type_mismatch_preamble}"
        f"{contract_token_preamble}"
        f"Validation error: {type(error).__name__}: {summary}\n"
        "Return strict JSON with literal values only; do not use Python-style "
        'expressions such as "a" * 64.\n'
        "Invalid response text:\n"
        f"{invalid_response_text}"
    )


def _schema_type_hint(schema: Any) -> str | None:
    if not isinstance(schema, dict):
        return None
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref:
        return ref.rsplit("/", maxsplit=1)[-1]
    schema_type = schema.get("type")
    if isinstance(schema_type, str):
        if schema_type == "array":
            items = _schema_type_hint(schema.get("items"))
            return f"array[{items}]" if items else "array"
        return schema_type
    if isinstance(schema_type, list):
        return "|".join(str(item) for item in schema_type)
    any_of = schema.get("anyOf")
    if isinstance(any_of, list):
        hints = [_schema_type_hint(item) for item in any_of]
        return "|".join(hint for hint in hints if hint)
    return None


def _format_required_schema_field(field_name: Any, properties: Any) -> str:
    name = str(field_name)
    if not isinstance(properties, dict):
        return name
    type_hint = _schema_type_hint(properties.get(name))
    return f"{name} ({type_hint})" if type_hint else name


def _validation_error_summary(error: Exception) -> str:
    # Use Pydantic's canonical ``ValidationError.json()`` rather than
    # ``json.dumps(error.errors(...))``. Pydantic v2 puts the originating
    # Python exception (often a ``ValueError`` from a ``@model_validator`` or
    # ``@field_validator``) in ``errors()[i]['ctx']['error']``, which the
    # stdlib ``json`` encoder cannot serialize and which previously crashed
    # the workflow with ``TypeError: Object of type ValueError is not JSON
    # serializable``. ``error.json()`` is the Pydantic-owned serializer and
    # already coerces those contexts to strings.
    if isinstance(error, ValidationError):
        return error.json(include_input=False, include_url=False)
    return str(error)


def _summarize_required_schema_fields(input_schema: dict[str, Any]) -> str:
    """Build a short bulleted list of required fields at the top level and per $def.

    The schema is already included in the prompt verbatim, but the NVIDIA
    inference API's ``guided_json`` mode is empirically advisory rather than
    strictly enforced (the ``evaluation_cost_estimate`` field was repeatedly
    dropped from valid-looking responses). Surfacing required fields by name
    in plain prose makes them harder for the model to overlook and gives the
    repair loop a clean signal without weakening the pydantic contract.
    """
    lines: list[str] = []
    top_title = str(input_schema.get("title", "<root>"))
    top_required = input_schema.get("required")
    if isinstance(top_required, list) and top_required:
        lines.append(
            f"- {top_title}: "
            + ", ".join(
                _format_required_schema_field(item, input_schema.get("properties"))
                for item in top_required
            )
        )
    defs = input_schema.get("$defs")
    if isinstance(defs, dict):
        for def_name in sorted(defs):
            def_schema = defs[def_name]
            if not isinstance(def_schema, dict):
                continue
            def_required = def_schema.get("required")
            if not isinstance(def_required, list) or not def_required:
                continue
            lines.append(
                f"- {def_name}: "
                + ", ".join(
                    _format_required_schema_field(item, def_schema.get("properties"))
                    for item in def_required
                )
            )
    if not lines:
        return ""
    return (
        "Required schema fields (every item below MUST be present in the "
        "response and satisfy the schema; dict and list fields must be "
        "non-empty where the schema validators require it):\n" + "\n".join(lines) + "\n"
    )


def _response_schema_name(input_model_name: str) -> str:
    cleaned = "".join(
        char if char.isalnum() or char in {"_", "-"} else "_" for char in input_model_name
    )
    return cleaned[:64] or "NatStructuredOutput"


def _structured_output_request_fields(
    profile: NatModelProfile,
    *,
    response_schema: dict[str, Any],
    response_schema_name: str,
) -> dict[str, Any]:
    if profile.structured_output == "guided_json":
        return {"guided_json": response_schema}
    if profile.structured_output == "json_schema":
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": _response_schema_name(response_schema_name),
                    "strict": True,
                    "schema": _openai_strict_response_schema(response_schema),
                },
            }
        }
    raise ValueError(f"unsupported structured_output mode: {profile.structured_output}")


def _openai_strict_response_schema(response_schema: dict[str, Any]) -> dict[str, Any]:
    """Return an OpenAI strict-json-schema-compatible copy.

    OpenAI-compatible strict structured outputs require every object property to
    be listed in ``required``. Pydantic schemas omit fields that have defaults,
    so convert those schemas before sending them to a strict endpoint while
    preserving nullable fields as nullable.
    """
    strict_schema = copy.deepcopy(response_schema)
    _require_all_object_properties(strict_schema)
    return strict_schema


def _require_all_object_properties(schema: Any) -> None:
    if isinstance(schema, list):
        for item in schema:
            _require_all_object_properties(item)
        return
    if not isinstance(schema, dict):
        return
    properties = schema.get("properties")
    if isinstance(properties, dict):
        schema["required"] = sorted(str(key) for key in properties)
        schema.setdefault("additionalProperties", False)
    for value in schema.values():
        _require_all_object_properties(value)


def _validate_step_payload_against_runtime_context(
    *,
    input_model_name: str,
    runtime_inputs: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    if input_model_name != "NatSelectorDecisionInput":
        return
    allowed_ids_raw = runtime_inputs.get("idea_ids")
    if not isinstance(allowed_ids_raw, list):
        return
    allowed_ids = {str(item) for item in allowed_ids_raw if str(item).strip()}
    if not allowed_ids:
        return
    proposal = payload.get("selector_decision")
    if not isinstance(proposal, dict):
        return
    outside = sorted(
        {
            str(item)
            for field in ("selected_idea_ids", "rejected_alternatives")
            for item in proposal.get(field, [])
            if str(item) not in allowed_ids
        }
    )
    if outside:
        raise ValueError(
            "NAT selector decision referenced idea IDs outside the bounded "
            f"context pack: {outside}. Allowed runtime_inputs.idea_ids: "
            f"{sorted(allowed_ids)}"
        )


def _bind_task_packet_prompt_reference(
    payload: dict[str, Any],
    previous_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Bind task-packet prompt provenance to the prompt artifact just written."""
    prompt_output = _previous_prompt_output(previous_outputs)
    if prompt_output is None:
        return payload
    task_packet = payload.get("task_packet")
    if not isinstance(task_packet, dict):
        return payload

    prompt_id = _required_previous_prompt_text(prompt_output, "prompt_id")
    artifact_prompt_hash = _prompt_hash_from_written_artifact(
        payload.get("run_dir"),
        prompt_id,
    )
    output_prompt_hash = _optional_previous_prompt_text(prompt_output, "prompt_hash")
    if output_prompt_hash is not None and output_prompt_hash != artifact_prompt_hash:
        raise ValueError(
            "NAT prompt output hash does not match the written prompt artifact "
            f"for prompt_id={prompt_id!r}"
        )

    updated = copy.deepcopy(payload)
    updated_task_packet = dict(task_packet)
    updated_task_packet["prompt_id"] = prompt_id
    updated_task_packet["prompt_hash"] = output_prompt_hash or artifact_prompt_hash
    updated["task_packet"] = updated_task_packet
    return updated


def _bind_task_packet_repo_owned_contracts(
    payload: dict[str, Any],
    runtime_inputs: dict[str, Any],
    previous_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Bind deterministic candidate contracts before task-packet validation.

    The task-packet agent selects and cites planning context, but the simulator
    action surface, MDP declaration template, governance constraints, and
    evaluator plan are repo-owned contracts derived from the discovery config
    and selected idea records. Rebinding them here keeps the downstream
    ``NatTaskPacketInput`` validators strict without asking the model to invent
    deterministic simulator-facing JSON.
    """
    discovery_config_path = runtime_inputs.get("discovery_config_path")
    if not isinstance(discovery_config_path, (str, Path)) or not str(discovery_config_path).strip():
        return payload
    task_packet = payload.get("task_packet")
    if not isinstance(task_packet, dict):
        return payload
    run_dir_raw = payload.get("run_dir")
    if not isinstance(run_dir_raw, (str, Path)) or not str(run_dir_raw).strip():
        raise ValueError("NAT task-packet contract binding requires run_dir")

    from .evaluator import load_discovery_config

    run_dir = Path(run_dir_raw)
    discovery_config = load_discovery_config(Path(discovery_config_path))
    selector_decision = _task_packet_selector_decision(
        run_dir,
        task_packet,
        previous_outputs,
    )
    if not selector_decision.selected_idea_ids:
        raise ValueError("NAT task-packet selector decision selected no ideas")
    selected_ideas = _task_packet_selected_ideas(
        run_dir,
        selector_decision.selected_idea_ids,
    )

    prompt_id = _required_task_packet_text(task_packet, "prompt_id")
    baseline_pack_id = _task_packet_baseline_pack_id(task_packet, runtime_inputs)
    task_packet_id = _task_packet_id_for_contract_binding(
        prompt_id=prompt_id,
        idea_ids=selector_decision.selected_idea_ids,
        selector_decision_id=selector_decision.selector_decision_id,
        baseline_pack_id=baseline_pack_id,
    )
    candidate_api = candidate_api_contract(discovery_config)
    governance = governance_constraints(discovery_config)
    evaluation_plan = _task_packet_evaluation_plan_for_selector(
        discovery_config,
        selector_decision,
    )

    updated = copy.deepcopy(payload)
    updated_task_packet = dict(task_packet)
    updated_task_packet.update(
        {
            "idea_ids": list(selector_decision.selected_idea_ids),
            "selector_decision_id": selector_decision.selector_decision_id,
            "baseline_pack_id": baseline_pack_id,
            "allowed_mutation_surface": list(discovery_config.candidate.mutation_scope),
            "candidate_api_contract": candidate_api,
            "candidate_metadata_template": candidate_metadata_template(
                discovery_config,
                selected_ideas,
            ),
            "expected_outputs": _task_packet_expected_outputs(task_packet_id),
            "artifact_output_dir": candidate_artifact_output_dir(task_packet_id),
            "review_gate_requirements": _task_packet_review_gate_requirements(),
            "evaluation_plan": evaluation_plan,
            "governance_constraints": governance,
            "contract_refs": prompt_contract_refs(
                candidate_api=candidate_api,
                governance=governance,
                evaluation=evaluation_plan,
            ),
        }
    )
    if not isinstance(updated_task_packet.get("input_artifact_hashes"), dict) or not (
        updated_task_packet.get("input_artifact_hashes")
    ):
        updated_task_packet["input_artifact_hashes"] = _runtime_input_artifact_hashes(
            runtime_inputs
        )
    updated["task_packet"] = updated_task_packet
    return updated


def _task_packet_selector_decision(
    run_dir: Path,
    task_packet: dict[str, Any],
    previous_outputs: dict[str, Any],
) -> SelectorDecision:
    selector_output = _previous_selector_output(previous_outputs)
    selector_id = (
        _optional_previous_prompt_text(selector_output, "selector_decision_id")
        if selector_output is not None
        else None
    )
    if selector_id is None:
        selector_id = _optional_task_packet_text(task_packet, "selector_decision_id")
    if selector_id is None:
        raise ValueError("NAT task-packet contract binding requires selector_decision_id")
    selector_path = run_dir / "selector" / f"{selector_id}.json"
    if not selector_path.exists():
        raise ValueError(f"NAT selector decision artifact is missing: {selector_path}")
    return read_json_artifact(selector_path, SelectorDecision)


def _previous_selector_output(previous_outputs: dict[str, Any]) -> dict[str, Any] | None:
    for output in reversed(list(previous_outputs.values())):
        if isinstance(output, dict) and _optional_previous_prompt_text(
            output,
            "selector_decision_id",
        ):
            return output
    return None


def _task_packet_selected_ideas(
    run_dir: Path,
    idea_ids: list[str],
) -> list[IdeaRecord]:
    selection = IdeaCatalog(run_dir).records_for_ids(
        idea_ids,
        max_items=max(1, len(idea_ids)),
    )
    ideas = [entry.idea for entry in selection.entries]
    missing = sorted(set(idea_ids) - {idea.idea_id for idea in ideas})
    if missing:
        raise ValueError(f"NAT task-packet selected idea artifacts are missing: {missing}")
    return ideas


def _task_packet_baseline_pack_id(
    task_packet: dict[str, Any],
    runtime_inputs: dict[str, Any],
) -> str:
    current = _optional_task_packet_text(task_packet, "baseline_pack_id")
    if current is not None:
        return current
    runtime_baseline = runtime_inputs.get("baseline_pack")
    if isinstance(runtime_baseline, (str, Path)) and str(runtime_baseline).strip():
        return str(runtime_baseline)
    return "baseline_pack_pending"


def _task_packet_id_for_contract_binding(
    *,
    prompt_id: str,
    idea_ids: list[str],
    selector_decision_id: str,
    baseline_pack_id: str,
) -> str:
    id_hash = _stable_nat_hash(
        {
            "prompt_id": prompt_id,
            "idea_ids": list(idea_ids),
            "selector_decision_id": selector_decision_id,
            "baseline_pack_id": baseline_pack_id,
        }
    )
    return f"task_{id_hash[:12]}"


def _task_packet_expected_outputs(task_packet_id: str) -> dict[str, Any]:
    return task_packet_expected_outputs(task_packet_id)


def _task_packet_review_gate_requirements() -> dict[str, Any]:
    return {
        "static_scan_required": True,
        "candidate_metadata_complete": True,
        "no_simulator_semantic_changes": True,
        "no_evaluator_loopholes": True,
        "no_hidden_seed_access": True,
        "no_hidden_cpu_sync": True,
        "side_effect_boundary": "opencode_workspace_allowlist_then_harness_copy",
        "simulation_requires_accepted_review": True,
    }


def _task_packet_evaluation_plan_for_selector(
    discovery_config: Any,
    selector_decision: SelectorDecision,
) -> dict[str, Any]:
    plan = prompt_evaluation_plan(discovery_config)
    plan.update(
        {
            "selector_decision_id": selector_decision.selector_decision_id,
            "selected_candidate_ids": list(selector_decision.selected_candidate_ids),
            "common_random_numbers": discovery_config.seeds.common_random_numbers,
        }
    )
    return plan


def _runtime_input_artifact_hashes(runtime_inputs: dict[str, Any]) -> dict[str, str]:
    context_hash = runtime_inputs.get("context_pack_hash")
    if not isinstance(context_hash, str) or not context_hash.strip():
        raise ValueError("NAT task-packet contract binding requires context_pack_hash")
    context_artifact_id = runtime_inputs.get("context_pack_artifact_id") or runtime_inputs.get(
        "context_pack_path"
    )
    if not isinstance(context_artifact_id, str) or not context_artifact_id.strip():
        context_artifact_id = "context/context_pack.json"
    return {context_artifact_id: context_hash.strip()}


def _required_task_packet_text(task_packet: dict[str, Any], field_name: str) -> str:
    value = _optional_task_packet_text(task_packet, field_name)
    if value is None:
        raise ValueError(f"NAT task packet omitted {field_name}")
    return value


def _optional_task_packet_text(task_packet: dict[str, Any], field_name: str) -> str | None:
    value = task_packet.get(field_name)
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _bind_runtime_owned_promotion_output_dir(
    payload: dict[str, Any],
    runtime_inputs: dict[str, Any],
) -> dict[str, Any]:
    output_dir = runtime_inputs.get("output_dir")
    if output_dir is None:
        return payload
    updated = dict(payload)
    updated["output_dir"] = str(output_dir)
    return updated


def _promotion_draft_output_artifact_id(output_artifact_ids: list[str]) -> str:
    for artifact_id in output_artifact_ids:
        if Path(artifact_id).name == "promotion_draft.json":
            return artifact_id
    return "promotion/promotion_draft.json"


def _previous_prompt_output(previous_outputs: dict[str, Any]) -> dict[str, Any] | None:
    for output in reversed(list(previous_outputs.values())):
        if isinstance(output, dict) and _optional_previous_prompt_text(output, "prompt_id"):
            return output
    return None


def _required_previous_prompt_text(output: dict[str, Any], field_name: str) -> str:
    value = _optional_previous_prompt_text(output, field_name)
    if value is None:
        raise ValueError(f"NAT previous prompt output omitted {field_name}")
    return value


def _optional_previous_prompt_text(output: dict[str, Any], field_name: str) -> str | None:
    value = output.get(field_name)
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _prompt_hash_from_written_artifact(run_dir: Any, prompt_id: str) -> str:
    if not isinstance(run_dir, (str, Path)):
        raise ValueError("NAT task packet prompt binding requires run_dir")
    prompt_dir = Path(run_dir) / "prompts"
    prompt_path = prompt_dir / f"{prompt_id}.md"
    prompt_meta_path = prompt_dir / f"{prompt_id}.json"
    if not prompt_path.exists() or not prompt_meta_path.exists():
        raise ValueError(
            "NAT task packet references a prompt output whose artifacts are missing: "
            f"{prompt_path}, {prompt_meta_path}"
        )
    try:
        metadata = json.loads(prompt_meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"NAT prompt metadata artifact is invalid JSON: {prompt_meta_path}"
        ) from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"NAT prompt metadata artifact must be a JSON object: {prompt_meta_path}")
    metadata_prompt_id = metadata.get("prompt_id")
    if metadata_prompt_id is not None and metadata_prompt_id != prompt_id:
        raise ValueError(
            "NAT prompt metadata prompt_id does not match the written prompt artifact: "
            f"{metadata_prompt_id!r} != {prompt_id!r}"
        )
    metadata_prompt_hash = metadata.get("prompt_hash")
    if isinstance(metadata_prompt_hash, str) and metadata_prompt_hash.strip():
        return metadata_prompt_hash.strip()
    return _prompt_markdown_artifact_hash(prompt_path.read_text(encoding="utf-8"))


async def _build_step_payload(
    *,
    builder: Builder,
    llm_profile: NatModelProfile | None,
    workflow_name: str,
    workflow_purpose: str,
    step_name: str,
    agent_role: str,
    function_name: str,
    input_model_name: str,
    base_payload: dict[str, Any],
    runtime_inputs: dict[str, Any],
    previous_outputs: dict[str, Any],
    hidden_seed_ids: list[int] | None = None,
) -> dict[str, Any]:
    if input_model_name == "NatPromotionDraftInput":
        base_payload = _bind_runtime_owned_promotion_output_dir(base_payload, runtime_inputs)
    if input_model_name == "NatReadRedactedArtifactsInput":
        return base_payload
    if input_model_name == "NatOpenCodeJobManifestInput":
        return _build_opencode_manifest_step_payload(base_payload, runtime_inputs)
    if llm_profile is None:
        raise ValueError(f"NAT workflow step {step_name} requires an llm")
    model_registry = nat_function_model_registry()
    input_model = model_registry[input_model_name]
    input_schema = input_model.model_json_schema()
    hidden_seed_ids = list(hidden_seed_ids or [])
    validation_feedback: str | None = None
    last_error: Exception | None = None
    attempt_history: list[dict[str, Any]] = []
    repair_forbidden_literals = (
        (OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH,)
        if input_model_name in {"NatPromptArtifactInput", "NatTaskPacketInput"}
        else ()
    )
    for attempt_index in range(max(1, llm_profile.retries + 1)):
        prompt = _build_model_prompt(
            workflow_name=workflow_name,
            workflow_purpose=workflow_purpose,
            step_name=step_name,
            agent_role=agent_role,
            function_name=function_name,
            input_model=input_model_name,
            input_schema=input_schema,
            base_payload=base_payload,
            runtime_inputs=runtime_inputs,
            previous_outputs=previous_outputs,
            validation_feedback=validation_feedback,
        )
        response_text = await asyncio.to_thread(
            _invoke_model_profile,
            llm_profile,
            prompt,
            response_schema=input_schema,
            response_schema_name=input_model_name,
        )
        try:
            generated = _extract_json_object(response_text)
            merged = {**base_payload, **generated}
            if input_model_name == "NatTaskPacketInput":
                merged = _bind_task_packet_prompt_reference(merged, previous_outputs)
                merged = _bind_task_packet_repo_owned_contracts(
                    merged,
                    runtime_inputs,
                    previous_outputs,
                )
            if input_model_name == "NatPromotionDraftInput":
                merged = _bind_runtime_owned_promotion_output_dir(merged, runtime_inputs)
            validated = input_model.model_validate(merged)
            payload = validated.model_dump(mode="json")
            _validate_step_payload_against_runtime_context(
                input_model_name=input_model_name,
                runtime_inputs=runtime_inputs,
                payload=payload,
            )
            return payload
        except (ValueError, ValidationError) as exc:
            last_error = exc
            validation_feedback = _validation_feedback(
                response_text,
                exc,
                forbidden_literals=repair_forbidden_literals,
                hidden_seed_ids=hidden_seed_ids,
            )
            error_summary = _sanitize_validation_feedback_text(
                _validation_error_summary(exc),
                forbidden_literals=repair_forbidden_literals,
                hidden_seed_ids=hidden_seed_ids,
            )
            attempt_history.append(
                {
                    "attempt": attempt_index,
                    "error_type": type(exc).__name__,
                    "error_summary": error_summary,
                    "missing_required_paths": _extract_missing_required_field_paths(exc),
                    "raw_response_text": _sanitize_validation_feedback_text(
                        response_text[:8000],
                        forbidden_literals=repair_forbidden_literals,
                        hidden_seed_ids=hidden_seed_ids,
                    ),
                }
            )
    error_summary = (
        _sanitize_validation_feedback_text(
            _validation_error_summary(last_error),
            forbidden_literals=repair_forbidden_literals,
            hidden_seed_ids=hidden_seed_ids,
        )
        if last_error is not None
        else "unknown"
    )
    _record_step_payload_failure(
        run_dir=base_payload.get("run_dir"),
        workflow_name=workflow_name,
        workflow_purpose=workflow_purpose,
        step_name=step_name,
        function_name=function_name,
        input_model_name=input_model_name,
        input_schema=input_schema,
        attempt_history=attempt_history,
        final_error_summary=error_summary,
    )
    raise ValueError(
        f"NAT LLM response did not validate as {input_model_name} "
        f"after repair attempts: {error_summary}"
    ) from last_error


def _record_step_payload_failure(
    *,
    run_dir: Any,
    workflow_name: str,
    workflow_purpose: str,
    step_name: str,
    function_name: str,
    input_model_name: str,
    input_schema: dict[str, Any],
    attempt_history: list[dict[str, Any]],
    final_error_summary: str,
) -> None:
    """Persist a forensic diagnostic before raising, on a best-effort basis.

    The NAT framework log path (``nat.builder.function``) renders raised
    exceptions through ``json.dumps``, which crashes with
    ``TypeError: Object of type ValueError is not JSON serializable`` and
    replaces the real failure with a misleading meta-error in the visible
    output. We cannot patch NAT here, so we ensure the underlying diagnostic
    is preserved on disk and in our own logger output before raising. This
    function MUST NOT raise; a filesystem or serialization failure during
    diagnostic capture must not mask the original modeling failure.
    """
    missing_required_paths = sorted(
        {path for entry in attempt_history for path in entry.get("missing_required_paths", [])}
    )
    diagnostic = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "workflow_name": workflow_name,
        "workflow_purpose": workflow_purpose,
        "step_name": step_name,
        "function_name": function_name,
        "input_model_name": input_model_name,
        "top_level_required": input_schema.get("required", []),
        "defs_required": _defs_required_summary(input_schema),
        "attempt_count": len(attempt_history),
        "missing_required_paths_union": missing_required_paths,
        "final_error_summary": final_error_summary,
        "attempt_history": attempt_history,
    }
    logger.error(
        "NAT step %s/%s/%s failed schema validation after %d attempts; "
        "missing required paths (union): %s; final error: %s",
        workflow_name,
        step_name,
        function_name,
        len(attempt_history),
        missing_required_paths or "<none reported>",
        final_error_summary,
    )
    try:
        if not isinstance(run_dir, (str, Path)):
            return
        run_dir_path = Path(run_dir)
        failures_dir = run_dir_path / "nat" / "failures"
        failures_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        artifact_path = (
            failures_dir / f"{workflow_name}__{step_name}__{function_name}__{timestamp}.json"
        )
        artifact_path.write_text(
            json.dumps(diagnostic, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        logger.error("NAT step failure diagnostic written to %s", artifact_path)
    except Exception as diag_exc:
        # Diagnostic capture must never mask the real modeling failure, so we
        # log the filesystem error and keep going rather than re-raising.
        logger.error(
            "NAT step failure diagnostic could not be persisted: %s: %s",
            type(diag_exc).__name__,
            diag_exc,
        )


def _defs_required_summary(input_schema: dict[str, Any]) -> dict[str, list[str]]:
    """Return ``{def_name: required_field_names}`` for every ``$defs`` object."""
    defs = input_schema.get("$defs")
    if not isinstance(defs, dict):
        return {}
    summary: dict[str, list[str]] = {}
    for name, def_schema in defs.items():
        if not isinstance(def_schema, dict):
            continue
        required = def_schema.get("required")
        if isinstance(required, list):
            summary[str(name)] = [str(item) for item in required]
    return summary


def _build_opencode_manifest_step_payload(
    base_payload: dict[str, Any],
    runtime_inputs: dict[str, Any],
) -> dict[str, Any]:
    """Build the administrative OpenCode manifest payload from explicit artifacts.

    NAT's implementation workflow prepares a local OpenCode job manifest; the
    real coding remains the OpenCode subprocess boundary. Keeping this payload
    deterministic avoids asking a model to invent repo-owned manifest defaults
    or dynamic validation metadata.
    """
    payload = dict(base_payload)
    manifest_artifact_id = runtime_inputs.get("manifest_artifact_id")
    if manifest_artifact_id is None:
        manifest_artifact_id = _infer_opencode_manifest_output_artifact_id(
            [str(item) for item in payload.get("output_artifact_ids", [])]
        )
    if manifest_artifact_id is not None:
        payload["manifest_artifact_id"] = str(manifest_artifact_id)
    if "timeout_sec" in runtime_inputs:
        payload["timeout_sec"] = int(runtime_inputs["timeout_sec"])
    for field_name in (
        "required_outputs",
        "allowed_output_paths",
        "validation_intent",
    ):
        if field_name in runtime_inputs and runtime_inputs[field_name] is not None:
            payload[field_name] = runtime_inputs[field_name]
    return NatOpenCodeJobManifestInput.model_validate(payload).model_dump(mode="json")


def _infer_opencode_manifest_output_artifact_id(
    output_artifact_ids: list[str],
) -> str | None:
    for artifact_id in output_artifact_ids:
        if artifact_id.startswith("opencode/jobs/") and artifact_id.endswith(".json"):
            return artifact_id
    for artifact_id in output_artifact_ids:
        if artifact_id != "nat_trace" and artifact_id.endswith(".json"):
            return artifact_id
    return None


def _invoke_model_profile(
    profile: NatModelProfile,
    prompt: str,
    *,
    response_schema: dict[str, Any],
    response_schema_name: str,
) -> str:
    if profile.endpoint_class not in {
        "nvidia_inference_api",
        "nim",
        "openai_compatible",
    }:
        raise ValueError(
            f"NAT LLM profile {profile.model_name} uses unsupported endpoint_class "
            f"for direct invocation: {profile.endpoint_class}"
        )
    if not profile.endpoint_url:
        raise ValueError(f"NAT LLM profile {profile.model_name} must configure endpoint_url")
    headers = {"Content-Type": "application/json"}
    if profile.credential_env:
        api_key = os.environ.get(profile.credential_env)
        if not api_key:
            raise ValueError(
                f"NAT LLM credential environment variable is not set: {profile.credential_env}"
            )
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": profile.model_name,
        "messages": [{"role": "user", "content": prompt}],
    }
    payload.update(
        _structured_output_request_fields(
            profile,
            response_schema=response_schema,
            response_schema_name=response_schema_name,
        )
    )
    if profile.temperature is not None:
        payload["temperature"] = profile.temperature
    if profile.max_tokens is not None:
        payload["max_tokens"] = profile.max_tokens
    request = urllib.request.Request(
        profile.endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    attempts = max(1, profile.retries + 1)
    last_error: Exception | None = None
    for _attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=profile.timeout_sec) as response:
                raw = response.read().decode("utf-8")
            return _content_from_model_response(raw, profile.model_name)
        except OSError as exc:
            last_error = exc
    raise ValueError(
        f"NAT LLM request failed for model profile {profile.model_name}"
    ) from last_error


def _content_from_model_response(raw_response: str, model_name: str) -> str:
    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise ValueError(f"NAT LLM response for {model_name} was not JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"NAT LLM response for {model_name} must be a JSON object")
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first_choice = choices[0]
        if isinstance(first_choice, dict):
            message = first_choice.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
            if isinstance(first_choice.get("text"), str):
                return first_choice["text"]
    for key in ("content", "text", "output_text"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
    raise ValueError(f"NAT LLM response for {model_name} did not contain text content")


@register_function(config_type=InventoryLabDiscoveryWorkflowConfig)
async def register_inventory_lab_discovery_workflow(
    config: InventoryLabDiscoveryWorkflowConfig,
    builder: Builder,
) -> Any:
    workflow_config_path = Path(config.workflow_config_path)
    workflow_config = load_nat_workflow_config(workflow_config_path)

    async def _run(payload_json: str) -> str:
        payload = _load_runtime_payload(payload_json)
        run_dir = Path(str(payload["run_dir"]))
        input_artifact_ids = [str(item) for item in payload["input_artifact_ids"]]
        output_artifact_ids = [str(item) for item in payload["output_artifact_ids"]]
        proposed_command_or_task = str(payload["proposed_command_or_task"])
        runtime_inputs = dict(payload.get("inputs") or {})
        hidden_seed_ids = _load_hidden_seed_ids_from_env()
        store = DiscoveryArtifactStore(run_dir)
        previous_outputs: dict[str, Any] = {}

        for step in workflow_config.workflow.steps:
            function_config = workflow_config.functions[step.function]
            profile = workflow_config.llms.get(step.llm or "")
            base_payload = {
                "schema_version": 1,
                "run_dir": str(run_dir),
                "input_artifacts": _artifact_refs(
                    input_artifact_ids,
                    step.input_artifacts or workflow_config.input_artifacts,
                    run_dir=run_dir,
                    candidate_visible=workflow_config.purpose != "promote",
                ),
                "output_artifact_ids": output_artifact_ids,
                "hidden_seed_ids_redacted": True,
            }
            status = "failed"
            redaction_status = "not_scanned"
            try:
                step_payload = await _build_step_payload(
                    builder=builder,
                    llm_profile=profile,
                    workflow_name=workflow_config.name,
                    workflow_purpose=workflow_config.purpose,
                    step_name=step.name,
                    agent_role=step.agent_role,
                    function_name=step.function,
                    input_model_name=function_config.input_model,
                    base_payload=base_payload,
                    runtime_inputs=runtime_inputs,
                    previous_outputs=previous_outputs,
                    hidden_seed_ids=hidden_seed_ids,
                )
                function = await builder.get_function(step.function)
                result = await function.ainvoke(step_payload)
                previous_outputs[step.name] = (
                    result.model_dump(mode="json") if hasattr(result, "model_dump") else result
                )
                status = "succeeded"
                redaction_status = "passed"
            except Exception:
                status = "failed"
                redaction_status = "not_scanned"
                raise
            finally:
                trace = create_nat_trace_record(
                    workflow_config,
                    workflow_config_path=workflow_config_path,
                    agent_role=step.agent_role,
                    function_name=step.function,
                    input_artifact_ids=input_artifact_ids,
                    output_artifact_ids=output_artifact_ids,
                    proposed_command_or_task=proposed_command_or_task,
                    status=status,
                    timestamp=datetime.now(UTC).isoformat(),
                    model_profile=profile.model_name if profile is not None else None,
                    endpoint_class=profile.endpoint_class if profile is not None else "nat",
                    permissions=function_config.permissions,
                    redaction_status=redaction_status,
                    telemetry=_context_pack_trace_telemetry(runtime_inputs),
                )
                write_nat_trace_record(
                    store,
                    workflow_config,
                    trace,
                    hidden_seed_ids=hidden_seed_ids,
                )

        return json.dumps(
            {
                "schema_version": 1,
                "workflow_name": workflow_config.name,
                "status": "succeeded",
                "output_artifact_ids": output_artifact_ids,
            },
            sort_keys=True,
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Execute a validated inventory-lab discovery workflow.",
    )


@register_function(config_type=ReadRedactedArtifactsConfig)
async def register_read_redacted_artifacts(
    _config: ReadRedactedArtifactsConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatReadRedactedArtifactsInput) -> NatRedactedArtifactsOutput:
        summaries = _read_redacted_artifacts_for_payload(payload)
        return NatRedactedArtifactsOutput(
            summaries=summaries,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Read artifact previews with hidden promotion details redacted.",
        input_schema=NatReadRedactedArtifactsInput,
    )


@register_function(config_type=WriteIdeaRecordConfig)
async def register_write_idea_record(
    _config: WriteIdeaRecordConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatWriteIdeaRecordInput) -> NatWriteIdeaRecordOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        ideas = _idea_records_from_nat_payload(payload)
        write_idea_records(store, ideas, hidden_seed_ids=hidden_seed_ids)
        return NatWriteIdeaRecordOutput(
            idea_ids=[idea.idea_id for idea in ideas],
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Materialize schema-valid NAT idea proposals as IdeaRecord artifacts.",
        input_schema=NatWriteIdeaRecordInput,
    )


@register_function(config_type=SelectHypothesesConfig)
async def register_select_hypotheses(
    _config: SelectHypothesesConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatSelectorDecisionInput) -> NatSelectorDecisionOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        decision = _selector_decision_from_nat_payload(payload)
        write_selector_decision(store, decision, hidden_seed_ids=hidden_seed_ids)
        return NatSelectorDecisionOutput(
            selector_decision_id=decision.selector_decision_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid SelectorDecision supplied by NAT.",
        input_schema=NatSelectorDecisionInput,
    )


@register_function(config_type=WritePromptArtifactConfig)
async def register_write_prompt_artifact(
    _config: WritePromptArtifactConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatPromptArtifactInput) -> NatPromptArtifactOutput:
        return _write_nat_prompt_artifact_payload(payload)

    yield FunctionInfo.from_fn(
        _run,
        description="Write prompt markdown and metadata supplied by NAT.",
        input_schema=NatPromptArtifactInput,
    )


@register_function(config_type=WriteTaskPacketConfig)
async def register_write_task_packet(
    _config: WriteTaskPacketConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatTaskPacketInput) -> NatTaskPacketOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        task_packet = _task_packet_from_nat_payload(payload)
        store.write_json(
            Path("task_packets") / f"{task_packet.task_packet_id}.json",
            task_packet,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        return NatTaskPacketOutput(
            task_packet_id=task_packet.task_packet_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid CodingTaskPacket supplied by NAT.",
        input_schema=NatTaskPacketInput,
    )


@register_function(config_type=PrepareOpenCodeJobManifestConfig)
async def register_prepare_opencode_job_manifest(
    _config: PrepareOpenCodeJobManifestConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatOpenCodeJobManifestInput) -> NatOpenCodeJobManifestOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        manifest, manifest_artifact_id = _opencode_manifest_from_nat_payload(payload)
        store.write_json(
            manifest_artifact_id,
            manifest,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        return NatOpenCodeJobManifestOutput(
            manifest_id=manifest.manifest_id,
            manifest_artifact_id=manifest_artifact_id,
            task_packet_id=manifest.task_packet_id,
            workspace_path=manifest.workspace_path,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Prepare a pre-run OpenCode job manifest from an explicit task packet.",
        input_schema=NatOpenCodeJobManifestInput,
    )


@register_function(config_type=RecordOpenCodeHarnessResultConfig)
async def register_record_opencode_harness_result(
    _config: RecordOpenCodeHarnessResultConfig,
    _builder: Builder,
) -> Any:
    async def _run(
        payload: NatOpenCodeHarnessResultInput,
    ) -> NatOpenCodeHarnessResultOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        result_payload, result_artifact_id, run_record = _opencode_result_record_payload(payload)
        store.write_json(
            result_artifact_id,
            result_payload,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        return NatOpenCodeHarnessResultOutput(
            run_record_id=run_record.run_record_id,
            manifest_id=run_record.manifest_id,
            task_packet_id=run_record.task_packet_id,
            status=run_record.status,
            result_artifact_id=result_artifact_id,
            candidate_artifact_dir=result_payload["candidate_artifact_dir"],
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status=run_record.redaction_status,
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Record a validated local OpenCode harness result artifact.",
        input_schema=NatOpenCodeHarnessResultInput,
    )


@register_function(config_type=WriteReviewRecordConfig)
async def register_write_review_record(
    _config: WriteReviewRecordConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatReviewRecordInput) -> NatReviewRecordOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        review = _review_record_from_nat_payload(payload)
        store.write_json(Path("reviews") / f"{review.review_id}.json", review)
        return NatReviewRecordOutput(
            review_id=review.review_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid ReviewRecord supplied by NAT.",
        input_schema=NatReviewRecordInput,
    )


@register_function(config_type=ScheduleEvaluationCommandConfig)
async def register_schedule_evaluation_command(
    _config: ScheduleEvaluationCommandConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatEvaluationIntentInput) -> NatEvaluationIntentOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        store.write_json("evaluation/command_intent.json", payload.command_intent)
        return NatEvaluationIntentOutput(
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write evaluator command intent supplied by NAT.",
        input_schema=NatEvaluationIntentInput,
    )


@register_function(config_type=WriteAnalysisReportConfig)
async def register_write_analysis_report(
    _config: WriteAnalysisReportConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatAnalysisReportInput) -> NatAnalysisReportOutput:
        report = _write_nat_analysis_report_artifacts(payload)
        return NatAnalysisReportOutput(
            analysis_report_id=report.analysis_report_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description=(
            "Write a deterministic AnalysisReport from score artifacts and "
            "NAT-supplied prose-only analysis notes."
        ),
        input_schema=NatAnalysisReportInput,
    )


@register_function(config_type=DraftPromotionPackageConfig)
async def register_draft_promotion_package(
    _config: DraftPromotionPackageConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatPromotionDraftInput) -> NatPromotionDraftOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        draft_artifact_id = _promotion_draft_output_artifact_id(payload.output_artifact_ids)
        store.write_json(draft_artifact_id, payload.draft)
        return NatPromotionDraftOutput(
            promotion_review_id=draft_artifact_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write prose-only promotion draft fields supplied by NAT.",
        input_schema=NatPromotionDraftInput,
    )


@register_function(config_type=WriteNatTraceConfig)
async def register_write_nat_trace(
    _config: WriteNatTraceConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatTraceWriteInput) -> NatTraceWriteOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        trace = _trace_record_from_nat_payload(payload)
        store.append_jsonl("nat/traces/runtime.jsonl", trace)
        return NatTraceWriteOutput(
            trace_id=trace.trace_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status=trace.redaction_status,
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid NatTraceRecord supplied by NAT.",
        input_schema=NatTraceWriteInput,
    )
