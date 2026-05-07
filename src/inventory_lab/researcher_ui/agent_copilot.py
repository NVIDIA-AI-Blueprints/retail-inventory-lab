"""Artifact-grounded agent copilot data model and audit records.

The copilot is downstream of persisted artifacts. It assembles redacted
artifact context, validates action-card requirements, and can persist explicit
audit artifacts. It does not call a model, launch commands, construct a
simulator, or alter evaluator-owned metrics.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from inventory_lab.researcher_ui.artifact_browser import (
    ArtifactPreview,
    ArtifactRun,
    CandidatePreview,
    artifact_payload_for_display,
    candidate_leaderboard,
    redact_for_ui,
)

AgentRole = Literal["triage", "repair_proposal", "review_draft", "next_experiment"]
AgentPermission = Literal["read_only", "propose_only", "launch_preview"]
AgentStatus = Literal["draft", "accepted", "rejected", "superseded"]
EndpointClass = Literal[
    "disabled",
    "mock",
    "nvidia_inference_api",
    "nim",
    "openai_compatible",
    "nat",
]
MdpImpact = Literal["none", "modeling_proposal"]
IssueSeverity = Literal["info", "warning", "error"]

_ACTION_ROLES = {"repair_proposal", "next_experiment"}
_VALID_PERMISSIONS: set[str] = {"read_only", "propose_only", "launch_preview"}
_TRUE_VALUES = {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AgentCopilotIssue:
    """Non-fatal copilot diagnostic for UI display and tests."""

    severity: IssueSeverity
    message: str
    artifact_id: str | None = None


@dataclass(frozen=True)
class AgentCopilotSettings:
    """Runtime settings sourced from config or environment by the caller."""

    enabled: bool = False
    model_profile: str | None = None
    endpoint_class: EndpointClass = "disabled"
    endpoint_url: str | None = None
    credential_env: str | None = None
    permissions: AgentPermission = "read_only"
    timeout_sec: float = 30.0
    audit_root: str | None = None
    disabled_reason: str | None = "Agent workflows disabled by configuration."


@dataclass(frozen=True)
class AgentScope:
    """Artifact-bound scope for a copilot response."""

    run_id: str | None
    candidate_id: str | None
    artifact_ids: tuple[str, ...] = ()

    def to_record(self) -> dict[str, Any]:
        """Return the contract-shaped scope mapping."""
        return {
            "run_id": self.run_id,
            "candidate_id": self.candidate_id,
            "artifact_ids": list(self.artifact_ids),
        }


@dataclass(frozen=True)
class AgentContextArtifact:
    """One artifact summary made visible to the copilot."""

    artifact_id: str
    artifact_kind: str
    name: str
    path: str
    seed_split: str | None = None
    redacted: bool = False
    content_preview: str = ""


@dataclass(frozen=True)
class AgentCopilotContext:
    """Selected artifact context assembled for an agent or mocked response."""

    enabled: bool
    model_profile: str | None
    endpoint_class: EndpointClass
    endpoint_url: str | None
    credential_env: str | None
    permissions: AgentPermission
    timeout_sec: float
    audit_root: str | None
    scope: AgentScope
    artifacts: tuple[AgentContextArtifact, ...] = ()
    seed_redaction: dict[str, bool] = field(
        default_factory=lambda: {
            "promotion_seed_ids_visible": False,
            "hidden_stress_paths_visible": False,
        }
    )
    issues: tuple[AgentCopilotIssue, ...] = ()


@dataclass(frozen=True)
class AgentActionCard:
    """Auditable agent output or proposed action."""

    action_id: str
    scope: AgentScope
    agent_role: AgentRole
    model_profile: str | None
    endpoint_class: EndpointClass
    permissions: AgentPermission
    input_artifact_ids: tuple[str, ...]
    seed_redaction: dict[str, bool]
    artifact_citations: tuple[str, ...]
    requested_action: str
    response_summary: str
    proposed_command: tuple[str, ...] | None = None
    proposed_config_diff: Mapping[str, Any] | None = None
    mdp_impact: MdpImpact = "none"
    status: AgentStatus = "draft"
    created_at: str = ""
    updated_at: str = ""
    issues: tuple[AgentCopilotIssue, ...] = ()

    def to_record(self) -> dict[str, Any]:
        """Return a serializable ``agent_action_card`` audit record."""
        return {
            "schema_version": 1,
            "action_id": self.action_id,
            "scope": self.scope.to_record(),
            "agent_role": self.agent_role,
            "model_profile": self.model_profile,
            "endpoint_class": self.endpoint_class,
            "permissions": self.permissions,
            "input_artifact_ids": list(self.input_artifact_ids),
            "seed_redaction": dict(self.seed_redaction),
            "artifact_citations": list(self.artifact_citations),
            "requested_action": self.requested_action,
            "response_summary": self.response_summary,
            "proposed_command": (
                list(self.proposed_command) if self.proposed_command is not None else None
            ),
            "proposed_config_diff": (
                dict(self.proposed_config_diff) if self.proposed_config_diff is not None else None
            ),
            "mdp_impact": self.mdp_impact,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "validation_issues": [
                {
                    "severity": issue.severity,
                    "message": issue.message,
                    "artifact_id": issue.artifact_id,
                }
                for issue in self.issues
            ],
        }


def agent_settings_from_env(
    environ: Mapping[str, str] | None = None,
) -> AgentCopilotSettings:
    """Build copilot settings from environment variables.

    Credentials are intentionally not read here; only profile names and endpoint
    classes become UI-visible metadata.
    """
    env = environ if environ is not None else os.environ
    enabled = str(env.get("INVENTORY_LAB_AGENT_COPILOT_ENABLED", "")).lower()
    is_enabled = enabled in _TRUE_VALUES
    raw_permission = env.get(
        "INVENTORY_LAB_AGENT_COPILOT_PERMISSIONS",
        "propose_only" if is_enabled else "read_only",
    )
    permissions: AgentPermission = (
        raw_permission if raw_permission in _VALID_PERMISSIONS else "read_only"
    )  # type: ignore[assignment]
    endpoint = env.get("INVENTORY_LAB_AGENT_ENDPOINT_CLASS")
    endpoint_class: EndpointClass = _endpoint_class(endpoint, is_enabled)
    endpoint_url = env.get("INVENTORY_LAB_AGENT_ENDPOINT_URL")
    if endpoint_url is None and endpoint_class == "nvidia_inference_api":
        endpoint_url = "https://inference-api.nvidia.com/v1/chat/completions"
    credential_env = env.get("INVENTORY_LAB_AGENT_CREDENTIAL_ENV")
    if credential_env is None and endpoint_class == "nvidia_inference_api":
        credential_env = "inf_key"
    timeout_raw = env.get("INVENTORY_LAB_AGENT_TIMEOUT_SEC", "30")
    try:
        timeout_sec = max(float(timeout_raw), 1.0)
    except ValueError:
        timeout_sec = 30.0
    return AgentCopilotSettings(
        enabled=is_enabled,
        model_profile=env.get("INVENTORY_LAB_AGENT_MODEL_PROFILE") if is_enabled else None,
        endpoint_class=endpoint_class,
        endpoint_url=endpoint_url if is_enabled else None,
        credential_env=credential_env if is_enabled else None,
        permissions=permissions if is_enabled else "read_only",
        timeout_sec=timeout_sec,
        audit_root=env.get("INVENTORY_LAB_AGENT_AUDIT_ROOT"),
        disabled_reason=None if is_enabled else "Agent workflows disabled by configuration.",
    )


def build_copilot_context(
    run: ArtifactRun,
    *,
    candidate_id: str | None = None,
    artifact_names: Sequence[str] | None = None,
    settings: AgentCopilotSettings | None = None,
    max_artifacts: int = 10,
) -> AgentCopilotContext:
    """Assemble redacted, artifact-bound context for the selected run/candidate."""
    selected_settings = settings or AgentCopilotSettings()
    issues: list[AgentCopilotIssue] = []
    if not selected_settings.enabled and selected_settings.disabled_reason:
        issues.append(AgentCopilotIssue("info", selected_settings.disabled_reason))

    candidate = _select_candidate(run, candidate_id)
    if candidate_id is not None and candidate is None:
        issues.append(
            AgentCopilotIssue(
                "warning",
                f"Candidate {candidate_id!r} was not found in the selected run.",
            )
        )

    requested_names = set(artifact_names or ())
    artifacts: list[AgentContextArtifact] = []
    for artifact in run.artifacts:
        if not artifact.exists:
            continue
        if requested_names and artifact.name not in requested_names:
            continue
        artifacts.append(_context_artifact(artifact))
        if len(artifacts) >= max_artifacts:
            break

    if candidate is not None:
        for artifact in (candidate.score, candidate.record):
            if artifact is None or not artifact.exists:
                continue
            artifacts.append(
                _context_artifact(
                    artifact,
                    seed_split=candidate.seed_split,
                    promotion_context=candidate.seed_split == "promotion",
                )
            )

    artifact_ids = tuple(dict.fromkeys(artifact.artifact_id for artifact in artifacts))
    if not artifact_ids:
        issues.append(AgentCopilotIssue("warning", "No readable artifacts were selected."))

    return AgentCopilotContext(
        enabled=selected_settings.enabled,
        model_profile=selected_settings.model_profile,
        endpoint_class=selected_settings.endpoint_class,
        endpoint_url=selected_settings.endpoint_url,
        credential_env=selected_settings.credential_env,
        permissions=selected_settings.permissions,
        timeout_sec=selected_settings.timeout_sec,
        audit_root=selected_settings.audit_root,
        scope=AgentScope(
            run_id=run.run_id,
            candidate_id=candidate.candidate_id if candidate is not None else candidate_id,
            artifact_ids=artifact_ids,
        ),
        artifacts=tuple(artifacts),
        issues=tuple(issues),
    )


def build_mock_agent_action_cards(
    run: ArtifactRun,
    context: AgentCopilotContext,
    *,
    now: str | None = None,
) -> tuple[AgentActionCard, ...]:
    """Build deterministic action cards for UI tests and disabled-network runs."""
    if not context.enabled:
        return ()
    timestamp = now or datetime.now(UTC).isoformat()
    citations = context.scope.artifact_ids[:4]
    if not citations:
        return ()

    cards: list[AgentActionCard] = [
        build_agent_action_card(
            role="triage",
            context=context,
            requested_action="summarize_selected_artifacts",
            response_summary=_run_summary(run),
            artifact_citations=citations,
            created_at=timestamp,
        )
    ]

    candidate = _select_candidate(run, context.scope.candidate_id)
    if candidate is not None and candidate.status == "failed":
        cards.append(
            build_agent_action_card(
                role="repair_proposal",
                context=context,
                requested_action="propose_candidate_repair",
                response_summary=_repair_summary(candidate),
                artifact_citations=_candidate_citations(candidate, citations),
                proposed_config_diff=_repair_config_diff(candidate),
                mdp_impact=_candidate_mdp_impact(candidate),
                created_at=timestamp,
            )
        )

    launch_preview = _first_launch_preview(run)
    if launch_preview is not None:
        cards.append(
            build_agent_action_card(
                role="next_experiment",
                context=context,
                requested_action="preview_next_experiment",
                response_summary=(
                    "Reuse the validated launch preview as the auditable next experiment candidate."
                ),
                artifact_citations=citations,
                proposed_command=launch_preview.command_preview,
                created_at=timestamp,
            )
        )

    if any(
        artifact.name in {"champion_review.json", "champion_pr.md"} for artifact in run.artifacts
    ):
        cards.append(
            build_agent_action_card(
                role="review_draft",
                context=context,
                requested_action="draft_review_material",
                response_summary=(
                    "Draft review text from promotion package artifacts only; "
                    "approval remains human-owned."
                ),
                artifact_citations=citations,
                created_at=timestamp,
            )
        )
    return tuple(cards)


def build_requested_agent_action_card(
    run: ArtifactRun,
    context: AgentCopilotContext,
    *,
    role: AgentRole,
    requested_action: str,
    created_at: str | None = None,
) -> AgentActionCard:
    """Build one action card from an explicit UI request."""
    timestamp = created_at or datetime.now(UTC).isoformat()
    citations = context.scope.artifact_ids
    candidate = _select_candidate(run, context.scope.candidate_id)
    summary, provider_issues = _agent_response_summary(
        run,
        context,
        role=role,
        requested_action=requested_action,
    )
    permission_issues: tuple[AgentCopilotIssue, ...] = ()
    if context.permissions == "read_only" and role in _ACTION_ROLES:
        permission_issues = (
            AgentCopilotIssue(
                "error",
                "Read-only agent permissions cannot propose commands or config changes.",
            ),
        )
    command = None
    config_diff = None
    mdp_impact: MdpImpact = "none"
    if not permission_issues and role == "repair_proposal" and candidate is not None:
        config_diff = _repair_config_diff(candidate)
        mdp_impact = _candidate_mdp_impact(candidate)
    elif not permission_issues and role == "next_experiment":
        launch_preview = _first_launch_preview(run)
        if launch_preview is not None:
            command = launch_preview.command_preview
        else:
            config_diff = {
                "next_experiment": "manual_config_selection_required",
                "run_id": run.run_id,
            }

    card = build_agent_action_card(
        role=role,
        context=context,
        requested_action=requested_action,
        response_summary=summary,
        artifact_citations=citations,
        proposed_command=command,
        proposed_config_diff=config_diff,
        mdp_impact=mdp_impact,
        created_at=timestamp,
    )
    if not provider_issues:
        provider_issues = permission_issues
    else:
        provider_issues = provider_issues + permission_issues
    if not provider_issues:
        return card
    return AgentActionCard(
        action_id=card.action_id,
        scope=card.scope,
        agent_role=card.agent_role,
        model_profile=card.model_profile,
        endpoint_class=card.endpoint_class,
        permissions=card.permissions,
        input_artifact_ids=card.input_artifact_ids,
        seed_redaction=card.seed_redaction,
        artifact_citations=card.artifact_citations,
        requested_action=card.requested_action,
        response_summary=card.response_summary,
        proposed_command=card.proposed_command,
        proposed_config_diff=card.proposed_config_diff,
        mdp_impact=card.mdp_impact,
        status=card.status,
        created_at=card.created_at,
        updated_at=card.updated_at,
        issues=card.issues + provider_issues,
    )


def build_agent_action_card(
    *,
    role: AgentRole,
    context: AgentCopilotContext,
    requested_action: str,
    response_summary: str,
    artifact_citations: Sequence[str],
    proposed_command: Sequence[str] | None = None,
    proposed_config_diff: Mapping[str, Any] | None = None,
    mdp_impact: MdpImpact = "none",
    status: AgentStatus = "draft",
    created_at: str | None = None,
    action_id: str | None = None,
) -> AgentActionCard:
    """Create and validate an auditable agent action card."""
    timestamp = created_at or datetime.now(UTC).isoformat()
    stable_action_id = action_id or f"agent_action_{_compact_timestamp(timestamp)}_{role}"
    normalized_citations = tuple(dict.fromkeys(str(item) for item in artifact_citations))
    normalized_command = tuple(str(item) for item in proposed_command) if proposed_command else None
    normalized_summary = _redacted_text(response_summary)
    normalized_diff = _redacted_mapping(proposed_config_diff)
    issues = validate_action_card_requirements(
        role=role,
        artifact_citations=normalized_citations,
        proposed_command=normalized_command,
        proposed_config_diff=normalized_diff,
    )
    return AgentActionCard(
        action_id=stable_action_id,
        scope=context.scope,
        agent_role=role,
        model_profile=context.model_profile,
        endpoint_class=context.endpoint_class,
        permissions=context.permissions,
        input_artifact_ids=tuple(context.scope.artifact_ids),
        seed_redaction=dict(context.seed_redaction),
        artifact_citations=normalized_citations,
        requested_action=requested_action,
        response_summary=normalized_summary,
        proposed_command=normalized_command,
        proposed_config_diff=normalized_diff,
        mdp_impact=mdp_impact,
        status=status,
        created_at=timestamp,
        updated_at=timestamp,
        issues=issues,
    )


def validate_action_card_requirements(
    *,
    role: AgentRole,
    artifact_citations: Sequence[str],
    proposed_command: Sequence[str] | None,
    proposed_config_diff: Mapping[str, Any] | None,
) -> tuple[AgentCopilotIssue, ...]:
    """Validate citation and action-preview requirements for a card."""
    issues: list[AgentCopilotIssue] = []
    if not artifact_citations:
        issues.append(
            AgentCopilotIssue(
                "error",
                "Agent action cards must cite at least one input artifact.",
            )
        )
    if role in _ACTION_ROLES and proposed_command is None and proposed_config_diff is None:
        issues.append(
            AgentCopilotIssue(
                "error",
                "Action recommendations must include a command preview or config diff.",
            )
        )
    return tuple(issues)


def write_agent_action_card(card: AgentActionCard, *, audit_root: str | Path) -> Path:
    """Persist one action card as an explicit audit artifact."""
    root = Path(audit_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{card.action_id}.json"
    target.write_text(
        json.dumps(card.to_record(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def build_agent_telemetry_record(
    *,
    context: AgentCopilotContext,
    status: str,
    action_id: str | None = None,
    telemetry_id: str | None = None,
    latency_ms: float | None = None,
    retry_count: int | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    tool_call_count: int | None = None,
    failures: Sequence[Mapping[str, Any]] = (),
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build a serializable NAT/model telemetry audit record.

    The record carries operational metadata only. It intentionally omits prompt
    text and model responses so hidden promotion seeds cannot be reintroduced
    through telemetry.
    """
    timestamp = created_at or datetime.now(UTC).isoformat()
    stable_id = telemetry_id or f"agent_telemetry_{_compact_timestamp(timestamp)}"
    token_total = total_tokens
    if token_total is None and (input_tokens is not None or output_tokens is not None):
        token_total = (input_tokens or 0) + (output_tokens or 0)
    return {
        "schema_version": 1,
        "telemetry_id": stable_id,
        "action_id": action_id,
        "scope": context.scope.to_record(),
        "model_profile": context.model_profile,
        "endpoint_class": context.endpoint_class,
        "permissions": context.permissions,
        "status": status,
        "created_at": timestamp,
        "telemetry": {
            "latency_ms": latency_ms,
            "retry_count": retry_count,
            "token_usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": token_total,
            },
            "tool_call_count": tool_call_count,
            "failure_count": len(failures),
            "failures": [dict(failure) for failure in failures],
        },
        "seed_redaction": dict(context.seed_redaction),
    }


def build_agent_nat_trace_record(
    *,
    context: AgentCopilotContext,
    workflow_config_path: str | Path,
    agent_role: str,
    proposed_command_or_task: str,
    output_artifact_ids: Sequence[str] = (),
    status: str = "planned",
    created_at: str | None = None,
) -> Any:
    """Build a discovery NAT trace record from UI copilot context.

    The trace stores operational provenance only. Prompt and response bodies are
    intentionally excluded so UI audit paths cannot reintroduce hidden seeds.
    """
    from inventory_lab.discovery.models import NatEndpointClass, NatTraceStatus
    from inventory_lab.discovery.nat_tools import NatWorkflowConfig, create_nat_trace_record

    trace_status = cast(
        NatTraceStatus,
        status
        if status in {"disabled", "fallback", "planned", "succeeded", "failed"}
        else "failed",
    )
    trace_endpoint = cast(
        NatEndpointClass,
        context.endpoint_class
        if context.endpoint_class
        in {"disabled", "nvidia_inference_api", "nim", "openai_compatible", "nat"}
        else "nat",
    )

    workflow_config = NatWorkflowConfig(
        name="ui_agent_copilot",
        phase=8,
        purpose="analyze",
        required_agents=[agent_role],
        llms={},
        functions={
            "write_nat_trace": {
                "description": "Write UI copilot NAT trace metadata.",
                "permissions": ["read_artifacts", "write_trace"],
                "input_model": "NatTraceWriteInput",
                "output_model": "NatTraceWriteOutput",
            }
        },
        workflow={
            "kind": "sequential",
            "steps": [
                {
                    "name": "write_ui_trace",
                    "agent_role": agent_role,
                    "function": "write_nat_trace",
                }
            ],
        },
        input_artifacts=list(context.scope.artifact_ids),
        output_artifacts=["nat_trace", *list(output_artifact_ids)],
    )
    return create_nat_trace_record(
        workflow_config,
        workflow_config_path=Path(workflow_config_path),
        agent_role=agent_role,
        function_name="write_nat_trace",
        input_artifact_ids=list(context.scope.artifact_ids),
        output_artifact_ids=output_artifact_ids,
        proposed_command_or_task=proposed_command_or_task,
        status=trace_status,
        timestamp=created_at,
        model_profile=context.model_profile,
        endpoint_class=trace_endpoint,
        permissions=[context.permissions, "write_trace"],
        telemetry={
            "scope": context.scope.to_record(),
            "endpoint_class": context.endpoint_class,
        },
    )


def write_agent_telemetry_record(
    record: Mapping[str, Any],
    *,
    audit_root: str | Path,
) -> Path:
    """Persist one NAT/model telemetry audit record."""
    telemetry_id = str(record.get("telemetry_id") or "agent_telemetry")
    root = Path(audit_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{telemetry_id}.json"
    target.write_text(
        json.dumps(dict(record), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def _endpoint_class(value: str | None, enabled: bool) -> EndpointClass:
    if not enabled:
        return "disabled"
    allowed = {"mock", "nvidia_inference_api", "nim", "openai_compatible", "nat"}
    return value if value in allowed else "mock"  # type: ignore[return-value]


def _select_candidate(run: ArtifactRun, candidate_id: str | None) -> CandidatePreview | None:
    if candidate_id is not None:
        for candidate in run.candidates:
            if candidate.candidate_id == candidate_id or candidate.node_id == candidate_id:
                return candidate
        return None
    leaderboard = candidate_leaderboard(run)
    return leaderboard[0] if leaderboard else None


def _context_artifact(
    artifact: ArtifactPreview,
    *,
    seed_split: str | None = None,
    promotion_context: bool = False,
) -> AgentContextArtifact:
    strict_promotion_context = (
        promotion_context or artifact.redacted or _mentions_hidden_promotion(artifact.content)
    )
    content, changed = redact_for_ui(
        artifact.content,
        promotion_context=strict_promotion_context,
    )
    safe_artifact = ArtifactPreview(
        name=artifact.name,
        path=artifact.path,
        kind=artifact.kind,
        exists=artifact.exists,
        content=content,
        redacted=artifact.redacted or changed,
        issues=artifact.issues,
    )
    return AgentContextArtifact(
        artifact_id=_artifact_id(artifact),
        artifact_kind=artifact.kind,
        name=artifact.name,
        path=artifact.path,
        seed_split=seed_split,
        redacted=safe_artifact.redacted,
        content_preview=artifact_payload_for_display(safe_artifact, max_chars=1200),
    )


def _artifact_id(artifact: ArtifactPreview) -> str:
    return artifact.path or artifact.name


def _mentions_hidden_promotion(value: Any) -> bool:
    try:
        text = json.dumps(value, sort_keys=True, default=str).lower()
    except TypeError:
        text = str(value).lower()
    return "promotion" in text or "hidden seed" in text or "hidden_stress" in text


def _run_summary(run: ArtifactRun) -> str:
    status = ", ".join(f"{key}={value}" for key, value in run.status_counts.items()) or "none"
    splits = ", ".join(f"{key}={value}" for key, value in run.seed_split_counts.items()) or "none"
    return f"Run {run.run_id}: kind={run.kind}; statuses={status}; seed_splits={splits}."


def _repair_summary(candidate: CandidatePreview) -> str:
    failure = candidate.failure_category or "unknown_failure"
    reason = candidate.failure_reason or "no evaluator failure reason recorded"
    return _redacted_text(f"Candidate {candidate.candidate_id} failed with {failure}: {reason}.")


def _candidate_citations(
    candidate: CandidatePreview,
    fallback: Sequence[str],
) -> tuple[str, ...]:
    citations: list[str] = []
    for artifact in (candidate.score, candidate.record):
        if artifact is not None and artifact.exists:
            citations.append(_artifact_id(artifact))
    citations.extend(fallback)
    return tuple(dict.fromkeys(citations))


def _repair_config_diff(candidate: CandidatePreview) -> dict[str, Any]:
    diff = {
        "repair_target": candidate.node_id or candidate.candidate_id,
        "mutation_scope": ["candidate_policy"],
        "failure_category": candidate.failure_category or "unknown",
    }
    if candidate.representation is not None:
        diff["representation"] = candidate.representation
    return diff


def _candidate_mdp_impact(candidate: CandidatePreview) -> MdpImpact:
    record = candidate.record
    if record is None or not isinstance(record.content, Mapping):
        return "none"
    mdp = record.content.get("mdp_declaration")
    if not isinstance(mdp, Mapping):
        return "none"
    return "modeling_proposal" if _mdp_has_changes(mdp) else "none"


def _mdp_has_changes(value: Mapping[str, Any]) -> bool:
    for nested in value.values():
        if isinstance(nested, Mapping):
            changes = nested.get("changes")
            if changes:
                return True
            if _mdp_has_changes(nested):
                return True
    return False


def _first_launch_preview(run: ArtifactRun) -> Any | None:
    for preview in run.launch_previews:
        if preview.dry_run_status == "passed":
            return preview
    return run.launch_previews[0] if run.launch_previews else None


def _agent_response_summary(
    run: ArtifactRun,
    context: AgentCopilotContext,
    *,
    role: AgentRole,
    requested_action: str,
) -> tuple[str, tuple[AgentCopilotIssue, ...]]:
    if not context.enabled:
        return (
            "Agent workflow is disabled; no model response was generated.",
            (AgentCopilotIssue("error", "Agent workflow is disabled."),),
        )
    if context.endpoint_class == "mock":
        summary = _mock_response_summary(
            run,
            context,
            role=role,
            requested_action=requested_action,
        )
        return summary, ()
    return _remote_response_summary(context, role=role, requested_action=requested_action)


def _mock_response_summary(
    run: ArtifactRun,
    context: AgentCopilotContext,
    *,
    role: AgentRole,
    requested_action: str,
) -> str:
    candidate = _select_candidate(run, context.scope.candidate_id)
    if role == "triage":
        return f"{_run_summary(run)} Request: {requested_action.strip() or 'triage'}"
    if role == "repair_proposal" and candidate is not None:
        return _repair_summary(candidate)
    if role == "next_experiment":
        return "Proposed next experiment is based on the selected launch preview and artifacts."
    if role == "review_draft":
        return "Draft review material should cite the selected artifacts and remain human-reviewed."
    return "No artifact-backed summary was available for the selected request."


def _remote_response_summary(
    context: AgentCopilotContext,
    *,
    role: AgentRole,
    requested_action: str,
) -> tuple[str, tuple[AgentCopilotIssue, ...]]:
    settings = AgentCopilotSettings(
        enabled=context.enabled,
        model_profile=context.model_profile,
        endpoint_class=context.endpoint_class,
        endpoint_url=context.endpoint_url,
        credential_env=context.credential_env,
        permissions=context.permissions,
        timeout_sec=context.timeout_sec,
        audit_root=context.audit_root,
    )
    endpoint_url = context_endpoint_url(context)
    if endpoint_url is None:
        return (
            "Remote agent endpoint is not configured.",
            (AgentCopilotIssue("error", "Remote agent endpoint is not configured."),),
        )
    model = context.model_profile
    if model is None:
        return (
            "Remote model profile is not configured.",
            (AgentCopilotIssue("error", "Remote model profile is not configured."),),
        )
    try:
        payload = _remote_request_payload(context, role=role, requested_action=requested_action)
        response = _post_remote_agent_request(
            endpoint_url,
            payload=payload,
            settings=settings,
        )
    except AgentRemoteError as exc:
        return str(exc), (AgentCopilotIssue("error", str(exc)),)
    return response, ()


def context_endpoint_url(context: AgentCopilotContext) -> str | None:
    """Return the configured endpoint URL for remote contexts."""
    if context.endpoint_url is not None:
        return context.endpoint_url
    if context.endpoint_class == "nvidia_inference_api":
        return os.environ.get(
            "INVENTORY_LAB_AGENT_ENDPOINT_URL",
            "https://inference-api.nvidia.com/v1/chat/completions",
        )
    return os.environ.get("INVENTORY_LAB_AGENT_ENDPOINT_URL")


def _remote_request_payload(
    context: AgentCopilotContext,
    *,
    role: AgentRole,
    requested_action: str,
) -> dict[str, Any]:
    artifact_summaries = [
        {
            "artifact_id": artifact.artifact_id,
            "name": artifact.name,
            "seed_split": artifact.seed_split,
            "redacted": artifact.redacted,
            "content_preview": artifact.content_preview,
        }
        for artifact in context.artifacts
    ]
    return {
        "model": context.model_profile,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an artifact-grounded inventory-lab copilot. "
                    "Cite artifact IDs, preserve redaction, and never redefine "
                    "simulator or evaluator semantics."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "agent_role": role,
                        "requested_action": requested_action,
                        "scope": context.scope.to_record(),
                        "seed_redaction": context.seed_redaction,
                        "artifacts": artifact_summaries,
                    },
                    sort_keys=True,
                ),
            },
        ],
    }


class AgentRemoteError(RuntimeError):
    """Remote agent invocation failed before producing usable content."""


def _post_remote_agent_request(
    endpoint_url: str,
    *,
    payload: Mapping[str, Any],
    settings: AgentCopilotSettings,
) -> str:
    credential_env = settings.credential_env
    token = os.environ.get(credential_env) if credential_env else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.timeout_sec) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.URLError as exc:
        raise AgentRemoteError(f"Remote agent request failed: {exc}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return _redacted_text(raw)
    return _redacted_text(_extract_response_content(parsed))


def _extract_response_content(payload: Any) -> str:
    if isinstance(payload, Mapping):
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                message = first.get("message")
                if isinstance(message, Mapping) and isinstance(message.get("content"), str):
                    return message["content"]
                if isinstance(first.get("text"), str):
                    return first["text"]
        if isinstance(payload.get("content"), str):
            return payload["content"]
        if isinstance(payload.get("response"), str):
            return payload["response"]
    return json.dumps(payload, sort_keys=True, default=str)


def _redacted_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if value is None:
        return None
    redacted, _changed = redact_for_ui(dict(value), promotion_context=True)
    return redacted if isinstance(redacted, Mapping) else dict(value)


def _redacted_text(value: str) -> str:
    redacted, _changed = redact_for_ui(value, promotion_context=True)
    return redacted if isinstance(redacted, str) else value


def _compact_timestamp(value: str) -> str:
    return (
        value.replace("-", "").replace(":", "").replace(".", "").replace("+", "Z").replace("T", "_")
    )


__all__ = [
    "AgentActionCard",
    "AgentContextArtifact",
    "AgentCopilotContext",
    "AgentCopilotIssue",
    "AgentCopilotSettings",
    "AgentPermission",
    "AgentRole",
    "AgentScope",
    "AgentStatus",
    "EndpointClass",
    "MdpImpact",
    "agent_settings_from_env",
    "build_agent_action_card",
    "build_agent_nat_trace_record",
    "build_agent_telemetry_record",
    "build_copilot_context",
    "build_mock_agent_action_cards",
    "build_requested_agent_action_card",
    "validate_action_card_requirements",
    "write_agent_action_card",
    "write_agent_telemetry_record",
]
