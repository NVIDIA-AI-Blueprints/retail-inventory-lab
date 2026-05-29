"""Artifact-grounded Discovery Loop Console blueprints and readiness checks.

The console models in this module are UI/readiness contracts only. They read
persisted discovery artifacts, validate existing schemas, and inspect local
preflight prerequisites. They do not launch commands, construct simulators, run
rollouts, compute rewards/costs/KPIs, or make audit records authoritative.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from inventory_lab.discovery.artifacts import read_json_artifact, read_jsonl_artifacts
from inventory_lab.discovery.deep_agents_graphs import load_deep_agents_workflow_config
from inventory_lab.discovery.evaluator import load_discovery_config, load_seed_bundle
from inventory_lab.discovery.experiment_tree import ExperimentTreeArtifact
from inventory_lab.discovery.ideas import IdeaCatalog
from inventory_lab.discovery.models import (
    AgentTraceRecord,
    AnalysisReport,
    BaselineEvidencePack,
    CandidateRecord,
    CandidateWorkspaceOutputSummary,
    ChampionPromotionArtifact,
    CodingTaskPacket,
    DiscoveryContextPack,
    DiscoveryEvidencePack,
    DiscoveryScore,
    HumanDecisionRecord,
    ReviewRecord,
    SelectorDecision,
    SolutionDatabaseRecord,
)
from inventory_lab.discovery.seed_visibility import find_seed_id_leaks
from inventory_lab.discovery.selector import (
    PromotionEligibilitySelection,
    PromotionEligibilitySelectionError,
    load_latest_selector_decision,
    select_promotion_review_candidate,
)
from inventory_lab.researcher_ui.launch_preview import (
    CommandKind,
    CommandMeta,
    IdeaSelectionEvent,
    LaunchPreview,
    LaunchPreviewIssue,
    build_discover_analyze_preview,
    build_discover_baseline_preview,
    build_discover_evaluate_preview,
    build_discover_human_decision_preview,
    build_discover_implement_candidate_preview,
    build_discover_plan_candidates_preview_from_selection,
    build_discover_promote_preview,
    build_discover_review_preview,
    build_discover_run_preview,
    build_discover_select_candidate_preview,
    build_discover_suggest_preview,
    build_discover_trainable_checkpoint_preview,
    build_idea_selection_event,
    command_meta_for,
    validate_discovery_config,
)
from inventory_lab.researcher_ui.launch_preview import (
    OutputCheck as OutputCheckId,
)

FindingSeverity = Literal["info", "warning", "error"]
CheckStatus = Literal["passed", "warning", "failed", "not_applicable"]
BlueprintWorkflow = Literal[
    "smoke",
    "ts1_step_through",
    "ts1_trainable_checkpoint",
    "one_click_runner",
    "ts2_stress",
    "promotion_review",
]
PreflightCheckId = Literal[
    "required_credentials",
    "required_agent_model_credentials",
    "deep_agents_runtime_available",
    "langgraph_config_available",
    "agent_protocol_server_available",
    "agent_workflow_config",
    "agent_trace_contract",
    "candidate_workspace_summary_contract",
    "required_review_artifacts",
]
InputCheckId = Literal[
    "discovery_config",
    "baseline_smoke_review",
    "baseline_smoke_score",
    "ts1_baseline_pack",
    "idea_catalog",
    "explicit_idea_selection",
    "selector_decision",
    "task_packet",
    "candidate_store",
    "ts1_candidate_score",
    "ts2_stress_score",
    "promotion_evidence",
    "analysis_ready",
    "promotion_candidate_selection",
    "champion_review_ready",
]

ModelT = TypeVar("ModelT", bound=BaseModel)


class TrainableCheckpointWorkflowArtifact(BaseModel):
    """Typed UI-side schema for ``trainable_checkpoints/*/workflow.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    workflow: Literal["trainable_checkpoint"]
    created_at: str
    stage: str
    stage_config: dict[str, Any]
    gate_name: str
    gate_execution_mode: Literal["single_gate"]
    representation: str
    source_discovery_config_path: str
    trainable_discovery_config_path: str
    training_experiment_source: str
    training_experiment_snapshot: str
    candidate_node_id: str
    candidate_status: str
    candidate_ref: str
    candidate_path: str
    checkpoint_candidate_path: str | None
    score_path: str
    candidate_record_path: str
    candidate_store_path: str
    candidate_evidence_pack_path: str
    experiment_tree_path: str
    automated_review_path: str
    selected_checkpoint_path: str | None
    selected_checkpoint_hash: str | None
    training_config_hash: str | None
    selected_checkpoint_metric: dict[str, Any] | None
    ranking_eligible: bool | None
    mdp_contract: dict[str, Any]


_DEFAULT_WORKFLOW_CONFIGS: dict[CommandKind, Path] = {
    "discover-suggest": Path("configs/discovery/deep_agents/suggest.yaml"),
    "discover-plan-candidates": Path("configs/discovery/deep_agents/plan_candidates.yaml"),
    "discover-implement-candidate": Path(
        "configs/discovery/deep_agents/implement_candidate.yaml"
    ),
    "discover-run": Path("configs/discovery/deep_agents/discovery_loop.yaml"),
    "discover-analyze": Path("configs/discovery/deep_agents/analyze.yaml"),
    "discover-promote": Path("configs/discovery/deep_agents/promote.yaml"),
}
_PROMOTION_READY_STATUSES = {"needs_human_review"}
_PROMOTION_BLOCKED_STATUSES = {"blocked"}
SMOKE_TS1_WORKFLOWS: frozenset[BlueprintWorkflow] = frozenset({"smoke", "ts1_step_through"})
FULL_CONSOLE_WORKFLOWS: frozenset[BlueprintWorkflow] = frozenset(
    {
        "smoke",
        "ts1_step_through",
        "ts1_trainable_checkpoint",
        "one_click_runner",
        "ts2_stress",
        "promotion_review",
    }
)


@dataclass(frozen=True)
class CheckFinding:
    """Structured resolver finding suitable for UI display or runner enforcement."""

    severity: FindingSeverity
    code: str
    message: str
    path: str | None = None
    artifact_kind: str | None = None
    expected: Any | None = None
    actual: Any | None = None


@dataclass(frozen=True)
class ArtifactEvidence:
    """One validated, hash-addressed artifact observed by the resolver."""

    kind: str
    path: str
    sha256: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InputCheck:
    """Prerequisite check derived from persisted artifacts, not UI audit status."""

    check_id: InputCheckId
    label: str
    status: CheckStatus
    findings: tuple[CheckFinding, ...] = ()
    evidence: tuple[ArtifactEvidence, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "passed"


@dataclass(frozen=True)
class OutputCheck:
    """Typed expected-output validator result for one command artifact."""

    check_id: OutputCheckId
    command_kind: CommandKind
    label: str
    status: CheckStatus
    findings: tuple[CheckFinding, ...] = ()
    evidence: tuple[ArtifactEvidence, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "passed"


@dataclass(frozen=True)
class StepContext:
    """Deterministic resolver inputs for one run or prospective launch card."""

    run_dir: Path | None = None
    artifact_root: Path | None = None
    discovery_config_path: Path | None = None
    output_root: Path | None = None
    candidate_node_id: str | None = None
    candidate_id: str | None = None
    expected_gate: str | None = None
    score_path: Path | None = None
    candidate_record_path: Path | None = None
    review_path: Path | None = None
    task_packet_path: Path | None = None
    workflow_config_paths: Mapping[CommandKind, Path] = field(default_factory=dict)
    idea_selection_event: IdeaSelectionEvent | None = None
    env: Mapping[str, str] | None = None
    executable_resolver: Callable[[str], str | None] = shutil.which

    def __post_init__(self) -> None:
        for field_name in (
            "run_dir",
            "artifact_root",
            "discovery_config_path",
            "output_root",
            "score_path",
            "candidate_record_path",
            "review_path",
            "task_packet_path",
        ):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, Path):
                object.__setattr__(self, field_name, Path(value))
        object.__setattr__(
            self,
            "workflow_config_paths",
            {key: Path(value) for key, value in self.workflow_config_paths.items()},
        )

    @property
    def effective_root(self) -> Path | None:
        """Return the root where command outputs should be inspected."""
        return self.output_root or self.run_dir

    @property
    def environment(self) -> Mapping[str, str]:
        """Return deterministic environment inputs for local preflight checks."""
        return self.env if self.env is not None else os.environ


@dataclass(frozen=True)
class StepBlueprint:
    """One launch or resolver card in the Discovery Loop Console graph."""

    step_id: str
    workflow: BlueprintWorkflow
    title: str
    command_kind: CommandKind
    description: str
    input_checks: tuple[InputCheckId, ...] = ()
    output_checks: tuple[OutputCheckId, ...] = ()
    expected_gate: str | None = None
    candidate_node_id_required: bool = False
    explicit_idea_selection_required: bool = False

    @property
    def command_meta(self) -> CommandMeta:
        return command_meta_for(self.command_kind)


@dataclass(frozen=True)
class PreflightCheck:
    """Deterministic local prerequisite check for agent-runtime cards."""

    check_id: PreflightCheckId
    label: str
    status: CheckStatus
    findings: tuple[CheckFinding, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "passed"


@dataclass(frozen=True)
class StepReadiness:
    """Resolved launch readiness and existing-output state for a blueprint."""

    blueprint: StepBlueprint
    launch_ready: bool
    step_complete: bool
    input_checks: tuple[InputCheck, ...] = ()
    output_checks: tuple[OutputCheck, ...] = ()
    preflight_checks: tuple[PreflightCheck, ...] = ()
    findings: tuple[CheckFinding, ...] = ()


@dataclass(frozen=True)
class PromotionSelectionResolution:
    """Resolver-backed promotion selection result.

    This is the UI-side source for ``discover-promote candidate_node_id``.
    It never emits the CLI's ``auto`` literal and does not rely on captured
    stdout from ``discover-select-candidate``.
    """

    status: CheckStatus
    selected_candidate_node_id: str | None
    findings: tuple[CheckFinding, ...]
    eligibility: PromotionEligibilitySelection | None = None
    candidate_findings: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class ConsoleStepLaunchSpec:
    """Resolved UI launch preview and runner context for one console card."""

    blueprint: StepBlueprint
    context: StepContext
    readiness: StepReadiness
    preview: LaunchPreview
    selection_events: tuple[Mapping[str, Any], ...] = ()


DISCOVERY_CONSOLE_BLUEPRINTS: tuple[StepBlueprint, ...] = (
    StepBlueprint(
        step_id="smoke-review-builtin",
        workflow="smoke",
        title="Smoke Review Built-In Candidate",
        command_kind="discover-review",
        description="Review the built-in smoke candidate before the cheap baseline gate.",
        input_checks=("discovery_config",),
        output_checks=("review_record",),
    ),
    StepBlueprint(
        step_id="smoke-evaluate-baseline-gate",
        workflow="smoke",
        title="Smoke Evaluate Baseline Gate",
        command_kind="discover-evaluate",
        description="Run the baseline_smoke single gate for wiring diagnostics.",
        input_checks=("discovery_config", "baseline_smoke_review"),
        output_checks=("discovery_score", "candidate_record", "resolved_config"),
        expected_gate="baseline_smoke",
    ),
    StepBlueprint(
        step_id="ts1-baseline-pack",
        workflow="ts1_step_through",
        title="TS1 Baseline Evidence",
        command_kind="discover-baseline",
        description="Create ranking-eligible TS1 baseline evidence for planning.",
        input_checks=("discovery_config",),
        output_checks=("baseline_evidence_pack", "baseline_score", "baseline_resolved_configs"),
        expected_gate="ts1_search_ranking",
    ),
    StepBlueprint(
        step_id="ts1-suggest-ideas",
        workflow="ts1_step_through",
        title="Suggest Candidate Ideas",
        command_kind="discover-suggest",
        description="Use Deep Agents to write seed-redacted IdeaRecord artifacts.",
        input_checks=("discovery_config", "ts1_baseline_pack"),
        output_checks=("idea_index", "agent_trace"),
    ),
    StepBlueprint(
        step_id="ts1-plan-candidates",
        workflow="ts1_step_through",
        title="Plan Candidate Task Packets",
        command_kind="discover-plan-candidates",
        description="Plan non-interactive task packets from explicit idea selections.",
        input_checks=(
            "discovery_config",
            "ts1_baseline_pack",
            "idea_catalog",
            "explicit_idea_selection",
        ),
        output_checks=("selector_decision", "context_pack", "task_packet", "agent_trace"),
        explicit_idea_selection_required=True,
    ),
    StepBlueprint(
        step_id="ts1-implement-candidate",
        workflow="ts1_step_through",
        title="Implement Candidate",
        command_kind="discover-implement-candidate",
        description="Prepare candidate-harness implementation and evaluator handoff.",
        input_checks=("discovery_config", "task_packet"),
        output_checks=(
            "candidate_workspace_summary",
            "implementation_handoff",
            "review_record",
            "discovery_score",
            "agent_trace",
        ),
    ),
    StepBlueprint(
        step_id="ts1-trainable-checkpoint",
        workflow="ts1_trainable_checkpoint",
        title="Run TS1 Trainable Checkpoint",
        command_kind="discover-trainable-checkpoint",
        description=(
            "Train and evaluate a checkpoint-backed TS1 candidate, then write "
            "candidate evidence for the next planning turn."
        ),
        input_checks=("discovery_config",),
        output_checks=(
            "trainable_checkpoint_workflow",
            "checkpoint_candidate",
            "discovery_score",
            "candidate_record",
            "candidate_store",
            "candidate_evidence_pack",
            "experiment_tree",
        ),
        expected_gate="ts1_search_ranking",
    ),
    StepBlueprint(
        step_id="ts1-one-click-runner",
        workflow="one_click_runner",
        title="Run TS1 Discovery Loop",
        command_kind="discover-run",
        description="Run or resume the artifact-backed TS1 discovery controller.",
        input_checks=("discovery_config",),
        output_checks=(
            "candidate_store",
            "journal",
            "experiment_tree",
            "run_summary",
            "throughput_summary",
        ),
        expected_gate="ts1_search_ranking",
    ),
    StepBlueprint(
        step_id="ts1-analyze",
        workflow="ts1_step_through",
        title="Analyze Evaluated Candidates",
        command_kind="discover-analyze",
        description="Write bounded analysis evidence, reports, and solution memory.",
        input_checks=("candidate_store", "ts1_candidate_score"),
        output_checks=(
            "analysis_summary",
            "analysis_reports",
            "analysis_evidence_pack",
            "solution_database",
            "agent_trace",
        ),
    ),
    StepBlueprint(
        step_id="ts2-stress-evaluate",
        workflow="ts2_stress",
        title="Run Explicit TS2 Stress Gate",
        command_kind="discover-evaluate",
        description="Run the explicit ts2_scaled_stress gate for finalist stress evidence.",
        input_checks=("candidate_store", "ts1_candidate_score"),
        output_checks=("discovery_score", "candidate_record", "resolved_config"),
        expected_gate="ts2_scaled_stress",
        candidate_node_id_required=True,
    ),
    StepBlueprint(
        step_id="promotion-held-out-run",
        workflow="promotion_review",
        title="Run Held-Out Promotion Gate",
        command_kind="discover-run",
        description="Run a held-out promotion split for one finalist candidate.",
        input_checks=("discovery_config", "candidate_store", "ts1_candidate_score"),
        output_checks=(
            "candidate_store",
            "journal",
            "experiment_tree",
            "run_summary",
            "throughput_summary",
        ),
        expected_gate="held_out_promotion",
        candidate_node_id_required=True,
    ),
    StepBlueprint(
        step_id="promotion-analyze",
        workflow="promotion_review",
        title="Refresh Promotion Analysis",
        command_kind="discover-analyze",
        description="Refresh analysis and solution memory after promotion evidence.",
        input_checks=("promotion_evidence",),
        output_checks=(
            "analysis_summary",
            "analysis_reports",
            "analysis_evidence_pack",
            "solution_database",
            "agent_trace",
        ),
    ),
    StepBlueprint(
        step_id="promotion-select-candidate",
        workflow="promotion_review",
        title="Resolve Promotion Candidate",
        command_kind="discover-select-candidate",
        description="Select the single promotion-reviewed candidate from typed artifacts.",
        input_checks=("analysis_ready",),
        output_checks=("resolver_selection_event",),
    ),
    StepBlueprint(
        step_id="promotion-build-package",
        workflow="promotion_review",
        title="Build Promotion Review Package",
        command_kind="discover-promote",
        description="Build a human-review package for the resolver-selected candidate.",
        input_checks=("promotion_candidate_selection",),
        output_checks=("champion_review", "champion_pr", "agent_trace"),
        candidate_node_id_required=True,
    ),
    StepBlueprint(
        step_id="promotion-human-decision",
        workflow="promotion_review",
        title="Record Human Decision",
        command_kind="discover-human-decision",
        description="Record explicit human accept/reject provenance after review.",
        input_checks=("champion_review_ready",),
        output_checks=("human_decision_record", "solution_database"),
        candidate_node_id_required=True,
    ),
)


def blueprint_by_id(step_id: str) -> StepBlueprint:
    """Return a blueprint by id."""
    for blueprint in DISCOVERY_CONSOLE_BLUEPRINTS:
        if blueprint.step_id == step_id:
            return blueprint
    raise KeyError(f"unknown discovery console step: {step_id}")


def smoke_and_ts1_console_blueprints() -> tuple[StepBlueprint, ...]:
    """Return the smoke and TS1 step-through cards."""
    return tuple(
        blueprint
        for blueprint in DISCOVERY_CONSOLE_BLUEPRINTS
        if blueprint.workflow in SMOKE_TS1_WORKFLOWS
    )


def full_console_blueprints() -> tuple[StepBlueprint, ...]:
    """Return all discovery console cards."""
    return tuple(
        blueprint
        for blueprint in DISCOVERY_CONSOLE_BLUEPRINTS
        if blueprint.workflow in FULL_CONSOLE_WORKFLOWS
    )


def build_smoke_and_ts1_step_launch_spec(
    blueprint: str | StepBlueprint,
    context: StepContext,
    *,
    selected_idea_ids: Sequence[str] = (),
    task_packet: str | Path | None = None,
    actor: str = "local_user_or_service_identity",
) -> ConsoleStepLaunchSpec:
    """Build the preview/readiness bundle used by the Dash console.

    The function renders documented non-interactive CLI previews only. It does
    not launch a subprocess; the Dash callback passes the returned preview and
    readiness to ``StepRunner`` after explicit approval.
    """
    step = blueprint_by_id(blueprint) if isinstance(blueprint, str) else blueprint
    if step.workflow not in SMOKE_TS1_WORKFLOWS:
        raise ValueError(f"{step.step_id} is outside smoke/TS1 console scope")

    base_context, selection_payloads = _base_context_with_controls(
        step,
        context,
        selected_idea_ids=selected_idea_ids,
        task_packet=task_packet,
        actor=actor,
    )
    readiness = resolve_step_readiness(step, base_context)
    preview = _smoke_ts1_step_preview(step, base_context, task_packet=task_packet)
    return ConsoleStepLaunchSpec(
        blueprint=step,
        context=base_context,
        readiness=readiness,
        preview=preview,
        selection_events=selection_payloads,
    )


def build_discovery_console_step_launch_spec(
    blueprint: str | StepBlueprint,
    context: StepContext,
    *,
    selected_idea_ids: Sequence[str] = (),
    task_packet: str | Path | None = None,
    candidate_node_id: str | None = None,
    training_experiment: str | Path | None = None,
    runner_gate: str | None = None,
    runner_single_gate: bool = False,
    runner_resume: bool | None = None,
    runner_max_candidates: int | None = None,
    runner_max_workers: int | None = None,
    human_decision: Literal["accepted", "rejected"] | None = None,
    human_reviewer: str = "",
    human_rationale: str = "",
    human_accepted_confirmed: bool = False,
    actor: str = "local_user_or_service_identity",
) -> ConsoleStepLaunchSpec:
    """Build a preview/readiness bundle for all discovery console cards."""
    step = blueprint_by_id(blueprint) if isinstance(blueprint, str) else blueprint
    if step.workflow not in FULL_CONSOLE_WORKFLOWS:
        raise ValueError(f"{step.step_id} is outside discovery console scope")

    base_context, selection_payloads = _base_context_with_controls(
        step,
        context,
        selected_idea_ids=selected_idea_ids,
        task_packet=task_packet,
        actor=actor,
    )
    base_context = _promotion_context_with_controls(
        step,
        base_context,
        candidate_node_id=candidate_node_id,
    )
    promotion_payloads = _promotion_selection_events(
        step,
        base_context,
        decision=human_decision,
        reviewer=human_reviewer,
        rationale=human_rationale,
        accepted_confirmed=human_accepted_confirmed,
        actor=actor,
    )
    readiness = resolve_step_readiness(step, base_context)
    preview = _discovery_console_step_preview(
        step,
        base_context,
        task_packet=task_packet,
        training_experiment=training_experiment,
        runner_gate=runner_gate,
        runner_single_gate=runner_single_gate,
        runner_resume=runner_resume,
        runner_max_candidates=runner_max_candidates,
        runner_max_workers=runner_max_workers,
        human_decision=human_decision,
        human_reviewer=human_reviewer,
        human_rationale=human_rationale,
        human_accepted_confirmed=human_accepted_confirmed,
    )
    return ConsoleStepLaunchSpec(
        blueprint=step,
        context=base_context,
        readiness=readiness,
        preview=preview,
        selection_events=(*selection_payloads, *promotion_payloads),
    )


def _base_context_with_controls(
    step: StepBlueprint,
    context: StepContext,
    *,
    selected_idea_ids: Sequence[str],
    task_packet: str | Path | None,
    actor: str,
) -> tuple[StepContext, tuple[Mapping[str, Any], ...]]:
    idea_event = context.idea_selection_event
    selection_payloads: list[Mapping[str, Any]] = []
    cleaned_idea_ids = tuple(
        str(value).strip() for value in selected_idea_ids if str(value).strip()
    )
    if step.explicit_idea_selection_required and idea_event is None:
        idea_event = build_idea_selection_event(
            run_dir=context.run_dir or "",
            selected_idea_ids=cleaned_idea_ids,
            actor=actor,
            source_artifact_ids=(
                (
                    (context.run_dir / "ideas" / "index.jsonl").as_posix()
                    if context.run_dir is not None
                    else "ideas/index.jsonl"
                ),
            ),
        )
        selection_payloads.append(idea_event.audit_payload())

    task_packet_path = context.task_packet_path
    if step.step_id == "ts1-implement-candidate" and task_packet is not None:
        task_packet_path = Path(task_packet)

    next_context = StepContext(
        run_dir=context.run_dir,
        artifact_root=context.artifact_root,
        discovery_config_path=context.discovery_config_path,
        output_root=context.output_root,
        candidate_node_id=context.candidate_node_id,
        candidate_id=context.candidate_id,
        expected_gate=context.expected_gate,
        score_path=context.score_path,
        candidate_record_path=context.candidate_record_path,
        review_path=context.review_path,
        task_packet_path=task_packet_path,
        workflow_config_paths=context.workflow_config_paths,
        idea_selection_event=idea_event,
        env=context.env,
        executable_resolver=context.executable_resolver,
    )
    return next_context, tuple(selection_payloads)


def _promotion_context_with_controls(
    step: StepBlueprint,
    context: StepContext,
    *,
    candidate_node_id: str | None,
) -> StepContext:
    selected_candidate = (candidate_node_id or context.candidate_node_id or "").strip() or None
    if step.step_id in {
        "promotion-select-candidate",
        "promotion-build-package",
        "promotion-human-decision",
    }:
        selected_candidate = promotion_candidate_node_id_for_preview(context)
    return StepContext(
        run_dir=context.run_dir,
        artifact_root=context.artifact_root,
        discovery_config_path=context.discovery_config_path,
        output_root=context.output_root,
        candidate_node_id=selected_candidate,
        candidate_id=context.candidate_id,
        expected_gate=context.expected_gate,
        score_path=context.score_path,
        candidate_record_path=context.candidate_record_path,
        review_path=context.review_path,
        task_packet_path=context.task_packet_path,
        workflow_config_paths=context.workflow_config_paths,
        idea_selection_event=context.idea_selection_event,
        env=context.env,
        executable_resolver=context.executable_resolver,
    )


def _promotion_selection_events(
    step: StepBlueprint,
    context: StepContext,
    *,
    decision: Literal["accepted", "rejected"] | None,
    reviewer: str,
    rationale: str,
    accepted_confirmed: bool,
    actor: str,
) -> tuple[Mapping[str, Any], ...]:
    events: list[Mapping[str, Any]] = []
    if step.step_id in {"promotion-select-candidate", "promotion-build-package"}:
        selection = resolve_promotion_candidate_selection(context)
        if selection.status == "passed" and selection.selected_candidate_node_id is not None:
            events.append(_promotion_selection_event(selection, context, actor=actor))
    if step.step_id == "promotion-human-decision" and decision is not None:
        candidate = context.candidate_node_id or ""
        events.append(
            {
                "schema_version": 1,
                "event_kind": "ui_human_decision_confirmation",
                "selected_ids": [candidate] if candidate else [],
                "actor": actor,
                "created_at": _utc_now(),
                "interactive": False,
                "decision": decision,
                "reviewer": reviewer,
                "rationale": rationale,
                "accepted_confirmed": accepted_confirmed,
                "permission_state": "explicit_human_decision",
            }
        )
    return tuple(events)


def _smoke_ts1_step_preview(
    step: StepBlueprint,
    context: StepContext,
    *,
    task_packet: str | Path | None,
) -> LaunchPreview:
    config_path = context.discovery_config_path
    run_dir = context.run_dir
    if config_path is None or run_dir is None:
        return _missing_launch_preview(step, "Discovery config and run directory are required.")

    workflow_config = _workflow_config_path(context, step.command_kind)
    if step.step_id == "smoke-review-builtin":
        return build_discover_review_preview(
            config_path,
            candidate="builtin:no_order",
            task_packet_id="legacy_direct_evaluate",
            output=run_dir,
        )
    if step.step_id == "smoke-evaluate-baseline-gate":
        return build_discover_evaluate_preview(
            config_path,
            candidate="builtin:no_order",
            gate="baseline_smoke",
            single_gate=True,
            output=run_dir / "evaluations" / "builtin_no_order",
        )
    if step.step_id == "ts1-baseline-pack":
        return build_discover_baseline_preview(
            config_path,
            output=run_dir,
            gate="ts1_search_ranking",
        )
    if step.step_id == "ts1-suggest-ideas":
        return build_discover_suggest_preview(
            config_path,
            output=run_dir,
            baseline_pack=run_dir / "baseline" / "baseline_evidence_pack.json",
            agent_workflow_config=workflow_config,
        )
    if step.step_id == "ts1-plan-candidates":
        if context.idea_selection_event is None:
            return build_discover_plan_candidates_preview_from_selection(
                config_path,
                selection_event=build_idea_selection_event(
                    run_dir=run_dir,
                    selected_idea_ids=(),
                    source_artifact_ids=(str(run_dir / "ideas" / "index.jsonl"),),
                ),
                baseline_pack=run_dir / "baseline" / "baseline_evidence_pack.json",
                agent_workflow_config=workflow_config,
            )
        return build_discover_plan_candidates_preview_from_selection(
            config_path,
            selection_event=context.idea_selection_event,
            baseline_pack=run_dir / "baseline" / "baseline_evidence_pack.json",
            agent_workflow_config=workflow_config,
        )
    if step.step_id == "ts1-implement-candidate":
        selected_packet = task_packet or context.task_packet_path or ""
        return build_discover_implement_candidate_preview(
            config_path,
            run_dir=run_dir,
            task_packet=selected_packet,
            gate="ts1_search_ranking",
            single_gate=True,
            agent_workflow_config=workflow_config,
        )
    if step.step_id == "ts1-analyze":
        return build_discover_analyze_preview(
            run_dir,
            all_evaluated=True,
            agent_workflow_config=workflow_config,
        )
    return _missing_launch_preview(step, f"{step.step_id} is not launchable in smoke/TS1 scope.")


def _discovery_console_step_preview(
    step: StepBlueprint,
    context: StepContext,
    *,
    task_packet: str | Path | None,
    training_experiment: str | Path | None,
    runner_gate: str | None,
    runner_single_gate: bool,
    runner_resume: bool | None,
    runner_max_candidates: int | None,
    runner_max_workers: int | None,
    human_decision: Literal["accepted", "rejected"] | None,
    human_reviewer: str,
    human_rationale: str,
    human_accepted_confirmed: bool,
) -> LaunchPreview:
    if step.workflow in SMOKE_TS1_WORKFLOWS:
        return _smoke_ts1_step_preview(step, context, task_packet=task_packet)
    config_path = context.discovery_config_path
    run_dir = context.run_dir
    if run_dir is None:
        return _missing_launch_preview(step, "Discovery run directory is required.")
    workflow_config = _workflow_config_path(context, step.command_kind)
    if step.step_id == "ts1-trainable-checkpoint":
        if config_path is None:
            return _missing_launch_preview(step, "Discovery config is required.")
        return build_discover_trainable_checkpoint_preview(
            config_path,
            run_dir=run_dir,
            training_experiment=training_experiment,
            stage="ts1_ranking_training",
        )
    if step.step_id == "ts1-one-click-runner":
        if config_path is None:
            return _missing_launch_preview(step, "Discovery config is required.")
        return build_discover_run_preview(
            config_path,
            output=run_dir,
            max_candidates=runner_max_candidates,
            max_workers=runner_max_workers,
            gate=runner_gate,
            single_gate=runner_single_gate,
            resume=runner_resume,
        )
    if step.step_id == "ts2-stress-evaluate":
        if config_path is None:
            return _missing_launch_preview(step, "Discovery config is required.")
        candidate_ref = _candidate_ref_for_context(context)
        if candidate_ref is None:
            return _missing_launch_preview(
                step,
                "TS2 stress evaluation requires a candidate_ref from candidate_store.json.",
            )
        return build_discover_evaluate_preview(
            config_path,
            candidate=candidate_ref,
            gate="ts2_scaled_stress",
            single_gate=True,
            output=run_dir / "evaluations" / f"{context.candidate_node_id}_ts2_scaled_stress",
        )
    if step.step_id == "promotion-held-out-run":
        if config_path is None:
            return _missing_launch_preview(step, "Discovery config is required.")
        return build_discover_run_preview(
            config_path,
            output=run_dir,
            max_candidates=runner_max_candidates,
            max_workers=runner_max_workers,
            gate="held_out_promotion",
            single_gate=True,
            resume=runner_resume,
            promotion_redaction=True,
        )
    if step.step_id == "promotion-analyze":
        return build_discover_analyze_preview(
            run_dir,
            all_evaluated=True,
            agent_workflow_config=workflow_config,
        )
    if step.step_id == "promotion-select-candidate":
        return build_discover_select_candidate_preview(run_dir)
    if step.step_id == "promotion-build-package":
        candidate = context.candidate_node_id or promotion_candidate_node_id_for_preview(context)
        if not candidate:
            return _missing_launch_preview(
                step,
                "Promotion package requires a resolver-selected candidate_node_id.",
            )
        return build_discover_promote_preview(
            run_dir,
            candidate_node_id=candidate,
            agent_workflow_config=workflow_config,
            allow_blocked=True,
        )
    if step.step_id == "promotion-human-decision":
        candidate = context.candidate_node_id or promotion_candidate_node_id_for_preview(context)
        if not candidate:
            return _missing_launch_preview(
                step,
                "Human decision requires a resolver-selected candidate_node_id.",
            )
        if human_decision is None:
            return _missing_launch_preview(step, "Human decision must be accepted or rejected.")
        if human_decision == "accepted" and not human_accepted_confirmed:
            return _missing_launch_preview(
                step,
                "Accepted human decisions require explicit reviewer confirmation.",
            )
        return build_discover_human_decision_preview(
            run_dir,
            candidate_node_id=candidate,
            decision=human_decision,
            reviewer=human_reviewer,
            rationale=human_rationale,
        )
    return _missing_launch_preview(step, f"{step.step_id} is not launchable in console scope.")


def _missing_launch_preview(step: StepBlueprint, message: str) -> LaunchPreview:
    meta = step.command_meta
    return LaunchPreview(
        command_kind=step.command_kind,
        label=step.title,
        command_preview=("inventory-lab", step.command_kind),
        replay_command=(),
        command_meta=meta,
        launch_kind=meta.launch_kind,
        persistent_output_required=meta.persistent_output_required,
        dry_run_status="failed",
        output_root=None,
        expected_outputs=meta.output_checks,
        issues=(
            LaunchPreviewIssue(
                "error",
                message,
                field="discovery_console_context",
            ),
        ),
    )


def resolve_step_readiness(
    blueprint: str | StepBlueprint,
    context: StepContext,
) -> StepReadiness:
    """Resolve one blueprint using only artifacts and deterministic local checks."""
    step = blueprint_by_id(blueprint) if isinstance(blueprint, str) else blueprint
    expected_gate = step.expected_gate or context.expected_gate
    step_context = _context_with_expected_gate(context, expected_gate)
    input_checks = tuple(
        resolve_input_check(check_id, step_context) for check_id in step.input_checks
    )
    output_checks = tuple(
        validate_output_check(check_id, step_context, command_kind=step.command_kind)
        for check_id in step.output_checks
    )
    preflight_checks = tuple(resolve_preflight_checks(step, step_context))
    findings = _step_findings(
        step,
        input_checks=input_checks,
        output_checks=output_checks,
        preflight_checks=preflight_checks,
        context=step_context,
    )
    launch_ready = (
        not any(_is_blocking(check) for check in (*input_checks, *preflight_checks))
        and not (step.candidate_node_id_required and not context.candidate_node_id)
        and not (step.explicit_idea_selection_required and context.idea_selection_event is None)
    )
    step_complete = bool(output_checks) and all(check.passed for check in output_checks)
    return StepReadiness(
        blueprint=step,
        launch_ready=launch_ready,
        step_complete=step_complete,
        input_checks=input_checks,
        output_checks=output_checks,
        preflight_checks=preflight_checks,
        findings=tuple(findings),
    )


def resolve_all_step_readiness(context: StepContext) -> tuple[StepReadiness, ...]:
    """Resolve all console blueprints for one context."""
    return tuple(
        resolve_step_readiness(blueprint, context) for blueprint in DISCOVERY_CONSOLE_BLUEPRINTS
    )


def resolve_input_check(check_id: InputCheckId, context: StepContext) -> InputCheck:
    """Resolve one prerequisite check from artifact validators."""
    if check_id == "discovery_config":
        return _input_discovery_config(context)
    if check_id == "baseline_smoke_review":
        return _input_from_output(
            check_id,
            "Accepted smoke review",
            validate_output_check("review_record", context, command_kind="discover-review"),
        )
    if check_id == "baseline_smoke_score":
        return _input_from_output(
            check_id,
            "Passed baseline smoke score",
            validate_output_check(
                "discovery_score",
                _context_with_expected_gate(context, "baseline_smoke"),
                command_kind="discover-evaluate",
            ),
        )
    if check_id == "ts1_baseline_pack":
        return _input_from_output(
            check_id,
            "Ranking-eligible TS1 baseline pack",
            validate_output_check(
                "baseline_evidence_pack",
                _context_with_expected_gate(context, "ts1_search_ranking"),
                command_kind="discover-baseline",
            ),
        )
    if check_id == "idea_catalog":
        return _input_from_output(
            check_id,
            "Active idea catalog",
            validate_output_check("idea_index", context, command_kind="discover-suggest"),
        )
    if check_id == "explicit_idea_selection":
        return _input_explicit_idea_selection(context)
    if check_id == "selector_decision":
        return _input_from_output(
            check_id,
            "Selector decision",
            validate_output_check(
                "selector_decision", context, command_kind="discover-plan-candidates"
            ),
        )
    if check_id == "task_packet":
        return _input_from_output(
            check_id,
            "Coding task packet",
            validate_output_check("task_packet", context, command_kind="discover-plan-candidates"),
        )
    if check_id == "candidate_store":
        return _input_from_output(
            check_id,
            "Candidate store",
            validate_output_check("candidate_store", context, command_kind="discover-run"),
        )
    if check_id == "ts1_candidate_score":
        return _input_from_output(
            check_id,
            "Passed TS1 candidate score",
            validate_output_check(
                "discovery_score",
                _context_with_expected_gate(context, context.expected_gate or "ts1_search_ranking"),
                command_kind="discover-evaluate",
            ),
        )
    if check_id == "ts2_stress_score":
        return _input_from_output(
            check_id,
            "Passed TS2 stress score",
            validate_output_check(
                "discovery_score",
                _context_with_expected_gate(context, "ts2_scaled_stress"),
                command_kind="discover-evaluate",
            ),
        )
    if check_id == "promotion_evidence":
        return _input_promotion_evidence(context)
    if check_id == "analysis_ready":
        return _input_analysis_ready(context)
    if check_id == "promotion_candidate_selection":
        return _input_promotion_candidate_selection(context)
    if check_id == "champion_review_ready":
        return _input_champion_review_ready(context)
    raise AssertionError(f"unhandled input check {check_id}")


def validate_output_check(
    check_id: OutputCheckId,
    context: StepContext,
    *,
    command_kind: CommandKind,
) -> OutputCheck:
    """Run a typed expected-output validator by identifier."""
    validator = _OUTPUT_VALIDATORS.get(check_id)
    if validator is None:
        finding = _finding("error", "output_check_unknown", f"No validator for {check_id!r}")
        return _output(check_id, command_kind, _label_for_output_check(check_id), [finding])
    return validator(context, command_kind)


def validate_command_outputs(
    command_kind: CommandKind,
    context: StepContext,
) -> tuple[OutputCheck, ...]:
    """Validate the output checks declared in launch command metadata."""
    meta = command_meta_for(command_kind)
    return tuple(
        validate_output_check(check_id, context, command_kind=command_kind)
        for check_id in meta.output_checks
    )


def resolve_preflight_checks(
    blueprint: StepBlueprint,
    context: StepContext,
) -> tuple[PreflightCheck, ...]:
    """Return deterministic agent-runtime preflight checks for a blueprint."""
    meta = blueprint.command_meta
    checks: list[PreflightCheck] = []
    workflow_config = _workflow_config_path(context, meta.command_kind)
    if meta.requires_deep_agents:
        checks.append(_preflight_agent_workflow_config(meta, workflow_config))
        checks.append(_preflight_deep_agents_runtime(meta))
    if meta.requires_langgraph_config:
        checks.append(_preflight_langgraph_config(meta))
    if meta.requires_agent_protocol_server:
        checks.append(_preflight_agent_protocol_server(meta))
    if meta.requires_agent_model_credentials:
        checks.append(_preflight_required_credentials(meta, context, workflow_config))
        checks.append(_preflight_agent_model_credentials(meta, context))
    if "agent_trace" in meta.output_checks:
        checks.append(_preflight_agent_trace_contract(meta, workflow_config))
    if "candidate_workspace_summary" in meta.output_checks or meta.requires_candidate_harness:
        checks.append(_preflight_candidate_workspace_summary_contract(meta))
    if meta.command_kind in {"discover-promote", "discover-human-decision"}:
        checks.append(_preflight_required_review_artifacts(meta, context))
    return tuple(checks)


def resolve_promotion_candidate_selection(context: StepContext) -> PromotionSelectionResolution:
    """Select one promotion-reviewed candidate from artifacts without stdout."""
    if context.run_dir is None:
        return PromotionSelectionResolution(
            status="failed",
            selected_candidate_node_id=None,
            findings=(
                _finding(
                    "error",
                    "run_dir_missing",
                    "promotion candidate selection requires a discovery run directory",
                ),
            ),
        )
    try:
        selection = select_promotion_review_candidate(context.run_dir)
    except PromotionEligibilitySelectionError as exc:
        candidates = tuple(candidate.model_dump(mode="json") for candidate in exc.candidates)
        return PromotionSelectionResolution(
            status="failed",
            selected_candidate_node_id=None,
            findings=(
                _finding(
                    "error",
                    "promotion_selection_blocked",
                    str(exc),
                    path=str(context.run_dir / "candidate_store.json"),
                ),
            ),
            candidate_findings=candidates,
        )
    except Exception as exc:
        return PromotionSelectionResolution(
            status="failed",
            selected_candidate_node_id=None,
            findings=(
                _finding(
                    "error",
                    "promotion_selection_invalid",
                    f"promotion candidate resolver failed: {exc}",
                    path=str(context.run_dir),
                ),
            ),
        )
    selected = selection.selected_candidate_id
    findings: list[CheckFinding] = []
    if selected == "auto":
        findings.append(
            _finding(
                "error",
                "promotion_selection_auto_forbidden",
                "resolver selected forbidden candidate_node_id 'auto'",
            )
        )
    status: CheckStatus = "failed" if findings else "passed"
    return PromotionSelectionResolution(
        status=status,
        selected_candidate_node_id=None if findings else selected,
        findings=tuple(findings),
        eligibility=selection,
    )


def promotion_candidate_node_id_for_preview(context: StepContext) -> str | None:
    """Return the resolver-selected candidate id for a promote preview."""
    selection = resolve_promotion_candidate_selection(context)
    return selection.selected_candidate_node_id if selection.status == "passed" else None


def _promotion_selection_event(
    selection: PromotionSelectionResolution,
    context: StepContext,
    *,
    actor: str,
) -> Mapping[str, Any]:
    selected = selection.selected_candidate_node_id or ""
    refs: list[dict[str, Any]] = []
    if selection.eligibility is not None:
        for artifact in selection.eligibility.selected_candidate_artifacts:
            refs.append(
                {
                    "kind": artifact.kind,
                    "path": artifact.path,
                    "sha256": artifact.hash,
                    "record_ids": list(artifact.record_ids),
                    "node_ids": list(artifact.node_ids),
                }
            )
    if not refs and context.run_dir is not None:
        for path in (
            context.run_dir / "candidate_store.json",
            context.run_dir / "solution_database.jsonl",
        ):
            if path.exists():
                refs.append(_source_artifact_ref(path, kind=path.name))
    return {
        "schema_version": 1,
        "event_kind": "ui_promotion_candidate_selection",
        "selected_ids": [selected] if selected else [],
        "source_artifact_refs": refs,
        "actor": actor,
        "created_at": _utc_now(),
        "interactive": False,
        "rationale": "Resolver-backed promotion-reviewed candidate selection.",
        "candidate_findings": list(selection.candidate_findings),
    }


def _candidate_ref_for_context(context: StepContext) -> str | None:
    candidate = (context.candidate_node_id or context.candidate_id or "").strip()
    if candidate.startswith("builtin:"):
        return candidate
    if not candidate or context.run_dir is None:
        return None
    node = _candidate_store_node_by_id(context.run_dir, candidate)
    if node is None:
        return None
    direct = _first_string(
        node,
        (
            "candidate_ref",
            "candidate_path",
            "candidate",
            "source_path",
            "candidate_source",
            "implementation_path",
        ),
    )
    if direct:
        return _run_relative_candidate_ref(context.run_dir, direct)
    artifact_paths = node.get("artifact_paths")
    if isinstance(artifact_paths, Mapping):
        nested = _first_string(
            artifact_paths,
            (
                "candidate_ref",
                "candidate_path",
                "candidate",
                "source_path",
                "implementation_path",
            ),
        )
        if nested:
            return _run_relative_candidate_ref(context.run_dir, nested)
    return None


def _candidate_store_node_by_id(run_dir: Path, candidate_node_id: str) -> Mapping[str, Any] | None:
    path = run_dir / "candidate_store.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    nodes = raw.get("nodes") if isinstance(raw, Mapping) else raw
    if not isinstance(nodes, list):
        return None
    for node in nodes:
        if isinstance(node, Mapping) and node.get("node_id") == candidate_node_id:
            return node
    return None


def _first_string(payload: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _run_relative_candidate_ref(run_dir: Path, value: str) -> str:
    path = Path(value)
    if path.is_absolute() or value.startswith("builtin:"):
        return value
    candidate = run_dir / path
    return str(candidate) if candidate.exists() else value


def _source_artifact_ref(path: Path, *, kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "path": str(path),
        "sha256": sha256(path.read_bytes()).hexdigest() if path.exists() else None,
    }


def validate_idea_selection_event(
    event: IdeaSelectionEvent,
    context: StepContext,
) -> InputCheck:
    """Validate a non-interactive UI idea-selection event against the live index."""
    findings: list[CheckFinding] = []
    if event.selection_source != "explicit_ui":
        findings.append(
            _finding(
                "error",
                "idea_selection_not_explicit",
                "UI idea selection must use selection_source='explicit_ui'",
                expected="explicit_ui",
                actual=event.selection_source,
            )
        )
    if event.interactive:
        findings.append(
            _finding(
                "error",
                "idea_selection_interactive_forbidden",
                "UI idea selection must be non-interactive",
                actual=True,
            )
        )
    if not event.selected_idea_ids:
        findings.append(
            _finding(
                "error",
                "idea_selection_empty",
                "UI idea selection must include at least one selected idea id",
            )
        )
    if context.run_dir is not None and Path(event.run_dir) != context.run_dir:
        findings.append(
            _finding(
                "error",
                "idea_selection_run_dir_mismatch",
                "idea selection event run_dir does not match the resolver context",
                expected=str(context.run_dir),
                actual=event.run_dir,
            )
        )
    evidence: list[ArtifactEvidence] = []
    if context.run_dir is not None and event.selected_idea_ids:
        try:
            selection = IdeaCatalog(context.run_dir).records_for_ids(
                event.selected_idea_ids,
                max_items=max(1, len(event.selected_idea_ids)),
            )
            evidence.append(
                _artifact_evidence(
                    context.run_dir / "ideas" / "index.jsonl",
                    "idea_index",
                    metadata={
                        "selected_idea_ids": list(event.selected_idea_ids),
                        "budget_report": selection.budget_report,
                    },
                )
            )
        except Exception as exc:
            findings.append(
                _finding(
                    "error",
                    "idea_selection_catalog_invalid",
                    f"selected idea ids are not active hash-valid live-index entries: {exc}",
                    path=str(context.run_dir / "ideas" / "index.jsonl"),
                )
            )
    return InputCheck(
        check_id="explicit_idea_selection",
        label="Explicit non-interactive idea selection",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        evidence=tuple(evidence),
        metadata=event.audit_payload(),
    )


def _input_discovery_config(context: StepContext) -> InputCheck:
    config_path = context.discovery_config_path or _discovery_config_path_from_run(context.run_dir)
    findings: list[CheckFinding] = []
    evidence: list[ArtifactEvidence] = []
    metadata: dict[str, Any] = {}
    if config_path is None:
        findings.append(
            _finding(
                "error",
                "discovery_config_missing",
                "No discovery config path was supplied or found in run artifacts.",
            )
        )
    else:
        preview = validate_discovery_config(config_path)
        metadata["dry_run_status"] = preview.dry_run_status
        metadata["summary"] = preview.summary
        if preview.snapshot_sha256 is not None:
            evidence.append(
                ArtifactEvidence(
                    kind="discovery_config",
                    path=str(config_path),
                    sha256=preview.snapshot_sha256,
                )
            )
        for issue in preview.issues:
            findings.append(
                _finding(
                    "error" if issue.severity == "error" else "warning",
                    "discovery_config_invalid",
                    issue.message,
                    path=issue.path,
                    artifact_kind="discovery_config",
                    actual=issue.field,
                )
            )
        if preview.dry_run_status == "failed" and not preview.issues:
            findings.append(
                _finding(
                    "error",
                    "discovery_config_invalid",
                    "Discovery config validation failed.",
                    path=str(config_path),
                )
            )
    return InputCheck(
        check_id="discovery_config",
        label="Discovery config",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        evidence=tuple(evidence),
        metadata=metadata,
    )


def _input_explicit_idea_selection(context: StepContext) -> InputCheck:
    if context.idea_selection_event is None:
        return InputCheck(
            check_id="explicit_idea_selection",
            label="Explicit non-interactive idea selection",
            status="failed",
            findings=(
                _finding(
                    "error",
                    "idea_selection_missing",
                    "discover-plan-candidates UI previews require explicit selected idea IDs.",
                ),
            ),
        )
    return validate_idea_selection_event(context.idea_selection_event, context)


def _input_promotion_evidence(context: StepContext) -> InputCheck:
    score = validate_output_check(
        "discovery_score",
        _context_with_expected_gate(context, "held_out_promotion"),
        command_kind="discover-evaluate",
    )
    tree = validate_output_check("experiment_tree", context, command_kind="discover-run")
    checks = (score, tree)
    findings = [finding for check in checks for finding in check.findings]
    evidence = [evidence for check in checks for evidence in check.evidence]
    return InputCheck(
        check_id="promotion_evidence",
        label="Held-out promotion evidence",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        evidence=tuple(evidence),
    )


def _input_analysis_ready(context: StepContext) -> InputCheck:
    reports = validate_output_check("analysis_reports", context, command_kind="discover-analyze")
    solution_db = validate_output_check(
        "solution_database", context, command_kind="discover-analyze"
    )
    checks = (reports, solution_db)
    findings = [finding for check in checks for finding in check.findings]
    evidence = [evidence for check in checks for evidence in check.evidence]
    return InputCheck(
        check_id="analysis_ready",
        label="Analysis and solution memory",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        evidence=tuple(evidence),
    )


def _input_promotion_candidate_selection(context: StepContext) -> InputCheck:
    selection = resolve_promotion_candidate_selection(context)
    findings = list(selection.findings)
    if (
        context.candidate_node_id is not None
        and selection.selected_candidate_node_id is not None
        and context.candidate_node_id != selection.selected_candidate_node_id
    ):
        findings.append(
            _finding(
                "error",
                "promotion_candidate_mismatch",
                "requested promotion candidate does not match resolver-selected candidate",
                expected=selection.selected_candidate_node_id,
                actual=context.candidate_node_id,
            )
        )
    if selection.selected_candidate_node_id == "auto":
        findings.append(
            _finding(
                "error",
                "promotion_candidate_auto_forbidden",
                "UI-launched promotion must never pass candidate_node_id 'auto'.",
            )
        )
    metadata: dict[str, Any] = {
        "selected_candidate_node_id": selection.selected_candidate_node_id,
        "candidate_findings": list(selection.candidate_findings),
    }
    if selection.eligibility is not None:
        metadata["eligibility"] = selection.eligibility.model_dump(mode="json")
    return InputCheck(
        check_id="promotion_candidate_selection",
        label="Resolver-backed promotion candidate selection",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        metadata=metadata,
    )


def _input_champion_review_ready(context: StepContext) -> InputCheck:
    check = validate_output_check("champion_review", context, command_kind="discover-promote")
    findings = list(check.findings)
    if check.metadata.get("package_status") not in _PROMOTION_READY_STATUSES:
        findings.append(
            _finding(
                "error",
                "champion_review_not_ready",
                "champion review package is not ready for human decision.",
                expected=sorted(_PROMOTION_READY_STATUSES),
                actual=check.metadata.get("package_status"),
            )
        )
    return InputCheck(
        check_id="champion_review_ready",
        label="Champion review ready for explicit human decision",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        evidence=check.evidence,
        metadata=check.metadata,
    )


def _input_from_output(
    check_id: InputCheckId,
    label: str,
    output_check: OutputCheck,
) -> InputCheck:
    return InputCheck(
        check_id=check_id,
        label=label,
        status=output_check.status,
        findings=output_check.findings,
        evidence=output_check.evidence,
        metadata={
            "source_output_check": output_check.check_id,
            **dict(output_check.metadata),
        },
    )


def _validate_evaluation_summary(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "summary.json")
    payload, findings = _load_json_object(path, "evaluation_summary")
    if payload is not None and not (payload.get("experiment_name") or payload.get("name")):
        findings.append(
            _finding(
                "warning",
                "evaluation_summary_missing_name",
                "summary.json is parseable but does not expose an experiment name.",
                path=str(path),
            )
        )
    return _output_from_path(
        "evaluation_summary", command_kind, "Evaluation summary", path, findings
    )


def _validate_evaluation_episodes(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    return _binary_file_check(
        "evaluation_episodes",
        command_kind,
        context,
        "episodes.parquet",
        "Evaluation episodes parquet",
    )


def _validate_evaluation_node_sku_kpis(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    return _binary_file_check(
        "evaluation_node_sku_kpis",
        command_kind,
        context,
        "node_sku_kpis.parquet",
        "Node/SKU KPI parquet",
    )


def _validate_evaluation_manifest(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "manifest.json")
    _payload, findings = _load_json_object(path, "evaluation_manifest")
    return _output_from_path(
        "evaluation_manifest", command_kind, "Evaluation manifest", path, findings
    )


def _validate_dashboard_ready_artifacts(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    findings: list[CheckFinding] = []
    evidence: list[ArtifactEvidence] = []
    for name in ("summary.json", "episodes.parquet", "node_sku_kpis.parquet"):
        path = _root_file(context, name)
        if not path.exists() or path.is_dir():
            findings.append(
                _finding(
                    "error",
                    "dashboard_artifact_missing",
                    f"dashboard-ready artifact is missing: {name}",
                    path=str(path),
                    artifact_kind="dashboard_ready_artifacts",
                )
            )
        else:
            evidence.append(_artifact_evidence(path, "dashboard_ready_artifacts"))
    return _output(
        "dashboard_ready_artifacts",
        command_kind,
        "Dashboard-ready artifacts",
        findings,
        evidence=evidence,
    )


def _validate_baseline_evidence_pack(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    path = _root_file(context, "baseline/baseline_evidence_pack.json")
    pack, findings = _read_model(path, BaselineEvidencePack, "baseline_evidence_pack")
    metadata: dict[str, Any] = {}
    if pack is not None:
        metadata.update(
            {
                "baseline_pack_id": pack.baseline_pack_id,
                "gate_name": pack.gate_name,
                "ranking_eligible": pack.ranking_eligible,
                "candidate_context_role": pack.candidate_context_role,
            }
        )
        if context.expected_gate and pack.gate_name != context.expected_gate:
            findings.append(
                _finding(
                    "error",
                    "baseline_pack_wrong_gate",
                    "baseline evidence pack gate does not satisfy the blueprint prerequisite",
                    path=str(path),
                    expected=context.expected_gate,
                    actual=pack.gate_name,
                )
            )
        if context.expected_gate == "ts1_search_ranking" and not pack.ranking_eligible:
            findings.append(
                _finding(
                    "error",
                    "baseline_pack_not_ranking_eligible",
                    "TS1 planning requires ranking-eligible baseline evidence.",
                    path=str(path),
                    expected=True,
                    actual=pack.ranking_eligible,
                )
            )
    return _output_from_path(
        "baseline_evidence_pack",
        command_kind,
        "Baseline evidence pack",
        path,
        findings,
        metadata=metadata,
    )


def _validate_baseline_score(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "baseline/score.json")
    score, findings = _read_model(path, DiscoveryScore, "baseline_score")
    metadata = _score_metadata(score)
    if score is not None:
        _score_status_findings(score, findings, path=path, expected_gate=context.expected_gate)
    return _output_from_path(
        "baseline_score", command_kind, "Baseline score", path, findings, metadata=metadata
    )


def _validate_baseline_resolved_configs(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    findings: list[CheckFinding] = []
    evidence: list[ArtifactEvidence] = []
    for name in (
        "baseline/resolved_discovery_config.json",
        "baseline/resolved_experiment_config.json",
    ):
        path = _root_file(context, name)
        _payload, local_findings = _load_json_object(path, "baseline_resolved_configs")
        findings.extend(local_findings)
        if not local_findings:
            evidence.append(_artifact_evidence(path, "baseline_resolved_configs"))
    return _output(
        "baseline_resolved_configs",
        command_kind,
        "Baseline resolved configs",
        findings,
        evidence=evidence,
    )


def _validate_review_record(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _review_record_path(context)
    review, findings = _read_model(path, ReviewRecord, "review_record")
    metadata: dict[str, Any] = {}
    if review is not None:
        metadata.update(
            {
                "review_id": review.review_id,
                "candidate_id": review.candidate_id,
                "review_status": review.review_status,
                "task_packet_id": review.task_packet_id,
            }
        )
        if context.candidate_id is not None and review.candidate_id != context.candidate_id:
            findings.append(
                _finding(
                    "error",
                    "review_wrong_candidate",
                    "review candidate_id does not match the expected candidate",
                    path=str(path),
                    expected=context.candidate_id,
                    actual=review.candidate_id,
                )
            )
        if review.review_status != "accepted":
            findings.append(
                _finding(
                    "error",
                    "review_not_accepted",
                    "downstream candidate work requires an accepted review record",
                    path=str(path),
                    expected="accepted",
                    actual=review.review_status,
                )
            )
    return _output_from_path(
        "review_record", command_kind, "Review record", path, findings, metadata=metadata
    )


def _validate_discovery_score(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _score_path(context)
    score, findings = _read_model(path, DiscoveryScore, "discovery_score")
    metadata = _score_metadata(score)
    if score is not None:
        expected_candidate = _expected_evaluator_candidate_id(context)
        if expected_candidate is not None and score.candidate_id != expected_candidate:
            findings.append(
                _finding(
                    "error",
                    "score_wrong_candidate",
                    "score candidate_id does not match candidate_store evaluator_candidate_id",
                    path=str(path),
                    expected=expected_candidate,
                    actual=score.candidate_id,
                )
            )
        _score_status_findings(score, findings, path=path, expected_gate=context.expected_gate)
    return _output_from_path(
        "discovery_score", command_kind, "Discovery score", path, findings, metadata=metadata
    )


def _validate_candidate_record(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _candidate_record_path(context)
    record, findings = _read_model(path, CandidateRecord, "candidate_record")
    metadata: dict[str, Any] = {}
    if record is not None:
        metadata.update(
            {
                "candidate_id": record.candidate_id,
                "representation": record.representation,
                "family": record.family,
                "implementation_mechanism": record.implementation_mechanism,
            }
        )
        expected_candidate = _expected_evaluator_candidate_id(context)
        if expected_candidate is not None and record.candidate_id != expected_candidate:
            findings.append(
                _finding(
                    "error",
                    "candidate_record_wrong_candidate",
                    "candidate_record candidate_id does not match candidate_store "
                    "evaluator_candidate_id",
                    path=str(path),
                    expected=expected_candidate,
                    actual=record.candidate_id,
                )
            )
    return _output_from_path(
        "candidate_record", command_kind, "Candidate record", path, findings, metadata=metadata
    )


def _validate_resolved_config(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    candidates = [
        _root_file(context, "resolved_config.json"),
        _root_file(context, "resolved_discovery_config.json"),
    ]
    path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    _payload, findings = _load_json_object(path, "resolved_config")
    return _output_from_path("resolved_config", command_kind, "Resolved config", path, findings)


def _validate_idea_index(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    root = _require_run_dir(context)
    path = root / "ideas" / "index.jsonl"
    findings: list[CheckFinding] = []
    metadata: dict[str, Any] = {}
    try:
        if context.idea_selection_event is not None:
            selection = IdeaCatalog(root).records_for_ids(
                context.idea_selection_event.selected_idea_ids,
                max_items=max(1, len(context.idea_selection_event.selected_idea_ids)),
            )
        else:
            selection = IdeaCatalog(root).active_selection(max_items=10_000)
        if not selection.entries:
            findings.append(
                _finding(
                    "error",
                    "idea_catalog_empty",
                    "live idea index has no active selectable ideas",
                    path=str(path),
                )
            )
        metadata = {
            "idea_ids": [entry.idea_id for entry in selection.entries],
            "budget_report": selection.budget_report,
        }
    except Exception as exc:
        findings.append(
            _finding(
                "error",
                "idea_catalog_invalid",
                f"live idea index is missing, stale, or hash-invalid: {exc}",
                path=str(path),
            )
        )
    return _output_from_path(
        "idea_index", command_kind, "Live idea index", path, findings, metadata=metadata
    )


def _validate_selector_decision(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    root = _require_run_dir(context)
    path = _latest_selector_path(root)
    decision, findings = _read_model(path, SelectorDecision, "selector_decision")
    metadata: dict[str, Any] = {}
    if decision is not None:
        metadata.update(
            {
                "selector_decision_id": decision.selector_decision_id,
                "selected_idea_ids": list(decision.selected_idea_ids),
                "selected_candidate_ids": list(decision.selected_candidate_ids),
            }
        )
        if not decision.selected_idea_ids and not decision.selected_candidate_ids:
            findings.append(
                _finding(
                    "error",
                    "selector_decision_empty",
                    "selector decision selected no ideas or candidates",
                    path=str(path),
                )
            )
        if context.idea_selection_event is not None:
            expected = list(context.idea_selection_event.selected_idea_ids)
            if list(decision.selected_idea_ids) != expected:
                findings.append(
                    _finding(
                        "error",
                        "selector_decision_wrong_idea_selection",
                        "selector decision does not match the explicit UI idea selection",
                        path=str(path),
                        expected=expected,
                        actual=list(decision.selected_idea_ids),
                    )
                )
    return _output_from_path(
        "selector_decision", command_kind, "Selector decision", path, findings, metadata=metadata
    )


def _validate_context_pack(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "context/context_pack.json")
    pack, findings = _read_model(path, DiscoveryContextPack, "context_pack")
    metadata: dict[str, Any] = {}
    if pack is not None:
        metadata.update(
            {
                "context_pack_id": pack.context_pack_id,
                "context_pack_hash": pack.context_pack_hash,
                "source_artifact_count": len(pack.source_artifact_refs),
            }
        )
    return _output_from_path(
        "context_pack", command_kind, "Context pack", path, findings, metadata=metadata
    )


def _validate_task_packet(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _task_packet_path(context)
    packet, findings = _read_model(path, CodingTaskPacket, "task_packet")
    metadata: dict[str, Any] = {}
    if packet is not None:
        metadata.update(
            {
                "task_packet_id": packet.task_packet_id,
                "selector_decision_id": packet.selector_decision_id,
                "idea_ids": list(packet.idea_ids),
                "coding_agent_profile": packet.coding_agent_profile,
            }
        )
        latest_selector = load_latest_selector_decision(_require_run_dir(context))
        if (
            latest_selector is not None
            and packet.selector_decision_id != latest_selector.selector_decision_id
        ):
            findings.append(
                _finding(
                    "error",
                    "task_packet_stale_selector",
                    "task packet references an older selector decision",
                    path=str(path),
                    expected=latest_selector.selector_decision_id,
                    actual=packet.selector_decision_id,
                )
            )
        if context.idea_selection_event is not None:
            expected_ids = list(context.idea_selection_event.selected_idea_ids)
            if list(packet.idea_ids) != expected_ids:
                findings.append(
                    _finding(
                        "error",
                        "task_packet_wrong_idea_selection",
                        "task packet idea_ids do not match the explicit UI idea selection",
                        path=str(path),
                        expected=expected_ids,
                        actual=list(packet.idea_ids),
                    )
                )
    return _output_from_path(
        "task_packet", command_kind, "Coding task packet", path, findings, metadata=metadata
    )


def _validate_candidate_workspace_summary(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    path = _latest_glob(_require_run_dir(context) / "deep_agents" / "runs", "*_outputs.json")
    summary, findings = _read_model(
        path,
        CandidateWorkspaceOutputSummary,
        "candidate_workspace_summary",
    )
    metadata: dict[str, Any] = {}
    if summary is not None:
        metadata.update(
            {
                "output_summary_id": summary.output_summary_id,
                "task_packet_id": summary.task_packet_id,
                "candidate_harness_runtime": summary.candidate_harness_runtime,
                "agent_runtime": summary.agent_runtime,
                "graph_id": summary.graph_id,
                "virtual_workspace": summary.virtual_workspace,
            }
        )
        if summary.candidate_harness_runtime != "deep_agents":
            findings.append(
                _finding(
                    "error",
                    "candidate_workspace_summary_wrong_runtime",
                    "candidate workspace summary must come from the Deep Agents harness",
                    path=str(path),
                    expected="deep_agents",
                    actual=summary.candidate_harness_runtime,
                )
            )
        if summary.agent_runtime != "deep_agents":
            findings.append(
                _finding(
                    "error",
                    "candidate_workspace_summary_missing_agent_runtime",
                    "candidate workspace summary must record agent_runtime='deep_agents'",
                    path=str(path),
                    expected="deep_agents",
                    actual=summary.agent_runtime,
                )
            )
        if not summary.virtual_workspace:
            findings.append(
                _finding(
                    "error",
                    "candidate_workspace_summary_not_virtual_workspace",
                    "candidate workspace summary must describe the virtual workspace boundary",
                    path=str(path),
                    expected=True,
                    actual=summary.virtual_workspace,
                )
            )
    return _output_from_path(
        "candidate_workspace_summary",
        command_kind,
        "Candidate workspace summary",
        path,
        findings,
        metadata=metadata,
    )


def _validate_implementation_handoff(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    path = _latest_glob(_require_run_dir(context) / "implementation", "implement_*.json")
    payload, findings = _load_json_object(path, "implementation_handoff")
    metadata: dict[str, Any] = {}
    if payload is not None:
        candidate_harness = _mapping(payload.get("candidate_harness"))
        review = _mapping(payload.get("review"))
        evaluation = _mapping(payload.get("evaluation"))
        metadata.update(
            {
                "implementation_id": payload.get("implementation_id"),
                "task_packet_id": payload.get("task_packet_id"),
                "candidate_harness_status": candidate_harness.get("status"),
                "candidate_harness_runtime": candidate_harness.get("runtime"),
                "agent_runtime": candidate_harness.get("agent_runtime"),
                "review_status": review.get("status"),
                "evaluation_status": evaluation.get("status"),
            }
        )
        expected_statuses = {
            "candidate_harness": (candidate_harness.get("status"), "succeeded"),
            "review": (review.get("status"), "accepted"),
            "evaluation": (evaluation.get("status"), "passed"),
        }
        for name, (actual, expected) in expected_statuses.items():
            if actual != expected:
                findings.append(
                    _finding(
                        "error",
                        f"implementation_handoff_{name}_not_ready",
                        f"implementation handoff {name} status is not ready",
                        path=str(path),
                        expected=expected,
                        actual=actual,
                    )
                )
    return _output_from_path(
        "implementation_handoff",
        command_kind,
        "Implementation handoff",
        path,
        findings,
        metadata=metadata,
    )


def _validate_trainable_checkpoint_workflow(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    path = _trainable_workflow_path(context)
    workflow, findings = _read_model(
        path,
        TrainableCheckpointWorkflowArtifact,
        "trainable_checkpoint_workflow",
    )
    metadata: dict[str, Any] = {}
    if workflow is not None:
        metadata.update(
            {
                "candidate_node_id": workflow.candidate_node_id,
                "candidate_status": workflow.candidate_status,
                "stage": workflow.stage,
                "gate_name": workflow.gate_name,
                "representation": workflow.representation,
                "ranking_eligible": workflow.ranking_eligible,
                "selected_checkpoint_hash": workflow.selected_checkpoint_hash,
            }
        )
        if (
            context.candidate_node_id is not None
            and workflow.candidate_node_id != context.candidate_node_id
        ):
            findings.append(
                _finding(
                    "error",
                    "trainable_workflow_wrong_candidate",
                    "workflow.json candidate_node_id does not match the requested candidate",
                    path=str(path),
                    expected=context.candidate_node_id,
                    actual=workflow.candidate_node_id,
                )
            )
        if context.expected_gate is not None and workflow.gate_name != context.expected_gate:
            findings.append(
                _finding(
                    "error",
                    "trainable_workflow_wrong_gate",
                    "workflow.json gate_name does not match the expected console gate",
                    path=str(path),
                    expected=context.expected_gate,
                    actual=workflow.gate_name,
                )
            )
        if workflow.stage != "trainable.ts1_ranking_training":
            findings.append(
                _finding(
                    "error",
                    "trainable_workflow_wrong_stage",
                    "workflow.json must describe the TS1 ranking training stage",
                    path=str(path),
                    expected="trainable.ts1_ranking_training",
                    actual=workflow.stage,
                )
            )
        if workflow.ranking_eligible is not True:
            findings.append(
                _finding(
                    "error",
                    "trainable_workflow_not_ranking_eligible",
                    "TS1 trainable checkpoint workflow must be ranking eligible",
                    path=str(path),
                    expected=True,
                    actual=workflow.ranking_eligible,
                )
            )
        if not workflow.selected_checkpoint_path or not workflow.selected_checkpoint_hash:
            findings.append(
                _finding(
                    "error",
                    "trainable_workflow_missing_checkpoint",
                    "workflow.json must cite the selected checkpoint path and hash",
                    path=str(path),
                )
            )
        for field_name in (
            "trainable_discovery_config_path",
            "training_experiment_snapshot",
            "candidate_path",
            "score_path",
            "candidate_record_path",
            "candidate_store_path",
            "candidate_evidence_pack_path",
            "experiment_tree_path",
            "automated_review_path",
        ):
            artifact_path = _resolve_run_path(context, Path(str(getattr(workflow, field_name))))
            if not artifact_path.exists() or artifact_path.is_dir():
                findings.append(
                    _finding(
                        "error",
                        "trainable_workflow_referenced_artifact_missing",
                        f"workflow.json references a missing artifact: {field_name}",
                        path=str(artifact_path),
                        artifact_kind="trainable_checkpoint_workflow",
                    )
                )
    return _output_from_path(
        "trainable_checkpoint_workflow",
        command_kind,
        "Trainable checkpoint workflow",
        path,
        findings,
        metadata=metadata,
    )


def _validate_checkpoint_candidate(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    workflow_path = _trainable_workflow_path(context)
    workflow, workflow_findings = _read_model(
        workflow_path,
        TrainableCheckpointWorkflowArtifact,
        "trainable_checkpoint_workflow",
    )
    path = _checkpoint_candidate_path(context, workflow)
    findings: list[CheckFinding] = []
    metadata: dict[str, Any] = {}
    if workflow is None and workflow_findings:
        findings.append(
            _finding(
                "error",
                "checkpoint_candidate_workflow_unavailable",
                "checkpoint candidate validation requires a valid workflow.json path reference",
                path=str(workflow_path),
                artifact_kind="checkpoint_candidate",
            )
        )
    elif workflow is not None:
        metadata.update(
            {
                "candidate_node_id": workflow.candidate_node_id,
                "selected_checkpoint_hash": workflow.selected_checkpoint_hash,
            }
        )
        if workflow.checkpoint_candidate_path is None:
            findings.append(
                _finding(
                    "error",
                    "checkpoint_candidate_path_missing",
                    "workflow.json did not record checkpoint_candidate_path",
                    path=str(workflow_path),
                    artifact_kind="checkpoint_candidate",
                )
            )
    if not path.exists() or path.is_dir():
        findings.append(
            _missing(path, "checkpoint_candidate", "checkpoint_candidate.py is missing.")
        )
    else:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            findings.append(
                _finding(
                    "error",
                    "checkpoint_candidate_unreadable",
                    f"checkpoint_candidate.py is unreadable: {exc}",
                    path=str(path),
                    artifact_kind="checkpoint_candidate",
                )
            )
        else:
            required_markers = {
                "CANDIDATE_METADATA": "checkpoint_candidate_missing_metadata",
                "class CandidatePolicy": "checkpoint_candidate_missing_policy",
                "trained_checkpoint": "checkpoint_candidate_not_checkpoint_backed",
                "checkpoint_loader_reference": "checkpoint_candidate_missing_loader",
            }
            for marker, code in required_markers.items():
                if marker not in text:
                    findings.append(
                        _finding(
                            "error",
                            code,
                            f"checkpoint_candidate.py is missing marker {marker!r}",
                            path=str(path),
                            artifact_kind="checkpoint_candidate",
                        )
                    )
    artifact_dir = path.parent / "checkpoint_candidate_artifacts"
    checkpoint_copies = sorted(artifact_dir.glob("*.pt")) if artifact_dir.exists() else []
    if not checkpoint_copies:
        findings.append(
            _missing(
                artifact_dir / "*.pt",
                "checkpoint_candidate",
                "checkpoint candidate artifact copy is missing.",
            )
        )
    elif workflow is not None and workflow.selected_checkpoint_hash:
        copy_hashes = [
            _artifact_evidence(candidate, "checkpoint_candidate").sha256
            for candidate in checkpoint_copies
        ]
        if workflow.selected_checkpoint_hash not in copy_hashes:
            findings.append(
                _finding(
                    "error",
                    "checkpoint_candidate_hash_mismatch",
                    "checkpoint candidate artifact copy does not match selected_checkpoint_hash",
                    path=str(artifact_dir),
                    expected=workflow.selected_checkpoint_hash,
                    actual=copy_hashes,
                )
            )
        metadata["checkpoint_artifact_count"] = len(checkpoint_copies)
    return _output_from_path(
        "checkpoint_candidate",
        command_kind,
        "Checkpoint-backed candidate",
        path,
        findings,
        metadata=metadata,
    )


def _validate_candidate_evidence_pack(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    path = _root_file(context, "candidate_evidence/candidate_evidence_pack.json")
    pack, findings = _read_model(path, DiscoveryEvidencePack, "candidate_evidence_pack")
    metadata: dict[str, Any] = {}
    if pack is not None:
        consumers = list(pack.consumer_contract.allowed_consumers)
        metadata.update(
            {
                "evidence_pack_id": pack.evidence_pack_id,
                "evidence_pack_hash": pack.evidence_pack_hash,
                "section_count": len(pack.sections),
                "allowed_consumers": consumers,
            }
        )
        required_consumers = {"discover-plan-candidates", "discover-run-resume-planning"}
        missing_consumers = sorted(required_consumers.difference(consumers))
        if missing_consumers:
            findings.append(
                _finding(
                    "error",
                    "candidate_evidence_pack_missing_consumers",
                    "candidate evidence pack is not reusable by downstream planning",
                    path=str(path),
                    expected=sorted(required_consumers),
                    actual=consumers,
                )
            )
    return _output_from_path(
        "candidate_evidence_pack",
        command_kind,
        "Candidate evidence pack",
        path,
        findings,
        metadata=metadata,
    )


def _validate_candidate_store(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "candidate_store.json")
    payload, findings = _load_json_list(path, "candidate_store")
    metadata: dict[str, Any] = {}
    if payload is not None:
        nodes = [item for item in payload if isinstance(item, Mapping)]
        metadata.update(
            {
                "node_count": len(nodes),
                "node_ids": [str(node.get("node_id")) for node in nodes if node.get("node_id")],
            }
        )
        if not nodes:
            findings.append(
                _finding(
                    "error",
                    "candidate_store_empty",
                    "candidate_store.json contains no candidate nodes",
                    path=str(path),
                )
            )
        for idx, node in enumerate(nodes):
            if not node.get("node_id") or not node.get("status"):
                findings.append(
                    _finding(
                        "error",
                        "candidate_store_node_malformed",
                        f"candidate store node at index {idx} is missing node_id or status",
                        path=str(path),
                    )
                )
        if context.candidate_node_id is not None and not any(
            node.get("node_id") == context.candidate_node_id for node in nodes
        ):
            findings.append(
                _finding(
                    "error",
                    "candidate_store_missing_candidate",
                    "candidate_store.json does not contain the requested candidate node",
                    path=str(path),
                    expected=context.candidate_node_id,
                    actual=metadata["node_ids"],
                )
            )
    return _output_from_path(
        "candidate_store", command_kind, "Candidate store", path, findings, metadata=metadata
    )


def _validate_journal(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "journal.jsonl")
    findings: list[CheckFinding] = []
    count = 0
    if not path.exists():
        findings.append(_missing(path, "journal", "journal.jsonl is missing"))
    else:
        try:
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                count += 1
                row = json.loads(line)
                if not isinstance(row, dict):
                    findings.append(
                        _finding(
                            "error",
                            "journal_record_not_object",
                            f"journal line {line_number} is not a JSON object",
                            path=str(path),
                        )
                    )
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(
                _finding(
                    "error", "journal_invalid", f"journal.jsonl is invalid: {exc}", path=str(path)
                )
            )
        if count == 0:
            findings.append(
                _finding("error", "journal_empty", "journal.jsonl has no records", path=str(path))
            )
    return _output_from_path(
        "journal",
        command_kind,
        "Discovery journal",
        path,
        findings,
        metadata={"record_count": count},
    )


def _validate_experiment_tree(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "experiment_tree.json")
    tree, findings = _read_model(path, ExperimentTreeArtifact, "experiment_tree")
    metadata: dict[str, Any] = {}
    if tree is not None:
        metadata["node_count"] = len(tree.nodes)
        if not tree.nodes:
            findings.append(
                _finding(
                    "error",
                    "experiment_tree_empty",
                    "experiment_tree.json contains no evidence nodes",
                    path=str(path),
                )
            )
        if context.candidate_node_id is not None and not any(
            node.candidate_node_id == context.candidate_node_id for node in tree.nodes
        ):
            findings.append(
                _finding(
                    "error",
                    "experiment_tree_missing_candidate",
                    "experiment_tree.json does not include the requested candidate node",
                    path=str(path),
                    expected=context.candidate_node_id,
                )
            )
        if context.expected_gate is not None and not any(
            node.gate_name == context.expected_gate and node.status == "passed"
            for node in tree.nodes
        ):
            findings.append(
                _finding(
                    "error",
                    "experiment_tree_missing_gate",
                    "experiment_tree.json does not include a passed node for the expected gate",
                    path=str(path),
                    expected=context.expected_gate,
                )
            )
    return _output_from_path(
        "experiment_tree", command_kind, "Experiment tree", path, findings, metadata=metadata
    )


def _validate_run_summary(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "run_summary.json")
    payload, findings = _load_json_object(path, "run_summary")
    metadata = dict(payload or {})
    return _output_from_path(
        "run_summary", command_kind, "Run summary", path, findings, metadata=metadata
    )


def _validate_throughput_summary(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "throughput_summary.json")
    payload, findings = _load_json_object(path, "throughput_summary")
    metadata = {
        key: payload.get(key)
        for key in ("valid_rate", "timeout_rate", "evaluated_count", "passed_count", "failed_count")
        if payload is not None and key in payload
    }
    return _output_from_path(
        "throughput_summary", command_kind, "Throughput summary", path, findings, metadata=metadata
    )


def _validate_analysis_summary(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "analysis_summary.json")
    payload, findings = _load_json_object(path, "analysis_summary")
    return _output_from_path(
        "analysis_summary",
        command_kind,
        "Analysis summary",
        path,
        findings,
        metadata=dict(payload or {}),
    )


def _validate_analysis_reports(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    root = _require_run_dir(context)
    report_paths = sorted((root / "analysis").glob("*/analysis_report.json"))
    findings: list[CheckFinding] = []
    evidence: list[ArtifactEvidence] = []
    metadata: dict[str, Any] = {"report_count": 0, "candidate_ids": []}
    if not report_paths:
        expected = root / "analysis" / (context.candidate_node_id or "*") / "analysis_report.json"
        findings.append(
            _missing(expected, "analysis_reports", "No analysis_report.json artifacts were found.")
        )
    for path in report_paths:
        report, local_findings = _read_model(path, AnalysisReport, "analysis_reports")
        findings.extend(local_findings)
        if report is None:
            continue
        if (
            context.candidate_node_id is not None
            and report.candidate_id != context.candidate_node_id
        ):
            continue
        metadata["report_count"] += 1
        metadata["candidate_ids"].append(report.candidate_id)
        evidence.append(
            _artifact_evidence(
                path, "analysis_reports", metadata={"analysis_report_id": report.analysis_report_id}
            )
        )
    if context.candidate_node_id is not None and metadata["report_count"] == 0:
        findings.append(
            _finding(
                "error",
                "analysis_report_wrong_candidate",
                "No analysis_report.json matches the requested candidate node id",
                expected=context.candidate_node_id,
                actual=metadata["candidate_ids"],
            )
        )
    return _output(
        "analysis_reports",
        command_kind,
        "Analysis reports",
        findings,
        evidence=tuple(evidence),
        metadata=metadata,
    )


def _validate_analysis_evidence_pack(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    path = _root_file(context, "analysis_evidence/analysis_evidence_pack.json")
    pack, findings = _read_model(path, DiscoveryEvidencePack, "analysis_evidence_pack")
    metadata: dict[str, Any] = {}
    if pack is not None:
        metadata.update(
            {
                "evidence_pack_id": pack.evidence_pack_id,
                "evidence_pack_hash": pack.evidence_pack_hash,
                "section_count": len(pack.sections),
            }
        )
    return _output_from_path(
        "analysis_evidence_pack",
        command_kind,
        "Analysis evidence pack",
        path,
        findings,
        metadata=metadata,
    )


def _validate_solution_database(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _root_file(context, "solution_database.jsonl")
    findings: list[CheckFinding] = []
    evidence: list[ArtifactEvidence] = []
    records: list[SolutionDatabaseRecord] = []
    if not path.exists():
        findings.append(_missing(path, "solution_database", "solution_database.jsonl is missing."))
    else:
        try:
            records = read_jsonl_artifacts(path, SolutionDatabaseRecord)
        except Exception as exc:
            findings.append(
                _finding(
                    "error",
                    "solution_database_invalid",
                    f"solution_database.jsonl is not valid solution memory: {exc}",
                    path=str(path),
                )
            )
        if not records:
            findings.append(
                _finding(
                    "error",
                    "solution_database_empty",
                    "solution_database.jsonl contains no typed solution records",
                    path=str(path),
                )
            )
        else:
            evidence.append(
                _artifact_evidence(
                    path,
                    "solution_database",
                    metadata={"record_ids": [record.solution_record_id for record in records]},
                )
            )
    return _output(
        "solution_database",
        command_kind,
        "Solution database",
        findings,
        evidence=tuple(evidence),
        metadata={"record_count": len(records)},
    )


def _validate_human_decision_record(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    root = _require_run_dir(context)
    paths = sorted((root / "human_decisions").glob("*.json"))
    path = _latest_path(paths) or root / "human_decisions" / "human_decision.json"
    decision, findings = _read_model(path, HumanDecisionRecord, "human_decision_record")
    metadata: dict[str, Any] = {}
    if decision is not None:
        metadata.update(
            {
                "human_decision_id": decision.human_decision_id,
                "candidate_id": decision.candidate_id,
                "decision": decision.decision,
                "candidate_status": decision.candidate_status,
                "permission_state": decision.permission_state,
                "automation_generated": decision.automation_generated,
            }
        )
        if (
            context.candidate_node_id is not None
            and decision.candidate_id != context.candidate_node_id
        ):
            findings.append(
                _finding(
                    "error",
                    "human_decision_wrong_candidate",
                    "human decision does not match requested candidate node id",
                    path=str(path),
                    expected=context.candidate_node_id,
                    actual=decision.candidate_id,
                )
            )
        if (
            decision.permission_state != "explicit_human_decision"
            or decision.automation_generated is not False
        ):
            findings.append(
                _finding(
                    "error",
                    "human_decision_not_explicit",
                    "human decision must be explicit and not automation-generated",
                    path=str(path),
                )
            )
    return _output_from_path(
        "human_decision_record",
        command_kind,
        "Human decision record",
        path,
        findings,
        metadata=metadata,
    )


def _validate_resolver_selection_event(
    context: StepContext, command_kind: CommandKind
) -> OutputCheck:
    selection = resolve_promotion_candidate_selection(context)
    metadata: dict[str, Any] = {
        "selected_candidate_node_id": selection.selected_candidate_node_id,
        "candidate_findings": list(selection.candidate_findings),
    }
    evidence: tuple[ArtifactEvidence, ...] = ()
    if selection.eligibility is not None:
        metadata["eligibility"] = selection.eligibility.model_dump(mode="json")
        evidence = tuple(
            ArtifactEvidence(
                kind=artifact.kind,
                path=artifact.path,
                sha256=artifact.hash,
                metadata={"record_ids": artifact.record_ids, "node_ids": artifact.node_ids},
            )
            for artifact in selection.eligibility.selected_candidate_artifacts
        )
    return _output(
        "resolver_selection_event",
        command_kind,
        "Resolver-backed selection event",
        list(selection.findings),
        evidence=evidence,
        metadata=metadata,
    )


def _validate_champion_review(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _champion_review_path(context)
    artifact, findings = _read_model(path, ChampionPromotionArtifact, "champion_review")
    metadata: dict[str, Any] = {}
    if artifact is not None:
        blocker_findings = [
            finding.model_dump(mode="json") for finding in artifact.blocker_findings
        ]
        metadata.update(
            {
                "candidate_node_id": artifact.candidate_node_id,
                "package_status": artifact.status,
                "deterministic_status": artifact.deterministic_status,
                "promotion_criteria_status": artifact.promotion_criteria_status,
                "approval_status": artifact.approval_status,
                "blocker_findings": blocker_findings,
            }
        )
        if (
            context.candidate_node_id is not None
            and artifact.candidate_node_id != context.candidate_node_id
        ):
            findings.append(
                _finding(
                    "error",
                    "champion_review_wrong_candidate",
                    "champion_review candidate_node_id does not match the requested candidate",
                    path=str(path),
                    expected=context.candidate_node_id,
                    actual=artifact.candidate_node_id,
                )
            )
        if artifact.status in _PROMOTION_BLOCKED_STATUSES:
            findings.append(
                _finding(
                    "error",
                    "champion_review_blocked",
                    "promotion package is blocked despite being a written champion_review.json",
                    path=str(path),
                    expected="needs_human_review",
                    actual=artifact.status,
                )
            )
        elif artifact.status not in _PROMOTION_READY_STATUSES:
            findings.append(
                _finding(
                    "error",
                    "champion_review_unknown_status",
                    "champion_review.json has an unsupported package status",
                    path=str(path),
                    expected=sorted(_PROMOTION_READY_STATUSES | _PROMOTION_BLOCKED_STATUSES),
                    actual=artifact.status,
                )
            )
        findings.extend(_hidden_seed_leak_findings(path, context, "champion_review"))
    return _output_from_path(
        "champion_review", command_kind, "Champion review", path, findings, metadata=metadata
    )


def _validate_champion_pr(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    path = _champion_review_path(context).with_name("champion_pr.md")
    findings: list[CheckFinding] = []
    if not path.exists() or path.is_dir():
        findings.append(_missing(path, "champion_pr", "champion_pr.md is missing."))
    else:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            findings.append(
                _finding(
                    "error",
                    "champion_pr_unreadable",
                    f"champion_pr.md is unreadable: {exc}",
                    path=str(path),
                )
            )
        else:
            if not text.strip():
                findings.append(
                    _finding(
                        "error", "champion_pr_empty", "champion_pr.md is empty.", path=str(path)
                    )
                )
            findings.extend(_hidden_seed_leak_findings(path, context, "champion_pr"))
    return _output_from_path("champion_pr", command_kind, "Champion PR draft", path, findings)


def _validate_agent_trace(context: StepContext, command_kind: CommandKind) -> OutputCheck:
    root = _require_run_dir(context)
    trace_paths = sorted((root / "deep_agents" / "traces").glob("*.jsonl"))
    findings: list[CheckFinding] = []
    evidence: list[ArtifactEvidence] = []
    trace_count = 0
    if not trace_paths:
        findings.append(
            _missing(
                root / "deep_agents" / "traces" / "*.jsonl",
                "agent_trace",
                "No Deep Agents trace JSONL artifacts were found.",
            )
        )
    for path in trace_paths:
        try:
            traces = read_jsonl_artifacts(path, AgentTraceRecord)
        except Exception as exc:
            findings.append(
                _finding(
                    "error",
                    "agent_trace_invalid",
                    f"Deep Agents trace file is invalid: {exc}",
                    path=str(path),
                )
            )
            continue
        if not traces:
            findings.append(
                _finding(
                    "error",
                    "agent_trace_empty",
                    "Deep Agents trace file has no records",
                    path=str(path),
                )
            )
            continue
        trace_count += len(traces)
        bad = [
            trace.trace_id
            for trace in traces
            if trace.agent_runtime != "deep_agents"
            or trace.status != "succeeded"
            or trace.redaction_status != "passed"
        ]
        if bad:
            findings.append(
                _finding(
                    "error",
                    "agent_trace_not_succeeded",
                    "Agent trace contains non-Deep-Agents, non-succeeded, "
                    "or redaction-failed records",
                    path=str(path),
                    actual=bad,
                )
            )
        evidence.append(
            _artifact_evidence(path, "agent_trace", metadata={"trace_count": len(traces)})
        )
    return _output(
        "agent_trace",
        command_kind,
        "Agent trace",
        findings,
        evidence=tuple(evidence),
        metadata={"trace_count": trace_count},
    )


_OUTPUT_VALIDATORS: dict[
    OutputCheckId,
    Callable[[StepContext, CommandKind], OutputCheck],
] = {
    "evaluation_summary": _validate_evaluation_summary,
    "evaluation_episodes": _validate_evaluation_episodes,
    "evaluation_node_sku_kpis": _validate_evaluation_node_sku_kpis,
    "evaluation_manifest": _validate_evaluation_manifest,
    "dashboard_ready_artifacts": _validate_dashboard_ready_artifacts,
    "baseline_evidence_pack": _validate_baseline_evidence_pack,
    "baseline_score": _validate_baseline_score,
    "baseline_resolved_configs": _validate_baseline_resolved_configs,
    "review_record": _validate_review_record,
    "discovery_score": _validate_discovery_score,
    "candidate_record": _validate_candidate_record,
    "resolved_config": _validate_resolved_config,
    "idea_index": _validate_idea_index,
    "selector_decision": _validate_selector_decision,
    "context_pack": _validate_context_pack,
    "task_packet": _validate_task_packet,
    "candidate_workspace_summary": _validate_candidate_workspace_summary,
    "implementation_handoff": _validate_implementation_handoff,
    "trainable_checkpoint_workflow": _validate_trainable_checkpoint_workflow,
    "checkpoint_candidate": _validate_checkpoint_candidate,
    "candidate_evidence_pack": _validate_candidate_evidence_pack,
    "candidate_store": _validate_candidate_store,
    "journal": _validate_journal,
    "experiment_tree": _validate_experiment_tree,
    "run_summary": _validate_run_summary,
    "throughput_summary": _validate_throughput_summary,
    "analysis_summary": _validate_analysis_summary,
    "analysis_reports": _validate_analysis_reports,
    "analysis_evidence_pack": _validate_analysis_evidence_pack,
    "solution_database": _validate_solution_database,
    "human_decision_record": _validate_human_decision_record,
    "resolver_selection_event": _validate_resolver_selection_event,
    "champion_review": _validate_champion_review,
    "champion_pr": _validate_champion_pr,
    "agent_trace": _validate_agent_trace,
}


def _preflight_agent_workflow_config(
    meta: CommandMeta,
    workflow_config: Path | None,
) -> PreflightCheck:
    findings: list[CheckFinding] = []
    metadata: dict[str, Any] = {}
    if workflow_config is None:
        findings.append(
            _finding(
                "error",
                "agent_workflow_config_missing",
                f"{meta.command_kind} requires an agent workflow config path.",
            )
        )
    elif not workflow_config.exists():
        findings.append(
            _finding(
                "error",
                "agent_workflow_config_not_found",
                "Agent workflow config does not exist.",
                path=str(workflow_config),
            )
        )
    else:
        try:
            config = load_deep_agents_workflow_config(workflow_config)
            metadata = {
                "workflow_name": config.name,
                "purpose": config.purpose,
                "required_agents": list(config.required_agents),
                "agent_runtime": meta.agent_runtime,
                "agent_graph_id": config.workflow.graph_id,
                "step_count": len(config.workflow.steps),
            }
        except Exception as exc:
            findings.append(
                _finding(
                    "error",
                    "agent_workflow_config_invalid",
                    f"Agent workflow config is invalid: {exc}",
                    path=str(workflow_config),
                )
            )
    return PreflightCheck(
        check_id="agent_workflow_config",
        label="Agent workflow config",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        metadata=metadata,
    )


def _preflight_required_credentials(
    meta: CommandMeta,
    context: StepContext,
    workflow_config: Path | None,
) -> PreflightCheck:
    findings: list[CheckFinding] = []
    required = _workflow_credential_names(workflow_config)
    env = context.environment
    missing = sorted(name for name in required if not env.get(name))
    if missing:
        findings.append(
            _finding(
                "error",
                "required_credentials_missing",
                "Agent-runtime launch is missing required credential environment variables.",
                path=str(workflow_config) if workflow_config is not None else None,
                expected=required,
                actual=missing,
            )
        )
    return PreflightCheck(
        check_id="required_credentials",
        label="Required agent credentials",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        metadata={"required_credentials": required, "command_kind": meta.command_kind},
    )


def _preflight_agent_model_credentials(
    meta: CommandMeta, context: StepContext
) -> PreflightCheck:
    findings: list[CheckFinding] = []
    if not context.environment.get("inf_key"):
        findings.append(
            _finding(
                "error",
                "agent_model_credentials_missing",
                "NVIDIA Inference API credential variable 'inf_key' is required.",
                expected="inf_key",
                actual=None,
            )
        )
    return PreflightCheck(
        check_id="required_agent_model_credentials",
        label="Agent model credentials",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        metadata={"command_kind": meta.command_kind},
    )


def _preflight_deep_agents_runtime(meta: CommandMeta) -> PreflightCheck:
    findings: list[CheckFinding] = []
    packages = ("deepagents", "langgraph")
    missing = [package for package in packages if find_spec(package) is None]
    if missing:
        findings.append(
            _finding(
                "error",
                "deep_agents_runtime_missing",
                "Deep Agents runtime packages are not importable.",
                expected=list(packages),
                actual=missing,
            )
        )
    return PreflightCheck(
        check_id="deep_agents_runtime_available",
        label="Deep Agents runtime availability",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        metadata={"command_kind": meta.command_kind, "packages": list(packages)},
    )


def _preflight_langgraph_config(meta: CommandMeta) -> PreflightCheck:
    findings: list[CheckFinding] = []
    metadata: dict[str, Any] = {"command_kind": meta.command_kind, "required_hard_gate": False}
    path = Path("langgraph.json")
    if not path.exists():
        findings.append(
            _finding(
                "warning",
                "langgraph_config_missing",
                "langgraph.json is absent; local synchronous launches do not require "
                "an Agent Protocol server.",
                path=str(path),
            )
        )
    else:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            metadata["topology_file"] = str(path)
            metadata["local_synchronous_execution"] = payload.get("local_synchronous_execution")
            metadata["agent_protocol_server_required"] = payload.get(
                "agent_protocol_server_required"
            )
            metadata["agent_graph_id"] = meta.agent_graph_id
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(
                _finding(
                    "warning",
                    "langgraph_config_unreadable",
                    f"langgraph.json could not be parsed: {exc}",
                    path=str(path),
                )
            )
    return PreflightCheck(
        check_id="langgraph_config_available",
        label="LangGraph topology config",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        metadata=metadata,
    )


def _preflight_agent_protocol_server(meta: CommandMeta) -> PreflightCheck:
    return PreflightCheck(
        check_id="agent_protocol_server_available",
        label="Agent Protocol server",
        status="not_applicable",
        metadata={
            "command_kind": meta.command_kind,
            "required": False,
            "reason": "local synchronous Deep Agents launches do not use Agent Protocol HTTP",
        },
    )


def _preflight_agent_trace_contract(
    meta: CommandMeta, workflow_config: Path | None
) -> PreflightCheck:
    findings: list[CheckFinding] = []
    metadata: dict[str, Any] = {}
    if workflow_config is None or not workflow_config.exists():
        findings.append(
            _finding(
                "error",
                "agent_trace_contract_no_workflow_config",
                "Trace expectations cannot be checked without a valid workflow config.",
                path=str(workflow_config) if workflow_config is not None else None,
            )
        )
    else:
        try:
            config = load_deep_agents_workflow_config(workflow_config)
            required = [f"{step.agent_role}:{step.tool}" for step in config.workflow.steps]
            metadata["required_trace_records"] = required
            metadata["trace_dir"] = config.trace_dir.as_posix()
            metadata["agent_graph_id"] = config.workflow.graph_id
            if not required:
                findings.append(
                    _finding(
                        "warning",
                        "agent_trace_contract_no_steps",
                        "Agent workflow has no step-level trace records; "
                        "model-level trace is still required.",
                        path=str(workflow_config),
                    )
                )
            output_artifacts = getattr(config, "output_artifacts", [])
            metadata["declared_output_artifacts"] = list(output_artifacts)
            if "agent_trace" not in output_artifacts:
                findings.append(
                    _finding(
                        "error",
                        "agent_trace_output_missing",
                        "Agent workflow config must declare agent_trace as an output artifact.",
                        path=str(workflow_config),
                    )
                )
        except Exception as exc:
            findings.append(
                _finding(
                    "error",
                    "agent_trace_contract_invalid_config",
                    f"Trace expectations could not be loaded: {exc}",
                    path=str(workflow_config),
                )
            )
    return PreflightCheck(
        check_id="agent_trace_contract",
        label="Agent trace contract",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        metadata=metadata,
    )


def _preflight_candidate_workspace_summary_contract(meta: CommandMeta) -> PreflightCheck:
    findings: list[CheckFinding] = []
    metadata: dict[str, Any] = {}
    workflow_config = _DEFAULT_WORKFLOW_CONFIGS["discover-implement-candidate"]
    if workflow_config is None or not workflow_config.exists():
        findings.append(
            _finding(
                "error",
                "candidate_workspace_summary_no_workflow_config",
                "Candidate workspace summary contract cannot be checked without workflow config.",
                path=str(workflow_config) if workflow_config is not None else None,
            )
        )
    else:
        try:
            config = load_deep_agents_workflow_config(workflow_config)
            general = config.general if isinstance(config.general, Mapping) else {}
            denies = general.get("denies")
            metadata = {
                "workflow_config": str(workflow_config),
                "candidate_workspace_boundary": general.get("candidate_workspace_boundary"),
                "candidate_coding_tools": general.get("candidate_coding_tools"),
                "declared_output_artifacts": list(config.output_artifacts),
                "denies": list(denies) if isinstance(denies, list) else [],
            }
        except Exception as exc:
            findings.append(
                _finding(
                    "error",
                    "candidate_workspace_summary_contract_invalid_config",
                    f"Candidate workspace summary contract could not be loaded: {exc}",
                    path=str(workflow_config),
                )
            )
        else:
            if "candidate_workspace_output" not in metadata["declared_output_artifacts"]:
                findings.append(
                    _finding(
                        "error",
                        "candidate_workspace_output_missing",
                        "implement_candidate workflow must declare candidate_workspace_output.",
                        path=str(workflow_config),
                    )
                )
            if metadata["candidate_workspace_boundary"] != "controlled_deep_agents_workspace":
                findings.append(
                    _finding(
                        "error",
                        "candidate_workspace_boundary_invalid",
                        "candidate workspace boundary must be controlled_deep_agents_workspace.",
                        path=str(workflow_config),
                        expected="controlled_deep_agents_workspace",
                        actual=metadata["candidate_workspace_boundary"],
                    )
                )
            if metadata["candidate_coding_tools"] != "built_in_filesystem_only":
                findings.append(
                    _finding(
                        "error",
                        "candidate_workspace_tools_invalid",
                        "candidate coding tools must be built_in_filesystem_only.",
                        path=str(workflow_config),
                        expected="built_in_filesystem_only",
                        actual=metadata["candidate_coding_tools"],
                    )
                )
    return PreflightCheck(
        check_id="candidate_workspace_summary_contract",
        label="Candidate workspace summary contract",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        metadata=metadata,
    )


def _preflight_required_review_artifacts(meta: CommandMeta, context: StepContext) -> PreflightCheck:
    if meta.command_kind == "discover-promote":
        checks = (
            validate_output_check("analysis_reports", context, command_kind="discover-analyze"),
            validate_output_check("solution_database", context, command_kind="discover-analyze"),
            validate_output_check(
                "resolver_selection_event", context, command_kind="discover-select-candidate"
            ),
        )
    elif meta.command_kind == "discover-human-decision":
        checks = (
            validate_output_check("champion_review", context, command_kind="discover-promote"),
        )
    else:
        checks = ()
    findings = [finding for check in checks for finding in check.findings]
    return PreflightCheck(
        check_id="required_review_artifacts",
        label="Required review artifacts",
        status=_status_from_findings(findings),
        findings=tuple(findings),
        metadata={"checked_output_ids": [check.check_id for check in checks]},
    )


def _context_with_expected_gate(context: StepContext, expected_gate: str | None) -> StepContext:
    if context.expected_gate == expected_gate:
        return context
    return StepContext(
        run_dir=context.run_dir,
        artifact_root=context.artifact_root,
        discovery_config_path=context.discovery_config_path,
        output_root=context.output_root,
        candidate_node_id=context.candidate_node_id,
        candidate_id=context.candidate_id,
        expected_gate=expected_gate,
        score_path=context.score_path,
        candidate_record_path=context.candidate_record_path,
        review_path=context.review_path,
        task_packet_path=context.task_packet_path,
        workflow_config_paths=context.workflow_config_paths,
        idea_selection_event=context.idea_selection_event,
        env=context.env,
        executable_resolver=context.executable_resolver,
    )


def _step_findings(
    step: StepBlueprint,
    *,
    input_checks: Sequence[InputCheck],
    output_checks: Sequence[OutputCheck],
    preflight_checks: Sequence[PreflightCheck],
    context: StepContext,
) -> list[CheckFinding]:
    findings: list[CheckFinding] = []
    if step.candidate_node_id_required and not context.candidate_node_id:
        findings.append(
            _finding(
                "error",
                "candidate_node_id_required",
                f"{step.step_id} requires a resolver-selected candidate_node_id.",
                expected="non-empty candidate_node_id",
            )
        )
    if step.explicit_idea_selection_required and context.idea_selection_event is None:
        findings.append(
            _finding(
                "error",
                "explicit_idea_selection_required",
                f"{step.step_id} requires an explicit non-interactive idea selection.",
            )
        )
    for check in (*input_checks, *preflight_checks):
        findings.extend(check.findings)
    for check in output_checks:
        if check.status == "failed":
            findings.extend(check.findings)
    return findings


def _is_blocking(check: InputCheck | PreflightCheck) -> bool:
    return check.status == "failed"


def _status_from_findings(findings: Sequence[CheckFinding]) -> CheckStatus:
    if any(finding.severity == "error" for finding in findings):
        return "failed"
    if any(finding.severity == "warning" for finding in findings):
        return "warning"
    return "passed"


def _output(
    check_id: OutputCheckId,
    command_kind: CommandKind,
    label: str,
    findings: Sequence[CheckFinding],
    *,
    evidence: Sequence[ArtifactEvidence] = (),
    metadata: Mapping[str, Any] | None = None,
) -> OutputCheck:
    return OutputCheck(
        check_id=check_id,
        command_kind=command_kind,
        label=label,
        status=_status_from_findings(findings),
        findings=tuple(findings),
        evidence=tuple(evidence),
        metadata=dict(metadata or {}),
    )


def _output_from_path(
    check_id: OutputCheckId,
    command_kind: CommandKind,
    label: str,
    path: Path,
    findings: Sequence[CheckFinding],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> OutputCheck:
    evidence = (
        ()
        if any(finding.severity == "error" for finding in findings)
        else (_artifact_evidence(path, check_id, metadata=metadata),)
    )
    return _output(check_id, command_kind, label, findings, evidence=evidence, metadata=metadata)


def _artifact_evidence(
    path: Path,
    kind: str,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> ArtifactEvidence:
    digest: str | None = None
    if path.exists() and path.is_file():
        digest = sha256(path.read_bytes()).hexdigest()
    return ArtifactEvidence(kind=kind, path=str(path), sha256=digest, metadata=dict(metadata or {}))


def _finding(
    severity: FindingSeverity,
    code: str,
    message: str,
    *,
    path: str | None = None,
    artifact_kind: str | None = None,
    expected: Any | None = None,
    actual: Any | None = None,
) -> CheckFinding:
    return CheckFinding(
        severity=severity,
        code=code,
        message=message,
        path=path,
        artifact_kind=artifact_kind,
        expected=expected,
        actual=actual,
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _missing(path: Path, artifact_kind: str, message: str) -> CheckFinding:
    return _finding(
        "error", "artifact_missing", message, path=str(path), artifact_kind=artifact_kind
    )


def _label_for_output_check(check_id: OutputCheckId) -> str:
    return check_id.replace("_", " ").title()


def _require_run_dir(context: StepContext) -> Path:
    root = context.run_dir or context.effective_root
    if root is None:
        return Path("__missing_run_dir__")
    return root


def _root_file(context: StepContext, relative_path: str) -> Path:
    root = context.effective_root or context.run_dir or Path("__missing_output_root__")
    return root / relative_path


def _load_json_object(path: Path, kind: str) -> tuple[dict[str, Any] | None, list[CheckFinding]]:
    findings: list[CheckFinding] = []
    if not path.exists() or path.is_dir():
        return None, [_missing(path, kind, f"{kind} artifact is missing.")]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [
            _finding(
                "error",
                "artifact_invalid_json",
                f"{kind} artifact is not valid JSON: {exc}",
                path=str(path),
                artifact_kind=kind,
            )
        ]
    if not isinstance(raw, dict):
        return None, [
            _finding(
                "error",
                "artifact_not_json_object",
                f"{kind} artifact must contain a JSON object.",
                path=str(path),
                artifact_kind=kind,
            )
        ]
    return raw, findings


def _load_json_list(path: Path, kind: str) -> tuple[list[Any] | None, list[CheckFinding]]:
    if not path.exists() or path.is_dir():
        return None, [_missing(path, kind, f"{kind} artifact is missing.")]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [
            _finding(
                "error",
                "artifact_invalid_json",
                f"{kind} artifact is not valid JSON: {exc}",
                path=str(path),
                artifact_kind=kind,
            )
        ]
    if not isinstance(raw, list):
        return None, [
            _finding(
                "error",
                "artifact_not_json_list",
                f"{kind} artifact must contain a JSON list.",
                path=str(path),
                artifact_kind=kind,
            )
        ]
    return raw, []


def _read_model(
    path: Path,
    model: type[ModelT],
    kind: str,
) -> tuple[ModelT | None, list[CheckFinding]]:
    if not path.exists() or path.is_dir():
        return None, [_missing(path, kind, f"{kind} artifact is missing.")]
    try:
        return read_json_artifact(path, model), []
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        return None, [
            _finding(
                "error",
                "artifact_schema_invalid",
                f"{kind} artifact failed typed validation: {exc}",
                path=str(path),
                artifact_kind=kind,
            )
        ]


def _binary_file_check(
    check_id: OutputCheckId,
    command_kind: CommandKind,
    context: StepContext,
    relative_path: str,
    label: str,
) -> OutputCheck:
    path = _root_file(context, relative_path)
    findings: list[CheckFinding] = []
    if not path.exists() or path.is_dir():
        findings.append(_missing(path, check_id, f"{relative_path} is missing."))
    elif path.stat().st_size <= 0:
        findings.append(
            _finding(
                "error",
                "artifact_empty",
                f"{relative_path} is empty.",
                path=str(path),
                artifact_kind=check_id,
            )
        )
    return _output_from_path(check_id, command_kind, label, path, findings)


def _score_status_findings(
    score: DiscoveryScore,
    findings: list[CheckFinding],
    *,
    path: Path,
    expected_gate: str | None,
) -> None:
    if score.status != "passed":
        findings.append(
            _finding(
                "error",
                "score_not_passed",
                "score status must be passed to unlock downstream steps",
                path=str(path),
                expected="passed",
                actual=score.status,
            )
        )
    if expected_gate:
        matching_gates = [gate for gate in score.gates if gate.name == expected_gate]
        if not matching_gates:
            findings.append(
                _finding(
                    "error",
                    "score_wrong_gate",
                    "score does not contain the expected gate",
                    path=str(path),
                    expected=expected_gate,
                    actual=[gate.name for gate in score.gates],
                )
            )
        elif not any(gate.status == "passed" for gate in matching_gates):
            findings.append(
                _finding(
                    "error",
                    "score_gate_not_passed",
                    "expected gate did not pass in score artifact",
                    path=str(path),
                    expected="passed",
                    actual=[gate.status for gate in matching_gates],
                )
            )


def _score_metadata(score: DiscoveryScore | None) -> dict[str, Any]:
    if score is None:
        return {}
    return {
        "candidate_id": score.candidate_id,
        "status": score.status,
        "seed_split": score.seed_split,
        "scenario": score.scenario,
        "primary_metric": score.primary_metric,
        "gate_names": [gate.name for gate in score.gates],
        "metric_value": score.metrics.get(score.primary_metric),
    }


def _candidate_store_nodes(context: StepContext) -> list[Mapping[str, Any]]:
    root = context.run_dir or context.effective_root
    if root is None:
        return []
    path = root / "candidate_store.json"
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, Mapping)]


def _candidate_store_node(context: StepContext) -> Mapping[str, Any] | None:
    if context.candidate_node_id is None:
        return None
    return next(
        (
            node
            for node in _candidate_store_nodes(context)
            if node.get("node_id") == context.candidate_node_id
        ),
        None,
    )


def _expected_evaluator_candidate_id(context: StepContext) -> str | None:
    if context.candidate_id:
        return context.candidate_id
    node = _candidate_store_node(context)
    value = node.get("evaluator_candidate_id") if node is not None else None
    return str(value) if isinstance(value, str) and value.strip() else None


def _score_path(context: StepContext) -> Path:
    if context.score_path is not None:
        return _resolve_run_path(context, context.score_path)
    node = _candidate_store_node(context)
    if node is not None and isinstance(node.get("score_path"), str):
        return _resolve_run_path(context, Path(str(node["score_path"])))
    root = context.effective_root or context.run_dir or Path("__missing_output_root__")
    candidates = [
        root / "score.json",
        root / "evaluations" / str(context.candidate_node_id or "") / "score.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    paths = sorted(root.rglob("score.json")) if root.exists() else []
    return paths[0] if paths else root / "score.json"


def _candidate_record_path(context: StepContext) -> Path:
    if context.candidate_record_path is not None:
        return _resolve_run_path(context, context.candidate_record_path)
    node = _candidate_store_node(context)
    if node is not None and isinstance(node.get("candidate_record_path"), str):
        return _resolve_run_path(context, Path(str(node["candidate_record_path"])))
    score_path = _score_path(context)
    sibling = score_path.with_name("candidate_record.json")
    if sibling.exists():
        return sibling
    root = context.effective_root or context.run_dir or Path("__missing_output_root__")
    paths = sorted(root.rglob("candidate_record.json")) if root.exists() else []
    return paths[0] if paths else root / "candidate_record.json"


def _review_record_path(context: StepContext) -> Path:
    if context.review_path is not None:
        return _resolve_run_path(context, context.review_path)
    root = context.effective_root or context.run_dir or Path("__missing_output_root__")
    if root.is_file():
        return root
    paths = sorted((root / "reviews").glob("*.json")) if (root / "reviews").exists() else []
    if not paths and root.exists():
        paths = sorted(root.rglob("*review*.json"))
    return _latest_path(paths) or root / "reviews" / "review.json"


def _task_packet_path(context: StepContext) -> Path:
    if context.task_packet_path is not None:
        return _resolve_run_path(context, context.task_packet_path)
    root = _require_run_dir(context)
    paths = sorted((root / "task_packets").glob("task_*.json"))
    return _latest_path(paths) or root / "task_packets" / "task.json"


def _trainable_workflow_path(context: StepContext) -> Path:
    root = context.effective_root or context.run_dir or Path("__missing_output_root__")
    if context.candidate_node_id is not None:
        return root / "trainable_checkpoints" / context.candidate_node_id / "workflow.json"
    workflow_root = root / "trainable_checkpoints"
    paths = sorted(workflow_root.glob("*/workflow.json")) if workflow_root.exists() else []
    return _latest_path(paths) or workflow_root / "missing" / "workflow.json"


def _checkpoint_candidate_path(
    context: StepContext,
    workflow: TrainableCheckpointWorkflowArtifact | None,
) -> Path:
    if workflow is not None and workflow.checkpoint_candidate_path:
        return _resolve_run_path(context, Path(workflow.checkpoint_candidate_path))
    root = context.effective_root or context.run_dir or Path("__missing_output_root__")
    node_id = context.candidate_node_id or (
        workflow.candidate_node_id if workflow is not None else "missing"
    )
    return root / "candidates" / node_id / "checkpoint_candidate.py"


def _latest_selector_path(root: Path) -> Path:
    paths = sorted((root / "selector").glob("selector_*.json"))
    return _latest_path(paths) or root / "selector" / "selector.json"


def _champion_review_path(context: StepContext) -> Path:
    root = context.effective_root or context.run_dir or Path("__missing_output_root__")
    direct = root / "champion_review.json"
    if direct.exists() or context.output_root is not None:
        return direct
    if context.candidate_node_id:
        candidate_path = root / context.candidate_node_id / "champion_review.json"
        if candidate_path.exists():
            return candidate_path
    paths = sorted(root.rglob("champion_review.json")) if root.exists() else []
    return _latest_path(paths) or direct


def _latest_glob(root: Path, pattern: str) -> Path:
    paths = sorted(root.glob(pattern)) if root.exists() else []
    return _latest_path(paths) or root / pattern.replace("*", "missing")


def _latest_path(paths: Sequence[Path]) -> Path | None:
    if not paths:
        return None
    return max(paths, key=lambda path: (path.stat().st_mtime_ns, path.name))


def _resolve_run_path(context: StepContext, path: Path) -> Path:
    if path.is_absolute():
        return path
    root = context.run_dir or context.effective_root
    if root is not None and (root / path).exists():
        return root / path
    return path


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _workflow_config_path(context: StepContext, command_kind: CommandKind) -> Path | None:
    if command_kind in context.workflow_config_paths:
        return context.workflow_config_paths[command_kind]
    return _DEFAULT_WORKFLOW_CONFIGS.get(command_kind)


def _workflow_credential_names(workflow_config: Path | None) -> list[str]:
    if workflow_config is None or not workflow_config.exists():
        return ["inf_key"]
    try:
        config = load_deep_agents_workflow_config(workflow_config)
    except Exception:
        return ["inf_key"]
    names = {
        profile.credential_env
        for profile in config.llms.values()
        if profile.credential_env is not None and profile.credential_env.strip()
    }
    return sorted(names)


def _discovery_config_path_from_run(run_dir: Path | None) -> Path | None:
    if run_dir is None:
        return None
    for path in (
        run_dir / "run_summary.json",
        run_dir / "manifest.json",
        run_dir / "resolved_config.json",
    ):
        payload, findings = _load_json_object(path, "discovery_config_ref")
        if findings or payload is None:
            continue
        for key in ("discovery_config", "discovery_config_path", "config_path", "config"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                candidate = Path(value)
                if not candidate.is_absolute() and not candidate.exists():
                    candidate = run_dir / candidate
                return candidate
        paths = payload.get("paths")
        if isinstance(paths, Mapping):
            value = paths.get("discovery_config") or paths.get("config_path")
            if isinstance(value, str) and value.strip():
                candidate = Path(value)
                if not candidate.is_absolute() and not candidate.exists():
                    candidate = run_dir / candidate
                return candidate
    return None


@dataclass(frozen=True)
class _HiddenSeedLookup:
    available: bool
    seed_ids: tuple[int, ...] = ()
    reason: str = "Cannot verify hidden promotion seed redaction."


def _hidden_seed_unavailable(reason: str) -> _HiddenSeedLookup:
    return _HiddenSeedLookup(
        available=False,
        reason=f"Cannot verify hidden promotion seed redaction: {reason}.",
    )


def _hidden_seed_ids(context: StepContext) -> _HiddenSeedLookup:
    config_path = context.discovery_config_path or _discovery_config_path_from_run(context.run_dir)
    if config_path is not None and config_path.exists():
        try:
            config = load_discovery_config(config_path)
            seed_bundle = load_seed_bundle(config.seeds.promotion)
            seed_ids = tuple(int(seed) for seed in seed_bundle.seed_ids)
            if not seed_ids:
                return _hidden_seed_unavailable("promotion seed bundle is empty")
            return _HiddenSeedLookup(available=True, seed_ids=seed_ids)
        except Exception:
            return _hidden_seed_ids_from_yaml(config_path)
    return _hidden_seed_unavailable("discovery config path is unavailable")


def _hidden_seed_ids_from_yaml(config_path: Path) -> _HiddenSeedLookup:
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return _hidden_seed_unavailable(f"{config_path} is unreadable")
    if not isinstance(raw, dict):
        return _hidden_seed_unavailable(f"{config_path} is malformed")
    seeds = raw.get("seeds")
    if not isinstance(seeds, Mapping) or not isinstance(seeds.get("promotion"), str):
        return _hidden_seed_unavailable(f"{config_path} has no promotion seed bundle")
    promotion = Path(str(seeds["promotion"]))
    if not promotion.is_absolute() and not promotion.exists():
        promotion = config_path.parent / promotion
    try:
        bundle = yaml.safe_load(promotion.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return _hidden_seed_unavailable(f"promotion seed bundle {promotion} is unreadable")
    if not isinstance(bundle, Mapping) or not isinstance(bundle.get("seed_ids"), list):
        return _hidden_seed_unavailable(f"promotion seed bundle {promotion} has no seed_ids list")
    seed_ids = tuple(int(seed) for seed in bundle["seed_ids"])
    if not seed_ids:
        return _hidden_seed_unavailable(f"promotion seed bundle {promotion} is empty")
    return _HiddenSeedLookup(available=True, seed_ids=seed_ids)


def _hidden_seed_leak_findings(path: Path, context: StepContext, kind: str) -> list[CheckFinding]:
    if not path.exists() or path.is_dir():
        return []
    lookup = _hidden_seed_ids(context)
    if not lookup.available or not lookup.seed_ids:
        return [
            _finding(
                "error",
                "hidden_seed_scan_unavailable",
                lookup.reason,
                path=str(path),
                artifact_kind=kind,
            )
        ]
    leaked = find_seed_id_leaks(path.read_text(encoding="utf-8", errors="ignore"), lookup.seed_ids)
    if not leaked:
        return []
    return [
        _finding(
            "error",
            "hidden_seed_leak",
            f"{kind} artifact leaks hidden promotion seed IDs.",
            path=str(path),
            artifact_kind=kind,
            actual=leaked,
        )
    ]


__all__ = [
    "DISCOVERY_CONSOLE_BLUEPRINTS",
    "FULL_CONSOLE_WORKFLOWS",
    "SMOKE_TS1_WORKFLOWS",
    "ArtifactEvidence",
    "CheckFinding",
    "CheckStatus",
    "ConsoleStepLaunchSpec",
    "InputCheck",
    "OutputCheck",
    "PreflightCheck",
    "PromotionSelectionResolution",
    "StepBlueprint",
    "StepContext",
    "StepReadiness",
    "blueprint_by_id",
    "build_discovery_console_step_launch_spec",
    "build_smoke_and_ts1_step_launch_spec",
    "full_console_blueprints",
    "promotion_candidate_node_id_for_preview",
    "resolve_all_step_readiness",
    "resolve_input_check",
    "resolve_preflight_checks",
    "resolve_promotion_candidate_selection",
    "resolve_step_readiness",
    "smoke_and_ts1_console_blueprints",
    "validate_command_outputs",
    "validate_idea_selection_event",
    "validate_output_check",
]
