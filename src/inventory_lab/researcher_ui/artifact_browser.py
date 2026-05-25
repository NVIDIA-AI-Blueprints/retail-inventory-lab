"""Read-only discovery and evaluation artifact browser data model.

The browser is downstream of persisted artifacts. It never constructs a
simulator, launches commands, mutates configs, writes artifacts, or computes
policy ranking semantics.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from inventory_lab.discovery.artifacts import (
    DiscoveryArtifactRefError,
    normalize_artifact_path_for_storage,
)
from inventory_lab.discovery.models import CandidateRecord, DiscoveryScore
from inventory_lab.researcher_ui.discovery_console import (
    StepContext,
    StepReadiness,
    resolve_all_step_readiness,
)
from inventory_lab.researcher_ui.launch_preview import (
    LaunchPreview,
    build_dashboard_preview,
    build_discover_promote_preview,
    build_discover_run_preview,
    build_discover_trainable_checkpoint_preview,
    redact_for_ui,
)

ArtifactKind = Literal["json", "jsonl", "text", "binary"]
RunKind = Literal["discovery", "evaluation"]
IssueSeverity = Literal["info", "warning", "error"]
PromotionReadinessStatus = Literal["ready", "warning", "blocked"]

DISCOVERY_JSON_ARTIFACTS = (
    "manifest.json",
    "resolved_config.json",
    "candidate_store.json",
    "experiment_tree.json",
    "automated_review.json",
    "run_summary.json",
    "throughput_summary.json",
    "scheduler_summary.json",
    "queue_summary.json",
    "champion_review.json",
)
DISCOVERY_JSONL_ARTIFACTS = ("journal.jsonl",)
DISCOVERY_TEXT_ARTIFACTS = ("champion_pr.md",)
EVALUATION_REQUIRED_ARTIFACTS = ("summary.json", "episodes.parquet", "node_sku_kpis.parquet")
EVALUATION_OPTIONAL_JSON_ARTIFACTS = ("manifest.json", "resolved_config.json", "score.json")

_SKIP_SCAN_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "configs",
    "src",
    "tests",
}


@dataclass(frozen=True)
class ArtifactIssue:
    """Non-fatal artifact diagnostic for display and tests."""

    severity: IssueSeverity
    message: str
    path: str | None = None


@dataclass(frozen=True)
class ArtifactPreview:
    """A parsed or listed artifact."""

    name: str
    path: str
    kind: ArtifactKind
    exists: bool
    content: Any | None = None
    redacted: bool = False
    issues: tuple[ArtifactIssue, ...] = ()


@dataclass(frozen=True)
class CandidatePreview:
    """Read-only candidate artifact summary."""

    candidate_id: str
    status: str
    seed_split: str
    scenario: str | None
    primary_metric: str | None
    primary_metric_value: float | None
    failure_category: str | None
    failure_reason: str | None
    representation: str | None
    family: str | None
    score: ArtifactPreview | None
    record: ArtifactPreview | None
    gates: tuple[dict[str, Any], ...] = ()
    baseline_comparisons: tuple[dict[str, Any], ...] = ()
    artifact_paths: tuple[str, ...] = ()
    node_id: str | None = None
    generation: int | None = None
    mutation_kind: str | None = None
    parent_ids: tuple[str, ...] = ()
    hypothesis: str | None = None
    runtime_sec: float | None = None
    peak_memory_bytes: int | None = None
    baseline_delta: float | None = None
    baseline_percent_delta: float | None = None
    common_random_numbers: bool | None = None
    kpi_metrics: tuple[tuple[str, float], ...] = ()
    journal_events: tuple[JournalEventPreview, ...] = ()


@dataclass(frozen=True)
class JournalEventPreview:
    """Candidate-scoped journal event for lineage and mutation history."""

    event_type: str
    timestamp: str | None
    summary: str


@dataclass(frozen=True)
class ExperimentNodePreview:
    """Read-only experiment-tree node summary for the workbench."""

    node_id: str
    node_type: str
    status: str
    candidate_node_id: str | None
    evaluator_candidate_id: str | None
    seed_split: str | None
    scenario: str | None
    gate_name: str | None
    command: str | None
    primary_metric_value: float | None
    baseline_delta: float | None
    runtime_sec: float | None
    peak_memory_bytes: int | None
    failure_category: str | None
    artifact_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class PromotionChecklistItem:
    """Derived human-review readiness item for one promotion package."""

    label: str
    status: PromotionReadinessStatus
    message: str


@dataclass(frozen=True)
class PromotionReviewPackage:
    """Read-only promotion package assembled by ``discover-promote``."""

    candidate_node_id: str
    evaluator_candidate_id: str | None
    status: str
    human_review_required: bool
    human_decision_present: bool
    review: ArtifactPreview
    pr_draft: ArtifactPreview | None
    mdp_summary: str | None
    declared_mdp_changes: tuple[str, ...]
    mdp_declaration: dict[str, Any]
    seed_policy: dict[str, Any]
    baseline_comparisons: tuple[dict[str, Any], ...]
    kpi_decomposition: tuple[tuple[str, Any], ...]
    runtime_memory: dict[str, Any]
    evidence: tuple[dict[str, Any], ...]
    validation_commands: tuple[str, ...]
    failure_modes: tuple[str, ...]
    risks: tuple[str, ...]
    promotion_findings: tuple[dict[str, Any], ...]
    source_artifacts: tuple[tuple[str, str], ...]
    checklist: tuple[PromotionChecklistItem, ...]


@dataclass(frozen=True)
class OpsAlert:
    """Operational alert derived from orchestration artifacts."""

    severity: IssueSeverity
    category: str
    message: str
    evidence_path: str | None = None


@dataclass(frozen=True)
class OpsTelemetryRecord:
    """Model, NAT, or agent workflow telemetry from explicit audit artifacts."""

    source_name: str
    source_path: str
    status: str
    model_profile: str | None = None
    endpoint_class: str | None = None
    latency_ms: float | None = None
    retry_count: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    tool_call_count: int | None = None
    failure_count: int = 0


@dataclass(frozen=True)
class OpsLaunchRecord:
    """Launch audit state from explicit ``ui_launch_request`` artifacts."""

    source_name: str
    source_path: str
    audit_id: str
    surface: str | None
    command_kind: str | None
    command_preview: tuple[str, ...]
    permission_state: str
    dry_run_status: str
    execution_status: str
    output_root: str | None = None
    expected_outputs: tuple[str, ...] = ()
    replay_command: tuple[str, ...] = ()
    launch_kind: str | None = None
    service_endpoint: dict[str, Any] | None = None
    allow_blocked: bool | None = None
    interactive_allowed: bool | None = None
    redaction_applied: bool | None = None
    leak_scan_status: str | None = None
    started_at: str | None = None
    completed_at: str | None = None


@dataclass(frozen=True)
class OpsThroughputView:
    """Read-only ops and throughput summary for one discovery run."""

    throughput_artifact: ArtifactPreview | None
    run_summary_artifact: ArtifactPreview | None
    scenario: str | None
    primary_metric: str | None
    execution: dict[str, Any]
    scheduler: dict[str, Any]
    queue_counts: dict[str, int]
    evaluated_count: int | None
    evaluated_this_run: int | None
    passed_count: int | None
    failed_count: int | None
    valid_rate: float | None
    timeout_rate: float | None
    failure_categories: dict[str, int]
    failure_domains: dict[str, int]
    diversity: dict[str, Any]
    candidates_per_hour: float | None
    gpu_runtime_sec_total: float | None
    gpu_hours_per_valid_candidate: float | None
    runtime: dict[str, Any]
    memory: dict[str, Any]
    gpu_visibility: dict[str, Any]
    scheduler_artifacts: tuple[ArtifactPreview, ...]
    gate_timings: tuple[dict[str, Any], ...]
    hardware: tuple[dict[str, Any], ...]
    telemetry: tuple[OpsTelemetryRecord, ...]
    launch_records: tuple[OpsLaunchRecord, ...]
    artifact_links: tuple[tuple[str, str], ...]
    alerts: tuple[OpsAlert, ...]


@dataclass(frozen=True)
class ArtifactRun:
    """One browsable run directory."""

    run_id: str
    kind: RunKind
    path: Path
    status_counts: dict[str, int] = field(default_factory=dict)
    seed_split_counts: dict[str, int] = field(default_factory=dict)
    failure_categories: dict[str, int] = field(default_factory=dict)
    artifacts: tuple[ArtifactPreview, ...] = ()
    candidates: tuple[CandidatePreview, ...] = ()
    experiment_nodes: tuple[ExperimentNodePreview, ...] = ()
    promotion_packages: tuple[PromotionReviewPackage, ...] = ()
    console_readiness: tuple[StepReadiness, ...] = ()
    dashboard_command: tuple[str, ...] = ()
    launch_previews: tuple[LaunchPreview, ...] = ()
    issues: tuple[ArtifactIssue, ...] = ()

    @property
    def key(self) -> str:
        """Stable UI key for callbacks."""
        return f"{self.kind}:{self.path.as_posix()}"


@dataclass(frozen=True)
class ArtifactBrowserState:
    """All runs found under a root."""

    root: Path
    runs: tuple[ArtifactRun, ...] = ()
    issues: tuple[ArtifactIssue, ...] = ()

    def get_run(self, key: str | None) -> ArtifactRun | None:
        """Return the selected run or the first available run."""
        if not self.runs:
            return None
        if key is None:
            return self.runs[0]
        for run in self.runs:
            if run.key == key:
                return run
        return self.runs[0]


def load_browser_state(root: str | Path = "artifacts") -> ArtifactBrowserState:
    """Scan artifact roots and return read-only run summaries."""
    artifact_root = Path(root)
    issues: list[ArtifactIssue] = []
    if not artifact_root.exists():
        return ArtifactBrowserState(
            root=artifact_root,
            issues=(
                ArtifactIssue(
                    "warning",
                    "Artifact root does not exist; no runs were found.",
                    str(artifact_root),
                ),
            ),
        )

    runs: list[ArtifactRun] = []
    seen: set[Path] = set()

    for run_dir in _iter_discovery_run_dirs(artifact_root):
        resolved = run_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        runs.append(load_discovery_run(run_dir))

    for run_dir in _iter_evaluation_run_dirs(artifact_root):
        resolved = run_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        runs.append(load_evaluation_run(run_dir))

    runs.sort(key=lambda run: (run.kind, run.path.as_posix()))
    if not runs:
        issues.append(
            ArtifactIssue(
                "warning",
                "No discovery or dashboard-ready evaluation runs were found.",
                str(artifact_root),
            )
        )
    return ArtifactBrowserState(root=artifact_root, runs=tuple(runs), issues=tuple(issues))


def load_discovery_run(run_dir: str | Path) -> ArtifactRun:
    """Load one discovery run directory without mutating it."""
    path = Path(run_dir)
    issues: list[ArtifactIssue] = []
    artifacts: list[ArtifactPreview] = []

    for name in DISCOVERY_JSON_ARTIFACTS:
        artifacts.append(
            _load_json_artifact(
                path / name,
                name=name,
                promotion_context=name == "champion_review.json",
            )
        )
    for name in DISCOVERY_JSONL_ARTIFACTS:
        artifacts.append(_load_jsonl_artifact(path / name, name=name))
    for name in DISCOVERY_TEXT_ARTIFACTS:
        artifacts.append(
            _load_text_artifact(
                path / name,
                name=name,
                promotion_context=name == "champion_pr.md",
            )
        )

    for log_path in sorted(path.rglob("*.log"))[:20]:
        artifacts.append(_load_text_artifact(log_path, name=_display_path(log_path, path)))
    for telemetry_path in _iter_ops_artifact_paths(path):
        artifacts.append(
            _load_json_artifact(telemetry_path, name=_display_path(telemetry_path, path))
        )
    for decision_path in _iter_human_decision_paths(path):
        artifacts.append(
            _load_json_artifact(
                decision_path,
                name=_display_path(decision_path, path),
                promotion_context=True,
            )
        )

    candidate_store = _payload_for(artifacts, "candidate_store.json")
    experiment_tree = _payload_for(artifacts, "experiment_tree.json")
    journal_payload = _payload_for(artifacts, "journal.jsonl")
    candidates = _load_candidate_previews(path, candidate_store, journal_payload)
    experiment_nodes = _load_experiment_nodes(path, experiment_tree)
    promotion_packages = _load_promotion_packages(path)
    console_readiness = resolve_all_step_readiness(
        StepContext(
            run_dir=path,
            artifact_root=path.parent,
            discovery_config_path=_discovery_config_path(artifacts, journal_payload),
        )
    )
    artifact_paths = {artifact.path for artifact in artifacts}
    for package in promotion_packages:
        for artifact in (package.review, package.pr_draft):
            if artifact is None or not artifact.exists or artifact.path in artifact_paths:
                continue
            artifacts.append(artifact)
            artifact_paths.add(artifact.path)

    if not any(artifact.exists for artifact in artifacts):
        issues.append(
            ArtifactIssue("warning", "No top-level discovery artifacts found.", str(path))
        )
    if not candidates:
        issues.append(
            ArtifactIssue(
                "warning",
                "No score or candidate record artifacts found.",
                str(path),
            )
        )

    for artifact in artifacts:
        issues.extend(artifact.issues)

    status_counts = Counter(candidate.status for candidate in candidates)
    seed_split_counts = Counter(candidate.seed_split for candidate in candidates)
    failure_categories = Counter(
        candidate.failure_category or "unknown"
        for candidate in candidates
        if candidate.status == "failed"
    )
    run_id = _discovery_run_id(path, artifacts)

    return ArtifactRun(
        run_id=run_id,
        kind="discovery",
        path=path,
        status_counts=dict(sorted(status_counts.items())),
        seed_split_counts=dict(sorted(seed_split_counts.items())),
        failure_categories=dict(sorted(failure_categories.items())),
        artifacts=tuple(artifacts),
        candidates=tuple(candidates),
        experiment_nodes=tuple(experiment_nodes),
        promotion_packages=tuple(promotion_packages),
        console_readiness=console_readiness,
        launch_previews=tuple(
            _discovery_launch_previews(
                path,
                artifacts=artifacts,
                journal_payload=journal_payload,
                candidates=candidates,
                experiment_nodes=experiment_nodes,
            )
        ),
        issues=tuple(issues),
    )


def load_evaluation_run(run_dir: str | Path) -> ArtifactRun:
    """Load one dashboard-ready evaluation result directory."""
    path = Path(run_dir)
    issues: list[ArtifactIssue] = []
    artifacts: list[ArtifactPreview] = []

    for name in EVALUATION_REQUIRED_ARTIFACTS:
        artifact_path = path / name
        if name.endswith(".json"):
            artifacts.append(_load_json_artifact(artifact_path, name=name))
        else:
            artifacts.append(_load_binary_artifact(artifact_path, name=name))
    for name in EVALUATION_OPTIONAL_JSON_ARTIFACTS:
        artifacts.append(_load_json_artifact(path / name, name=name))

    missing = [name for name in EVALUATION_REQUIRED_ARTIFACTS if not (path / name).exists()]
    if missing:
        issues.append(
            ArtifactIssue(
                "warning",
                f"Missing dashboard artifacts: {', '.join(missing)}",
                str(path),
            )
        )

    for artifact in artifacts:
        issues.extend(artifact.issues)

    summary = _payload_for(artifacts, "summary.json")
    run_id = _evaluation_run_id(path, summary)
    status = "dashboard_ready" if not missing else "incomplete"
    dashboard_command = _dashboard_command(path) if not missing else ()
    context_dir = (
        path
        if (path / "score.json").exists() or (path / "candidate_record.json").exists()
        else None
    )

    return ArtifactRun(
        run_id=run_id,
        kind="evaluation",
        path=path,
        status_counts={status: 1},
        artifacts=tuple(artifacts),
        dashboard_command=dashboard_command,
        launch_previews=(build_dashboard_preview(path, context_dir=context_dir),),
        issues=tuple(issues),
    )


def split_candidate_groups(run: ArtifactRun) -> dict[str, list[CandidatePreview]]:
    """Group candidates by seed split while preserving failed candidates."""
    groups: dict[str, list[CandidatePreview]] = {
        "search": [],
        "validation": [],
        "promotion": [],
        "unknown": [],
    }
    for candidate in run.candidates:
        split = candidate.seed_split if candidate.seed_split in groups else "unknown"
        groups[split].append(candidate)
    return groups


def representation_families(run: ArtifactRun) -> tuple[str, ...]:
    """Return representation families present in candidate artifacts."""
    families = {
        candidate.representation
        for candidate in run.candidates
        if candidate.representation is not None
    }
    return tuple(sorted(families))


def candidate_leaderboard(
    run: ArtifactRun,
    *,
    representation: str | None = None,
) -> list[CandidatePreview]:
    """Return candidates sorted by evaluator primary metric while retaining failures."""
    candidates = list(run.candidates)
    if representation is not None:
        candidates = [
            candidate for candidate in candidates if candidate.representation == representation
        ]
    return sorted(
        candidates,
        key=lambda candidate: (
            candidate.primary_metric_value is None,
            candidate.primary_metric_value
            if candidate.primary_metric_value is not None
            else float("inf"),
            candidate.candidate_id,
        ),
    )


def candidate_triage_labels(
    run: ArtifactRun,
    candidate: CandidatePreview,
) -> tuple[str, ...]:
    """Return display-only workbench labels from evaluator artifacts."""
    nodes = _experiment_nodes_for_candidate(run, candidate)
    labels: list[str] = []

    if candidate.status == "failed" or any(node.status == "failed" for node in nodes):
        labels.append("failed")
    if candidate.mutation_kind == "repair":
        labels.append("repaired")
    if any(node.status == "blocked" for node in nodes):
        labels.append("blocked")
    if _has_passed_aggregation(candidate, nodes):
        labels.append("promotion-ready")
    elif _has_baseline_improvement(candidate, nodes):
        labels.append("promising")

    if not labels and candidate.status != "unknown":
        labels.append(candidate.status)
    return tuple(labels)


def experiment_nodes_by_type(
    run: ArtifactRun,
) -> dict[str, list[ExperimentNodePreview]]:
    """Group experiment-tree nodes by stage for workbench rendering."""
    groups: dict[str, list[ExperimentNodePreview]] = {}
    for node in run.experiment_nodes:
        groups.setdefault(node.node_type, []).append(node)
    for nodes in groups.values():
        nodes.sort(
            key=lambda node: (
                node.primary_metric_value is None,
                node.primary_metric_value
                if node.primary_metric_value is not None
                else float("inf"),
                node.node_id,
            )
        )
    return dict(sorted(groups.items()))


def ts1_limitation_messages(run: ArtifactRun) -> tuple[str, ...]:
    """Return TS1 limitation labels required before representation-ranking claims."""
    touches_ts1 = any(candidate.scenario == "test_structure_1" for candidate in run.candidates)
    touches_ts1 = touches_ts1 or any(
        node.scenario == "test_structure_1" for node in run.experiment_nodes
    )
    if not touches_ts1:
        return ()
    return (
        "TS1 representation-ranking claims remain limited until the (s, S) "
        "baseline calibration and candidate-visible observation readiness "
        "questions are closed or explicitly accepted by human review.",
    )


def ops_throughput_view(run: ArtifactRun) -> OpsThroughputView | None:
    """Build the read-only ops view from persisted artifacts."""
    if run.kind != "discovery":
        return None

    artifacts = list(run.artifacts)
    throughput_artifact = _artifact_named(artifacts, "throughput_summary.json")
    run_summary_artifact = _artifact_named(artifacts, "run_summary.json")
    throughput = (
        throughput_artifact.content
        if throughput_artifact is not None and isinstance(throughput_artifact.content, dict)
        else {}
    )
    run_summary = (
        run_summary_artifact.content
        if run_summary_artifact is not None and isinstance(run_summary_artifact.content, dict)
        else {}
    )
    candidate_store = _payload_for(artifacts, "candidate_store.json")
    scheduler_artifacts = tuple(
        artifact
        for artifact in (
            _artifact_named(artifacts, "scheduler_summary.json"),
            _artifact_named(artifacts, "queue_summary.json"),
        )
        if artifact is not None and artifact.exists
    )
    scheduler_payloads = tuple(
        artifact.content
        for artifact in scheduler_artifacts
        if isinstance(artifact.content, Mapping)
    )

    failure_categories = _failure_categories_for_ops(
        throughput.get("failure_categories"),
        run.failure_categories,
        scheduler_payloads=scheduler_payloads,
    )
    queue_counts = _queue_counts_for_ops(
        candidate_store,
        run.status_counts,
        scheduler_payloads=scheduler_payloads,
    )
    gate_timings = _gate_timings_for_ops(run)
    hardware = _hardware_for_ops(run)
    telemetry = _telemetry_records_for_ops(artifacts)
    launch_records = _launch_records_for_ops(artifacts)
    artifact_links = _artifact_links_for_ops(
        throughput_artifact=throughput_artifact,
        run_summary_artifact=run_summary_artifact,
        run_summary=run_summary,
        run=run,
    )
    gpu_visibility = _mapping_or_empty(throughput.get("gpu_visibility"))
    alerts = _ops_alerts(
        throughput_artifact=throughput_artifact,
        run_summary_artifact=run_summary_artifact,
        throughput=throughput,
        queue_counts=queue_counts,
        failure_categories=failure_categories,
        gpu_visibility=gpu_visibility,
        telemetry=telemetry,
        launch_records=launch_records,
    )

    return OpsThroughputView(
        throughput_artifact=throughput_artifact,
        run_summary_artifact=run_summary_artifact,
        scenario=_str_or_none(throughput.get("scenario") or run_summary.get("scenario")),
        primary_metric=_str_or_none(
            throughput.get("primary_metric") or run_summary.get("primary_metric")
        ),
        execution=_mapping_or_empty(throughput.get("execution")),
        scheduler=_scheduler_state_for_ops(scheduler_payloads),
        queue_counts=queue_counts,
        evaluated_count=_int_or_none(
            _first_present(throughput.get("evaluated_count"), run_summary.get("evaluated_count"))
        ),
        evaluated_this_run=_int_or_none(throughput.get("evaluated_this_run")),
        passed_count=_int_or_none(
            _first_present(throughput.get("passed_count"), run_summary.get("passed_count"))
        ),
        failed_count=_int_or_none(
            _first_present(throughput.get("failed_count"), run_summary.get("failed_count"))
        ),
        valid_rate=_float_or_none(throughput.get("valid_rate")),
        timeout_rate=_float_or_none(throughput.get("timeout_rate")),
        failure_categories=failure_categories,
        failure_domains=_failure_domains_for_ops(failure_categories),
        diversity=_mapping_or_empty(throughput.get("diversity")),
        candidates_per_hour=_float_or_none(throughput.get("candidates_per_hour")),
        gpu_runtime_sec_total=_float_or_none(throughput.get("gpu_runtime_sec_total")),
        gpu_hours_per_valid_candidate=_float_or_none(
            throughput.get("gpu_hours_per_valid_candidate")
        ),
        runtime=_mapping_or_empty(throughput.get("runtime")),
        memory=_mapping_or_empty(throughput.get("memory")),
        gpu_visibility=gpu_visibility,
        scheduler_artifacts=scheduler_artifacts,
        gate_timings=gate_timings,
        hardware=hardware,
        telemetry=telemetry,
        launch_records=launch_records,
        artifact_links=artifact_links,
        alerts=alerts,
    )


def artifact_payload_for_display(artifact: ArtifactPreview, *, max_chars: int = 8000) -> str:
    """Format a preview payload for display without reading extra files."""
    if not artifact.exists:
        return "Missing"
    if artifact.content is None:
        return ""
    if isinstance(artifact.content, str):
        return artifact.content[:max_chars]
    return json.dumps(artifact.content, indent=2, sort_keys=True, default=str)[:max_chars]


def _artifact_named(
    artifacts: list[ArtifactPreview],
    name: str,
) -> ArtifactPreview | None:
    for artifact in artifacts:
        if artifact.name == name:
            return artifact
    return None


def _mapping_or_empty(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _failure_categories_for_ops(
    value: Any,
    fallback: Mapping[str, int],
    *,
    scheduler_payloads: tuple[Mapping[str, Any], ...] = (),
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    if isinstance(value, Mapping):
        for key, count in value.items():
            parsed_count = _int_or_none(count)
            if parsed_count is not None:
                counts[str(key)] += parsed_count
    else:
        counts.update({str(key): int(count) for key, count in fallback.items()})
    for payload in scheduler_payloads:
        scheduler_failures = payload.get("failure_categories")
        if not isinstance(scheduler_failures, Mapping):
            continue
        for key, count in scheduler_failures.items():
            parsed_count = _int_or_none(count)
            if parsed_count is not None:
                counts[str(key)] += parsed_count
    return dict(sorted(counts.items()))


def _queue_counts_for_ops(
    candidate_store: Any | None,
    fallback: Mapping[str, int],
    *,
    scheduler_payloads: tuple[Mapping[str, Any], ...] = (),
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for payload in scheduler_payloads:
        for key in ("queue_counts", "status_counts", "queue_state"):
            raw_counts = payload.get(key)
            if not isinstance(raw_counts, Mapping):
                continue
            for status, count in raw_counts.items():
                parsed_count = _int_or_none(count)
                if parsed_count is not None:
                    counts[str(status)] += parsed_count
            if counts:
                return dict(sorted(counts.items()))

    nodes = _candidate_store_index(candidate_store)
    for node in nodes:
        status = str(node.get("status") or "unknown")
        counts[status] += 1
    if not counts:
        counts.update({str(key): int(value) for key, value in fallback.items()})
    return dict(sorted(counts.items()))


def _scheduler_state_for_ops(
    scheduler_payloads: tuple[Mapping[str, Any], ...],
) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for payload in scheduler_payloads:
        scheduler = payload.get("scheduler")
        if isinstance(scheduler, Mapping):
            state.update(dict(scheduler))
        for key in (
            "scheduler_type",
            "scheduler_status",
            "queue_depth",
            "active_workers",
            "failed_workers",
            "pending_count",
            "running_count",
            "completed_count",
            "failed_count",
            "last_heartbeat_at",
        ):
            if key in payload:
                state[key] = payload[key]
    return state


def _gate_timings_for_ops(run: ArtifactRun) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for candidate in run.candidates:
        for gate in candidate.gates:
            rows.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "node_id": candidate.node_id,
                    "gate": gate.get("name") or "unknown_gate",
                    "status": gate.get("status") or "unknown",
                    "runtime_sec": _float_or_none(gate.get("runtime_sec")),
                    "peak_memory_bytes": _int_or_none(gate.get("peak_memory_bytes")),
                    "failure_category": candidate.failure_category,
                    "score_path": candidate.score.path if candidate.score is not None else None,
                }
            )
    rows.sort(
        key=lambda row: (
            row["runtime_sec"] is None,
            row["runtime_sec"] if row["runtime_sec"] is not None else float("inf"),
            str(row["candidate_id"]),
            str(row["gate"]),
        )
    )
    return tuple(rows)


def _hardware_for_ops(run: ArtifactRun) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for candidate in run.candidates:
        score_payload = (
            candidate.score.content
            if candidate.score is not None and isinstance(candidate.score.content, Mapping)
            else {}
        )
        hardware = score_payload.get("hardware") if isinstance(score_payload, Mapping) else None
        if not isinstance(hardware, Mapping):
            continue
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "node_id": candidate.node_id,
                "seed_split": candidate.seed_split,
                "hardware": dict(hardware),
                "score_path": candidate.score.path if candidate.score is not None else None,
            }
        )
    return tuple(rows)


def _telemetry_records_for_ops(
    artifacts: list[ArtifactPreview],
) -> tuple[OpsTelemetryRecord, ...]:
    records: list[OpsTelemetryRecord] = []
    for artifact in artifacts:
        if not artifact.exists or not _is_ops_telemetry_artifact_name(artifact.name):
            continue
        payload = artifact.content if isinstance(artifact.content, Mapping) else {}
        records.append(_telemetry_record_from_payload(artifact, payload))
    records.sort(key=lambda record: (record.source_name, record.source_path))
    return tuple(records)


def _launch_records_for_ops(
    artifacts: list[ArtifactPreview],
) -> tuple[OpsLaunchRecord, ...]:
    records: list[OpsLaunchRecord] = []
    for artifact in artifacts:
        if not artifact.exists:
            continue
        payload = artifact.content if isinstance(artifact.content, Mapping) else {}
        if not _is_ops_launch_artifact_name(artifact.name) and not _is_ui_launch_state_payload(
            payload
        ):
            continue
        command_preview = payload.get("command_preview")
        replay_command = payload.get("replay_command")
        expected_outputs = payload.get("expected_outputs")
        command_meta = payload.get("command_meta")
        meta = command_meta if isinstance(command_meta, Mapping) else {}
        service_endpoint = payload.get("service_endpoint")
        launch_kind = _str_or_none(payload.get("launch_kind") or meta.get("launch_kind"))
        is_service = launch_kind == "service"
        records.append(
            OpsLaunchRecord(
                source_name=artifact.name,
                source_path=artifact.path,
                audit_id=str(
                    payload.get("audit_id") or payload.get("launch_id") or Path(artifact.name).stem
                ),
                surface=_str_or_none(payload.get("surface")),
                command_kind=_str_or_none(payload.get("command_kind")),
                command_preview=tuple(_strings(command_preview)),
                permission_state=str(payload.get("permission_state") or "unknown"),
                dry_run_status=str(payload.get("dry_run_status") or "unknown"),
                execution_status=str(payload.get("execution_status") or "unknown"),
                output_root=(
                    None
                    if is_service
                    else _str_or_none(
                        _first_present(
                            payload.get("output_root"),
                            payload.get("produced_output_root"),
                            payload.get("intended_output_root"),
                        )
                    )
                ),
                expected_outputs=() if is_service else tuple(_strings(expected_outputs)),
                replay_command=tuple(_strings(replay_command)),
                launch_kind=launch_kind,
                service_endpoint=(
                    dict(service_endpoint) if isinstance(service_endpoint, Mapping) else None
                ),
                allow_blocked=_bool_or_none(payload.get("allow_blocked")),
                interactive_allowed=_bool_or_none(
                    _first_present(
                        payload.get("interactive_allowed"),
                        meta.get("interactive_allowed"),
                    )
                ),
                redaction_applied=_bool_or_none(payload.get("redaction_applied")),
                leak_scan_status=_str_or_none(payload.get("leak_scan_status")),
                started_at=_str_or_none(payload.get("started_at")),
                completed_at=_str_or_none(payload.get("completed_at")),
            )
        )
    records.sort(key=lambda record: (record.audit_id, record.source_path))
    return tuple(records)


def _telemetry_record_from_payload(
    artifact: ArtifactPreview,
    payload: Mapping[str, Any],
) -> OpsTelemetryRecord:
    telemetry = _first_mapping(
        payload.get("telemetry"),
        payload.get("nat_telemetry"),
        payload.get("model_telemetry"),
        payload.get("usage"),
    )
    usage = _first_mapping(
        payload.get("usage"),
        payload.get("token_usage"),
        telemetry.get("usage"),
        telemetry.get("token_usage"),
    )
    status = str(payload.get("status") or telemetry.get("status") or "unknown")
    validation_issues = payload.get("validation_issues")
    failure_count = _failure_count_from_telemetry(status, telemetry, validation_issues)
    input_tokens = _int_or_none(
        _first_present(
            usage.get("input_tokens"),
            usage.get("prompt_tokens"),
            telemetry.get("input_tokens"),
            telemetry.get("prompt_tokens"),
        )
    )
    output_tokens = _int_or_none(
        _first_present(
            usage.get("output_tokens"),
            usage.get("completion_tokens"),
            telemetry.get("output_tokens"),
            telemetry.get("completion_tokens"),
        )
    )
    total_tokens = _int_or_none(
        _first_present(
            usage.get("total_tokens"),
            usage.get("tokens_total"),
            usage.get("total"),
            telemetry.get("total_tokens"),
            telemetry.get("tokens_total"),
        )
    )
    if total_tokens is None and (input_tokens is not None or output_tokens is not None):
        total_tokens = (input_tokens or 0) + (output_tokens or 0)

    return OpsTelemetryRecord(
        source_name=artifact.name,
        source_path=artifact.path,
        status=status,
        model_profile=_str_or_none(
            _first_present(
                payload.get("model_profile"),
                payload.get("model"),
                telemetry.get("model_profile"),
                telemetry.get("model"),
            )
        ),
        endpoint_class=_str_or_none(
            _first_present(payload.get("endpoint_class"), telemetry.get("endpoint_class"))
        ),
        latency_ms=_latency_ms_from_telemetry(payload, telemetry),
        retry_count=_int_or_none(
            _first_present(
                payload.get("retry_count"),
                payload.get("retries"),
                telemetry.get("retry_count"),
                telemetry.get("retries"),
            )
        ),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        tool_call_count=_tool_call_count(payload, telemetry),
        failure_count=failure_count,
    )


def _first_mapping(*values: Any) -> dict[str, Any]:
    for value in values:
        if isinstance(value, Mapping):
            return dict(value)
    return {}


def _latency_ms_from_telemetry(
    payload: Mapping[str, Any],
    telemetry: Mapping[str, Any],
) -> float | None:
    latency_ms = _float_or_none(
        _first_present(
            payload.get("latency_ms"),
            payload.get("duration_ms"),
            telemetry.get("latency_ms"),
            telemetry.get("duration_ms"),
        )
    )
    if latency_ms is not None:
        return latency_ms
    latency_sec = _float_or_none(
        _first_present(
            payload.get("latency_sec"),
            payload.get("duration_sec"),
            telemetry.get("latency_sec"),
            telemetry.get("duration_sec"),
        )
    )
    return latency_sec * 1000.0 if latency_sec is not None else None


def _tool_call_count(
    payload: Mapping[str, Any],
    telemetry: Mapping[str, Any],
) -> int | None:
    explicit = _int_or_none(
        _first_present(
            payload.get("tool_call_count"),
            telemetry.get("tool_call_count"),
            telemetry.get("tool_calls_count"),
        )
    )
    if explicit is not None:
        return explicit
    for value in (payload.get("tool_calls"), telemetry.get("tool_calls")):
        if isinstance(value, list):
            return len(value)
    return None


def _failure_count_from_telemetry(
    status: str,
    telemetry: Mapping[str, Any],
    validation_issues: Any,
) -> int:
    failures = _int_or_none(telemetry.get("failure_count"))
    if failures is not None:
        return failures
    count = 1 if status in {"failed", "error", "blocked"} else 0
    if isinstance(validation_issues, list):
        count += sum(
            1
            for issue in validation_issues
            if isinstance(issue, Mapping) and issue.get("severity") == "error"
        )
    telemetry_failures = telemetry.get("failures")
    if isinstance(telemetry_failures, list):
        count += len(telemetry_failures)
    return count


def _artifact_links_for_ops(
    *,
    throughput_artifact: ArtifactPreview | None,
    run_summary_artifact: ArtifactPreview | None,
    run_summary: Mapping[str, Any],
    run: ArtifactRun,
) -> tuple[tuple[str, str], ...]:
    links: dict[str, str] = {}
    if throughput_artifact is not None and throughput_artifact.exists:
        links["throughput_summary"] = throughput_artifact.path
    if run_summary_artifact is not None and run_summary_artifact.exists:
        links["run_summary"] = run_summary_artifact.path
    for artifact_name in ("scheduler_summary.json", "queue_summary.json"):
        artifact = _artifact_named(list(run.artifacts), artifact_name)
        if artifact is not None and artifact.exists:
            links[artifact_name.removesuffix(".json")] = artifact.path
    for key in (
        "candidate_store_path",
        "experiment_tree_path",
        "automated_review_path",
        "throughput_summary_path",
    ):
        value = run_summary.get(key)
        if isinstance(value, str) and value:
            links[key] = value
    for candidate in run.candidates:
        if candidate.score is not None and candidate.score.exists:
            links[f"{candidate.candidate_id}:score"] = candidate.score.path
        if candidate.record is not None and candidate.record.exists:
            links[f"{candidate.candidate_id}:candidate_record"] = candidate.record.path
    return tuple(sorted(links.items()))


def _ops_alerts(
    *,
    throughput_artifact: ArtifactPreview | None,
    run_summary_artifact: ArtifactPreview | None,
    throughput: Mapping[str, Any],
    queue_counts: Mapping[str, int],
    failure_categories: Mapping[str, int],
    gpu_visibility: Mapping[str, Any],
    telemetry: tuple[OpsTelemetryRecord, ...],
    launch_records: tuple[OpsLaunchRecord, ...],
) -> tuple[OpsAlert, ...]:
    alerts: list[OpsAlert] = []
    if throughput_artifact is None or not throughput_artifact.exists:
        alerts.append(
            OpsAlert(
                "warning",
                "missing_throughput_summary",
                "throughput_summary.json is missing; ops metrics are incomplete",
            )
        )
    if run_summary_artifact is None or not run_summary_artifact.exists:
        alerts.append(
            OpsAlert(
                "warning",
                "missing_run_summary",
                "run_summary.json is missing; run-level links are incomplete",
            )
        )

    valid_rate = _float_or_none(throughput.get("valid_rate"))
    if valid_rate is not None and valid_rate < 0.5:
        alerts.append(
            OpsAlert(
                "warning",
                "invalid_candidate_rate",
                f"valid rate is {_rate_label(valid_rate)}, below the 50% ops threshold",
                throughput_artifact.path if throughput_artifact is not None else None,
            )
        )

    timeout_rate = _float_or_none(throughput.get("timeout_rate"))
    if timeout_rate is not None and timeout_rate >= 0.25:
        alerts.append(
            OpsAlert(
                "warning",
                "timeout_rate",
                f"timeout rate is {_rate_label(timeout_rate)}, at or above 25%",
                throughput_artifact.path if throughput_artifact is not None else None,
            )
        )

    active_queue_count = sum(
        count
        for status, count in queue_counts.items()
        if status in {"queued", "pending", "running", "evaluating", "generated"}
    )
    evaluated_this_run = _int_or_none(throughput.get("evaluated_this_run"))
    if active_queue_count > 0 and evaluated_this_run == 0:
        alerts.append(
            OpsAlert(
                "warning",
                "stalled_queue",
                "queue has active work but no candidates evaluated in this run",
                throughput_artifact.path if throughput_artifact is not None else None,
            )
        )

    for category, count in failure_categories.items():
        normalized = category.lower()
        if "memory" in normalized and count > 0:
            alerts.append(
                OpsAlert(
                    "error",
                    "memory_budget",
                    f"{count} memory-budget failure(s) reported",
                    throughput_artifact.path if throughput_artifact is not None else None,
                )
            )
        if "artifact" in normalized and "write" in normalized and count > 0:
            alerts.append(
                OpsAlert(
                    "error",
                    "artifact_write",
                    f"{count} artifact-write failure(s) reported",
                    throughput_artifact.path if throughput_artifact is not None else None,
                )
            )

    if gpu_visibility:
        cuda_available = gpu_visibility.get("cuda_available")
        device_count = _int_or_none(gpu_visibility.get("device_count"))
        if cuda_available is False or device_count == 0:
            alerts.append(
                OpsAlert(
                    "warning",
                    "gpu_visibility",
                    "GPU visibility metadata reports no visible CUDA device",
                    throughput_artifact.path if throughput_artifact is not None else None,
                )
            )

    failed_telemetry = [record for record in telemetry if record.failure_count > 0]
    if failed_telemetry:
        alerts.append(
            OpsAlert(
                "warning",
                "agent_workflow",
                f"{len(failed_telemetry)} agent/model telemetry record(s) report failures",
                failed_telemetry[0].source_path,
            )
        )
    failed_launches = [
        record
        for record in launch_records
        if record.dry_run_status == "failed" or record.execution_status in {"failed", "cancelled"}
    ]
    if failed_launches:
        alerts.append(
            OpsAlert(
                "warning",
                "launch_audit",
                f"{len(failed_launches)} launch audit record(s) report failed or cancelled work",
                failed_launches[0].source_path,
            )
        )
    unapproved_running = [
        record
        for record in launch_records
        if record.execution_status == "running" and record.permission_state != "approved"
    ]
    if unapproved_running:
        alerts.append(
            OpsAlert(
                "error",
                "launch_permission",
                "running launch audit exists without approved permission state",
                unapproved_running[0].source_path,
            )
        )
    return tuple(alerts)


def _failure_domains_for_ops(failure_categories: Mapping[str, int]) -> dict[str, int]:
    domains: Counter[str] = Counter()
    for category, count in failure_categories.items():
        domains[_failure_domain(category)] += count
    return dict(sorted(domains.items()))


def _failure_domain(category: str) -> str:
    normalized = category.lower()
    if any(token in normalized for token in ("scheduler", "queue", "worker", "dispatch")):
        return "scheduler"
    if any(token in normalized for token in ("agent", "nat", "model", "llm", "tool")):
        return "agent_workflow"
    if "artifact" in normalized or "write" in normalized:
        return "artifact_io"
    return "evaluator"


def _rate_label(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def _dashboard_command(path: Path) -> tuple[str, ...]:
    command = ["uv", "run", "inventory-lab", "dashboard", str(path)]
    if (path / "score.json").exists() or (path / "candidate_record.json").exists():
        command.extend(["--context-dir", str(path)])
    return tuple(command)


def _discovery_launch_previews(
    run_dir: Path,
    *,
    artifacts: list[ArtifactPreview],
    journal_payload: Any | None,
    candidates: list[CandidatePreview],
    experiment_nodes: list[ExperimentNodePreview],
) -> list[LaunchPreview]:
    previews: list[LaunchPreview] = []
    config_path = _discovery_config_path(artifacts, journal_payload)
    if config_path is not None:
        previews.append(
            build_discover_run_preview(
                config_path,
                output=run_dir,
                resume=True,
            )
        )
        previews.append(
            build_discover_trainable_checkpoint_preview(
                config_path,
                run_dir=run_dir,
                stage="ts1_ranking_training",
                resume=True,
            )
        )

    promotion_ready = _promotion_ready_node_ids(experiment_nodes)
    for candidate in candidates:
        if candidate.node_id is None or candidate.node_id not in promotion_ready:
            continue
        previews.append(
            build_discover_promote_preview(
                run_dir,
                candidate_node_id=candidate.node_id,
            )
        )
    return previews


def _discovery_config_path(
    artifacts: list[ArtifactPreview],
    journal_payload: Any | None,
) -> str | None:
    for name in ("run_summary.json", "manifest.json", "resolved_config.json"):
        payload = _payload_for(artifacts, name)
        config_path = _config_path_from_mapping(payload)
        if config_path is not None:
            return config_path

    if isinstance(journal_payload, list):
        for row in journal_payload:
            if not isinstance(row, Mapping):
                continue
            payload = row.get("payload")
            config_path = _config_path_from_mapping(payload)
            if config_path is not None:
                return config_path
    return None


def _config_path_from_mapping(payload: Any | None) -> str | None:
    if not isinstance(payload, Mapping):
        return None
    for key in (
        "discovery_config",
        "discovery_config_path",
        "config_path",
        "config",
    ):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    nested = payload.get("paths")
    if isinstance(nested, Mapping):
        value = nested.get("discovery_config") or nested.get("config_path")
        if isinstance(value, str) and value.strip():
            return value
    return None


def _promotion_ready_node_ids(nodes: list[ExperimentNodePreview]) -> set[str]:
    return {
        node.candidate_node_id
        for node in nodes
        if node.candidate_node_id is not None
        and node.node_type == "aggregation"
        and node.status == "passed"
        and node.seed_split == "promotion"
    }


def _load_promotion_packages(run_dir: Path) -> list[PromotionReviewPackage]:
    packages: list[PromotionReviewPackage] = []
    human_decision_candidate_ids = _human_decision_candidate_ids(run_dir)
    for review_path in sorted(run_dir.rglob("champion_review.json")):
        review = _load_json_artifact(
            review_path,
            name=_display_path(review_path, run_dir),
            promotion_context=True,
        )
        pr_path = review_path.with_name("champion_pr.md")
        pr_draft = _load_text_artifact(
            pr_path,
            name=_display_path(pr_path, run_dir),
            promotion_context=True,
        )
        payload = review.content if isinstance(review.content, dict) else {}
        packages.append(
            _promotion_package_from_payload(
                run_dir,
                payload,
                review=review,
                pr_draft=pr_draft,
                human_decision_present=str(payload.get("candidate_node_id"))
                in human_decision_candidate_ids,
            )
        )
    packages.sort(key=lambda package: (package.candidate_node_id, package.review.path))
    return packages


def _promotion_package_from_payload(
    run_dir: Path,
    payload: dict[str, Any],
    *,
    review: ArtifactPreview,
    pr_draft: ArtifactPreview | None,
    human_decision_present: bool,
) -> PromotionReviewPackage:
    mdp_effects = payload.get("mdp_effects")
    mdp_mapping = dict(mdp_effects) if isinstance(mdp_effects, Mapping) else {}
    mdp_declaration = mdp_mapping.get("declaration")
    seed_policy = payload.get("seed_policy")
    runtime_memory = payload.get("runtime_memory")
    source_artifacts = payload.get("source_artifacts")
    kpi_decomposition = payload.get("kpi_decomposition")

    return PromotionReviewPackage(
        candidate_node_id=str(payload.get("candidate_node_id") or review.path),
        evaluator_candidate_id=_str_or_none(payload.get("evaluator_candidate_id")),
        status=str(payload.get("status") or "unknown"),
        human_review_required=payload.get("human_review_required") is True,
        human_decision_present=human_decision_present,
        review=review,
        pr_draft=pr_draft,
        mdp_summary=_str_or_none(mdp_mapping.get("summary")),
        declared_mdp_changes=tuple(_strings(mdp_mapping.get("declared_changes"))),
        mdp_declaration=dict(mdp_declaration) if isinstance(mdp_declaration, Mapping) else {},
        seed_policy=dict(seed_policy) if isinstance(seed_policy, Mapping) else {},
        baseline_comparisons=tuple(_promotion_baseline_comparisons(payload)),
        kpi_decomposition=tuple(
            sorted(kpi_decomposition.items()) if isinstance(kpi_decomposition, Mapping) else ()
        ),
        runtime_memory=dict(runtime_memory) if isinstance(runtime_memory, Mapping) else {},
        evidence=tuple(_dicts(payload.get("evidence"))),
        validation_commands=tuple(_strings(payload.get("validation_commands"))),
        failure_modes=tuple(_strings(payload.get("failure_modes"))),
        risks=tuple(_strings(payload.get("risks"))),
        promotion_findings=tuple(_dicts(payload.get("promotion_findings"))),
        source_artifacts=tuple(
            sorted(
                (str(key), _normalize_ui_artifact_path(run_dir, value, kind=str(key)))
                for key, value in source_artifacts.items()
                if isinstance(value, str)
            )
            if isinstance(source_artifacts, Mapping)
            else ()
        ),
        checklist=tuple(
            _promotion_checklist(
                payload,
                review=review,
                pr_draft=pr_draft,
                human_decision_present=human_decision_present,
            )
        ),
    )


def _promotion_baseline_comparisons(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    comparisons = _dicts(payload.get("baseline_comparisons"))
    if comparisons:
        return comparisons
    for node in _dicts(payload.get("evidence")):
        comparisons.extend(_dicts(node.get("baseline_comparisons")))
    return comparisons


def _promotion_checklist(
    payload: Mapping[str, Any],
    *,
    review: ArtifactPreview,
    pr_draft: ArtifactPreview | None,
    human_decision_present: bool,
) -> list[PromotionChecklistItem]:
    items: list[PromotionChecklistItem] = []
    review_ready = review.exists and isinstance(review.content, dict) and not review.issues
    items.append(
        PromotionChecklistItem(
            "Review Artifact",
            "ready" if review_ready else "blocked",
            "champion_review.json is present and parseable"
            if review_ready
            else "champion_review.json is missing or could not be parsed",
        )
    )

    pr_ready = pr_draft is not None and pr_draft.exists and pr_draft.content not in (None, "")
    items.append(
        PromotionChecklistItem(
            "PR Draft",
            "ready" if pr_ready else "blocked",
            "champion_pr.md draft text is present"
            if pr_ready
            else "champion_pr.md draft text is missing",
        )
    )

    has_held_out = _held_out_promotion_evidence_present(payload)
    items.append(
        PromotionChecklistItem(
            "Held-Out Evidence",
            "ready" if has_held_out else "blocked",
            "held-out promotion evidence is present"
            if has_held_out
            else "missing passed promotion-split held-out evidence",
        )
    )

    has_baselines = bool(_promotion_baseline_comparisons(payload))
    items.append(
        PromotionChecklistItem(
            "Baseline Comparisons",
            "ready" if has_baselines else "blocked",
            "baseline comparisons are present"
            if has_baselines
            else "missing held-out baseline comparisons",
        )
    )

    has_trivial_baseline = _has_trivial_promotion_comparison(payload)
    items.append(
        PromotionChecklistItem(
            "Trivial Policy Comparison",
            "ready" if has_trivial_baseline else "blocked",
            "trivial-policy comparison is present"
            if has_trivial_baseline
            else "missing trivial-policy comparison",
        )
    )

    has_kpis = isinstance(payload.get("kpi_decomposition"), Mapping) and bool(
        payload.get("kpi_decomposition")
    )
    items.append(
        PromotionChecklistItem(
            "KPI Decomposition",
            "ready" if has_kpis else "blocked",
            "KPI decomposition is present" if has_kpis else "missing KPI decomposition",
        )
    )

    findings = _dicts(payload.get("promotion_findings"))
    error_findings = [finding for finding in findings if finding.get("severity") == "error"]
    warning_findings = [finding for finding in findings if finding.get("severity") == "warning"]
    if error_findings:
        status: PromotionReadinessStatus = "blocked"
        message = "; ".join(
            str(finding.get("category") or "promotion error") for finding in error_findings
        )
    elif warning_findings:
        status = "warning"
        message = "; ".join(
            str(finding.get("category") or "promotion warning") for finding in warning_findings
        )
    else:
        status = "ready"
        message = "no promotion package findings are blocking review"
    items.append(PromotionChecklistItem("Promotion Findings", status, message))

    ts1_status, ts1_message = _ts1_readiness_check(payload)
    items.append(PromotionChecklistItem("TS1 Readiness Label", ts1_status, ts1_message))

    human_review = payload.get("human_review_required") is True
    items.append(
        PromotionChecklistItem(
            "Human Review",
            "ready" if human_review else "blocked",
            "human review is required before merge or promotion"
            if human_review
            else "package does not declare required human review",
        )
    )

    items.append(
        PromotionChecklistItem(
            "Human Decision",
            "ready" if human_decision_present else "blocked",
            "explicit human decision record is present"
            if human_decision_present
            else "missing explicit human accept/reject decision record",
        )
    )

    declared_changes = _declared_changes_from_payload(payload)
    items.append(
        PromotionChecklistItem(
            "MDP Boundary",
            "warning" if declared_changes else "ready",
            "declared MDP changes require explicit modeling review"
            if declared_changes
            else "candidate metadata declares no simulator semantic changes",
        )
    )
    return items


def _held_out_promotion_evidence_present(payload: Mapping[str, Any]) -> bool:
    seed_policy = payload.get("seed_policy")
    if (
        isinstance(seed_policy, Mapping)
        and seed_policy.get("held_out_promotion_evidence_present") is True
    ):
        return True
    return any(
        node.get("seed_split") == "promotion" and node.get("status") == "passed"
        for node in _dicts(payload.get("evidence"))
    )


def _has_trivial_promotion_comparison(payload: Mapping[str, Any]) -> bool:
    return any(
        _is_trivial_baseline_id(comparison.get("baseline_id"))
        for comparison in _promotion_baseline_comparisons(payload)
    )


def _is_trivial_baseline_id(value: Any) -> bool:
    baseline_id = str(value or "").lower()
    return "trivial" in baseline_id or "no_order" in baseline_id or "no-order" in baseline_id


def _iter_human_decision_paths(run_dir: Path) -> list[Path]:
    decision_dir = run_dir / "human_decisions"
    if not decision_dir.is_dir():
        return []
    try:
        return sorted(decision_dir.glob("*.json"))
    except OSError:
        return []


def _human_decision_candidate_ids(run_dir: Path) -> set[str]:
    candidate_ids: set[str] = set()
    for decision_path in _iter_human_decision_paths(run_dir):
        try:
            raw = json.loads(decision_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, Mapping):
            continue
        if raw.get("permission_state") != "explicit_human_decision":
            continue
        if raw.get("automation_generated") is not False:
            continue
        candidate_id = raw.get("candidate_id")
        if isinstance(candidate_id, str) and candidate_id:
            candidate_ids.add(candidate_id)
    return candidate_ids


def _ts1_readiness_check(
    payload: Mapping[str, Any],
) -> tuple[PromotionReadinessStatus, str]:
    evidence = _dicts(payload.get("evidence"))
    touches_ts1 = any(node.get("scenario") == "test_structure_1" for node in evidence)
    risk_text = " ".join(_strings(payload.get("risks"))).lower()
    if not touches_ts1:
        return "ready", "not a TS1 promotion package"
    if "ts1" in risk_text and ("baseline calibration" in risk_text or "observation" in risk_text):
        return "warning", "TS1 readiness limitation is visible for human review"
    return "warning", "TS1 package is missing the documented readiness limitation label"


def _declared_changes_from_payload(payload: Mapping[str, Any]) -> list[str]:
    mdp_effects = payload.get("mdp_effects")
    if not isinstance(mdp_effects, Mapping):
        return []
    return _strings(mdp_effects.get("declared_changes"))


def _iter_ops_artifact_paths(run_dir: Path) -> list[Path]:
    patterns = (
        "agent_action_*.json",
        "agent_telemetry*.json",
        "model_telemetry*.json",
        "nat_telemetry*.json",
        "ui_launch_*.json",
    )
    paths: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(run_dir.rglob(pattern))[:40]:
            if path.name in DISCOVERY_JSON_ARTIFACTS or path in seen:
                continue
            paths.append(path)
            seen.add(path)
    for path in _iter_ui_launch_latest_state_paths(run_dir):
        if path in seen:
            continue
        paths.append(path)
        seen.add(path)
    return paths


def _is_ops_telemetry_artifact_name(name: str) -> bool:
    filename = Path(name).name
    prefixes = (
        "agent_action_",
        "agent_telemetry",
        "model_telemetry",
        "nat_telemetry",
    )
    return filename.endswith(".json") and filename.startswith(prefixes)


def _is_ops_launch_artifact_name(name: str) -> bool:
    filename = Path(name).name
    return filename.endswith(".json") and filename.startswith("ui_launch_")


def _is_ui_launch_state_payload(payload: Mapping[str, Any]) -> bool:
    return payload.get("record_kind") == "ui_launch_latest_state"


def _iter_ui_launch_latest_state_paths(run_dir: Path) -> list[Path]:
    paths: list[Path] = []
    registries = (
        run_dir / "ui_launches",
        run_dir.parent / "ui_launches",
        run_dir.parent.parent / "ui_launches",
    )
    seen_registries: set[Path] = set()
    for registry in registries:
        resolved = registry.resolve(strict=False)
        if resolved in seen_registries or not registry.is_dir():
            continue
        seen_registries.add(resolved)
        for path in sorted(registry.glob("*/latest_state.json")):
            if _ui_launch_state_matches_run(path, run_dir):
                paths.append(path)
    return paths


def _ui_launch_state_matches_run(path: Path, run_dir: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, Mapping) or not _is_ui_launch_state_payload(payload):
        return False
    run_resolved = run_dir.resolve(strict=False)
    for key in ("produced_output_root", "intended_output_root", "output_root"):
        value = payload.get(key)
        if not isinstance(value, str) or not value:
            continue
        output_resolved = Path(value).resolve(strict=False)
        if output_resolved == run_resolved or run_resolved in output_resolved.parents:
            return True
    if payload.get("launch_kind") == "service":
        input_ids = payload.get("input_artifact_ids")
        if isinstance(input_ids, list):
            for value in input_ids:
                if not isinstance(value, str) or not value:
                    continue
                if Path(value).resolve(strict=False) == run_resolved:
                    return True
    return False


def _iter_discovery_run_dirs(root: Path) -> list[Path]:
    candidates: list[Path] = []
    root_is_container = (root / "discovery").is_dir() or root.name == "discovery"
    if _looks_like_discovery_run(root) and (
        not root_is_container or _has_top_level_discovery_marker(root)
    ):
        candidates.append(root)

    discovery_root = root if root.name == "discovery" else root / "discovery"
    if discovery_root.is_dir():
        for child in sorted(discovery_root.iterdir()):
            if child.is_dir() and _looks_like_discovery_run(child):
                candidates.append(child)

    for child in _safe_child_dirs(root):
        if child.name in {"discovery", "eval_runs"}:
            continue
        if _looks_like_discovery_run(child):
            candidates.append(child)
    return candidates


def _iter_evaluation_run_dirs(root: Path) -> list[Path]:
    candidates: list[Path] = []
    if _looks_like_evaluation_run(root):
        candidates.append(root)

    scan_roots = [root / "eval_runs", root / "evaluation", root / "results"]
    if root.name not in {"eval_runs", "evaluation", "results"}:
        scan_roots.append(root)
    for scan_root in scan_roots:
        if not scan_root.is_dir():
            continue
        for child in _walk_dirs(scan_root, max_depth=4):
            if _looks_like_evaluation_run(child):
                candidates.append(child)
    return candidates


def _walk_dirs(root: Path, *, max_depth: int) -> list[Path]:
    dirs: list[Path] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        path, depth = stack.pop()
        for child in _safe_child_dirs(path):
            if child.name in _SKIP_SCAN_DIRS:
                continue
            dirs.append(child)
            if depth < max_depth:
                stack.append((child, depth + 1))
    return dirs


def _safe_child_dirs(path: Path) -> list[Path]:
    try:
        return sorted(child for child in path.iterdir() if child.is_dir())
    except OSError:
        return []


def _looks_like_discovery_run(path: Path) -> bool:
    if _has_top_level_discovery_marker(path):
        return True
    return (
        _has_descendant(path, "score.json")
        or _has_descendant(path, "candidate_record.json")
        or _has_descendant(path, "champion_review.json")
    )


def _has_top_level_discovery_marker(path: Path) -> bool:
    markers = (
        "candidate_store.json",
        "journal.jsonl",
        "experiment_tree.json",
        "automated_review.json",
        "run_summary.json",
        "throughput_summary.json",
        "champion_review.json",
        "champion_pr.md",
    )
    return any((path / marker).exists() for marker in markers)


def _looks_like_evaluation_run(path: Path) -> bool:
    return (path / "summary.json").exists() or any(
        (path / name).exists() for name in EVALUATION_REQUIRED_ARTIFACTS[1:]
    )


def _has_descendant(path: Path, filename: str) -> bool:
    try:
        next(path.rglob(filename))
    except (OSError, StopIteration):
        return False
    return True


def _load_json_artifact(
    path: Path,
    *,
    name: str,
    promotion_context: bool = False,
) -> ArtifactPreview:
    if not path.exists():
        return ArtifactPreview(name=name, path=str(path), kind="json", exists=False)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return ArtifactPreview(
            name=name,
            path=str(path),
            kind="json",
            exists=True,
            issues=(ArtifactIssue("warning", f"Could not parse {name}: {exc}", str(path)),),
        )
    redacted, changed = redact_for_ui(payload, promotion_context=promotion_context)
    return ArtifactPreview(
        name=name,
        path=str(path),
        kind="json",
        exists=True,
        content=redacted,
        redacted=changed,
    )


def _load_jsonl_artifact(path: Path, *, name: str) -> ArtifactPreview:
    if not path.exists():
        return ArtifactPreview(name=name, path=str(path), kind="jsonl", exists=False)
    issues: list[ArtifactIssue] = []
    rows: list[Any] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return ArtifactPreview(
            name=name,
            path=str(path),
            kind="jsonl",
            exists=True,
            issues=(ArtifactIssue("warning", f"Could not read {name}: {exc}", str(path)),),
        )
    for idx, line in enumerate(lines[:200], start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            issues.append(
                ArtifactIssue("warning", f"Invalid JSONL line {idx} in {name}: {exc}", str(path))
            )
            continue
        redacted, _changed = redact_for_ui(payload)
        rows.append(redacted)
    if len(lines) > 200:
        issues.append(ArtifactIssue("info", f"{name} preview truncated at 200 lines.", str(path)))
    return ArtifactPreview(
        name=name,
        path=str(path),
        kind="jsonl",
        exists=True,
        content=rows,
        redacted=any(issue.severity == "info" for issue in issues),
        issues=tuple(issues),
    )


def _load_text_artifact(
    path: Path,
    *,
    name: str,
    promotion_context: bool = False,
) -> ArtifactPreview:
    if not path.exists():
        return ArtifactPreview(name=name, path=str(path), kind="text", exists=False)
    try:
        text = path.read_text(encoding="utf-8")[:12000]
    except UnicodeDecodeError:
        text = "<binary or non-UTF-8 text>"
    except OSError as exc:
        return ArtifactPreview(
            name=name,
            path=str(path),
            kind="text",
            exists=True,
            issues=(ArtifactIssue("warning", f"Could not read {name}: {exc}", str(path)),),
        )
    redacted, changed = redact_for_ui(text, promotion_context=promotion_context)
    return ArtifactPreview(
        name=name,
        path=str(path),
        kind="text",
        exists=True,
        content=redacted,
        redacted=changed,
    )


def _load_binary_artifact(path: Path, *, name: str) -> ArtifactPreview:
    if not path.exists():
        return ArtifactPreview(name=name, path=str(path), kind="binary", exists=False)
    try:
        size_bytes = path.stat().st_size
    except OSError:
        size_bytes = None
    return ArtifactPreview(
        name=name,
        path=str(path),
        kind="binary",
        exists=True,
        content={"size_bytes": size_bytes},
    )


def _load_candidate_previews(
    run_dir: Path,
    candidate_store: Any | None,
    journal_payload: Any | None,
) -> list[CandidatePreview]:
    candidates: list[CandidatePreview] = []
    score_paths = sorted(run_dir.rglob("score.json"))
    seen_record_paths: set[Path] = set()
    node_index = _candidate_store_index(candidate_store)
    journal_index = _journal_event_index(journal_payload)

    for score_path in score_paths:
        score_artifact = _load_json_artifact(score_path, name=_display_path(score_path, run_dir))
        score_payload = score_artifact.content if isinstance(score_artifact.content, dict) else {}
        seed_split = str(score_payload.get("seed_split") or "unknown")
        score_artifact = _load_json_artifact(
            score_path,
            name=_display_path(score_path, run_dir),
            promotion_context=seed_split == "promotion",
        )
        score_payload = score_artifact.content if isinstance(score_artifact.content, dict) else {}
        record_path = _candidate_record_path(run_dir, score_path, score_payload)
        record_artifact = None
        record_payload: dict[str, Any] = {}
        if record_path is not None and record_path.exists():
            seen_record_paths.add(record_path)
            record_artifact = _load_json_artifact(
                record_path,
                name=_display_path(record_path, run_dir),
                promotion_context=seed_split == "promotion",
            )
            if isinstance(record_artifact.content, dict):
                record_payload = record_artifact.content

        issues = list(score_artifact.issues)
        issues.extend(_score_validation_issues(score_payload, score_path))
        if record_artifact is not None:
            issues.extend(record_artifact.issues)
            issues.extend(_record_validation_issues(record_payload, record_path))
            record_artifact = _merge_issues(record_artifact, issues) if issues else record_artifact
        elif issues:
            score_artifact = _merge_issues(score_artifact, issues)

        node = _node_for_score(node_index, run_dir, score_path, score_payload)
        candidates.append(
            _candidate_preview_from_payloads(
                run_dir=run_dir,
                score_payload=score_payload,
                record_payload=record_payload,
                score_artifact=score_artifact,
                record_artifact=record_artifact,
                node=node,
                journal_events=_journal_events_for_node(journal_index, node),
            )
        )

    for record_path in sorted(run_dir.rglob("candidate_record.json")):
        if record_path in seen_record_paths:
            continue
        record_artifact = _load_json_artifact(record_path, name=_display_path(record_path, run_dir))
        record_payload = (
            record_artifact.content if isinstance(record_artifact.content, dict) else {}
        )
        issues = list(record_artifact.issues)
        issues.extend(_record_validation_issues(record_payload, record_path))
        if issues:
            record_artifact = _merge_issues(record_artifact, issues)
        candidates.append(
            _candidate_preview_from_payloads(
                run_dir=run_dir,
                score_payload={},
                record_payload=record_payload,
                score_artifact=None,
                record_artifact=record_artifact,
                node=None,
                journal_events=(),
            )
        )

    candidates.sort(key=lambda candidate: (candidate.seed_split, candidate.candidate_id))
    return candidates


def _candidate_preview_from_payloads(
    *,
    run_dir: Path,
    score_payload: dict[str, Any],
    record_payload: dict[str, Any],
    score_artifact: ArtifactPreview | None,
    record_artifact: ArtifactPreview | None,
    node: Mapping[str, Any] | None,
    journal_events: tuple[JournalEventPreview, ...],
) -> CandidatePreview:
    node_payload = node or {}
    candidate_id = str(
        score_payload.get("candidate_id")
        or record_payload.get("candidate_id")
        or node_payload.get("evaluator_candidate_id")
        or node_payload.get("node_id")
        or "unknown_candidate"
    )
    primary_metric = score_payload.get("primary_metric")
    metrics = score_payload.get("metrics") if isinstance(score_payload.get("metrics"), dict) else {}
    primary_metric_value = None
    if primary_metric is not None and primary_metric in metrics:
        primary_metric_value = _float_or_none(metrics[primary_metric])

    baseline_comparisons = tuple(_dicts(score_payload.get("baseline_comparisons")))
    first_baseline = baseline_comparisons[0] if baseline_comparisons else {}
    record_lineage = (
        record_payload.get("lineage") if isinstance(record_payload.get("lineage"), Mapping) else {}
    )
    node_parent_ids = node_payload.get("parent_ids")
    record_parent_ids = (
        record_lineage.get("parent_ids") if isinstance(record_lineage, Mapping) else ()
    )
    artifact_paths = (
        _artifact_paths(run_dir, score_payload)
        + _artifact_paths(run_dir, record_payload)
        + _artifact_paths(run_dir, node_payload)
    )
    return CandidatePreview(
        candidate_id=candidate_id,
        status=str(score_payload.get("status") or node_payload.get("status") or "unknown"),
        seed_split=str(score_payload.get("seed_split") or "unknown"),
        scenario=_str_or_none(score_payload.get("scenario")),
        primary_metric=_str_or_none(primary_metric),
        primary_metric_value=primary_metric_value,
        failure_category=_str_or_none(
            score_payload.get("failure_category") or node_payload.get("failure_category")
        ),
        failure_reason=_str_or_none(
            score_payload.get("failure_reason") or node_payload.get("failure_reason")
        ),
        representation=_str_or_none(
            record_payload.get("representation") or node_payload.get("representation")
        ),
        family=_str_or_none(record_payload.get("family") or node_payload.get("family")),
        score=score_artifact,
        record=record_artifact,
        gates=tuple(_dicts(score_payload.get("gates"))),
        baseline_comparisons=baseline_comparisons,
        artifact_paths=tuple(sorted(set(artifact_paths))),
        node_id=_str_or_none(node_payload.get("node_id")),
        generation=_int_or_none(node_payload.get("generation")),
        mutation_kind=_str_or_none(
            node_payload.get("mutation_kind")
            or (
                record_lineage.get("mutation_kind") if isinstance(record_lineage, Mapping) else None
            )
        ),
        parent_ids=tuple(
            _strings(node_parent_ids if node_parent_ids is not None else record_parent_ids)
        ),
        hypothesis=_str_or_none(node_payload.get("hypothesis") or record_payload.get("hypothesis")),
        runtime_sec=_float_or_none(
            _first_present(score_payload.get("runtime_sec"), node_payload.get("runtime_sec"))
        ),
        peak_memory_bytes=_int_or_none(
            _first_present(
                score_payload.get("peak_memory_bytes"),
                node_payload.get("peak_memory_bytes"),
            )
        ),
        baseline_delta=_float_or_none(first_baseline.get("delta_mean_total_cost")),
        baseline_percent_delta=_float_or_none(first_baseline.get("percent_delta_mean_total_cost")),
        common_random_numbers=_bool_or_none(first_baseline.get("common_random_numbers")),
        kpi_metrics=tuple(_kpi_metrics(metrics)),
        journal_events=journal_events,
    )


def _load_experiment_nodes(
    run_dir: Path,
    experiment_tree: Any | None,
) -> list[ExperimentNodePreview]:
    if isinstance(experiment_tree, Mapping):
        raw_nodes = experiment_tree.get("nodes")
    else:
        raw_nodes = experiment_tree
    if not isinstance(raw_nodes, list):
        return []

    nodes: list[ExperimentNodePreview] = []
    for raw in raw_nodes:
        if not isinstance(raw, Mapping):
            continue
        metrics = raw.get("metrics") if isinstance(raw.get("metrics"), Mapping) else {}
        baseline_comparisons = _dicts(raw.get("baseline_comparisons"))
        first_baseline = baseline_comparisons[0] if baseline_comparisons else {}
        nodes.append(
            ExperimentNodePreview(
                node_id=str(raw.get("node_id") or "unknown_node"),
                node_type=str(raw.get("node_type") or "unknown"),
                status=str(raw.get("status") or "unknown"),
                candidate_node_id=_str_or_none(raw.get("candidate_node_id")),
                evaluator_candidate_id=_str_or_none(raw.get("evaluator_candidate_id")),
                seed_split=_str_or_none(raw.get("seed_split")),
                scenario=_str_or_none(raw.get("scenario")),
                gate_name=_str_or_none(raw.get("gate_name")),
                command=_str_or_none(raw.get("command")),
                primary_metric_value=_float_or_none(metrics.get("mean_total_cost")),
                baseline_delta=_float_or_none(first_baseline.get("delta_mean_total_cost")),
                runtime_sec=_float_or_none(raw.get("runtime_sec")),
                peak_memory_bytes=_int_or_none(raw.get("peak_memory_bytes")),
                failure_category=_str_or_none(raw.get("failure_category")),
                artifact_paths=tuple(sorted(set(_artifact_paths(run_dir, raw)))),
            )
        )
    nodes.sort(key=lambda node: (node.node_type, node.node_id))
    return nodes


def _experiment_nodes_for_candidate(
    run: ArtifactRun,
    candidate: CandidatePreview,
) -> list[ExperimentNodePreview]:
    candidate_keys = {candidate.candidate_id}
    if candidate.node_id is not None:
        candidate_keys.add(candidate.node_id)
    return [
        node
        for node in run.experiment_nodes
        if node.candidate_node_id in candidate_keys or node.evaluator_candidate_id in candidate_keys
    ]


def _has_passed_aggregation(
    candidate: CandidatePreview,
    nodes: list[ExperimentNodePreview],
) -> bool:
    if candidate.status != "passed":
        return False
    return any(node.node_type == "aggregation" and node.status == "passed" for node in nodes)


def _has_baseline_improvement(
    candidate: CandidatePreview,
    nodes: list[ExperimentNodePreview],
) -> bool:
    if candidate.status != "passed":
        return False
    deltas = [candidate.baseline_delta]
    deltas.extend(node.baseline_delta for node in nodes)
    return any(delta is not None and delta < 0 for delta in deltas)


def _payload_for(artifacts: list[ArtifactPreview], name: str) -> Any | None:
    for artifact in artifacts:
        if artifact.name == name and artifact.exists:
            return artifact.content
    return None


def _candidate_store_index(candidate_store: Any | None) -> list[Mapping[str, Any]]:
    if not isinstance(candidate_store, list):
        return []
    return [item for item in candidate_store if isinstance(item, Mapping)]


def _node_for_score(
    nodes: list[Mapping[str, Any]],
    run_dir: Path,
    score_path: Path,
    score_payload: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    score_text = score_path.as_posix()
    score_relative = _display_path(score_path, run_dir)
    candidate_id = str(score_payload.get("candidate_id") or "")
    for node in nodes:
        node_score = str(node.get("score_path") or "")
        normalized_node_score = _normalize_ui_artifact_path(
            run_dir,
            node_score,
            kind="score",
        )
        if node_score and (
            node_score == score_text
            or normalized_node_score == score_relative
            or score_text.endswith(node_score)
            or node_score.endswith(f"{score_path.parent.name}/{score_path.name}")
        ):
            return node
        if candidate_id and str(node.get("evaluator_candidate_id") or "") == candidate_id:
            return node
    return None


def _journal_event_index(
    journal_payload: Any | None,
) -> dict[str, tuple[JournalEventPreview, ...]]:
    if not isinstance(journal_payload, list):
        return {}
    events_by_node: dict[str, list[JournalEventPreview]] = {}
    for row in journal_payload:
        if not isinstance(row, Mapping):
            continue
        payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
        node_id = payload.get("node_id") if isinstance(payload, Mapping) else None
        if not isinstance(node_id, str) or not node_id:
            continue
        event_type = str(row.get("event_type") or "unknown_event")
        events_by_node.setdefault(node_id, []).append(
            JournalEventPreview(
                event_type=event_type,
                timestamp=_str_or_none(row.get("timestamp")),
                summary=_journal_event_summary(event_type, payload),
            )
        )
    return {node_id: tuple(events) for node_id, events in sorted(events_by_node.items())}


def _journal_events_for_node(
    journal_index: Mapping[str, tuple[JournalEventPreview, ...]],
    node: Mapping[str, Any] | None,
) -> tuple[JournalEventPreview, ...]:
    if node is None:
        return ()
    node_id = node.get("node_id")
    if not isinstance(node_id, str):
        return ()
    return journal_index.get(node_id, ())


def _journal_event_summary(event_type: str, payload: Mapping[str, Any]) -> str:
    if event_type == "candidate_generated":
        mutation = payload.get("mutation_kind") or "unknown_mutation"
        representation = payload.get("representation") or "unknown_representation"
        parents = payload.get("parent_ids")
        parent_text = ", ".join(_strings(parents)) if isinstance(parents, list) else "-"
        return f"{mutation}; representation={representation}; parents={parent_text}"
    if event_type == "candidate_evaluation_started":
        candidate_ref = payload.get("candidate_ref") or "<candidate>"
        evaluation_dir = payload.get("evaluation_dir") or "-"
        return f"candidate={candidate_ref}; evaluation_dir={evaluation_dir}"
    if event_type == "candidate_evaluated":
        status = payload.get("status") or "unknown"
        metric = payload.get("primary_metric")
        failure = payload.get("failure_category")
        parts = [f"status={status}"]
        if metric is not None:
            parts.append(f"mean_total_cost={metric}")
        if failure is not None:
            parts.append(f"failure={failure}")
        return "; ".join(parts)
    return ", ".join(f"{key}={value}" for key, value in sorted(payload.items()))


def _candidate_record_path(
    run_dir: Path,
    score_path: Path,
    score_payload: Mapping[str, Any],
) -> Path | None:
    artifacts = score_payload.get("artifacts")
    if isinstance(artifacts, Mapping):
        record = artifacts.get("candidate_record")
        if isinstance(record, str):
            try:
                relative = normalize_artifact_path_for_storage(
                    run_dir,
                    record,
                    kind="candidate_record",
                    allow_directory=False,
                )
            except DiscoveryArtifactRefError:
                relative = None
            if relative is not None:
                return run_dir / relative
    sibling = score_path.parent / "candidate_record.json"
    return sibling if sibling.exists() else None


def _score_validation_issues(payload: dict[str, Any], path: Path) -> list[ArtifactIssue]:
    if not payload:
        return []
    try:
        DiscoveryScore(**payload)
    except ValidationError as exc:
        return [
            ArtifactIssue(
                "warning",
                f"Score schema warning: {exc.errors()[0]['msg']}",
                str(path),
            )
        ]
    return []


def _record_validation_issues(payload: dict[str, Any], path: Path | None) -> list[ArtifactIssue]:
    if not payload or path is None:
        return []
    try:
        CandidateRecord(**payload)
    except ValidationError as exc:
        return [
            ArtifactIssue(
                "warning",
                f"Candidate record schema warning: {exc.errors()[0]['msg']}",
                str(path),
            )
        ]
    return []


def _merge_issues(artifact: ArtifactPreview, issues: list[ArtifactIssue]) -> ArtifactPreview:
    return ArtifactPreview(
        name=artifact.name,
        path=artifact.path,
        kind=artifact.kind,
        exists=artifact.exists,
        content=artifact.content,
        redacted=artifact.redacted,
        issues=tuple(issues),
    )


def _artifact_paths(run_dir: Path, payload: Mapping[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("artifacts", "artifact_paths", "source_artifacts"):
        values = payload.get(key)
        if isinstance(values, Mapping):
            for artifact_key, value in values.items():
                if isinstance(value, str):
                    paths.append(
                        _normalize_ui_artifact_path(run_dir, value, kind=str(artifact_key))
                    )
    return paths


def _normalize_ui_artifact_path(run_dir: Path, value: str, *, kind: str) -> str:
    try:
        return (
            normalize_artifact_path_for_storage(
                run_dir,
                value,
                kind=kind,
                allow_directory=False,
            )
            or value
        )
    except DiscoveryArtifactRefError:
        return value


def _dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _discovery_run_id(path: Path, artifacts: list[ArtifactPreview]) -> str:
    run_summary = _payload_for(artifacts, "run_summary.json")
    if isinstance(run_summary, Mapping):
        run_dir = run_summary.get("run_dir")
        if isinstance(run_dir, str) and run_dir:
            return Path(run_dir).name
    return path.name


def _evaluation_run_id(path: Path, summary: Any | None) -> str:
    if isinstance(summary, Mapping):
        name = summary.get("experiment_name")
        if isinstance(name, str) and name:
            return f"{name}/{path.name}"
    return path.name


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_present(*values: Any) -> Any | None:
    for value in values:
        if value is not None:
            return value
    return None


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _bool_or_none(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _kpi_metrics(metrics: Mapping[str, Any]) -> list[tuple[str, float]]:
    kpi_names = (
        "fill_rate",
        "service_level",
        "lost_sales",
        "inventory_turns",
        "working_capital",
        "working_capital_proxy",
        "var_95",
        "cvar_95",
    )
    values: list[tuple[str, float]] = []
    for name in kpi_names:
        if name not in metrics:
            continue
        parsed = _float_or_none(metrics[name])
        if parsed is not None:
            values.append((name, parsed))
    return values


def _str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


__all__ = [
    "ArtifactBrowserState",
    "ArtifactIssue",
    "ArtifactPreview",
    "ArtifactRun",
    "CandidatePreview",
    "ExperimentNodePreview",
    "JournalEventPreview",
    "OpsAlert",
    "OpsLaunchRecord",
    "OpsTelemetryRecord",
    "OpsThroughputView",
    "artifact_payload_for_display",
    "candidate_leaderboard",
    "candidate_triage_labels",
    "experiment_nodes_by_type",
    "load_browser_state",
    "load_discovery_run",
    "load_evaluation_run",
    "ops_throughput_view",
    "redact_for_ui",
    "representation_families",
    "split_candidate_groups",
    "ts1_limitation_messages",
]
