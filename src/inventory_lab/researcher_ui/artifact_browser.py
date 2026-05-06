"""Read-only discovery and evaluation artifact browser data model.

The browser is downstream of persisted artifacts. It never constructs a
simulator, launches commands, mutates configs, writes artifacts, or computes
policy ranking semantics.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from inventory_lab.discovery.models import CandidateRecord, DiscoveryScore
from inventory_lab.researcher_ui.launch_preview import (
    LaunchPreview,
    build_dashboard_preview,
    build_discover_promote_preview,
    build_discover_run_preview,
)

ArtifactKind = Literal["json", "jsonl", "text", "binary"]
RunKind = Literal["discovery", "evaluation"]
IssueSeverity = Literal["info", "warning", "error"]

DISCOVERY_JSON_ARTIFACTS = (
    "manifest.json",
    "resolved_config.json",
    "candidate_store.json",
    "experiment_tree.json",
    "automated_review.json",
    "run_summary.json",
    "throughput_summary.json",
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
_PROMOTION_NUMBER_RE = re.compile(r"(?<![0-9A-Za-z._-])\d{4,}(?![0-9A-Za-z._-])")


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
        artifacts.append(_load_json_artifact(path / name, name=name))
    for name in DISCOVERY_JSONL_ARTIFACTS:
        artifacts.append(_load_jsonl_artifact(path / name, name=name))
    for name in DISCOVERY_TEXT_ARTIFACTS:
        artifacts.append(_load_text_artifact(path / name, name=name))

    for log_path in sorted(path.rglob("*.log"))[:20]:
        artifacts.append(_load_text_artifact(log_path, name=_display_path(log_path, path)))

    candidate_store = _payload_for(artifacts, "candidate_store.json")
    experiment_tree = _payload_for(artifacts, "experiment_tree.json")
    journal_payload = _payload_for(artifacts, "journal.jsonl")
    candidates = _load_candidate_previews(path, candidate_store, journal_payload)
    experiment_nodes = _load_experiment_nodes(experiment_tree)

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
            candidate
            for candidate in candidates
            if candidate.representation == representation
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


def artifact_payload_for_display(artifact: ArtifactPreview, *, max_chars: int = 8000) -> str:
    """Format a preview payload for display without reading extra files."""
    if not artifact.exists:
        return "Missing"
    if artifact.content is None:
        return ""
    if isinstance(artifact.content, str):
        return artifact.content[:max_chars]
    return json.dumps(artifact.content, indent=2, sort_keys=True, default=str)[:max_chars]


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
    return _has_descendant(path, "score.json") or _has_descendant(path, "candidate_record.json")


def _has_top_level_discovery_marker(path: Path) -> bool:
    markers = (
        "candidate_store.json",
        "journal.jsonl",
        "experiment_tree.json",
        "automated_review.json",
        "run_summary.json",
        "throughput_summary.json",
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


def _load_text_artifact(path: Path, *, name: str) -> ArtifactPreview:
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
    redacted, changed = redact_for_ui(text)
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
        record_path = _candidate_record_path(score_path, score_payload)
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

        node = _node_for_score(node_index, score_path, score_payload)
        candidates.append(
            _candidate_preview_from_payloads(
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
        _artifact_paths(score_payload)
        + _artifact_paths(record_payload)
        + _artifact_paths(node_payload)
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
                record_lineage.get("mutation_kind")
                if isinstance(record_lineage, Mapping)
                else None
            )
        ),
        parent_ids=tuple(
            _strings(node_parent_ids if node_parent_ids is not None else record_parent_ids)
        ),
        hypothesis=_str_or_none(
            node_payload.get("hypothesis") or record_payload.get("hypothesis")
        ),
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
        baseline_percent_delta=_float_or_none(
            first_baseline.get("percent_delta_mean_total_cost")
        ),
        common_random_numbers=_bool_or_none(first_baseline.get("common_random_numbers")),
        kpi_metrics=tuple(_kpi_metrics(metrics)),
        journal_events=journal_events,
    )


def _load_experiment_nodes(experiment_tree: Any | None) -> list[ExperimentNodePreview]:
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
                artifact_paths=tuple(sorted(set(_artifact_paths(raw)))),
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
        if node.candidate_node_id in candidate_keys
        or node.evaluator_candidate_id in candidate_keys
    ]


def _has_passed_aggregation(
    candidate: CandidatePreview,
    nodes: list[ExperimentNodePreview],
) -> bool:
    if candidate.status != "passed":
        return False
    return any(
        node.node_type == "aggregation" and node.status == "passed"
        for node in nodes
    )


def _has_baseline_improvement(
    candidate: CandidatePreview,
    nodes: list[ExperimentNodePreview],
) -> bool:
    if candidate.status != "passed":
        return False
    deltas = [candidate.baseline_delta]
    deltas.extend(node.baseline_delta for node in nodes)
    return any(delta is not None and delta < 0 for delta in deltas)


def redact_for_ui(value: Any, *, promotion_context: bool = False) -> tuple[Any, bool]:
    """Redact held-out promotion seed details from arbitrary artifact payloads."""

    def walk(item: Any, in_promotion: bool) -> tuple[Any, bool]:
        if isinstance(item, Mapping):
            local_promotion = in_promotion or _mapping_is_promotion(item)
            changed = False
            redacted: dict[Any, Any] = {}
            for key, nested in item.items():
                key_text = str(key).lower()
                if local_promotion and _is_sensitive_promotion_key(key_text):
                    redacted[key] = "<hidden>"
                    changed = True
                    continue
                child, child_changed = walk(nested, local_promotion)
                redacted[key] = child
                changed = changed or child_changed
            return redacted, changed
        if isinstance(item, list):
            changed = False
            values: list[Any] = []
            for nested in item:
                child, child_changed = walk(nested, in_promotion)
                values.append(child)
                changed = changed or child_changed
            return values, changed
        if isinstance(item, tuple):
            changed = False
            values = []
            for nested in item:
                child, child_changed = walk(nested, in_promotion)
                values.append(child)
                changed = changed or child_changed
            return tuple(values), changed
        if isinstance(item, str) and in_promotion:
            redacted = _redact_promotion_string(item)
            return redacted, redacted != item
        return item, False

    return walk(value, promotion_context)


def _mapping_is_promotion(item: Mapping[Any, Any]) -> bool:
    split = str(item.get("seed_split") or item.get("split") or "").lower()
    if split == "promotion":
        return True
    visible = item.get("candidate_visible")
    name = str(item.get("name") or item.get("seed_bundle") or "").lower()
    return visible is False and "promotion" in name


def _is_sensitive_promotion_key(key: str) -> bool:
    if key in {"seed_split", "common_random_numbers", "candidate_visible"}:
        return False
    return "seed" in key or "stress" in key or key in {"scenario_path", "scenario_paths"}


def _redact_promotion_string(value: str) -> str:
    lower = value.lower()
    if "hidden" in lower and ("promotion" in lower or "stress" in lower):
        return "<hidden>"
    return _PROMOTION_NUMBER_RE.sub("<hidden-seed-id>", value)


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
    score_path: Path,
    score_payload: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    score_text = score_path.as_posix()
    candidate_id = str(score_payload.get("candidate_id") or "")
    for node in nodes:
        node_score = str(node.get("score_path") or "")
        if node_score and (
            node_score == score_text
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
    return {
        node_id: tuple(events)
        for node_id, events in sorted(events_by_node.items())
    }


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


def _candidate_record_path(score_path: Path, score_payload: Mapping[str, Any]) -> Path | None:
    artifacts = score_payload.get("artifacts")
    if isinstance(artifacts, Mapping):
        record = artifacts.get("candidate_record")
        if isinstance(record, str):
            candidate = Path(record)
            if candidate.exists():
                return candidate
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


def _artifact_paths(payload: Mapping[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("artifacts", "artifact_paths", "source_artifacts"):
        values = payload.get(key)
        if isinstance(values, Mapping):
            for value in values.values():
                if isinstance(value, str):
                    paths.append(value)
    return paths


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
    "artifact_payload_for_display",
    "candidate_leaderboard",
    "candidate_triage_labels",
    "experiment_nodes_by_type",
    "load_browser_state",
    "load_discovery_run",
    "load_evaluation_run",
    "redact_for_ui",
    "representation_families",
    "split_candidate_groups",
    "ts1_limitation_messages",
]
