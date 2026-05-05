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
    dashboard_command: tuple[str, ...] = ()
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
    candidates = _load_candidate_previews(path, candidate_store)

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

    return ArtifactRun(
        run_id=run_id,
        kind="evaluation",
        path=path,
        status_counts={status: 1},
        artifacts=tuple(artifacts),
        dashboard_command=dashboard_command,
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
) -> list[CandidatePreview]:
    candidates: list[CandidatePreview] = []
    score_paths = sorted(run_dir.rglob("score.json"))
    seen_record_paths: set[Path] = set()
    node_index = _candidate_store_index(candidate_store)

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
) -> CandidatePreview:
    candidate_id = str(
        score_payload.get("candidate_id")
        or record_payload.get("candidate_id")
        or (node or {}).get("evaluator_candidate_id")
        or (node or {}).get("node_id")
        or "unknown_candidate"
    )
    primary_metric = score_payload.get("primary_metric")
    metrics = score_payload.get("metrics") if isinstance(score_payload.get("metrics"), dict) else {}
    primary_metric_value = None
    if primary_metric is not None and primary_metric in metrics:
        primary_metric_value = _float_or_none(metrics[primary_metric])

    artifact_paths = _artifact_paths(score_payload) + _artifact_paths(record_payload)
    return CandidatePreview(
        candidate_id=candidate_id,
        status=str(score_payload.get("status") or (node or {}).get("status") or "unknown"),
        seed_split=str(score_payload.get("seed_split") or "unknown"),
        scenario=_str_or_none(score_payload.get("scenario")),
        primary_metric=_str_or_none(primary_metric),
        primary_metric_value=primary_metric_value,
        failure_category=_str_or_none(
            score_payload.get("failure_category") or (node or {}).get("failure_category")
        ),
        failure_reason=_str_or_none(
            score_payload.get("failure_reason") or (node or {}).get("failure_reason")
        ),
        representation=_str_or_none(
            record_payload.get("representation") or (node or {}).get("representation")
        ),
        family=_str_or_none(record_payload.get("family") or (node or {}).get("family")),
        score=score_artifact,
        record=record_artifact,
        gates=tuple(_dicts(score_payload.get("gates"))),
        baseline_comparisons=tuple(_dicts(score_payload.get("baseline_comparisons"))),
        artifact_paths=tuple(sorted(set(artifact_paths))),
    )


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
    "artifact_payload_for_display",
    "load_browser_state",
    "load_discovery_run",
    "load_evaluation_run",
    "redact_for_ui",
    "split_candidate_groups",
]
