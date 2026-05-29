"""Idea artifact helpers for discovery.

Ideas are prompt and selection artifacts. They summarize evidence-backed
mechanisms and allowed mutation surfaces, but they do not define simulator
transition, feasibility, cost, reward, KPI, graph, demand, or lead-time
semantics.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .agent_runtime import (
    AgentWorkflowExecutionResult,
    AgentWorkflowExecutorProtocol,
    resolve_agent_workflow_config_path,
)
from .artifacts import DiscoveryArtifactStore, assert_no_hidden_seed_leaks, json_ready
from .deep_agents_runner import DeepAgentsWorkflowExecutor
from .evaluator import load_discovery_config, load_seed_bundle
from .models import CatalogVisibility, IdeaRecord, IdeaStatus
from .nat_runner import (
    NatWorkflowExecutor,
)

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_]+")
_ACTIVE_IDEA_STATUSES = {"proposed", "selected", "combined", "implemented"}
_INACTIVE_IDEA_STATUSES = {"rejected", "archived"}
_IDEA_STATUSES = _ACTIVE_IDEA_STATUSES | _INACTIVE_IDEA_STATUSES
_CATALOG_VISIBILITIES = {"active", "inactive"}
_IDEA_INDEX_REQUIRED_FIELDS = {
    "schema_version",
    "idea_id",
    "status",
    "lifecycle_status",
    "catalog_visibility",
    "inclusion_reason",
    "source",
    "novelty_diversity_tag",
    "risk",
    "mutation_surface",
    "prior_evidence_artifact_ids",
    "idea_hash",
    "path",
    "full_record_hash",
    "compact_summary_hash",
    "replacement_idea_id",
    "supersedes_idea_ids",
}
_IDEA_INDEX_ALLOWED_FIELDS = set(_IDEA_INDEX_REQUIRED_FIELDS)
_COMPACT_SUMMARY_HASH_FIELD = "compact_summary_hash"


@dataclass(frozen=True)
class DiscoverySuggestResult:
    """Returned by ``discover-suggest`` after mandatory agent idea generation."""

    run_dir: Path
    ideas: list[IdeaRecord]
    idea_paths: list[Path]
    index_path: Path
    agent_result: AgentWorkflowExecutionResult

    @property
    def nat_result(self) -> AgentWorkflowExecutionResult:
        """Legacy NAT result compatibility accessor."""
        return self.agent_result


@dataclass(frozen=True)
class IdeaCatalogEntry:
    """Validated live-index entry plus its immutable full idea record."""

    idea: IdeaRecord
    relative_path: Path
    absolute_path: Path
    line_number: int
    lifecycle_status: IdeaStatus
    catalog_visibility: CatalogVisibility
    inclusion_reason: str
    full_record_hash: str
    compact_summary_hash: str
    replacement_idea_id: str | None
    supersedes_idea_ids: tuple[str, ...]
    raw_entry: dict[str, Any]

    @property
    def idea_id(self) -> str:
        return self.idea.idea_id

    @property
    def artifact_id(self) -> str:
        return self.relative_path.as_posix()


@dataclass(frozen=True)
class IdeaCatalogSelection:
    """Bounded idea-catalog selection for planning input."""

    entries: list[IdeaCatalogEntry]
    budget_report: dict[str, Any]

    @property
    def ideas(self) -> list[IdeaRecord]:
        return [entry.idea for entry in self.entries]

    @property
    def artifact_ids(self) -> list[str]:
        return [entry.artifact_id for entry in self.entries]


class IdeaCatalog:
    """Authoritative run-local live idea catalog backed by ``ideas/index.jsonl``."""

    def __init__(self, root: Path, *, index_path: Path | None = None) -> None:
        self.root = root
        self.index_path = index_path or root / "ideas" / "index.jsonl"
        self.entries = _load_catalog_entries(root, self.index_path)

    def active_selection(
        self,
        *,
        max_items: int,
        budget: Any | None = None,
    ) -> IdeaCatalogSelection:
        """Return active ideas from the live index under explicit context budgets."""
        return _bounded_catalog_selection(
            self.entries,
            max_items=max_items,
            budget=budget,
            inclusion_reason="active_idea_from_live_index",
        )

    def records_for_ids(
        self,
        idea_ids: Sequence[str],
        *,
        max_items: int,
        budget: Any | None = None,
    ) -> IdeaCatalogSelection:
        """Return explicitly requested active ideas, failing closed on catalog issues."""
        requested = list(dict.fromkeys(idea_ids))
        if not requested:
            raise ValueError("explicit idea selection requires at least one idea_id")
        effective_max_items = _budget_max_items(max_items, budget)
        if len(requested) > effective_max_items:
            raise ValueError(
                f"requested {len(requested)} idea IDs, exceeding idea catalog budget "
                f"{effective_max_items}"
            )
        by_id = {entry.idea_id: entry for entry in self.entries}
        missing = sorted(idea_id for idea_id in requested if idea_id not in by_id)
        if missing:
            raise ValueError(f"requested idea IDs were not found in live index: {missing}")
        inactive = [
            idea_id for idea_id in requested if by_id[idea_id].catalog_visibility != "active"
        ]
        if inactive:
            raise ValueError(f"requested idea IDs are inactive in live index: {inactive}")
        selected = [by_id[idea_id] for idea_id in requested]
        return _bounded_catalog_selection(
            selected,
            max_items=max_items,
            budget=budget,
            raw_source_count=len(self.entries),
            inclusion_reason="explicit_active_idea_from_live_index",
        )


def run_discover_suggest(
    discovery_config_path: Path,
    *,
    output: Path,
    baseline_pack: Path | None = None,
    idea_budget: int = 4,
    user_preference_tags: Sequence[str] = (),
    agent_workflow_config: Path | None = None,
    agent_executor: AgentWorkflowExecutorProtocol | None = None,
    nat_workflow_config: Path | None = None,
    nat_executor: AgentWorkflowExecutorProtocol | None = None,
) -> DiscoverySuggestResult:
    """Run the configured agent workflow and read schema-valid idea artifacts."""
    if idea_budget <= 0:
        raise ValueError("idea_budget must be positive")

    discovery_config = load_discovery_config(discovery_config_path)
    hidden_seed_ids = load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    executors_conflict = (
        agent_executor is not None
        and nat_executor is not None
        and agent_executor is not nat_executor
    )
    if executors_conflict:
        raise ValueError("agent_executor and nat_executor must refer to the same executor")
    legacy_nat_requested = (
        nat_executor is not None
        or nat_workflow_config is not None
        or _is_legacy_nat_workflow_config(agent_workflow_config)
    )
    executor = (
        agent_executor
        or nat_executor
        or (NatWorkflowExecutor() if legacy_nat_requested else DeepAgentsWorkflowExecutor())
    )
    workflow_config = resolve_agent_workflow_config_path(
        agent_workflow_config,
        nat_workflow_config,
    ) or Path(
        "configs/discovery/nat/suggest.yaml"
        if legacy_nat_requested
        else "configs/discovery/deep_agents/suggest.yaml"
    )
    agent_result = _run_agent_for_suggest(
        discovery_config_path=discovery_config_path,
        output=output,
        baseline_pack=baseline_pack,
        idea_budget=idea_budget,
        user_preference_tags=user_preference_tags,
        hidden_seed_ids=hidden_seed_ids,
        workflow_config=workflow_config,
        executor=executor,
        trace_output_artifact_id="nat_trace" if legacy_nat_requested else "agent_trace",
    )
    return collect_agent_suggest_result(
        output=output,
        agent_result=agent_result,
        idea_budget=idea_budget,
    )


def collect_agent_suggest_result(
    *,
    output: Path,
    agent_result: AgentWorkflowExecutionResult,
    idea_budget: int,
) -> DiscoverySuggestResult:
    """Load and validate schema-bound ideas after a mocked or live agent run."""
    store = DiscoveryArtifactStore(output)
    index_path = store.path_for("ideas/index.jsonl")
    if not index_path.exists():
        raise ValueError("agent suggest workflow did not produce ideas/index.jsonl")
    ideas, idea_paths = _load_indexed_idea_records(output, index_path)
    if not ideas:
        raise ValueError("agent suggest workflow did not produce idea artifacts")
    if len(ideas) > idea_budget:
        raise ValueError(
            f"agent suggest workflow wrote {len(ideas)} ideas, exceeding budget {idea_budget}"
        )
    return DiscoverySuggestResult(
        run_dir=output,
        ideas=ideas,
        idea_paths=idea_paths,
        index_path=index_path,
        agent_result=agent_result,
    )


def collect_nat_suggest_result(
    *,
    output: Path,
    nat_result: AgentWorkflowExecutionResult,
    idea_budget: int,
) -> DiscoverySuggestResult:
    """Legacy NAT compatibility wrapper for suggest result collection."""
    return collect_agent_suggest_result(
        output=output,
        agent_result=nat_result,
        idea_budget=idea_budget,
    )


def _build_agent_suggest_input_artifacts(
    *,
    discovery_config_path: Path,
    output: Path,
    baseline_pack: Path | None,
) -> list[str]:
    artifacts: list[Path] = []
    if baseline_pack is not None:
        artifacts.append(baseline_pack)
    artifacts.append(
        _discovery_config_artifact_for_suggest(
            discovery_config_path=discovery_config_path,
            output=output,
            baseline_pack=baseline_pack,
        )
    )
    return [_artifact_id_for_run_dir(path, output) for path in artifacts]


def _build_nat_suggest_input_artifacts(
    *,
    discovery_config_path: Path,
    output: Path,
    baseline_pack: Path | None,
) -> list[str]:
    """Legacy NAT compatibility wrapper for suggest input artifact IDs."""
    return _build_agent_suggest_input_artifacts(
        discovery_config_path=discovery_config_path,
        output=output,
        baseline_pack=baseline_pack,
    )


def _discovery_config_artifact_for_suggest(
    *,
    discovery_config_path: Path,
    output: Path,
    baseline_pack: Path | None,
) -> Path:
    candidates: list[Path] = []
    if baseline_pack is not None:
        candidates.append(baseline_pack.parent / "resolved_discovery_config.json")
    candidates.append(output / "baseline" / "resolved_discovery_config.json")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return discovery_config_path


def _artifact_id_for_run_dir(path: Path, run_dir: Path) -> str:
    try:
        return str(path.resolve().relative_to(run_dir.resolve()))
    except ValueError:
        return str(path)


def _run_agent_for_suggest(
    *,
    discovery_config_path: Path,
    output: Path,
    baseline_pack: Path | None,
    idea_budget: int,
    user_preference_tags: Sequence[str],
    hidden_seed_ids: list[int],
    workflow_config: Path,
    executor: AgentWorkflowExecutorProtocol,
    trace_output_artifact_id: str,
) -> AgentWorkflowExecutionResult:
    return executor.run(
        workflow_config,
        run_dir=output,
        input_artifact_ids=_build_agent_suggest_input_artifacts(
            discovery_config_path=discovery_config_path,
            output=output,
            baseline_pack=baseline_pack,
        ),
        output_artifact_ids=["ideas/index.jsonl", trace_output_artifact_id],
        proposed_command_or_task="discover-suggest",
        hidden_seed_ids=hidden_seed_ids,
        workflow_input={
            "discovery_config_path": str(discovery_config_path),
            "baseline_pack": str(baseline_pack) if baseline_pack is not None else None,
            "idea_budget": idea_budget,
            "user_preference_tags": list(user_preference_tags),
        },
    )


def _run_nat_for_suggest(
    *,
    discovery_config_path: Path,
    output: Path,
    baseline_pack: Path | None,
    idea_budget: int,
    user_preference_tags: Sequence[str],
    hidden_seed_ids: list[int],
    nat_workflow_config: Path | None,
    nat_executor: AgentWorkflowExecutorProtocol | None,
) -> AgentWorkflowExecutionResult:
    return _run_agent_for_suggest(
        discovery_config_path=discovery_config_path,
        output=output,
        baseline_pack=baseline_pack,
        idea_budget=idea_budget,
        user_preference_tags=user_preference_tags,
        hidden_seed_ids=hidden_seed_ids,
        workflow_config=nat_workflow_config or Path("configs/discovery/nat/suggest.yaml"),
        executor=nat_executor or NatWorkflowExecutor(),
        trace_output_artifact_id="nat_trace",
    )


def _is_legacy_nat_workflow_config(path: Path | str | None) -> bool:
    if path is None:
        return False
    return "configs/discovery/nat" in Path(path).as_posix()


def create_idea_record(
    *,
    source: str,
    mechanism: str,
    expected_kpi_impact: dict[str, Any],
    novelty_diversity_tag: str,
    risk: str,
    mutation_surface: Sequence[str],
    evaluation_cost_estimate: dict[str, Any],
    prior_evidence_artifact_ids: Sequence[str] = (),
    parent_idea_ids: Sequence[str] = (),
    compatible_idea_ids: Sequence[str] = (),
    conflicting_idea_ids: Sequence[str] = (),
    ablation_requirements: Sequence[str] = (),
    user_preference_tags: Sequence[str] = (),
    selector_notes: str | None = None,
    mdp_grounding: dict[str, Any] | None = None,
    status: IdeaStatus = "proposed",
    idea_id: str | None = None,
    created_at: str | None = None,
) -> IdeaRecord:
    """Build a stable ``IdeaRecord`` from explicit artifact-backed inputs."""
    timestamp = created_at or datetime.now(UTC).isoformat()
    payload: dict[str, Any] = {
        "created_at": timestamp,
        "source": source,
        "mechanism": mechanism,
        "expected_kpi_impact": expected_kpi_impact,
        "novelty_diversity_tag": novelty_diversity_tag,
        "risk": risk,
        "mutation_surface": list(mutation_surface),
        "prior_evidence_artifact_ids": list(prior_evidence_artifact_ids),
        "evaluation_cost_estimate": evaluation_cost_estimate,
        "status": status,
        "parent_idea_ids": list(parent_idea_ids),
        "compatible_idea_ids": list(compatible_idea_ids),
        "conflicting_idea_ids": list(conflicting_idea_ids),
        "ablation_requirements": list(ablation_requirements),
        "user_preference_tags": list(user_preference_tags),
        "selector_notes": selector_notes,
        "mdp_grounding": mdp_grounding,
    }
    digest = _stable_hash(payload)[:12]
    payload["idea_id"] = idea_id or f"idea_{_slug(novelty_diversity_tag)}_{digest}"
    payload["idea_hash"] = _stable_hash(payload)
    return IdeaRecord.model_validate(payload)


def idea_record_path(idea: IdeaRecord) -> Path:
    """Return the store-relative JSON path for an idea."""
    return Path("ideas") / f"{idea.idea_id}.json"


def write_idea_record(
    store: DiscoveryArtifactStore,
    idea: IdeaRecord,
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> Path:
    """Write one idea and append its compact index entry."""
    relative_path = idea_record_path(idea)
    path = _write_immutable_idea_json(
        store,
        relative_path,
        idea,
        hidden_seed_ids=hidden_seed_ids,
    )
    full_record_hash = _path_sha256(path)
    store.append_jsonl(
        "ideas/index.jsonl",
        idea_index_entry(idea, relative_path, full_record_hash=full_record_hash),
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return path


def write_idea_records(
    store: DiscoveryArtifactStore,
    ideas: Sequence[IdeaRecord],
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> list[Path]:
    """Write ideas and refresh the run-local idea index."""
    paths: list[Path] = []
    relative_paths: list[Path] = []
    for idea in ideas:
        relative_path = idea_record_path(idea)
        path = _write_immutable_idea_json(
            store,
            relative_path,
            idea,
            hidden_seed_ids=hidden_seed_ids,
        )
        paths.append(path)
        relative_paths.append(relative_path)

    index_entries = [
        idea_index_entry(
            idea,
            relative_path,
            full_record_hash=_path_sha256(path),
        )
        for idea, relative_path, path in zip(ideas, relative_paths, paths, strict=True)
    ]
    store.write_json(
        "ideas/index.json",
        {"schema_version": 1, "ideas": index_entries},
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    index_path = store.path_for("ideas/index.jsonl")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    assert_no_hidden_seed_leaks(
        {"ideas": index_entries},
        hidden_seed_ids=hidden_seed_ids,
        artifact_name=index_path.name,
    )
    with index_path.open("w", encoding="utf-8") as handle:
        for entry in index_entries:
            handle.write(json.dumps(entry, sort_keys=True))
            handle.write("\n")
    return paths


def idea_index_entry(
    idea: IdeaRecord,
    path: Path,
    *,
    full_record_hash: str,
    catalog_visibility: CatalogVisibility | None = None,
    replacement_idea_id: str | None = None,
    supersedes_idea_ids: Sequence[str] = (),
    inclusion_reason: str | None = None,
) -> dict[str, Any]:
    """Return the compact JSONL/index entry for one idea."""
    visibility = catalog_visibility or catalog_visibility_for_status(idea.status)
    reason = inclusion_reason or _default_inclusion_reason(
        lifecycle_status=idea.status,
        catalog_visibility=visibility,
    )
    entry: dict[str, Any] = {
        "schema_version": 1,
        "idea_id": idea.idea_id,
        "status": idea.status,
        "lifecycle_status": idea.status,
        "catalog_visibility": visibility,
        "inclusion_reason": reason,
        "source": idea.source,
        "novelty_diversity_tag": idea.novelty_diversity_tag,
        "risk": idea.risk,
        "mutation_surface": list(idea.mutation_surface),
        "prior_evidence_artifact_ids": list(idea.prior_evidence_artifact_ids),
        "idea_hash": idea.idea_hash,
        "path": str(path),
        "full_record_hash": full_record_hash,
        "replacement_idea_id": replacement_idea_id,
        "supersedes_idea_ids": list(supersedes_idea_ids),
    }
    entry["compact_summary_hash"] = idea_index_compact_summary_hash(entry)
    return entry


def catalog_visibility_for_status(status: IdeaStatus) -> CatalogVisibility:
    """Return the default planning visibility for an idea lifecycle status."""
    if status in _ACTIVE_IDEA_STATUSES:
        return "active"
    return "inactive"


def load_idea_records(root: Path) -> list[IdeaRecord]:
    """Load all individual idea JSON artifacts from ``root / ideas``."""
    ideas_dir = root / "ideas"
    if not ideas_dir.exists():
        return []
    records: list[IdeaRecord] = []
    for path in sorted(ideas_dir.glob("idea_*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        records.append(IdeaRecord.model_validate(raw))
    return records


def _load_indexed_idea_records(root: Path, index_path: Path) -> tuple[list[IdeaRecord], list[Path]]:
    """Load idea records referenced by the refreshed suggest-step index."""
    catalog = IdeaCatalog(root, index_path=index_path)
    return (
        [entry.idea for entry in catalog.entries],
        [entry.absolute_path for entry in catalog.entries],
    )


def _load_catalog_entries(root: Path, index_path: Path) -> list[IdeaCatalogEntry]:
    if not index_path.exists():
        raise ValueError(f"live idea index is missing: {index_path}")
    latest_by_id: dict[str, IdeaCatalogEntry] = {}
    for line_number, line in enumerate(index_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        latest_by_id[_require_idea_id(line, index_path=index_path, line_number=line_number)] = (
            _catalog_entry_from_index_line(root, index_path, line, line_number)
        )
    return sorted(latest_by_id.values(), key=lambda entry: entry.line_number)


def _require_idea_id(line: str, *, index_path: Path, line_number: int) -> str:
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{index_path}:{line_number} is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{index_path}:{line_number} must contain an object")
    idea_id = raw.get("idea_id")
    if not isinstance(idea_id, str) or not idea_id.strip():
        raise ValueError(f"{index_path}:{line_number} is missing non-empty idea_id")
    return idea_id


def _catalog_entry_from_index_line(
    root: Path,
    index_path: Path,
    line: str,
    line_number: int,
) -> IdeaCatalogEntry:
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{index_path}:{line_number} is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{index_path}:{line_number} must contain an object")
    _validate_index_entry_shape(raw, index_path=index_path, line_number=line_number)
    expected_compact_hash = idea_index_compact_summary_hash(raw)
    if raw["compact_summary_hash"] != expected_compact_hash:
        raise ValueError(
            f"{index_path}:{line_number} compact_summary_hash mismatch for {raw['idea_id']!r}"
        )
    relative_path, absolute_path = _resolve_catalog_relative_path(
        root,
        raw["path"],
        index_path=index_path,
        line_number=line_number,
    )
    actual_full_hash = _path_sha256(absolute_path)
    if raw["full_record_hash"] != actual_full_hash:
        raise ValueError(
            f"{index_path}:{line_number} full-record hash mismatch for {raw['idea_id']!r}"
        )
    try:
        record = IdeaRecord.model_validate(json.loads(absolute_path.read_text(encoding="utf-8")))
    except Exception as exc:
        raise ValueError(
            f"{index_path}:{line_number} references malformed idea record {raw['path']!r}"
        ) from exc
    if record.idea_id != raw["idea_id"]:
        raise ValueError(
            f"{index_path}:{line_number} references {raw['idea_id']!r} "
            f"but {raw['path']!r} contains {record.idea_id!r}"
        )
    if record.idea_hash != raw["idea_hash"]:
        raise ValueError(f"{index_path}:{line_number} idea_hash mismatch for {raw['idea_id']!r}")
    return IdeaCatalogEntry(
        idea=record,
        relative_path=relative_path,
        absolute_path=absolute_path,
        line_number=line_number,
        lifecycle_status=raw["lifecycle_status"],
        catalog_visibility=raw["catalog_visibility"],
        inclusion_reason=raw["inclusion_reason"],
        full_record_hash=raw["full_record_hash"],
        compact_summary_hash=raw["compact_summary_hash"],
        replacement_idea_id=raw["replacement_idea_id"],
        supersedes_idea_ids=tuple(raw["supersedes_idea_ids"]),
        raw_entry=dict(raw),
    )


def _validate_index_entry_shape(
    raw: dict[str, Any],
    *,
    index_path: Path,
    line_number: int,
) -> None:
    keys = set(raw)
    missing = sorted(_IDEA_INDEX_REQUIRED_FIELDS - keys)
    unknown = sorted(keys - _IDEA_INDEX_ALLOWED_FIELDS)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing {missing}")
        if unknown:
            details.append(f"unknown {unknown}")
        raise ValueError(
            f"{index_path}:{line_number} malformed idea index entry: {', '.join(details)}"
        )
    if raw["schema_version"] != 1:
        raise ValueError(f"{index_path}:{line_number} schema_version must be 1")
    for field in (
        "idea_id",
        "status",
        "lifecycle_status",
        "catalog_visibility",
        "inclusion_reason",
        "source",
        "novelty_diversity_tag",
        "risk",
        "idea_hash",
        "path",
        "full_record_hash",
        "compact_summary_hash",
    ):
        if not isinstance(raw[field], str) or not raw[field].strip():
            raise ValueError(f"{index_path}:{line_number} field {field!r} must be non-empty text")
    if raw["status"] != raw["lifecycle_status"]:
        raise ValueError(f"{index_path}:{line_number} status and lifecycle_status must match")
    if raw["lifecycle_status"] not in _IDEA_STATUSES:
        raise ValueError(
            f"{index_path}:{line_number} unknown lifecycle status {raw['lifecycle_status']!r}"
        )
    if raw["catalog_visibility"] not in _CATALOG_VISIBILITIES:
        raise ValueError(
            f"{index_path}:{line_number} unknown catalog visibility {raw['catalog_visibility']!r}"
        )
    for field in ("mutation_surface", "prior_evidence_artifact_ids", "supersedes_idea_ids"):
        values = raw[field]
        if not isinstance(values, list) or any(
            not isinstance(item, str) or not item.strip() for item in values
        ):
            raise ValueError(f"{index_path}:{line_number} field {field!r} must be text list")
    if not raw["mutation_surface"]:
        raise ValueError(f"{index_path}:{line_number} mutation_surface must not be empty")
    replacement = raw["replacement_idea_id"]
    if replacement is not None and (not isinstance(replacement, str) or not replacement.strip()):
        raise ValueError(f"{index_path}:{line_number} replacement_idea_id must be text or null")


def _resolve_catalog_relative_path(
    root: Path,
    raw_path: str,
    *,
    index_path: Path,
    line_number: int,
) -> tuple[Path, Path]:
    relative_path = Path(raw_path)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"{index_path}:{line_number} path traversal is not allowed: {raw_path!r}")
    if not relative_path.parts or relative_path.parts[0] != "ideas":
        raise ValueError(
            f"{index_path}:{line_number} idea path must stay under ideas/: {raw_path!r}"
        )
    if relative_path.suffix != ".json" or relative_path.name in {"index.json", "index.jsonl"}:
        raise ValueError(f"{index_path}:{line_number} idea path must reference an idea JSON record")
    absolute_path = root / relative_path
    if not absolute_path.exists():
        raise ValueError(f"{index_path}:{line_number} references missing {raw_path}")
    try:
        absolute_path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"{index_path}:{line_number} idea path escapes run directory: {raw_path!r}"
        ) from exc
    return relative_path, absolute_path


def _bounded_catalog_selection(
    entries: Sequence[IdeaCatalogEntry],
    *,
    max_items: int,
    budget: Any | None,
    inclusion_reason: str,
    raw_source_count: int | None = None,
) -> IdeaCatalogSelection:
    budget_values = _catalog_budget_values(max_items=max_items, budget=budget)
    candidates = [entry for entry in entries if entry.catalog_visibility == "active"]
    selected: list[IdeaCatalogEntry] = []
    emitted_chars = 0
    emitted_bytes = 0
    truncation_reason: str | None = None
    for entry in candidates:
        if len(selected) >= budget_values["max_items"]:
            truncation_reason = "max_items"
            break
        full_summary_text = _catalog_context_summary_text(entry)
        summary_text = full_summary_text[: budget_values["max_chars_per_item"]]
        if len(summary_text) < len(full_summary_text):
            truncation_reason = truncation_reason or "max_chars_per_item"
        remaining_chars = budget_values["max_total_chars"] - emitted_chars
        if remaining_chars <= 0:
            truncation_reason = "max_total_chars"
            break
        summary_text = summary_text[:remaining_chars]
        summary_bytes = len(summary_text.encode("utf-8"))
        max_bytes = budget_values["max_bytes"]
        if max_bytes is not None and emitted_bytes + summary_bytes > max_bytes:
            truncation_reason = "max_bytes"
            break
        selected.append(entry)
        emitted_chars += len(summary_text)
        emitted_bytes += summary_bytes
    raw_count = raw_source_count if raw_source_count is not None else len(entries)
    if truncation_reason is None and len(selected) < len(candidates):
        truncation_reason = "inactive_or_unselected"
    budget_report = {
        "max_items": budget_values["max_items"],
        "max_chars_per_item": budget_values["max_chars_per_item"],
        "max_total_chars": budget_values["max_total_chars"],
        "max_bytes": budget_values["max_bytes"],
        "raw_source_count": raw_count,
        "included_count": len(selected),
        "omitted_count": max(0, raw_count - len(selected)),
        "emitted_chars": emitted_chars,
        "emitted_bytes": emitted_bytes,
        "truncation_reason": truncation_reason,
        "inclusion_reason": inclusion_reason,
    }
    return IdeaCatalogSelection(entries=selected, budget_report=budget_report)


def _catalog_budget_values(*, max_items: int, budget: Any | None) -> dict[str, int | None]:
    effective_max_items = _budget_max_items(max_items, budget)
    return {
        "max_items": effective_max_items,
        "max_chars_per_item": int(getattr(budget, "max_chars_per_item", 1200)),
        "max_total_chars": int(getattr(budget, "max_total_chars", 12000)),
        "max_bytes": getattr(budget, "max_bytes", None),
    }


def _budget_max_items(max_items: int, budget: Any | None) -> int:
    if max_items <= 0:
        raise ValueError("idea catalog max_items must be positive")
    configured = int(getattr(budget, "max_items", max_items))
    return min(max_items, configured)


def _catalog_context_summary_text(entry: IdeaCatalogEntry) -> str:
    payload = {
        "idea_id": entry.idea_id,
        "lifecycle_status": entry.lifecycle_status,
        "catalog_visibility": entry.catalog_visibility,
        "inclusion_reason": entry.inclusion_reason,
        "novelty_diversity_tag": entry.idea.novelty_diversity_tag,
        "risk": entry.idea.risk,
        "mutation_surface": list(entry.idea.mutation_surface),
        "full_record_path": entry.relative_path.as_posix(),
        "full_record_hash": entry.full_record_hash,
        "compact_summary_hash": entry.compact_summary_hash,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _write_immutable_idea_json(
    store: DiscoveryArtifactStore,
    relative_path: Path,
    idea: IdeaRecord,
    *,
    hidden_seed_ids: Iterable[int],
) -> Path:
    path = store.path_for(relative_path)
    data = json_ready(idea)
    assert_no_hidden_seed_leaks(
        data,
        hidden_seed_ids=hidden_seed_ids,
        artifact_name=path.name,
    )
    serialized = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise ValueError(
                f"idea archive record is immutable and already exists: {relative_path}"
            )
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")
    return path


def _default_inclusion_reason(
    *,
    lifecycle_status: IdeaStatus,
    catalog_visibility: CatalogVisibility,
) -> str:
    if catalog_visibility == "active":
        return "active_idea_from_live_index"
    return f"inactive_{lifecycle_status}_idea_archived"


def idea_index_compact_summary_hash(entry: dict[str, Any]) -> str:
    """Hash the compact index payload excluding its self-referential hash field."""
    compact_payload = {
        key: value for key, value in entry.items() if key != _COMPACT_SUMMARY_HASH_FIELD
    }
    return _stable_hash(compact_payload)


def _path_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _slug(value: str) -> str:
    slug = _SLUG_RE.sub("_", value.strip().lower()).strip("_")
    return slug[:48] or "idea"


__all__ = [
    "DiscoverySuggestResult",
    "IdeaCatalog",
    "IdeaCatalogEntry",
    "IdeaCatalogSelection",
    "catalog_visibility_for_status",
    "create_idea_record",
    "idea_index_compact_summary_hash",
    "idea_index_entry",
    "idea_record_path",
    "load_idea_records",
    "run_discover_suggest",
    "write_idea_record",
    "write_idea_records",
]
