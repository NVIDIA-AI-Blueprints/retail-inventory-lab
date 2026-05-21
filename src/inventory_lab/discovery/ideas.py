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

from .artifacts import DiscoveryArtifactStore
from .evaluator import load_discovery_config, load_seed_bundle
from .models import IdeaRecord, IdeaStatus
from .nat_runner import (
    NatWorkflowExecutionResult,
    NatWorkflowExecutor,
    NatWorkflowExecutorProtocol,
)

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_]+")


@dataclass(frozen=True)
class DiscoverySuggestResult:
    """Returned by ``discover-suggest`` after mandatory NAT idea generation."""

    run_dir: Path
    ideas: list[IdeaRecord]
    idea_paths: list[Path]
    index_path: Path
    nat_result: NatWorkflowExecutionResult


def run_discover_suggest(
    discovery_config_path: Path,
    *,
    output: Path,
    baseline_pack: Path | None = None,
    idea_budget: int = 4,
    user_preference_tags: Sequence[str] = (),
    nat_workflow_config: Path | None = None,
    nat_executor: NatWorkflowExecutorProtocol | None = None,
) -> DiscoverySuggestResult:
    """Run the configured NAT workflow and read schema-valid idea artifacts."""
    if idea_budget <= 0:
        raise ValueError("idea_budget must be positive")

    discovery_config = load_discovery_config(discovery_config_path)
    hidden_seed_ids = load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    nat_result = _run_nat_for_suggest(
        discovery_config_path=discovery_config_path,
        output=output,
        baseline_pack=baseline_pack,
        idea_budget=idea_budget,
        user_preference_tags=user_preference_tags,
        hidden_seed_ids=hidden_seed_ids,
        nat_workflow_config=nat_workflow_config,
        nat_executor=nat_executor,
    )
    return collect_nat_suggest_result(
        output=output,
        nat_result=nat_result,
        idea_budget=idea_budget,
    )


def collect_nat_suggest_result(
    *,
    output: Path,
    nat_result: NatWorkflowExecutionResult,
    idea_budget: int,
) -> DiscoverySuggestResult:
    """Load and validate schema-bound ideas after a mocked or live NAT run."""
    store = DiscoveryArtifactStore(output)
    index_path = store.path_for("ideas/index.jsonl")
    if not index_path.exists():
        raise ValueError("NAT suggest workflow did not produce ideas/index.jsonl")
    ideas, idea_paths = _load_indexed_idea_records(output, index_path)
    if not ideas:
        raise ValueError("NAT suggest workflow did not produce idea artifacts")
    if len(ideas) > idea_budget:
        raise ValueError(
            f"NAT suggest workflow wrote {len(ideas)} ideas, exceeding budget {idea_budget}"
        )
    return DiscoverySuggestResult(
        run_dir=output,
        ideas=ideas,
        idea_paths=idea_paths,
        index_path=index_path,
        nat_result=nat_result,
    )


def _build_nat_suggest_input_artifacts(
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


def _run_nat_for_suggest(
    *,
    discovery_config_path: Path,
    output: Path,
    baseline_pack: Path | None,
    idea_budget: int,
    user_preference_tags: Sequence[str],
    hidden_seed_ids: list[int],
    nat_workflow_config: Path | None,
    nat_executor: NatWorkflowExecutorProtocol | None,
) -> NatWorkflowExecutionResult:
    workflow_config = nat_workflow_config or Path("configs/discovery/nat/suggest.yaml")
    executor = nat_executor or NatWorkflowExecutor()
    return executor.run(
        workflow_config,
        run_dir=output,
        input_artifact_ids=_build_nat_suggest_input_artifacts(
            discovery_config_path=discovery_config_path,
            output=output,
            baseline_pack=baseline_pack,
        ),
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        proposed_command_or_task="discover-suggest",
        hidden_seed_ids=hidden_seed_ids,
        workflow_input={
            "discovery_config_path": str(discovery_config_path),
            "baseline_pack": str(baseline_pack) if baseline_pack is not None else None,
            "idea_budget": idea_budget,
            "user_preference_tags": list(user_preference_tags),
        },
    )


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
    path = store.write_json(
        relative_path,
        idea,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    store.append_jsonl(
        "ideas/index.jsonl",
        idea_index_entry(idea, relative_path),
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
        path = store.write_json(
            relative_path,
            idea,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        paths.append(path)
        relative_paths.append(relative_path)

    index_entries = [
        idea_index_entry(idea, relative_path)
        for idea, relative_path in zip(ideas, relative_paths, strict=True)
    ]
    store.write_json(
        "ideas/index.json",
        {"schema_version": 1, "ideas": index_entries},
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    index_path = store.path_for("ideas/index.jsonl")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", encoding="utf-8") as handle:
        for entry in index_entries:
            handle.write(json.dumps(entry, sort_keys=True))
            handle.write("\n")
    return paths


def idea_index_entry(idea: IdeaRecord, path: Path) -> dict[str, Any]:
    """Return the compact JSONL/index entry for one idea."""
    return {
        "schema_version": 1,
        "idea_id": idea.idea_id,
        "status": idea.status,
        "source": idea.source,
        "novelty_diversity_tag": idea.novelty_diversity_tag,
        "risk": idea.risk,
        "mutation_surface": list(idea.mutation_surface),
        "prior_evidence_artifact_ids": list(idea.prior_evidence_artifact_ids),
        "idea_hash": idea.idea_hash,
        "path": str(path),
    }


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
    records: list[IdeaRecord] = []
    paths: list[Path] = []
    for line_number, line in enumerate(index_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f"ideas/index.jsonl line {line_number} is missing a path")
        path = Path(raw_path)
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            raise ValueError(f"ideas/index.jsonl line {line_number} references missing {raw_path}")
        record = IdeaRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
        indexed_id = entry.get("idea_id")
        if indexed_id is not None and indexed_id != record.idea_id:
            raise ValueError(
                f"ideas/index.jsonl line {line_number} references {indexed_id!r} "
                f"but {path} contains {record.idea_id!r}"
            )
        records.append(record)
        paths.append(path)
    return records, paths


def _stable_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _slug(value: str) -> str:
    slug = _SLUG_RE.sub("_", value.strip().lower()).strip("_")
    return slug[:48] or "idea"


__all__ = [
    "DiscoverySuggestResult",
    "create_idea_record",
    "idea_index_entry",
    "idea_record_path",
    "load_idea_records",
    "run_discover_suggest",
    "write_idea_record",
    "write_idea_records",
]
