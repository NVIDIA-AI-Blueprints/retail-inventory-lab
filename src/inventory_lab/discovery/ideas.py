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

from .artifacts import DiscoveryArtifactStore, read_json_artifact
from .evaluator import load_discovery_config, load_seed_bundle
from .models import BaselineEvidencePack, IdeaRecord, IdeaStatus
from .nat_runner import OptionalNatWorkflowResult, prepare_optional_nat_workflow
from .nat_tools import NatMode

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_]+")


@dataclass(frozen=True)
class DiscoverySuggestResult:
    """Returned by ``discover-suggest`` local fallback idea generation."""

    run_dir: Path
    ideas: list[IdeaRecord]
    idea_paths: list[Path]
    index_path: Path
    nat_result: OptionalNatWorkflowResult | None = None


def run_discover_suggest(
    discovery_config_path: Path,
    *,
    output: Path,
    baseline_pack: Path | None = None,
    idea_budget: int = 4,
    user_preference_tags: Sequence[str] = (),
    nat_mode: NatMode | None = None,
    nat_workflow_config: Path | None = None,
) -> DiscoverySuggestResult:
    """Write deterministic local ideas from baseline/config evidence.

    This is the NAT-free fallback path. It consumes existing discovery config
    and optional baseline evidence, then writes seed-redacted idea artifacts.
    """
    if idea_budget <= 0:
        raise ValueError("idea_budget must be positive")

    discovery_config = load_discovery_config(discovery_config_path)
    baseline = (
        read_json_artifact(baseline_pack, BaselineEvidencePack)
        if baseline_pack is not None
        else None
    )
    hidden_seed_ids = load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    store = DiscoveryArtifactStore(output)
    nat_result = _maybe_prepare_nat_workflow(
        discovery_config_path=discovery_config_path,
        discovery_config=discovery_config,
        output=output,
        hidden_seed_ids=hidden_seed_ids,
        nat_mode=nat_mode,
        nat_workflow_config=nat_workflow_config,
        input_artifact_ids=[str(discovery_config_path)]
        + ([str(baseline_pack)] if baseline_pack is not None else []),
        proposed_command_or_task="discover-suggest",
    )
    ideas = _local_idea_records(
        discovery_config_path=discovery_config_path,
        discovery_config=discovery_config,
        baseline_pack=baseline_pack,
        baseline=baseline,
        idea_budget=idea_budget,
        user_preference_tags=user_preference_tags,
    )
    idea_paths = write_idea_records(store, ideas, hidden_seed_ids=hidden_seed_ids)
    return DiscoverySuggestResult(
        run_dir=output,
        ideas=ideas,
        idea_paths=idea_paths,
        index_path=store.path_for("ideas/index.jsonl"),
        nat_result=nat_result,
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
    path = store.write_json(
        idea_record_path(idea),
        idea,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    store.append_jsonl(
        "ideas/index.jsonl",
        idea_index_entry(idea, path),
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
    for idea in ideas:
        path = store.write_json(
            idea_record_path(idea),
            idea,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        paths.append(path)

    index_entries = [
        idea_index_entry(idea, path) for idea, path in zip(ideas, paths, strict=True)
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


def _maybe_prepare_nat_workflow(
    *,
    discovery_config_path: Path,
    discovery_config: Any,
    output: Path,
    hidden_seed_ids: list[int],
    nat_mode: NatMode | None,
    nat_workflow_config: Path | None,
    input_artifact_ids: list[str],
    proposed_command_or_task: str,
) -> OptionalNatWorkflowResult | None:
    configured_nat = getattr(discovery_config, "nat", None)
    mode = nat_mode or (configured_nat.mode if configured_nat is not None else "disabled")
    if mode == "disabled":
        return None
    workflow_config = (
        nat_workflow_config
        or Path("configs/discovery/nat/suggest.yaml")
    )
    return prepare_optional_nat_workflow(
        workflow_config,
        run_dir=output,
        input_artifact_ids=input_artifact_ids or [str(discovery_config_path)],
        proposed_command_or_task=proposed_command_or_task,
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        hidden_seed_ids=hidden_seed_ids,
        requested_mode=mode,
    )


def _local_idea_records(
    *,
    discovery_config_path: Path,
    discovery_config: Any,
    baseline_pack: Path | None,
    baseline: BaselineEvidencePack | None,
    idea_budget: int,
    user_preference_tags: Sequence[str],
) -> list[IdeaRecord]:
    source = baseline.baseline_pack_id if baseline is not None else str(discovery_config_path)
    prior_evidence = [source]
    if baseline_pack is not None:
        prior_evidence.append(str(baseline_pack))
    baseline_metric = (
        baseline.metrics.get(discovery_config.target.primary_metric)
        if baseline is not None
        else None
    )
    specs = _idea_specs(discovery_config)
    idea_ids = [f"idea_{_slug(spec['tag'])}_{idx:02d}" for idx, spec in enumerate(specs)]
    ideas: list[IdeaRecord] = []
    created_at = datetime.now(UTC).isoformat()
    for idx, spec in enumerate(specs[:idea_budget]):
        idea_id = idea_ids[idx]
        ideas.append(
            create_idea_record(
                idea_id=idea_id,
                created_at=created_at,
                source=source,
                mechanism=str(spec["mechanism"]),
                expected_kpi_impact={
                    discovery_config.target.primary_metric: "decrease",
                    "baseline_metric": baseline_metric,
                    "evidence_scope": "baseline/search-visible aggregate artifacts",
                },
                novelty_diversity_tag=str(spec["tag"]),
                risk=str(spec["risk"]),
                mutation_surface=discovery_config.candidate.mutation_scope,
                prior_evidence_artifact_ids=prior_evidence,
                evaluation_cost_estimate={
                    "first_gate": "search",
                    "scenario": discovery_config.target.scenario,
                },
                compatible_idea_ids=[
                    other_id for other_id in idea_ids[:idea_budget] if other_id != idea_id
                ],
                ablation_requirements=["single_idea"],
                user_preference_tags=user_preference_tags,
                selector_notes=(
                    "Local deterministic fallback idea; simulator semantics and final "
                    "ranking objective remain evaluator-owned."
                ),
            )
        )
    return ideas


def _idea_specs(discovery_config: Any) -> list[dict[str, str]]:
    specs = [
        {
            "tag": representation,
            "risk": "medium",
            "mechanism": (
                f"Probe a candidate-local {representation} policy representation while "
                "keeping simulator actions, feasibility, cost, reward, and KPI semantics "
                "owned by the evaluator."
            ),
        }
        for representation in discovery_config.candidate.representations
    ]
    specs.extend(
        [
            {
                "tag": "near_miss_repair",
                "risk": "low",
                "mechanism": (
                    "Use search-visible near-miss evidence to repair candidate-local "
                    "policy parameters without changing simulator or evaluator semantics."
                ),
            },
            {
                "tag": "risk_guardrail",
                "risk": "medium",
                "mechanism": (
                    "Favor candidate-local controls expected to preserve fill-rate and "
                    "service guardrails while reducing mean total cost."
                ),
            },
            {
                "tag": "interesting_failure_repair",
                "risk": "medium",
                "mechanism": (
                    "Convert interesting failure evidence into a constrained repair idea "
                    "that remains inside candidate policy/config mutation scope."
                ),
            },
        ]
    )
    return specs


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
