"""Compatible idea-combination planning for discovery."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .artifacts import DiscoveryArtifactStore
from .constants import disallowed_mutation_surfaces, forbidden_requested_mutation_surfaces
from .models import IdeaRecord


class CombinationConflictError(ValueError):
    """Raised when ideas cannot be combined safely."""


class IdeaCombinationPlan(BaseModel):
    """Artifact describing one compatible idea combination and ablation plan."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    combination_plan_id: str
    created_at: str
    idea_ids: list[str]
    parent_idea_ids: list[str] = Field(default_factory=list)
    mutation_surface: list[str]
    lineage: dict[str, Any]
    compatibility_notes: list[str]
    conflict_checks: dict[str, Any]
    ablation_plan: dict[str, Any]
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    combination_hash: str

    @model_validator(mode="after")
    def required_fields_are_valid(self) -> IdeaCombinationPlan:
        for value in (self.combination_plan_id, self.created_at, self.combination_hash):
            if not value.strip():
                raise ValueError("combination text fields must not be empty")
        if len(self.idea_ids) < 2:
            raise ValueError("combination plans require at least two ideas")
        if len(set(self.idea_ids)) != len(self.idea_ids):
            raise ValueError("combination idea_ids must be unique")
        if not self.mutation_surface:
            raise ValueError("mutation_surface must not be empty")
        return self


def plan_idea_combination(
    ideas: Sequence[IdeaRecord],
    *,
    allowed_mutation_surface: Iterable[str],
    created_at: str | None = None,
    combination_plan_id: str | None = None,
) -> IdeaCombinationPlan:
    """Build one compatible combination plan with single-idea ablation arms."""
    if len(ideas) < 2:
        raise CombinationConflictError("at least two ideas are required for a combination")
    allowed = set(allowed_mutation_surface)
    by_id = {idea.idea_id: idea for idea in ideas}
    if len(by_id) != len(ideas):
        raise CombinationConflictError("duplicate idea IDs are not allowed in combinations")

    mutation_surfaces = [surface for idea in ideas for surface in idea.mutation_surface]
    disallowed = sorted(
        {
            *disallowed_mutation_surfaces(
                mutation_surfaces,
                allowed_mutation_surface=allowed,
            ),
            *forbidden_requested_mutation_surfaces(mutation_surfaces),
        }
    )
    if disallowed:
        raise CombinationConflictError(
            f"combination uses disallowed mutation surface(s): {disallowed}"
        )

    conflicts = _explicit_conflicts(ideas)
    if conflicts:
        raise CombinationConflictError(f"combination contains conflicting ideas: {conflicts}")

    incompatible = _incompatible_pairs(ideas)
    if incompatible:
        raise CombinationConflictError(f"combination contains incompatible ideas: {incompatible}")

    created = created_at or datetime.now(UTC).isoformat()
    idea_ids = sorted(by_id)
    plan_id = combination_plan_id or f"combo_{_stable_hash({'idea_ids': idea_ids})[:12]}"
    mutation_surface = sorted({surface for idea in ideas for surface in idea.mutation_surface})
    ablation_plan = _ablation_plan(plan_id, idea_ids)
    payload: dict[str, Any] = {
        "combination_plan_id": plan_id,
        "created_at": created,
        "idea_ids": idea_ids,
        "parent_idea_ids": sorted(
            {parent_id for idea in ideas for parent_id in [*idea.parent_idea_ids, idea.idea_id]}
        ),
        "mutation_surface": mutation_surface,
        "lineage": {
            "source_idea_hashes": {idea.idea_id: idea.idea_hash for idea in ideas},
            "mechanisms": {idea.idea_id: idea.mechanism for idea in ideas},
        },
        "compatibility_notes": [
            "No explicit idea conflicts were present.",
            "Every mutation surface is within the allowed discovery scope.",
            "Single-idea ablations are required before crediting the combination.",
        ],
        "conflict_checks": {
            "allowed_mutation_surface": sorted(allowed),
            "disallowed_mutation_surface": [],
            "explicit_conflicts": [],
            "incompatible_pairs": [],
        },
        "ablation_plan": ablation_plan,
        "artifact_paths": {},
        "combination_hash": "pending",
    }
    payload["combination_hash"] = _stable_hash(payload)
    return IdeaCombinationPlan.model_validate(payload)


def write_combination_plan(
    store: DiscoveryArtifactStore,
    plan: IdeaCombinationPlan,
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> Path:
    """Write an idea-combination plan under ``combinations/``."""
    path = Path("combinations") / f"{plan.combination_plan_id}.json"
    payload = plan.model_dump(mode="json")
    payload["artifact_paths"] = {"combination_plan": str(store.path_for(path))}
    payload["combination_hash"] = "pending"
    payload["combination_hash"] = _stable_hash(payload)
    updated_plan = IdeaCombinationPlan.model_validate(payload)
    return store.write_json(
        path,
        updated_plan,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def load_latest_combination_plan(root: Path) -> IdeaCombinationPlan | None:
    """Load the lexically latest combination plan under ``root / combinations``."""
    combinations_dir = root / "combinations"
    if not combinations_dir.exists():
        return None
    paths = sorted(combinations_dir.glob("combo_*.json"))
    if not paths:
        return None
    raw = json.loads(paths[-1].read_text(encoding="utf-8"))
    return IdeaCombinationPlan.model_validate(raw)


def _explicit_conflicts(ideas: Sequence[IdeaRecord]) -> list[tuple[str, str]]:
    ids = {idea.idea_id for idea in ideas}
    conflicts: list[tuple[str, str]] = []
    for idea in ideas:
        for conflict_id in idea.conflicting_idea_ids:
            if conflict_id in ids:
                conflicts.append(tuple(sorted((idea.idea_id, conflict_id))))
    return sorted(set(conflicts))


def _incompatible_pairs(ideas: Sequence[IdeaRecord]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for idx, left in enumerate(ideas):
        for right in ideas[idx + 1 :]:
            if left.compatible_idea_ids and right.idea_id not in left.compatible_idea_ids:
                pairs.append((left.idea_id, right.idea_id))
            if right.compatible_idea_ids and left.idea_id not in right.compatible_idea_ids:
                pairs.append((left.idea_id, right.idea_id))
    return sorted(set(pairs))


def _ablation_plan(plan_id: str, idea_ids: Sequence[str]) -> dict[str, Any]:
    arms = [{"arm_id": "baseline", "idea_ids": []}]
    arms.extend({"arm_id": f"single_{idea_id}", "idea_ids": [idea_id]} for idea_id in idea_ids)
    arms.append({"arm_id": "combined", "idea_ids": list(idea_ids)})
    return {
        "schema_version": 1,
        "ablation_plan_id": f"{plan_id}_ablation",
        "required_arms": arms,
        "evaluation_order": [arm["arm_id"] for arm in arms],
        "success_rule": (
            "The combined candidate must beat the configured baseline and each "
            "single-idea ablation on the configured simulator objective before "
            "the combination receives mechanism credit."
        ),
    }


def _stable_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


__all__ = [
    "CombinationConflictError",
    "IdeaCombinationPlan",
    "load_latest_combination_plan",
    "plan_idea_combination",
    "write_combination_plan",
]
