"""Seed-redacted coding prompt artifacts for discovery.

Prompt artifacts are candidate-visible orchestration records. They summarize
existing discovery evidence and constraints, but they do not define simulator
transition, feasibility, cost, reward, KPI, graph, demand, lead-time, or
ranking semantics.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inventory_lab.config.discovery import DiscoveryConfig

from .artifacts import DiscoveryArtifactSeedLeakError, DiscoveryArtifactStore
from .models import BaselineEvidencePack, IdeaRecord, SelectorDecision
from .reproducibility import gate_action_shape, gate_target
from .seed_visibility import find_seed_id_leaks


@dataclass(frozen=True)
class CodingPromptArtifact:
    """In-memory prompt artifact before persistence."""

    prompt_id: str
    markdown: str
    metadata: dict[str, Any]
    prompt_hash: str


def build_coding_prompt_artifact(
    discovery_config: DiscoveryConfig,
    *,
    ideas: Sequence[IdeaRecord],
    selector_decision: SelectorDecision,
    baseline_pack: BaselineEvidencePack | None,
    baseline_pack_path: Path | None,
    input_artifact_hashes: Mapping[str, str],
) -> CodingPromptArtifact:
    """Build one deterministic candidate-visible coding prompt artifact."""
    if not ideas:
        raise ValueError("at least one selected idea is required to build a prompt")

    context = {
        "schema_version": 1,
        "scenario": discovery_config.target.scenario,
        "primary_metric": discovery_config.target.primary_metric,
        "candidate_family": discovery_config.candidate.family,
        "representations": list(discovery_config.candidate.representations),
        "action_shape": discovery_config.candidate.action_shape,
        "allowed_imports": list(discovery_config.candidate.allowed_imports),
        "allowed_mutation_surface": list(discovery_config.candidate.mutation_scope),
        "baseline": _baseline_summary(baseline_pack, baseline_pack_path),
        "selected_ideas": [_idea_prompt_summary(idea) for idea in ideas],
        "selector": _selector_prompt_summary(selector_decision),
        "candidate_api_contract": candidate_api_contract(discovery_config),
        "governance_constraints": governance_constraints(discovery_config),
        "evaluation_plan": prompt_evaluation_plan(discovery_config),
        "input_artifact_hashes": dict(sorted(input_artifact_hashes.items())),
    }
    markdown = render_coding_prompt(context)
    prompt_hash = stable_hash({"markdown": markdown})
    prompt_id = f"prompt_{prompt_hash[:12]}"
    metadata = {
        "schema_version": 1,
        "prompt_id": prompt_id,
        "prompt_hash": prompt_hash,
        "candidate_visible": True,
        "redaction_policy": {
            "promotion_seed_ids": "withheld",
            "hidden_stress_paths": "withheld",
            "promotion_per_seed_traces": "withheld",
        },
        "input_artifact_hashes": dict(sorted(input_artifact_hashes.items())),
        "context": context,
        "markdown_path": f"prompts/{prompt_id}.md",
    }
    return CodingPromptArtifact(
        prompt_id=prompt_id,
        markdown=markdown,
        metadata=metadata,
        prompt_hash=prompt_hash,
    )


def render_coding_prompt(context: Mapping[str, Any]) -> str:
    """Render the candidate-visible markdown prompt from structured context."""
    lines: list[str] = [
        "# Inventory-Lab Candidate Coding Task",
        "",
        "Implement candidate-local policy/config changes only. The simulator, "
        "evaluator, rollout, feasibility, cost, reward, KPI, graph, demand, "
        "lead-time, and final ranking semantics remain evaluator-owned.",
        "",
        "## Objective",
        "",
        f"- Scenario: {context['scenario']}",
        f"- Primary metric: {context['primary_metric']} (minimize)",
        f"- Candidate family: {context['candidate_family']}",
        f"- Supported representations: {', '.join(context['representations'])}",
        f"- Action shape: {context['action_shape']}",
        "",
        "## Baseline Evidence",
        "",
    ]
    baseline = context["baseline"]
    lines.extend(
        [
            f"- Baseline pack: {baseline['baseline_pack_id']}",
            f"- Baseline policy: {baseline['baseline_policy_ref']}",
            f"- Metrics: {json.dumps(baseline['metrics'], sort_keys=True)}",
            f"- Known limitations: {json.dumps(baseline['known_limitations'], sort_keys=True)}",
            "",
            "## Selected Ideas",
            "",
        ]
    )
    for idea in context["selected_ideas"]:
        lines.extend(
            [
                f"### {idea['idea_id']}",
                "",
                f"- Mechanism: {idea['mechanism']}",
                f"- Expected KPI impact: {json.dumps(idea['expected_kpi_impact'], sort_keys=True)}",
                f"- Risk: {idea['risk']}",
                f"- Mutation surface: {', '.join(idea['mutation_surface'])}",
                f"- Evidence artifacts: {', '.join(idea['prior_evidence_artifact_ids'])}",
                "",
            ]
        )

    api = context["candidate_api_contract"]
    constraints = context["governance_constraints"]
    evaluation = context["evaluation_plan"]
    lines.extend(
        [
            "## Candidate API Contract",
            "",
            f"- Class: {api['class_name']}",
            f"- reset: {api['reset_signature']}",
            f"- act: {api['act_signature']}",
            f"- Return tensor: {api['return_tensor']}",
            f"- Expected device: {api['expected_device']}",
            "",
            "## Governance Constraints",
            "",
            f"- Allowed imports: {', '.join(context['allowed_imports'])}",
            f"- Allowed mutation surface: {', '.join(context['allowed_mutation_surface'])}",
            f"- Forbidden surfaces: {', '.join(constraints['forbidden_mutation_surfaces'])}",
            f"- MDP changes allowed: {constraints['mdp_changes_allowed']}",
            f"- Hidden promotion seeds: {constraints['promotion_seed_policy']}",
            "",
            "## Evaluation Plan",
            "",
            f"- Visible gates: {json.dumps(evaluation['candidate_visible_gates'], sort_keys=True)}",
            f"- Withheld gates: {json.dumps(evaluation['withheld_gate_policy'], sort_keys=True)}",
            f"- Final ranking: {evaluation['final_ranking']}",
            "",
            "## Expected Output",
            "",
            "- A candidate Python file containing `CANDIDATE_METADATA` and `CandidatePolicy`.",
            "- Candidate-local config or checkpoint artifacts only when needed.",
            "- No network calls, subprocesses, hidden seed access, or hot-path CPU sync.",
            "",
        ]
    )
    return "\n".join(lines)


def write_prompt_artifacts(
    store: DiscoveryArtifactStore,
    prompt: CodingPromptArtifact,
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> tuple[Path, Path]:
    """Write markdown and JSON prompt artifacts under ``prompts/``."""
    prompt_path = store.path_for(Path("prompts") / f"{prompt.prompt_id}.md")
    metadata_path = store.path_for(Path("prompts") / f"{prompt.prompt_id}.json")
    _assert_text_has_no_hidden_seed_leaks(
        prompt.markdown,
        hidden_seed_ids=hidden_seed_ids,
        artifact_name=prompt_path.name,
    )
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(prompt.markdown + "\n", encoding="utf-8")
    store.write_json(
        Path("prompts") / f"{prompt.prompt_id}.json",
        prompt.metadata,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return prompt_path, metadata_path


def candidate_api_contract(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    """Return the candidate API contract visible in prompts and task packets."""
    return {
        "class_name": "CandidatePolicy",
        "reset_signature": "reset(*, batch_size: int, device: str) -> None",
        "act_signature": "act(observation, context) -> torch.Tensor",
        "return_tensor": (
            f"nonnegative finite tensor with shape {discovery_config.candidate.action_shape} "
            "over eligible edge-SKU shipment actions"
        ),
        "action_shape": discovery_config.candidate.action_shape,
        "action_semantics": (
            "requested per-edge per-SKU shipment quantities over the compiled eligible action set F"
        ),
        "expected_device": _candidate_expected_device(discovery_config),
        "hot_path_constraints": [
            (
                "no .cpu(), .numpy(), .item(), tolist(), tensor truthiness, "
                "or tensor-to-Python conversion"
            ),
            "no per-environment Python loops in rollout-facing act()",
            "no filesystem, network, subprocess, or agent calls in act()",
        ],
    }


def candidate_metadata_template(
    discovery_config: DiscoveryConfig,
    ideas: Sequence[IdeaRecord],
) -> dict[str, Any]:
    """Return a candidate metadata template constrained to the current phase."""
    representation = _preferred_representation(discovery_config, ideas)
    return {
        "family": discovery_config.candidate.family,
        "representation": representation,
        "policy_search_representation": representation,
        "hypothesis": _combined_hypothesis(ideas),
        "mdp_declaration": {
            "state_variables": {"reads": [], "changes": []},
            "decision_variables": {
                "emits": discovery_config.candidate.action_shape,
                "changes": [],
            },
            "exogenous_information": {"reads": [], "changes": []},
            "transition_function": {"reads": "simulator outputs only", "changes": []},
            "objective_function": {
                "training_proxy": None,
                "final_metric": discovery_config.target.primary_metric,
                "changes": [],
            },
        },
        "allowed_imports": list(discovery_config.candidate.allowed_imports),
        "mutation_scope": list(discovery_config.candidate.mutation_scope),
        "device": _candidate_expected_device(discovery_config),
        "budgets": _candidate_budget_declaration(discovery_config),
        "action_format": "simulator_action",
    }


def governance_constraints(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    """Return candidate-visible governance constraints for planning artifacts."""
    return {
        "simulator_source_of_truth": True,
        "no_simulator_semantic_changes": True,
        "no_evaluator_loopholes": True,
        "no_hidden_seed_access": True,
        "no_hidden_cpu_sync": True,
        "candidate_writes_only_under_artifact_dir": True,
        "mdp_changes_allowed": False,
        "allowed_mutation_surface": list(discovery_config.candidate.mutation_scope),
        "forbidden_mutation_surfaces": [
            "simulator_transition",
            "simulator_feasibility",
            "reward",
            "cost",
            "kpi",
            "demand",
            "lead_time",
            "graph",
            "rollout",
            "evaluator_scoring",
        ],
        "promotion_seed_policy": (
            "promotion seed IDs, hidden stress paths, and per-seed promotion traces "
            "are withheld from candidate-visible context"
        ),
    }


def prompt_evaluation_plan(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    """Return seed-redacted evaluation plan metadata for candidate-visible context."""
    visible_splits = set(discovery_config.seeds.candidate_visible_splits)
    visible_gates: list[dict[str, Any]] = []
    withheld_gates: list[str] = []
    for gate in discovery_config.gates:
        gate_kind = gate.kind or gate.name
        if gate.seed_split in visible_splits:
            visible_gates.append(
                {
                    "name": gate.name,
                    "kind": gate_kind,
                    "seed_split": gate.seed_split,
                    "timeout_sec": gate.budget.timeout_sec,
                    "memory_bytes": gate.budget.memory_bytes,
                    "device": gate.budget.device,
                    "num_envs": gate.budget.num_envs,
                    "episode_horizon": gate.budget.episode_horizon,
                    "target": gate_target(discovery_config, gate),
                    "action_shape": gate_action_shape(discovery_config, gate),
                }
            )
        else:
            withheld_gates.append(gate_kind)
    return {
        "primary_metric": discovery_config.target.primary_metric,
        "candidate_visible_gates": visible_gates,
        "withheld_gate_policy": {
            "gate_kinds": sorted(set(withheld_gates)),
            "reason": (
                "held-out promotion seeds and hidden stress details are not candidate-visible"
            ),
        },
        "final_ranking": (
            "Final promotion uses simulator total cost and configured KPIs on held-out "
            "evaluation after review; prompt context is not promotion evidence."
        ),
    }


def stable_hash(payload: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 hash for JSON-compatible payloads."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _baseline_summary(
    baseline_pack: BaselineEvidencePack | None,
    baseline_pack_path: Path | None,
) -> dict[str, Any]:
    if baseline_pack is None:
        return {
            "baseline_pack_id": "baseline_pack_pending",
            "baseline_policy_ref": "configured experiment policy",
            "baseline_policy_kind": "pending",
            "metrics": {},
            "known_limitations": ["No baseline evidence pack was provided for this task packet."],
            "artifact_path": str(baseline_pack_path) if baseline_pack_path is not None else None,
        }
    return {
        "baseline_pack_id": baseline_pack.baseline_pack_id,
        "baseline_policy_ref": baseline_pack.baseline_policy_ref,
        "baseline_policy_kind": baseline_pack.baseline_policy_kind,
        "metrics": dict(sorted(baseline_pack.metrics.items())),
        "known_limitations": list(baseline_pack.known_limitations),
        "artifact_path": str(baseline_pack_path) if baseline_pack_path is not None else None,
    }


def _idea_prompt_summary(idea: IdeaRecord) -> dict[str, Any]:
    return {
        "idea_id": idea.idea_id,
        "mechanism": idea.mechanism,
        "expected_kpi_impact": idea.expected_kpi_impact,
        "novelty_diversity_tag": idea.novelty_diversity_tag,
        "risk": idea.risk,
        "mutation_surface": list(idea.mutation_surface),
        "prior_evidence_artifact_ids": list(idea.prior_evidence_artifact_ids),
        "ablation_requirements": list(idea.ablation_requirements),
        "mdp_grounding": (
            idea.mdp_grounding.model_dump(mode="json") if idea.mdp_grounding is not None else None
        ),
    }


def _selector_prompt_summary(selector_decision: SelectorDecision) -> dict[str, Any]:
    return {
        "selector_decision_id": selector_decision.selector_decision_id,
        "selected_idea_ids": list(selector_decision.selected_idea_ids),
        "selected_candidate_ids": list(selector_decision.selected_candidate_ids),
        "rationale": selector_decision.rationale,
        "diversity_coverage": selector_decision.diversity_coverage,
        "pareto_context": selector_decision.pareto_context,
        "near_miss_context": selector_decision.near_miss_context,
        "interesting_failure_context": selector_decision.interesting_failure_context,
        "next_actions": list(selector_decision.next_actions),
        "combination_plan_id": selector_decision.combination_plan_id,
        "ablation_plan": selector_decision.ablation_plan,
    }


def _preferred_representation(
    discovery_config: DiscoveryConfig,
    ideas: Sequence[IdeaRecord],
) -> str:
    allowed = set(discovery_config.candidate.representations)
    for idea in ideas:
        if idea.novelty_diversity_tag in allowed:
            return idea.novelty_diversity_tag
    if discovery_config.candidate.representations:
        return discovery_config.candidate.representations[0]
    return discovery_config.candidate.family


def _combined_hypothesis(ideas: Sequence[IdeaRecord]) -> str:
    if len(ideas) == 1:
        return ideas[0].mechanism
    return "Combine selected candidate-local mechanisms: " + "; ".join(
        idea.mechanism for idea in ideas
    )


def _candidate_expected_device(discovery_config: DiscoveryConfig) -> str:
    for gate in discovery_config.gates:
        if gate.seed_split in discovery_config.seeds.candidate_visible_splits:
            return gate.budget.device
    return discovery_config.gates[0].budget.device


def _candidate_budget_declaration(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    gate = discovery_config.gates[0]
    for candidate_gate in discovery_config.gates:
        if candidate_gate.seed_split in discovery_config.seeds.candidate_visible_splits:
            gate = candidate_gate
            break
    return {
        "timeout_sec": gate.budget.timeout_sec,
        "memory_bytes": gate.budget.memory_bytes,
        "device": gate.budget.device,
    }


def _assert_text_has_no_hidden_seed_leaks(
    text: str,
    *,
    hidden_seed_ids: Iterable[int],
    artifact_name: str,
) -> None:
    leaked = find_seed_id_leaks(text, hidden_seed_ids)
    if leaked:
        raise DiscoveryArtifactSeedLeakError(
            artifact_name=artifact_name,
            leaked_seed_ids=leaked,
        )


__all__ = [
    "CodingPromptArtifact",
    "build_coding_prompt_artifact",
    "candidate_api_contract",
    "candidate_metadata_template",
    "governance_constraints",
    "prompt_evaluation_plan",
    "render_coding_prompt",
    "stable_hash",
    "write_prompt_artifacts",
]
