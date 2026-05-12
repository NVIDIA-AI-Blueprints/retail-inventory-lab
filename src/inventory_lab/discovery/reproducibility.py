"""Discovery reproducibility and gate-plan artifact helpers.

These helpers serialize orchestration metadata only. They do not define or
modify simulator transitions, costs, rewards, feasibility, KPIs, or seed
semantics.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from inventory_lab.config.discovery import (
    DiscoveryConfig,
    DiscoveryGateConfig,
    DiscoverySeedBundleConfig,
)

_KNOWN_ACTION_DIMS = {
    "baseline_structure": 37,
    "test_structure_1": 375,
    "test_structure_2": 7740,
}

_TS1_DEFAULT_PATHS = {
    "experiment": "configs/experiments/ts1_experiment.yaml",
    "network": "configs/networks/test_structure_1",
    "demand": "configs/demand/normal_iid_ts1.yaml",
    "lead_time": "configs/lead_times/stochastic_ts1.yaml",
    "cost": "configs/costs/ts1_costs.yaml",
    "policy": "configs/policies/ss_policy_ts1.yaml",
    "simulator": "configs/simulator/gpu_batched_ts1.yaml",
    "training": "configs/training/ppo_small_ts1.yaml",
    "evaluation": "configs/evaluation/monte_carlo.yaml",
}

_TS2_DEFAULT_PATHS = {
    "single_gpu_smoke_experiment": "configs/experiments/ts2_smoke_experiment.yaml",
    "production_metadata_experiment": "configs/experiments/ts2_experiment.yaml",
    "multigpu_fast_experiment": "configs/experiments/ts2_multigpu_fast_experiment.yaml",
    "multigpu_scaleout_experiment": "configs/experiments/ts2_multigpu_scaleout_experiment.yaml",
    "network": "configs/networks/test_structure_2",
    "simulator": "configs/simulator/gpu_batched_ts2_multigpu.yaml",
    "training_fast": "configs/training/ppo_small_ts2_multigpu_fast.yaml",
    "training_scaleout": "configs/training/ppo_small_ts2_multigpu_scaleout.yaml",
    "overhead_diagnostic": "docs/overhead-analysis.md",
}


def gate_kind(gate: DiscoveryGateConfig) -> str:
    """Return the configured gate kind, falling back to the gate name."""
    return gate.kind or gate.name


def gate_target(config: DiscoveryConfig, gate: DiscoveryGateConfig) -> dict[str, Any]:
    """Return the target scenario/experiment for a gate."""
    target = gate.target or config.target
    return {
        "scenario": target.scenario,
        "experiment": str(target.experiment),
        "primary_metric": target.primary_metric,
        "uses_gate_override": gate.target is not None,
    }


def gate_action_shape(config: DiscoveryConfig, gate: DiscoveryGateConfig) -> str | None:
    """Return the expected flat batched action shape for a gate target."""
    scenario = str(gate_target(config, gate)["scenario"])
    action_dim = _KNOWN_ACTION_DIMS.get(scenario)
    if action_dim is None:
        return None
    return f"(B, {action_dim})"


def build_gate_catalog(config: DiscoveryConfig) -> dict[str, Any]:
    """Return seed-redacted gate metadata for decisions and prompts."""
    visible_splits = set(config.seeds.candidate_visible_splits)
    gates: list[dict[str, Any]] = []
    for index, gate in enumerate(config.gates):
        kind = gate_kind(gate)
        gates.append(
            {
                "index": index,
                "name": gate.name,
                "kind": kind,
                "seed_split": gate.seed_split,
                "candidate_visible": gate.seed_split in visible_splits,
                "target": gate_target(config, gate),
                "action_shape": gate_action_shape(config, gate),
                "decision_role": _gate_decision_role(kind),
                "budget": {
                    "timeout_sec": gate.budget.timeout_sec,
                    "memory_bytes": gate.budget.memory_bytes,
                    "device": gate.budget.device,
                    "num_envs": gate.budget.num_envs,
                    "episode_horizon": gate.budget.episode_horizon,
                    "target_wall_clock_sec": gate.budget.target_wall_clock_sec,
                    "max_act_time_ratio": gate.budget.max_act_time_ratio,
                },
            }
        )
    return {
        "schema_version": 1,
        "primary_discovery_target": {
            "scenario": config.target.scenario,
            "experiment": str(config.target.experiment),
            "action_shape": config.candidate.action_shape,
            "role": "first_ranking_target",
        },
        "ts1": {
            "role": "first_discovery_ranking_target",
            "scenario": "test_structure_1",
            "action_shape": "(B, 375)",
            "paths": _TS1_DEFAULT_PATHS,
        },
        "ts2": {
            "role": "finalist_scaled_stress_gate",
            "scenario": "test_structure_2",
            "action_shape": "(B, 7740)",
            "paths": _TS2_DEFAULT_PATHS,
            "memory_budget_reference": "docs/overhead-analysis.md",
        },
        "gate_order": [gate["name"] for gate in gates],
        "gates": gates,
        "cascade": config.cascade.model_dump(mode="json"),
        "ranking_policy": (
            "TS1 search ranking is the first discovery ranking target; TS1 validation "
            "uses validation seeds; TS2 scaled ranking is a finalist stress gate and "
            "does not replace held-out promotion evidence."
        ),
        "hidden_context_policy": (
            "Promotion seed IDs, hidden stress details, and per-seed promotion traces "
            "are withheld from candidate-visible prompts and artifacts."
        ),
    }


def seed_bundle_summary(bundle: DiscoverySeedBundleConfig) -> dict[str, Any]:
    """Return seed-bundle metadata, redacting hidden promotion seed IDs."""
    summary = {
        "name": bundle.name,
        "split": bundle.split,
        "candidate_visible": bundle.candidate_visible,
        "seed_count": len(bundle.seed_ids),
        "seed_ids_hash": stable_hash(bundle.seed_ids),
        "common_random_numbers": bundle.common_random_numbers,
        "deterministic_stream_replay": bundle.deterministic_stream_replay,
        "num_envs": bundle.num_envs,
        "episode_horizon": bundle.episode_horizon,
    }
    if bundle.candidate_visible:
        summary["seed_ids"] = list(bundle.seed_ids)
    else:
        summary["seed_ids"] = "<hidden>"
    return summary


def load_seed_bundle(path: Path) -> DiscoverySeedBundleConfig:
    """Load one seed bundle without importing evaluator code."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"seed bundle must be a YAML mapping: {path}")
    return DiscoverySeedBundleConfig(**raw)


def seed_split_summaries(config: DiscoveryConfig) -> dict[str, Any]:
    """Return summaries for search, validation, and promotion seed bundles."""
    return {
        "search": seed_bundle_summary(load_seed_bundle(config.seeds.search)),
        "validation": seed_bundle_summary(load_seed_bundle(config.seeds.validation)),
        "promotion": seed_bundle_summary(load_seed_bundle(config.seeds.promotion)),
    }


def stable_hash(payload: Any) -> str:
    """Return a stable SHA-256 hash for JSON-compatible payloads."""
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _gate_decision_role(kind: str) -> str:
    if kind == "static_scan":
        return "hard_static_guard"
    if kind in {"toy_invariant_rollout", "baseline_smoke", "runtime_gpu_hot_path"}:
        return "pre_ranking_safety_guard"
    if kind == "ts1_search_ranking":
        return "first_ranking_target_search"
    if kind == "ts1_validation_ranking":
        return "first_ranking_target_validation"
    if kind == "ts2_scaled_ranking":
        return "finalist_scaled_stress"
    if kind in {"held_out_promotion", "champion_bakeoff"}:
        return "hidden_promotion_review"
    return "custom_gate"
