"""Baseline evidence-pack generation for discovery.

This module is an artifact orchestration layer. It consumes existing validated
discovery, experiment, simulator, and baseline-policy paths; it does not define
transition, stochastic-process, feasibility, cost, reward, or KPI semantics.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from inventory_lab.config.discovery import (
    DiscoveryConfig,
    DiscoveryGateConfig,
    DiscoverySeedBundleConfig,
)
from inventory_lab.config.experiment import ExperimentConfig
from inventory_lab.config.policy import SSPolicyConfig
from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
from inventory_lab.policies.ss_policy import SSPolicy
from inventory_lab.run import _resolve_and_validate

from .artifacts import assert_no_hidden_seed_leaks, write_json_artifact
from .candidates import NoOrderRolloutPolicy
from .evaluator import (
    _build_gate_experiment_config,
    _gate_kind,
    _hardware_metadata,
    _peak_memory_bytes,
    _reset_peak_memory,
    _score_metrics,
    _seed_bundle_path,
    _select_gate,
    _ts1_readiness,
    load_discovery_config,
    load_seed_bundle,
)
from .models import BaselineComparison, BaselineEvidencePack, DiscoveryScore, GateResult
from .reproducibility import gate_target
from .runtime_guard import time_limit


@dataclass(frozen=True)
class DiscoveryBaselineResult:
    """Returned by :func:`run_discover_baseline`."""

    pack: BaselineEvidencePack
    score: DiscoveryScore
    run_dir: Path
    baseline_dir: Path
    baseline_pack_path: Path
    score_path: Path
    resolved_discovery_config_path: Path
    resolved_experiment_config_path: Path
    baseline_summary_path: Path


_BASELINE_ROLLOUT_GATE_KINDS = {
    "toy_invariant_rollout",
    "baseline_smoke",
    "ts1_search_ranking",
    "ts1_validation_ranking",
    "ts2_scaled_ranking",
    "held_out_promotion",
    "champion_bakeoff",
}


def run_discover_baseline(
    discovery_config_path: Path,
    *,
    output: Path,
    gate_name: str | None = None,
    baseline_policy_ref: Path | None = None,
    command_argv: list[str] | None = None,
) -> DiscoveryBaselineResult:
    """Run the configured baseline policy and write a baseline evidence pack.

    The selected gate supplies explicit rollout budget and seed-split metadata.
    If no gate is provided, ``baseline_smoke`` is preferred when present to
    avoid accidentally launching an expensive TS1/TS2 ranking gate.
    """
    wall_start = time.perf_counter()
    discovery_config = load_discovery_config(discovery_config_path)
    selected_gate = _select_baseline_gate(discovery_config, gate_name)
    seed_bundle = load_seed_bundle(_seed_bundle_path(discovery_config, selected_gate.seed_split))
    experiment_config = _build_gate_experiment_config(
        discovery_config,
        selected_gate,
        seed_bundle,
    )
    selected_target = gate_target(discovery_config, selected_gate)
    baseline_policy_path = _resolve_baseline_policy_ref(
        Path(str(selected_target["experiment"])),
        baseline_policy_ref,
    )
    if baseline_policy_ref is not None:
        experiment_config = _with_baseline_policy_override(experiment_config, baseline_policy_path)

    run_dir = Path(output)
    baseline_dir = run_dir / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    device, graph = _resolve_and_validate(
        experiment_config,
        device_override=selected_gate.budget.device,
    )
    policy = SSPolicy(experiment_config.policy, graph)

    gate_start = time.perf_counter()
    peak_start = _reset_peak_memory(device)
    with time_limit(selected_gate.budget.timeout_sec):
        baseline_result = run_monte_carlo_evaluation(
            experiment_config,
            policy=policy,
            graph=graph,
            device=device,
        )
        trivial_result = run_monte_carlo_evaluation(
            experiment_config,
            policy=NoOrderRolloutPolicy(graph.num_actions),
            graph=graph,
            device=device,
        )
    peak_memory = _peak_memory_bytes(device, peak_start)
    if selected_gate.budget.memory_bytes > 0 and peak_memory > selected_gate.budget.memory_bytes:
        raise RuntimeError(
            f"baseline peak memory {peak_memory} exceeded budget "
            f"{selected_gate.budget.memory_bytes}"
        )

    metrics = _score_metrics(baseline_result)
    _assert_metrics_finite(metrics)
    gate_result = GateResult(
        name=selected_gate.name,
        runtime_sec=time.perf_counter() - gate_start,
        peak_memory_bytes=peak_memory,
        status="passed",
        details={
            "kind": _gate_kind(selected_gate),
            "seed_split": selected_gate.seed_split,
            "num_envs": experiment_config.simulator.num_envs,
            "episode_horizon": experiment_config.simulator.episode_horizon,
            "baseline": experiment_config.policy.name,
        },
    )
    baseline_comparison = BaselineComparison(
        baseline_id=experiment_config.policy.name,
        delta_mean_total_cost=0.0,
        percent_delta_mean_total_cost=0.0,
        common_random_numbers=seed_bundle.common_random_numbers,
        reason="baseline self-comparison",
    )
    trivial_comparison = _baseline_to_trivial_comparison(
        baseline_result,
        trivial_result,
        baseline_id="trivial_no_order",
        common_random_numbers=seed_bundle.common_random_numbers,
    )

    resolved_discovery_path = baseline_dir / "resolved_discovery_config.json"
    resolved_experiment_path = baseline_dir / "resolved_experiment_config.json"
    baseline_summary_path = baseline_dir / "baseline_summary.json"
    trivial_summary_path = baseline_dir / "trivial_no_order_summary.json"
    score_path = baseline_dir / "score.json"
    pack_path = baseline_dir / "baseline_evidence_pack.json"

    resolved_config_payload = {
        "discovery": discovery_config.model_dump(mode="json"),
        "experiment": experiment_config.model_dump(mode="json"),
        "gate": selected_gate.model_dump(mode="json"),
        "seed_bundle": seed_bundle.model_dump(mode="json"),
        "baseline_policy_ref": str(baseline_policy_path),
    }
    hidden_seed_ids = _promotion_seed_ids(discovery_config)
    seed_summaries = _seed_split_summaries(discovery_config)

    write_json_artifact(resolved_discovery_path, discovery_config)
    write_json_artifact(resolved_experiment_path, experiment_config)
    write_json_artifact(baseline_summary_path, baseline_result.summary)
    write_json_artifact(trivial_summary_path, trivial_result.summary)

    artifact_paths = {
        "baseline_evidence_pack": str(pack_path),
        "score": str(score_path),
        "resolved_discovery_config": str(resolved_discovery_path),
        "resolved_experiment_config": str(resolved_experiment_path),
        "baseline_summary": str(baseline_summary_path),
        "trivial_no_order_summary": str(trivial_summary_path),
    }
    score = DiscoveryScore(
        candidate_id=_baseline_candidate_id(experiment_config),
        status="passed",
        metrics=metrics,
        baseline_comparisons=[baseline_comparison],
        seed_split=selected_gate.seed_split,
        scenario=str(selected_target["scenario"]),
        runtime_sec=time.perf_counter() - wall_start,
        peak_memory_bytes=peak_memory,
        gates=[gate_result],
        hardware=_hardware_metadata(device),
        artifacts=artifact_paths,
    )
    score_hash = _stable_score_hash(score)
    write_json_artifact(
        score_path,
        score,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )

    pack_payload = {
        "baseline_pack_id": _baseline_pack_id(discovery_config, selected_gate, score_hash),
        "created_at": datetime.now(UTC).isoformat(),
        "objective": {
            "primary_metric": discovery_config.target.primary_metric,
            "direction": "minimize",
            "source": "discovery.target.primary_metric",
        },
        "constraints": _baseline_constraints(discovery_config),
        "scenario": str(selected_target["scenario"]),
        "scenario_config_snapshot_path": str(resolved_experiment_path),
        "baseline_policy_ref": str(baseline_policy_path),
        "baseline_policy_kind": experiment_config.policy.family,
        "allowed_mutation_surface": discovery_config.candidate.mutation_scope,
        "evaluation_budget": _evaluation_budget(selected_gate, seed_bundle, experiment_config),
        "seed_split_summaries": seed_summaries,
        "metrics": metrics,
        "component_kpis": baseline_result.summary,
        "baseline_comparisons": [baseline_comparison.model_dump(mode="json")],
        "gate_results": [gate_result.model_dump(mode="json")],
        "hardware": _hardware_metadata(device),
        "commands": [_command_record(discovery_config_path, output, selected_gate, command_argv)],
        "artifact_paths": artifact_paths,
        "baseline_policy_hash": _hash_path_or_json(
            baseline_policy_path,
            experiment_config.policy.model_dump(mode="json"),
        ),
        "resolved_config_hash": _hash_json(resolved_config_payload),
        "score_hash": score_hash,
        "pack_hash": "pending",
        "trivial_baseline_comparisons": [trivial_comparison.model_dump(mode="json")],
        "ts1_readiness_checklist": _ts1_readiness(discovery_config, selected_gate),
        "known_limitations": _known_limitations(discovery_config, selected_gate),
        "human_notes": None,
        "dashboard_links": [],
    }
    pack_payload["pack_hash"] = _stable_pack_hash(pack_payload)
    pack = BaselineEvidencePack.model_validate(pack_payload)
    assert_no_hidden_seed_leaks(
        pack,
        hidden_seed_ids=hidden_seed_ids,
        artifact_name=pack_path.name,
    )
    write_json_artifact(pack_path, pack)
    return DiscoveryBaselineResult(
        pack=pack,
        score=score,
        run_dir=run_dir,
        baseline_dir=baseline_dir,
        baseline_pack_path=pack_path,
        score_path=score_path,
        resolved_discovery_config_path=resolved_discovery_path,
        resolved_experiment_config_path=resolved_experiment_path,
        baseline_summary_path=baseline_summary_path,
    )


def _select_baseline_gate(
    config: DiscoveryConfig,
    gate_name: str | None,
) -> DiscoveryGateConfig:
    if gate_name is not None:
        gate = _select_gate(config, gate_name)
    else:
        preferred = [
            gate
            for gate in config.gates
            if gate.name == "baseline_smoke" or _gate_kind(gate) == "baseline_smoke"
        ]
        if preferred:
            gate = preferred[0]
        else:
            visible_splits = set(config.seeds.candidate_visible_splits)
            rollout_gates = [
                candidate_gate
                for candidate_gate in config.gates
                if _gate_kind(candidate_gate) in _BASELINE_ROLLOUT_GATE_KINDS
                and candidate_gate.seed_split in visible_splits
            ]
            if not rollout_gates:
                raise ValueError(
                    "discover-baseline needs an explicit rollout gate; no baseline_smoke "
                    "or candidate-visible rollout gate is configured"
                )
            gate = rollout_gates[0]
    kind = _gate_kind(gate)
    if kind not in _BASELINE_ROLLOUT_GATE_KINDS:
        raise ValueError(
            f"discover-baseline requires a rollout gate, got {gate.name!r} with kind {kind!r}"
        )
    return gate


def _with_baseline_policy_override(
    experiment_config: ExperimentConfig,
    baseline_policy_path: Path,
) -> ExperimentConfig:
    with baseline_policy_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"baseline policy config must be a YAML mapping: {baseline_policy_path}")
    return experiment_config.model_copy(update={"policy": SSPolicyConfig(**raw)})


def _resolve_baseline_policy_ref(
    experiment_path: Path,
    baseline_policy_ref: Path | None,
) -> Path:
    if baseline_policy_ref is not None:
        if not baseline_policy_ref.exists():
            raise FileNotFoundError(f"baseline policy config not found: {baseline_policy_ref}")
        return baseline_policy_ref
    with Path(experiment_path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict) or not raw.get("policy"):
        raise ValueError(f"experiment config is missing policy ref: {experiment_path}")
    policy_ref = Path(str(raw["policy"]))
    if policy_ref.is_absolute():
        return policy_ref
    return policy_ref


def _seed_split_summaries(config: DiscoveryConfig) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for split in ("search", "validation", "promotion"):
        bundle = load_seed_bundle(_seed_bundle_path(config, split))
        summaries[split] = {
            "bundle_name": bundle.name,
            "split": bundle.split,
            "candidate_visible": bundle.candidate_visible,
            "seed_count": len(bundle.seed_ids),
            "seed_ids_hash": _hash_json(bundle.seed_ids),
            "common_random_numbers": bundle.common_random_numbers,
            "deterministic_stream_replay": bundle.deterministic_stream_replay,
            "num_envs": bundle.num_envs,
            "episode_horizon": bundle.episode_horizon,
        }
    return summaries


def _promotion_seed_ids(config: DiscoveryConfig) -> list[int]:
    return load_seed_bundle(config.seeds.promotion).seed_ids


def _evaluation_budget(
    gate: DiscoveryGateConfig,
    seed_bundle: DiscoverySeedBundleConfig,
    experiment_config: ExperimentConfig,
) -> dict[str, Any]:
    return {
        "gate": gate.name,
        "gate_kind": _gate_kind(gate),
        "seed_split": gate.seed_split,
        "timeout_sec": gate.budget.timeout_sec,
        "memory_bytes": gate.budget.memory_bytes,
        "device": gate.budget.device,
        "num_envs": experiment_config.simulator.num_envs,
        "episode_horizon": experiment_config.simulator.episode_horizon,
        "seed_count": len(seed_bundle.seed_ids),
        "num_episodes": experiment_config.evaluation.num_episodes,
        "target_wall_clock_sec": gate.budget.target_wall_clock_sec,
    }


def _baseline_constraints(config: DiscoveryConfig) -> dict[str, Any]:
    return {
        "simulator_source_of_truth": True,
        "no_simulator_semantic_changes": True,
        "no_reward_cost_kpi_redefinition": True,
        "external_agent_orchestrator_required": False,
        "candidate_action_shape": config.candidate.action_shape,
        "allowed_mutation_surface": config.candidate.mutation_scope,
        "candidate_visible_seed_splits": config.seeds.candidate_visible_splits,
        "hidden_promotion_seeds_redacted": True,
    }


def _known_limitations(
    config: DiscoveryConfig,
    gate: DiscoveryGateConfig | None = None,
) -> list[str]:
    scenario = (
        str(gate_target(config, gate)["scenario"]) if gate is not None else config.target.scenario
    )
    if scenario != "test_structure_1":
        return []
    readiness = _ts1_readiness(config, gate)
    if readiness.get("representation_ranking_claim_allowed") is True:
        return []
    limitation = readiness.get("limitation_label") or "ts1_readiness_not_accepted"
    return [f"TS1 representation-ranking claims are limited by {limitation}."]


def _command_record(
    discovery_config_path: Path,
    output: Path,
    gate: DiscoveryGateConfig,
    command_argv: list[str] | None,
) -> dict[str, Any]:
    argv = command_argv or [
        "inventory-lab",
        "discover-baseline",
        str(discovery_config_path),
        "--output",
        str(output),
        "--gate",
        gate.name,
    ]
    return {
        "name": "discover-baseline",
        "argv": argv,
        "cwd": str(Path.cwd()),
        "gate": gate.name,
        "agent_runtime": "not_required",
    }


def _baseline_candidate_id(experiment_config: ExperimentConfig) -> str:
    return f"baseline_{experiment_config.policy.name}"


def _baseline_to_trivial_comparison(
    baseline_result: Any,
    trivial_result: Any,
    *,
    baseline_id: str,
    common_random_numbers: bool,
) -> BaselineComparison:
    baseline_cost = _score_metrics(baseline_result)["mean_total_cost"]
    trivial_cost = _score_metrics(trivial_result)["mean_total_cost"]
    delta = baseline_cost - trivial_cost
    percent = 0.0 if trivial_cost == 0 else (delta / trivial_cost) * 100.0
    return BaselineComparison(
        baseline_id=baseline_id,
        delta_mean_total_cost=delta,
        percent_delta_mean_total_cost=percent,
        common_random_numbers=common_random_numbers,
        reason="configured baseline compared against trivial no-order policy",
    )


def _baseline_pack_id(
    config: DiscoveryConfig,
    gate: DiscoveryGateConfig,
    score_hash: str,
) -> str:
    target = gate_target(config, gate)
    digest = _hash_json(
        {
            "scenario": target["scenario"],
            "gate": gate.name,
            "score_hash": score_hash,
        }
    )
    return f"baseline_pack_{digest[:16]}"


def _assert_metrics_finite(metrics: dict[str, float]) -> None:
    bad = [key for key, value in metrics.items() if not math.isfinite(value)]
    if bad:
        raise ValueError(f"non-finite baseline metrics: {bad}")


def _stable_score_hash(score: DiscoveryScore) -> str:
    payload = score.model_dump(mode="json")
    payload.pop("runtime_sec", None)
    payload.pop("peak_memory_bytes", None)
    payload.pop("hardware", None)
    payload.pop("artifacts", None)
    for gate in payload.get("gates", []):
        gate.pop("runtime_sec", None)
        gate.pop("peak_memory_bytes", None)
    return _hash_json(payload)


def _stable_pack_hash(pack_payload: dict[str, Any]) -> str:
    payload = copy.deepcopy(pack_payload)
    payload.pop("created_at", None)
    payload.pop("commands", None)
    payload.pop("artifact_paths", None)
    payload.pop("scenario_config_snapshot_path", None)
    payload.pop("pack_hash", None)
    for gate in payload.get("gate_results", []):
        gate.pop("runtime_sec", None)
        gate.pop("peak_memory_bytes", None)
    return _hash_json(payload)


def _hash_path_or_json(path: Path, fallback_payload: Any) -> str:
    if path.exists() and path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return _hash_json(fallback_payload)


def _hash_json(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


__all__ = ["DiscoveryBaselineResult", "run_discover_baseline"]
