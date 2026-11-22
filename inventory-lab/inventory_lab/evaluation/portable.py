# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit portable-bundle evaluation using native scenario accounting."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

from inventory_lab import __version__
from inventory_lab.config.evaluation import EvaluationProtocol
from inventory_lab.config.runtime import RuntimeConfig
from inventory_lab.config.scenario import (
    ScenarioReference,
    load_scenario_components,
    resolve_scenario_bundle,
    scenario_bundle_digest,
)
from inventory_lab.evaluation.bundle import (
    OBSERVATION_CONTRACT,
    BundlePolicyAdapter,
    verify_policy_bundle,
)
from inventory_lab.evaluation.manifest import build_scenario_manifest
from inventory_lab.evaluation.monte_carlo import MonteCarloResult, run_scenario_evaluation
from inventory_lab.evaluation.reporting import save_results

# Arena metric names are display conventions over native Inventory Lab KPIs.
# Fraction-to-percentage conversions happen only here, after native aggregation.
_ARENA_METRIC_ALIASES = {
    "total_cost": ("mean_total_cost", 1.0),
    "fill_rate": ("mean_fill_rate_percentage", 100.0),
    "service_level": ("mean_service_level_percentage", 100.0),
    "cvar_95": ("cvar_95_total_cost", 1.0),
}


def _source_digest() -> str:
    """Hash package Python sources, including simulator and evaluator code."""
    package = Path(__file__).resolve().parents[1]
    files = {
        path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _metrics_for_receipt(result: MonteCarloResult) -> dict[str, float]:
    """Flatten native means and scalar tail statistics with explicit aliases."""
    metrics: dict[str, float] = {}
    for name, statistics in result.summary.items():
        value = statistics.get("mean", statistics.get("value"))
        if value is not None:
            metrics[name] = value
            alias = _ARENA_METRIC_ALIASES.get(name)
            if alias is not None:
                label, factor = alias
                metrics[label] = value * factor
    cost_std = result.summary.get("total_cost", {}).get("std")
    if cost_std is not None:
        metrics["total_cost_std"] = cost_std
    if any(not math.isfinite(value) for value in metrics.values()):
        raise ValueError("evaluation metrics must be finite")
    return metrics


def _write_receipt(path: Path, payload: dict[str, Any]) -> None:
    """Atomically publish a complete JSON receipt within the owned output root."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def evaluate_policy_bundle(
    *,
    bundle_directory: str | Path,
    scenario: str,
    protocol_path: str | Path,
    horizon: int,
    output_directory: str | Path,
    catalog_root: str | Path | None = None,
    device: str = "cpu",
    num_envs: int = 1,
    policy_seed: int = 0,
    request_id: str | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a verified local bundle and publish ``evaluation.json``.

    The output directory must not exist. ``bundle_directory/eval`` is the
    reserved official output location and is excluded from policy hashes.
    Other outputs must stay outside the policy source tree. Once claimed,
    failures publish
    a failed receipt and are re-raised. Successful receipts point to the native
    timestamped result artifacts. Evaluation uses one fresh bundle policy per
    rollout group, retaining its history across the warm-up measurement boundary.

    ``policy_seed`` independently seeds policy initialization, reset, actions,
    and cleanup through Python, NumPy, and Torch. Replay retains the simulator's
    fixed-topology contract; changing batch size may change stochastic results.
    """
    output = Path(output_directory).absolute()
    if output.exists():
        raise FileExistsError(f"evaluation output already exists: {output}")

    # Resolve paths before protecting source trees from generated output.
    # The reserved eval/ subtree is excluded from the policy bundle hash.
    scenario_root = resolve_scenario_bundle(ScenarioReference(id=scenario), catalog_root=catalog_root)
    bundle_root = Path(bundle_directory).resolve()
    resolved_output = output.resolve()
    nested_policy_output = resolved_output.is_relative_to(bundle_root)
    official_output = resolved_output.is_relative_to(bundle_root / "eval")
    protected_roots = (scenario_root.resolve(), Path(__file__).resolve().parents[1])
    if (nested_policy_output and not official_output) or any(
        resolved_output.is_relative_to(root) for root in protected_roots
    ):
        raise ValueError("evaluation output must be outside bundle, scenario, and package sources, except bundle/eval")

    # Claim a fresh attempt directory so earlier results remain untouched.
    output.mkdir(parents=True, exist_ok=False)
    receipt_path = output / "evaluation.json"
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "request_id": request_id if isinstance(request_id, str) else None,
        "status": "running",
    }
    try:
        if type(horizon) is not int or horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        if type(policy_seed) is not int or not 0 <= policy_seed < 2**63:
            raise ValueError("policy_seed must be an integer in [0, 2**63)")
        if request_id is not None and not isinstance(request_id, str):
            raise ValueError("request_id must be a string when supplied")
        runtime = RuntimeConfig(device=device, num_envs=num_envs)
        receipt["execution"] = {
            "horizon": horizon,
            "device": runtime.device,
            "num_envs": num_envs,
            "policy_seed": policy_seed,
        }

        # Record input identities before running policy code. Hash the same
        # protocol bytes that are parsed into the execution settings.
        bundle = verify_policy_bundle(bundle_directory, project_root=project_root)
        protocol_file = Path(protocol_path).absolute()
        protocol_bytes = protocol_file.read_bytes()
        protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
        protocol = EvaluationProtocol.model_validate(yaml.safe_load(protocol_bytes))
        protocol.validate_for_execution(horizon=horizon, world_size=1)
        source_digest = _source_digest()
        receipt.update(
            bundle_hash=bundle.bundle_hash,
            protocol_sha256=protocol_sha256,
            observation_contract=OBSERVATION_CONTRACT,
            source_identity={
                "package_version": __version__,
                "source_sha256": source_digest,
            },
        )
        components = load_scenario_components(scenario, device=device, catalog_root=catalog_root)
        receipt.update(
            scenario_reference=scenario,
            scenario_source_reference=components.scenario.reference.model_dump(mode="json", exclude_none=True),
            scenario_digest=components.scenario.digest,
        )
        group_index = 0
        policy_group_seeds: list[int] = []

        # Isolate each rollout group's policy state and random stream. The
        # runner keeps that policy alive across warm-up and measurement.
        def policy_factory() -> BundlePolicyAdapter:
            """Derive a private stream seed for the next ordered native group."""
            nonlocal group_index
            payload = f"{policy_seed}:{group_index}".encode("ascii")
            group_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)
            group_index += 1
            policy_group_seeds.append(group_seed)
            return BundlePolicyAdapter(bundle, components.graph, policy_seed=group_seed)

        result = run_scenario_evaluation(
            scenario_components=components,
            policy=None,
            policy_factory=policy_factory,
            runtime=runtime,
            evaluation_protocol=protocol,
            horizon=horizon,
            retain_rollout_results=False,
            include_node_sku_records=False,
        )

        # Reject results if the current inputs no longer match their recorded
        # identities; otherwise the receipt could describe a different policy.
        if verify_policy_bundle(bundle.directory, project_root=bundle.project_root).bundle_hash != bundle.bundle_hash:
            raise ValueError("policy bundle changed during evaluation")
        if hashlib.sha256(protocol_file.read_bytes()).hexdigest() != protocol_sha256:
            raise ValueError("evaluation protocol changed during evaluation")
        if scenario_bundle_digest(components.scenario.bundle_root) != components.scenario.digest:
            raise ValueError("scenario source changed during evaluation")
        if _source_digest() != source_digest:
            raise ValueError("Inventory Lab sources changed during evaluation")

        # Check that metrics are finite before saving native result artifacts.
        metrics = _metrics_for_receipt(result)
        manifest = build_scenario_manifest(
            scenario_components=components,
            execution_identity=result.execution_identity,
            runtime=runtime,
            evaluation_protocol=protocol,
            base_seed=policy_seed,
            horizon=horizon,
            extra={
                "bundle_hash": bundle.bundle_hash,
                "protocol_sha256": protocol_sha256,
                "source_sha256": source_digest,
                "policy_group_seeds": policy_group_seeds,
                "observation_contract": OBSERVATION_CONTRACT,
                "request_id": request_id,
            },
        )
        result.metadata["policy_evaluation"] = manifest.extra
        run_directory = save_results(result, output / "results", manifest=manifest)
        if run_directory is None:
            raise RuntimeError("native evaluator did not save result artifacts")
        artifacts = {
            "summary": "summary.json",
            "episodes": "episodes.parquet",
            "node_sku_kpis": "node_sku_kpis.parquet",
            "execution_identity": "execution_identity.json",
            "manifest": "manifest.json",
        }

        # Keep artifact paths relative so the complete output can be moved.
        receipt.update(
            status="complete",
            metrics=metrics,
            execution_identity=result.execution_identity.to_dict(),
            policy_group_seeds=policy_group_seeds,
            artifacts={
                name: str((run_directory / filename).relative_to(output)) for name, filename in artifacts.items()
            },
        )
        receipt["source_identity"].update(git_sha=manifest.git_sha, git_dirty=manifest.git_dirty)
        _write_receipt(receipt_path, receipt)
        return receipt
    except BaseException as error:
        # Record failures and Python interrupts in this attempt's receipt, then
        # propagate the original exception to the caller.
        receipt.update(
            status="failed",
            error={"type": type(error).__name__, "message": str(error)},
        )
        _write_receipt(receipt_path, receipt)
        raise
