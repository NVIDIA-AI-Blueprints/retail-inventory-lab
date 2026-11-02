# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native evaluation and evidence export shared by baseline and learned policies."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from inventory_lab.config import (
    EvaluationProtocol,
    RuntimeConfig,
    ScenarioComponents,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import init_resolved_runtime
from inventory_lab.evaluation import (
    MonteCarloResult,
    build_scenario_manifest,
    run_scenario_evaluation,
    save_results,
)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_protocol(path: Path) -> EvaluationProtocol:
    """Use the native validated schema; this revision has no protocol YAML reader."""
    return EvaluationProtocol.model_validate(yaml.safe_load(path.read_text()))


def evaluation_provenance(
    runtime: RuntimeConfig, identity: dict[str, Any], input_paths: tuple[Path, ...]
) -> dict[str, Any]:
    """Record inputs, source hashes, and package versions for one evaluation."""
    source_paths = sorted(Path("src").rglob("*.py"))
    return {
        "command": sys.argv,
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "inventory-lab",
                "torch",
                "numpy",
                "pandas",
                "pydantic",
                "pyyaml",
            )
        },
        "inventory_lab_direct_url": json.loads(
            importlib.metadata.distribution("inventory-lab").read_text(
                "direct_url.json"
            )
            or "null"
        ),
        "input_sha256": {str(p): sha256(p) for p in input_paths},
        "source_sha256": {str(p): sha256(p) for p in source_paths},
        "policy": identity,
        "runtime": runtime.model_dump(mode="json"),
    }


def evaluate(
    *,
    components: ScenarioComponents,
    policy: Any,
    protocol: EvaluationProtocol,
    output: Path,
    identity: dict[str, Any],
    device: str = "cpu",
    num_envs: int = 2,
    input_paths: tuple[Path, ...] = (),
) -> Path:
    """Run fixed-topology native evaluation and retain complete comparison evidence.

    Later examples pass their loaded policy here. Output paths are never reused.
    No simulator transitions or policy decisions are implemented by this helper.
    """
    required = {"total_cost", "fill_rate", "service_level", "cvar_95"}
    if not required.issubset(protocol.metrics) or not (
        protocol.aggregation.compute_mean and protocol.aggregation.compute_std
    ):
        raise ValueError(
            "Example evaluation requires cost, fill, service, CVaR metrics with mean/std aggregation"
        )
    runtime = RuntimeConfig(device=device, num_envs=num_envs, world_size=1)
    resolved = resolve_launcher_runtime(runtime)
    if resolved.world_size != 1:
        raise ValueError("Reference evaluation requires one process")
    if protocol.measurement_steps is None:
        raise ValueError("Evaluation requires an explicit number of measurement days")
    horizon = protocol.warmup_steps + protocol.measurement_steps
    protocol.validate_for_execution(horizon=horizon, world_size=1)
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    provenance = evaluation_provenance(runtime, identity, input_paths)
    write_json(output / "provenance.json", provenance)
    started = time.monotonic()
    try:
        result = run_scenario_evaluation(
            scenario_components=components,
            policy=policy,
            runtime=runtime,
            resolved_runtime=resolved,
            evaluation_protocol=protocol,
            horizon=horizon,
            dist_info=init_resolved_runtime(resolved),
            store_trajectories=True,
            retain_rollout_results=True,
        )
        manifest = build_scenario_manifest(
            scenario_components=components,
            execution_identity=result.execution_identity,
            runtime=runtime,
            evaluation_protocol=protocol,
            base_seed=42,
            horizon=horizon,
            extra={
                "policy_evaluation": identity,
                "source_hashes": provenance["source_sha256"],
            },
        )
        manifest.finalize(result.wall_clock_seconds)
        native = save_results(result, output_dir=output, manifest=manifest)
        if native is None:
            raise RuntimeError("Native evaluation did not save its results")
        metrics, checks = export_evidence(
            result=result,
            output=output,
            native=native,
            protocol=protocol,
            runtime=runtime,
            horizon=horizon,
            identity=identity,
            provenance=provenance,
        )
        write_json(
            output / "completion.json",
            {"exit_status": 0, "seconds": time.monotonic() - started, **checks},
        )
        print(json.dumps(metrics), flush=True)
        return native
    except Exception as exc:
        write_json(
            output / "completion.json",
            {
                "exit_status": 1,
                "error": repr(exc),
                "seconds": time.monotonic() - started,
            },
        )
        raise


def export_evidence(
    *,
    result: MonteCarloResult,
    output: Path,
    native: Path,
    protocol: EvaluationProtocol,
    runtime: RuntimeConfig,
    horizon: int,
    identity: dict[str, Any],
    provenance: dict[str, Any],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Save counters and comparison metadata alongside native evaluation outputs."""
    # Preserve original tensor dtypes, including integer counters, without flat-record casts.
    torch.save(
        [
            {
                "episode_seeds": rr.episode_seeds,
                "metadata": rr.metadata,
                "kpis": rr.batched_kpis,
            }
            for rr in result.rollout_results
        ],
        output / "native_kpis.pt",
    )
    # Keep the small display/selection interface; derive every aggregate from Lab.
    summary = result.summary
    metrics = {
        "mean_total_cost": summary["total_cost"]["mean"],
        "mean_fill_rate_percentage": summary["fill_rate"]["mean"] * 100,
        "mean_service_level_percentage": summary["service_level"]["mean"] * 100,
        "total_cost_std": summary["total_cost"]["std"],
        "cvar_95_total_cost": summary["cvar_95"]["value"],
    }
    if len(result.episode_records) != protocol.num_episodes or not all(
        math.isfinite(v) for v in metrics.values()
    ):
        raise ValueError("Incomplete episodes or nonfinite metrics")
    checks = export_diagnostics(result, output, protocol)
    write_json(output / "metrics.json", metrics)
    write_json(
        output / "handoff.json",
        {
            "schema_version": 1,
            "native_output": str(native.relative_to(output)),
            "metrics": "metrics.json",
            "native_counters": "native_kpis.pt",
            "policy": identity,
            "execution_identity": result.metadata["execution_identity"],
            "protocol": protocol.model_dump(mode="json"),
            "horizon": horizon,
            "runtime": runtime.model_dump(mode="json"),
            "inventory_lab_revision": (provenance["inventory_lab_direct_url"] or {})
            .get("vcs_info", {})
            .get("commit_id"),
            "trajectory_sha256": {
                p.name: sha256(p)
                for p in sorted((native / "trajectories").glob("*.pt"))
            },
            "pairing": "Require identical episode order, rollout groups, revision, scenario and actual demand/lead_times tensors.",
        },
    )
    return metrics, checks


def export_diagnostics(
    result: MonteCarloResult, output: Path, protocol: EvaluationProtocol
) -> dict[str, Any]:
    """Summarize node/SKU service in the measurement and final 125-period windows."""
    rows = []
    episode_offset = 0
    for rollout in result.rollout_results:
        tensors = rollout.trajectories
        actions = tensors["actions"]
        if not torch.isfinite(actions).all() or (actions < 0).any():
            raise ValueError("Invalid requested action")
        for window, start in (
            ("measurement", protocol.warmup_steps),
            ("late", max(protocol.warmup_steps, rollout.horizon - 125)),
        ):
            demand = tensors["demand"][:, start:]
            lost_sales = tensors["lost_sales"][:, start:]
            if (
                not torch.isfinite(demand).all()
                or not torch.isfinite(lost_sales).all()
                or (lost_sales > demand).any()
            ):
                raise ValueError("Invalid native demand/loss evidence")
            for batch_index in range(rollout.num_episodes):
                for retailer_index, node_index in enumerate(
                    result.metadata["retailer_node_indices"]
                ):
                    for sku_index, sku_id in enumerate(
                        result.metadata["sku_ids_by_idx"]
                    ):
                        pair_demand = demand[batch_index, :, retailer_index, sku_index]
                        pair_lost_sales = lost_sales[
                            batch_index, :, retailer_index, sku_index
                        ]
                        demand_units = float(pair_demand.sum())
                        lost_units = float(pair_lost_sales.sum())
                        if demand_units <= 0:
                            continue
                        service_level = 1 - float((pair_lost_sales > 0).float().mean())
                        rows.append(
                            {
                                "episode_id": episode_offset + batch_index,
                                "window": window,
                                "node_idx": node_index,
                                "sku_id": sku_id,
                                "demand": demand_units,
                                "lost_sales": lost_units,
                                "fill_rate": 1 - lost_units / demand_units,
                                "service_level": service_level,
                            }
                        )
        episode_offset += rollout.num_episodes
    pd.DataFrame(rows).to_parquet(output / "demanded_pair_windows.parquet", index=False)
    return {
        "episodes": episode_offset,
        "valid_requested_actions": True,
        "demanded_pair_window_rows": len(rows),
    }
