# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze the approved experimental design before any simulation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import yaml


def main() -> None:
    """Write disjoint exact labels, candidate vectors and immutable design hashes."""
    root = Path("runs/hybrid-retailer-ss-upstream-ppo/20261025-execution")
    target = root / "predeclaration.json"
    if target.exists():
        raise FileExistsError(target)
    groups = {
        "smoke": (925000000, 2),
        "retailer_search": (925010000, 32),
        "retailer_selection": (925020000, 128),
        "ppo_validation": (925030000, 128),
        "baseline_search": (925040000, 32),
        "baseline_selection": (925050000, 128),
        "confirmation": (925080000, 1000),
        "cloning": (925090000, 32),
    }
    labels = {
        key: list(range(start, start + count)) for key, (start, count) in groups.items()
    }
    for index in range(16):
        labels[f"train_{index:02d}"] = list(
            range(926000000 + index * 10000, 926000000 + index * 10000 + 4000)
        )
    labels["pilot"] = list(range(927000000, 927004000))
    flat = [v for group in labels.values() for v in group]
    if len(flat) != len(set(flat)):
        raise ValueError("Overlapping labels")
    # Exact integer tokens avoid accidental decimal/digest substring matches.
    import re

    reserved = set(flat)
    conflicts = []
    scanned = []
    for directory in ("configs/evaluation", "configs/training", "runs"):
        for path in Path(directory).rglob("*"):
            if path.suffix not in {".json", ".yaml", ".yml"} or root in path.parents:
                continue
            if path.stat().st_size > 10_000_000:
                continue
            found = reserved.intersection(
                int(x)
                for x in re.findall(
                    r"(?<![\w.])\d{9}(?![\w.])", path.read_text(errors="replace")
                )
            )
            scanned.append(str(path))
            if found:
                conflicts.append({"path": str(path), "labels": sorted(found)})
    if conflicts:
        raise ValueError(conflicts)
    (root / "seed-audit.json").write_text(
        json.dumps({"scanned": scanned, "conflicts": conflicts}, indent=2)
    )
    for name in groups:
        config = {
            "num_episodes": len(labels[name]),
            "episode_seeds": labels[name],
            "warmup_steps": 60,
            "measurement_steps": 365,
            "metrics": [
                "total_cost",
                "holding_cost",
                "fill_rate",
                "lost_sales_units",
                "lost_sales_cost",
                "service_level",
                "cvar_95",
            ],
            "aggregation": {
                "compute_mean": True,
                "compute_std": True,
                "compute_quantiles": [0.05, 0.5, 0.95],
            },
        }
        Path(f"configs/evaluation/hybrid_{name}.yaml").write_text(
            yaml.safe_dump(config)
        )
    vectors = [[1.0] * 8, [1.5] * 4 + [0.75] * 4]
    sobol = torch.quasirandom.SobolEngine(8, scramble=True, seed=250125)
    points = sobol.draw(126).double()
    vectors += (
        points * torch.tensor([2.5] * 4 + [1.75] * 4)
        + torch.tensor([0.5] * 4 + [0.25] * 4)
    ).tolist()
    base = (
        torch.quasirandom.SobolEngine(4, scramble=True, seed=250126).draw(127).double()
    )
    baseline = [[1.0] * 4] + (
        base * torch.tensor([2.5, 2.5, 1.75, 1.75])
        + torch.tensor([0.5, 0.5, 0.25, 0.25])
    ).tolist()
    design = {
        "experiment": "experiment-fc54f756-1594-4199-8ae6-f9cf5e5635f0",
        "arena_job": "subagent-run-92bc3618-8f44-48cf-b2b4-ee32f6d18e31",
        "objective": "Minimum mean native total network cost ONLY; no KPI eligibility or stopping.",
        "horizon": 425,
        "warmup": 60,
        "measurement": 365,
        "labels": labels,
        "evaluation_group_size": 2,
        "retailer_coarse": vectors,
        "baseline_coarse": baseline,
        "refinement": {
            "centers": 4,
            "points_per_center": 32,
            "offset": "scrambled Sobol(8, seed=250127 + center rank), [-.25,.25], clipped; reject duplicates and draw next",
            "finalists": 8,
        },
        "retailer_freeze": "one selection by mean network cost on retailer_selection; then immutable YAML + SHA256",
        "model": {
            "hidden": [256, 256],
            "activation": "SiLU",
            "gate": "Bernoulli logits",
            "quantity": "LogNormal unbounded location; fixed forecast scale",
            "sigma": [0.05, 0.30],
            "sigma_initial": 0.1,
            "decoder": "gate_probability >= .5, conditional median",
        },
        "training": {
            "environments": 32,
            "rollout": 128,
            "epochs": 4,
            "minibatch": 8192,
            "gamma": 1.0,
            "gae_lambda": 0.95,
            "reward_divisor": 100,
            "critic_lr": 0.0003,
            "value_coefficient": 0.5,
            "entropy_coefficient": 0.001,
            "gradient_clip": 0.5,
            "kl_limit": 0.02,
            "advantage": "single pooled RMS; no per-SKU whitening",
            "spread_lr": "actor lr / 10",
            "max_updates": 404,
            "wall_hours": 8,
            "validation_every": 16,
            "model_seeds": [42, 43, 44, 45],
            "settings": [[0.00003, 0.1], [0.00003, 0.2], [0.0001, 0.1], [0.0001, 0.2]],
            "tie_break": ["config id", "seed", "earlier update"],
        },
        "cloning": {
            "enabled": True,
            "groups": 1,
            "environments": 32,
            "days": 425,
            "keep_days": "every eighth pre-transition day",
            "epochs": 10,
            "batch": 8192,
            "lr": 0.0003,
            "loss": "BCE gates + active squared log-scaled quantities",
            "initialization_seed": 250128,
            "data": "training-only cloning labels; native upstream with frozen retailers",
            "normalization": "fixed physical scaling only; no fitted affine statistics",
        },
        "pilot": {
            "updates": 64,
            "setting": 0,
            "seed": 42,
            "separate_attempt": True,
            "gate": "finite optimization, nonzero actor gradients, reload equality, completed paired B1 validation; weak cost is diagnostic, no service gate",
        },
        "resources": {
            "concurrent_gpus": 16,
            "main_gpu_hours": 128,
            "aux_gpu_hours": 32,
            "total_gpu_hours": 160,
            "pilot_wall_hours": 2,
            "calibration_gpu_hours": 12,
            "confirmation_gpu_hours": 16,
            "other_gpu_hours": 2,
        },
        "retention": "shared storage; per-group native KPIs, exogenous SHA256, cost attribution and aggregate diagnostics; full native replay for finalists; no per-step tensor archives per trial",
        "bootstrap": {
            "resamples": 20000,
            "seed": 250129,
            "unit": "whole ordered two-row rollout group",
        },
        "optional_context_ppo": False,
        "plan_hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path("plans/hybrid-retailer-ss-upstream-ppo.md"),
                Path("plans/hybrid-retailer-ss-upstream-ppo-literature.md"),
            ]
        },
        "input_hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path("uv.lock"),
                Path("pyproject.toml"),
                *Path("configs/scenarios/retail_10n_2000sku_v1").rglob("*"),
            ]
            if p.is_file()
        },
        "implementation_revisions": "All source snapshots hashed before each launch; fixes recorded without overwriting attempts.",
    }
    target.write_text(json.dumps(design, indent=2) + "\n")
    (root / "predeclaration.sha256").write_text(
        hashlib.sha256(target.read_bytes()).hexdigest() + "\n"
    )
    print("Frozen", target)


if __name__ == "__main__":
    main()
