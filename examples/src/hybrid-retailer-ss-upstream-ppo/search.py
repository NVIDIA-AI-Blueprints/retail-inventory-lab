# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cost-only joint threshold search with stage barriers and complete pairing checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml
from inventory_lab.config import load_scenario_components
from policy import FrozenSS, Thresholds
from simulation import evaluate, write_json


def _read(path: Path) -> object:
    """Read JSON evidence at a stage boundary."""
    return json.loads(path.read_text())


def prepare(root: Path, declaration: dict, stage: str) -> None:
    """Freeze complete candidate vectors before any stage evaluation starts."""
    if stage == "coarse":
        vectors = declaration["retailer_coarse"]
        offset = 0
    elif stage == "refine":
        coarse = _complete(root, "coarse")
        centers = sorted(
            coarse, key=lambda row: (row["metrics"]["mean_total_cost"], row["id"])
        )[:4]
        prior = {tuple(row["vector"]) for row in coarse}
        vectors = []
        for rank, center in enumerate(centers):
            engine = torch.quasirandom.SobolEngine(8, scramble=True, seed=250127 + rank)
            count = 0
            while count < 32:
                point = (
                    torch.tensor(center["vector"], dtype=torch.float64)
                    + (engine.draw(1)[0].double() - 0.5) * 0.5
                )
                low = torch.tensor([0.5] * 4 + [0.25] * 4)
                high = torch.tensor([3.0] * 4 + [2.0] * 4)
                vector = tuple(point.maximum(low).minimum(high).tolist())
                if vector not in prior:
                    vectors.append(list(vector))
                    prior.add(vector)
                    count += 1
        offset = 128
        write_json(root / "refinement-centers.json", centers)
    elif stage == "retailer-selection":
        trace = _complete(root, "coarse") + _complete(root, "refine")
        selected = sorted(
            trace, key=lambda row: (row["metrics"]["mean_total_cost"], row["id"])
        )[:8]
        tasks = [
            {"id": row["id"], "vector": row["vector"], "config": row["config"]}
            for row in selected
        ]
        write_json(root / f"{stage}-tasks.json", tasks)
        return
    elif stage == "baseline":
        vectors = declaration["baseline_coarse"]
        offset = 0
    elif stage == "baseline-selection":
        selected = sorted(
            _complete(root, "baseline"),
            key=lambda row: (row["metrics"]["mean_total_cost"], row["id"]),
        )[:8]
        write_json(
            root / f"{stage}-tasks.json",
            [
                {"id": row["id"], "vector": row["vector"], "config": row["config"]}
                for row in selected
            ],
        )
        return
    else:
        raise ValueError(stage)
    tasks = []
    for index, vector in enumerate(vectors):
        if stage == "baseline":
            config = Thresholds.model_validate(
                yaml.safe_load((root / "frozen-retailers.yaml").read_text())
            )
            config = Thresholds.model_validate(
                {**config.model_dump(), "dc_a": vector[:2], "dc_b": vector[2:]}
            )
        else:
            config = Thresholds(retailer_a=vector[:4], retailer_b=vector[4:])
        tasks.append(
            {
                "id": offset + index,
                "vector": vector,
                "config": config.checked().model_dump(),
            }
        )
    write_json(root / f"{stage}-tasks.json", tasks)


def _complete(root: Path, stage: str) -> list[dict]:
    """Require every candidate and identical actual exogenous streams before selection."""
    tasks = _read(root / f"{stage}-tasks.json")
    rows = []
    reference = None
    for task in tasks:
        directory = root / stage / f"candidate-{task['id']:03d}"
        groups = _read(directory / "groups.json")
        if reference is None:
            reference = groups
        if groups != reference:
            raise ValueError("Actual exogenous group mismatch")
        metrics = _read(directory / "metrics.json")
        rows.append({**task, "metrics": metrics})
    write_json(root / f"{stage}-trace.json", rows)
    return rows


def main() -> None:
    """Prepare stages, execute isolated candidates, or freeze cost-only winners."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "worker", "select"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    declaration = _read(args.manifest)
    if args.command == "prepare":
        prepare(args.root, declaration, args.stage)
    elif args.command == "worker":
        torch.set_num_threads(1)
        c = load_scenario_components(
            "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cuda"
        )
        tasks = _read(args.root / f"{args.stage}-tasks.json")
        purpose = {
            "coarse": "retailer_search",
            "refine": "retailer_search",
            "retailer-selection": "retailer_selection",
            "baseline": "baseline_search",
            "baseline-selection": "baseline_selection",
        }[args.stage]
        for task in tasks[args.worker :: args.workers]:
            policy = FrozenSS(c.graph, Thresholds.model_validate(task["config"]))
            metrics = evaluate(
                c,
                policy,
                declaration["labels"][purpose],
                args.root / args.stage / f"candidate-{task['id']:03d}",
            )
            print(json.dumps({"id": task["id"], "metrics": metrics}), flush=True)
    else:
        rows = _complete(args.root, args.stage)
        selected = min(
            rows, key=lambda row: (row["metrics"]["mean_total_cost"], row["id"])
        )
        name = (
            "frozen-retailers"
            if args.stage == "retailer-selection"
            else "frozen-baseline"
        )
        path = args.root / f"{name}.yaml"
        if path.exists():
            raise FileExistsError("Freeze is write-once")
        path.write_text(yaml.safe_dump(selected["config"]))
        write_json(
            args.root / f"{name}.json",
            {
                "selected": selected,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "all_candidates": rows,
                "selection": "cost only; exact tie by candidate id",
            },
        )
        print(json.dumps(selected), flush=True)


if __name__ == "__main__":
    main()
