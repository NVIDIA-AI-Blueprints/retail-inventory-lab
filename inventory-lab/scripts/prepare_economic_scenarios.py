# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare standalone constrained-retail bundles and evaluation protocols."""

from __future__ import annotations

import argparse
import copy
import csv
import shutil
from pathlib import Path

import yaml

from inventory_lab.config import EvaluationProtocol, ScenarioReference, load_scenario_components

REPO_ROOT = Path(__file__).resolve().parents[2]


def prepare(recipe_path: Path, output_dir: Path) -> list[Path]:
    recipe = yaml.safe_load(recipe_path.read_text())
    source = (recipe_path.parent / recipe["source"]).resolve()
    reference = output_dir / recipe["reference"]
    shutil.copytree(source, reference, ignore=shutil.ignore_patterns("README.md"))
    for path in (recipe_path.parent / recipe["capacity_config"]).glob("*.csv"):
        shutil.copy2(path, reference / "graph" / path.name)
    # Preserve the constrained graph identity without tracking duplicate graph rows.
    for path in (reference / "graph").glob("*.csv"):
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            headers, rows = reader.fieldnames, list(reader)
        for row in rows:
            row["compiled_graph_id"] = reference.name
            if "graph_name" in row:
                row["graph_name"] = recipe["graph_name"]
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=headers, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    components = load_scenario_components(
        ScenarioReference(path=reference.name), workspace_root=output_dir, device="cpu",
    )
    print(f"{reference}: {components.scenario.digest}")
    source = reference
    objective = yaml.safe_load((source / "objective.yaml").read_text())
    with (source / "graph/compiled_edge_skus.csv").open() as stream:
        sku_ids = sorted({int(row["sku_id"]) for row in csv.DictReader(stream)})
    bundles = [reference]
    for name, variant in recipe["variants"].items():
        target = output_dir / name
        # copytree refuses existing destinations, preserving earlier experiments.
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("README.md"))
        configured = copy.deepcopy(objective)
        for field in ("holding_cost", "lost_sales_penalty"):
            for node in configured[field]:
                if node.startswith("supplier"):
                    continue
                rate_key = "lost_sales" if field == "lost_sales_penalty" else (
                    "dc_holding" if node.startswith("dc") else "store_holding"
                )
                rates = {"default": variant[rate_key]}
                overrides = {
                    sku: group[rate_key]
                    for group in variant.get("classes", {}).values()
                    for sku in sku_ids
                    if (sku - 1) % 10 + 1 in group["positions"]
                }
                if overrides:
                    rates["per_sku"] = overrides
                configured[field][node] = rates
        (target / "objective.yaml").write_text(yaml.safe_dump(configured, sort_keys=False))
        components = load_scenario_components(
            ScenarioReference(path=name), workspace_root=output_dir, device="cpu",
        )
        print(f"{target}: {components.scenario.digest}")
        bundles.append(target)
    evaluation = recipe["evaluation"]
    protocol_dir = output_dir / "evaluation"
    protocol_dir.mkdir()
    for name, settings in evaluation["protocols"].items():
        configured = dict(settings)
        seed_start = configured.pop("seed_start")
        configured["episode_seeds"] = list(range(seed_start, seed_start + configured["num_episodes"]))
        configured["metrics"] = evaluation["metrics"]
        configured["aggregation"] = evaluation["aggregation"]
        protocol = EvaluationProtocol.model_validate(configured)
        (protocol_dir / f"{name}.yaml").write_text(yaml.safe_dump(protocol.model_dump(), sort_keys=False))
    return bundles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=Path(__file__).parent / "scenario_inputs/economic_variants.yaml")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts/retail_scenarios")
    args = parser.parse_args()
    prepare(args.recipe.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
