# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize the constrained-retail economic recipe as standalone bundles."""

from __future__ import annotations

import argparse
import copy
import csv
import shutil
from pathlib import Path

import yaml

from inventory_lab.config import ScenarioReference, load_scenario_components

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
    return bundles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=REPO_ROOT / "scenarios/economic_variants.yaml")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts/retail_scenarios")
    args = parser.parse_args()
    prepare(args.recipe.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
