# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog-driven built-in and workspace scenario resolution."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from inventory_lab.config import ScenarioReference, load_scenario, load_scenario_components
from inventory_lab.config.scenario import ScenarioCatalog

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "inventory_lab" / "scenarios"


def test_catalog_contains_selected_scenarios() -> None:
    raw = yaml.safe_load((PACKAGE_ROOT / "catalog.yaml").read_text())
    catalog = ScenarioCatalog.model_validate(raw)
    assert catalog.schema_version == 1
    assert set(catalog.scenarios) == {"constrained_economic_sku_classes"}
    assert (
        load_scenario("constrained_economic_sku_classes").digest
        == load_scenario(
            ScenarioReference(path="constrained_economic_sku_classes"), workspace_root=PACKAGE_ROOT,
        ).digest
    )


@pytest.mark.parametrize(
    ("scenario_id", "compiled_graph_id"),
    [("constrained_economic_sku_classes", "retail_10n_2000sku_constrained_v1")],
)
def test_public_loader_compiles_packaged_graph_csvs(scenario_id: str, compiled_graph_id: str) -> None:
    loaded = load_scenario(scenario_id)
    graph_dir = loaded.bundle_root / loaded.config.compiled_graph
    assert {path.name for path in graph_dir.iterdir()} == {
        "compiled_graphs.csv",
        "compiled_nodes.csv",
        "compiled_edges.csv",
        "compiled_edge_skus.csv",
        "compiled_capacity_constraints.csv",
        "compiled_capacity_constraint_members.csv",
    }
    assert load_scenario_components(scenario_id, device="cpu").graph.compiled_graph_id == (compiled_graph_id)


def test_catalog_rejects_duplicate_bundle_paths() -> None:
    with pytest.raises(ValueError, match="unique"):
        ScenarioCatalog.model_validate({"schema_version": 1, "scenarios": {"one": "bundle", "two": "bundle"}})


@pytest.mark.parametrize("path", [".", "bundle/", "./bundle", "bundle//child"])
def test_catalog_rejects_noncanonical_bundle_paths(path: str) -> None:
    with pytest.raises(ValueError, match="safe POSIX-relative path"):
        ScenarioCatalog.model_validate({"schema_version": 1, "scenarios": {"one": path}})


def test_catalog_rejects_distinct_spellings_of_the_same_bundle() -> None:
    with pytest.raises(ValueError, match="safe POSIX-relative path"):
        ScenarioCatalog.model_validate(
            {
                "schema_version": 1,
                "scenarios": {"one": "bundle", "two": "bundle/"},
            }
        )


def test_catalog_yaml_rejects_duplicate_ids(tmp_path: Path) -> None:
    (tmp_path / "catalog.yaml").write_text(
        "schema_version: 1\nscenarios:\n  duplicate: one\n  duplicate: two\n",
        encoding="utf-8",
    )
    with pytest.raises(yaml.constructor.ConstructorError, match="duplicate key"):
        load_scenario(ScenarioReference(id="duplicate"), catalog_root=tmp_path)


@pytest.mark.parametrize("scenario_id", ["ts1", "baseline", "retail_18n_100sku_v1", "retail_10n_2000sku_v1"])
def test_retired_scenarios_are_not_loadable(scenario_id: str) -> None:
    with pytest.raises(ValueError, match="Unknown built-in scenario ID"):
        load_scenario(scenario_id)
