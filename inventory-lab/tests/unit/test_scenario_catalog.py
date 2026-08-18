"""Catalog-driven built-in and workspace scenario resolution."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from inventory_lab.config import ScenarioReference, load_scenario
from inventory_lab.config.scenario import ScenarioCatalog

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "scenarios"


def test_cutover_catalog_contains_exactly_baseline_and_ts1() -> None:
    raw = yaml.safe_load((PACKAGE_ROOT / "catalog.yaml").read_text())
    catalog = ScenarioCatalog.model_validate(raw)
    assert catalog.schema_version == 1
    assert set(catalog.scenarios) == {"baseline", "ts1"}
    assert load_scenario("baseline").digest == load_scenario("baseline").digest
    assert load_scenario("ts1").digest == load_scenario("ts1").digest


def test_third_catalog_entry_uses_generic_resolution(tmp_path: Path) -> None:
    shutil.copytree(PACKAGE_ROOT / "baseline", tmp_path / "future")
    (tmp_path / "catalog.yaml").write_text(
        "schema_version: 1\nscenarios:\n  future: future\n", encoding="utf-8"
    )
    loaded = load_scenario(ScenarioReference(id="future"), catalog_root=tmp_path)
    assert loaded.reference.id == "future"
    assert loaded.config.schema_version == 1


def test_workspace_path_loader_never_joins_builtin_catalog() -> None:
    fixture_root = Path(__file__).resolve().parents[1] / "fixtures" / "scenarios"
    loaded = load_scenario(
        ScenarioReference(path="ts2"), workspace_root=fixture_root
    )
    assert loaded.bundle_root == (fixture_root / "ts2").resolve()
    with pytest.raises(ValueError, match="workspace_root is required"):
        load_scenario(ScenarioReference(path="ts2"))


def test_catalog_rejects_duplicate_bundle_paths() -> None:
    with pytest.raises(ValueError, match="unique"):
        ScenarioCatalog.model_validate(
            {"schema_version": 1, "scenarios": {"one": "bundle", "two": "bundle"}}
        )


@pytest.mark.parametrize("path", [".", "bundle/", "./bundle", "bundle//child"])
def test_catalog_rejects_noncanonical_bundle_paths(path: str) -> None:
    with pytest.raises(ValueError, match="safe POSIX-relative path"):
        ScenarioCatalog.model_validate(
            {"schema_version": 1, "scenarios": {"one": path}}
        )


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
