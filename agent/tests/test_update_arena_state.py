"""Tests for the root Arena state migration script."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from diskcache import Index


def test_update_arena_state_migrates_every_experiment_store(tmp_path: Path) -> None:
    """Legacy KPI objects become sparse metric mappings across project stores."""
    state_root = tmp_path / ".inventory-lab"
    first_store = state_root / "projects" / "one" / "experiments"
    second_store = state_root / "projects" / "two" / "experiments"
    first = Index(str(first_store))
    second = Index(str(second_store))
    first["experiment-1"] = {
        "id": "experiment-1",
        "name": "One",
        "kpis": {
            "mean_total_cost": 12,
            "mean_fill_rate_percentage": None,
            "mean_service_level_percentage": None,
            "total_cost_std": None,
            "cvar_95_total_cost": None,
        },
    }
    second["experiment-2"] = {
        "id": "experiment-2",
        "name": "Two",
        "kpis": {
            "mean_total_cost": None,
            "mean_fill_rate_percentage": 98.5,
            "mean_service_level_percentage": None,
            "total_cost_std": None,
            "cvar_95_total_cost": None,
        },
    }
    first.cache.close()
    second.cache.close()
    script = Path(__file__).parents[2] / "update-arena-state.py"

    completed = subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "2 experiment(s) migrated across 2 registry store(s)" in completed.stdout
    first = Index(str(first_store))
    second = Index(str(second_store))
    assert first["experiment-1"]["metrics"] == {"mean_total_cost": 12.0}
    assert second["experiment-2"]["metrics"] == {"mean_fill_rate_percentage": 98.5}
    assert "kpis" not in first["experiment-1"]
    assert "kpis" not in second["experiment-2"]
    first.cache.close()
    second.cache.close()
    assert len(list((state_root / "projects" / "one").glob("experiments.pre-metrics-*.json"))) == 1
    assert len(list((state_root / "projects" / "two").glob("experiments.pre-metrics-*.json"))) == 1

    repeated = subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        check=False,
        text=True,
    )

    assert repeated.returncode == 0, repeated.stderr
    assert "0 experiment(s) migrated across 2 registry store(s)" in repeated.stdout
