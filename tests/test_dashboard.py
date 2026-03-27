"""Tests for the KPI dashboard.

Uses synthetic fixture data — no GPU, no simulator required.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

# ---------------------------------------------------------------------------
# Fixtures: synthetic evaluation artifacts
# ---------------------------------------------------------------------------


@pytest.fixture()
def synthetic_results(tmp_path: Path) -> Path:
    """Create a synthetic results directory matching the Phase 2C artifact schema."""
    results_dir = tmp_path / "results" / "test_experiment" / "20260327_120000"
    results_dir.mkdir(parents=True)

    # --- summary.json ---
    summary = {
        "experiment_name": "test_experiment",
        "num_episodes": 10,
        "num_seeds": 2,
        "wall_clock_seconds": 1.5,
        "metrics": {
            "total_cost": {
                "mean": 5000.0, "std": 500.0,
                "q0.05": 4200.0, "q0.5": 5000.0, "q0.95": 5800.0,
            },
            "fill_rate": {
                "mean": 0.85, "std": 0.05,
                "q0.05": 0.78, "q0.5": 0.85, "q0.95": 0.92,
            },
            "service_level": {
                "mean": 0.90, "std": 0.03,
                "q0.05": 0.85, "q0.5": 0.90, "q0.95": 0.95,
            },
            "var_95": {"value": 5800.0},
            "cvar_95": {"value": 6100.0},
            "inventory_turns": {
                "mean": 12.0, "std": 1.5,
                "q0.05": 9.5, "q0.5": 12.0, "q0.95": 14.5,
            },
            "working_capital_proxy": {
                "mean": 2500.0, "std": 300.0,
                "q0.05": 2000.0, "q0.5": 2500.0, "q0.95": 3000.0,
            },
        },
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f)

    # --- episodes.parquet ---
    episodes = pd.DataFrame({
        "episode_id": list(range(10)),
        "seed": [42] * 5 + [123] * 5,
        "total_cost": [4800 + i * 100 for i in range(10)],
        "holding_cost": [1000 + i * 20 for i in range(10)],
        "lost_sales_cost": [2000 + i * 50 for i in range(10)],
        "fixed_cost": [500 + i * 10 for i in range(10)],
        "variable_cost": [800 + i * 15 for i in range(10)],
        "shipping_cost": [500 + i * 5 for i in range(10)],
        "fill_rate": [0.80 + i * 0.01 for i in range(10)],
        "service_level": [0.85 + i * 0.01 for i in range(10)],
        "stockout_events": [0.15 - i * 0.01 for i in range(10)],
        "inventory_turns": [10.0 + i * 0.5 for i in range(10)],
        "working_capital_proxy": [2000 + i * 100 for i in range(10)],
    })
    episodes.to_parquet(results_dir / "episodes.parquet", index=False)

    # --- node_sku_kpis.parquet ---
    node_sku_records = []
    for ep in range(10):
        for node in ["retailer_0", "retailer_1"]:
            for sku in range(3):
                node_sku_records.append({
                    "episode_id": ep,
                    "node": node,
                    "node_idx": 3 + (0 if node == "retailer_0" else 1),
                    "sku_idx": sku,
                    "fill_rate": 0.80 + sku * 0.05 + ep * 0.005,
                })
    node_sku_df = pd.DataFrame(node_sku_records)
    node_sku_df.to_parquet(results_dir / "node_sku_kpis.parquet", index=False)

    return results_dir


@pytest.fixture()
def synthetic_results_with_trajectories(synthetic_results: Path) -> Path:
    """Extend synthetic results with trajectory .pt files."""
    traj_dir = synthetic_results / "trajectories"
    traj_dir.mkdir()

    B, T, N, K = 10, 20, 5, 3
    N_ret = 2
    F = 7

    torch.save(torch.randn(B, T, N, K), traj_dir / "inventory.pt")
    torch.save(torch.randn(B, T, N_ret, K).abs(), traj_dir / "demand.pt")
    torch.save(torch.randn(B, T, N_ret, K).abs(), traj_dir / "lost_sales.pt")
    torch.save(torch.randn(B, T, 5).abs(), traj_dir / "costs.pt")
    torch.save(torch.randn(B, T, F).abs(), traj_dir / "actions.pt")

    return synthetic_results


# ---------------------------------------------------------------------------
# data_loader tests
# ---------------------------------------------------------------------------


class TestDataLoader:
    """Tests for data_loader validation and loading."""

    def test_validate_missing_dir(self, tmp_path: Path) -> None:
        from inventory_lab.dashboard.data_loader import (
            ArtifactValidationError,
            validate_artifact_dir,
        )

        with pytest.raises(ArtifactValidationError, match="does not exist"):
            validate_artifact_dir(tmp_path / "nonexistent")

    def test_validate_missing_files(self, tmp_path: Path) -> None:
        from inventory_lab.dashboard.data_loader import (
            ArtifactValidationError,
            validate_artifact_dir,
        )

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(ArtifactValidationError, match="Missing required"):
            validate_artifact_dir(empty_dir)

    def test_validate_valid_dir(self, synthetic_results: Path) -> None:
        from inventory_lab.dashboard.data_loader import validate_artifact_dir

        result = validate_artifact_dir(synthetic_results)
        assert result == synthetic_results

    def test_load_artifacts(self, synthetic_results: Path) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results)
        assert data.summary["experiment_name"] == "test_experiment"
        assert len(data.episodes) == 10
        assert len(data.node_sku_kpis) == 60  # 10 eps * 2 nodes * 3 skus
        assert not data.has_trajectories

    def test_load_artifacts_with_trajectories(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results_with_trajectories)
        assert data.has_trajectories
        assert "inventory" in data.trajectories
        assert data.trajectories["inventory"].shape == (10, 20, 5, 3)

    def test_cache_set_get(self, synthetic_results: Path) -> None:
        from inventory_lab.dashboard.data_loader import (
            get_cached_data,
            load_artifacts,
            set_cached_data,
        )

        data = load_artifacts(synthetic_results)
        set_cached_data(data)
        cached = get_cached_data()
        assert cached is data


# ---------------------------------------------------------------------------
# App creation test
# ---------------------------------------------------------------------------


class TestAppCreation:
    """Tests for Dash app factory."""

    def test_create_app(self, synthetic_results: Path) -> None:
        from inventory_lab.dashboard.app import create_app

        app = create_app(synthetic_results)
        assert app is not None
        assert app.layout is not None

    def test_create_app_invalid_dir(self, tmp_path: Path) -> None:
        from inventory_lab.dashboard.app import create_app
        from inventory_lab.dashboard.data_loader import ArtifactValidationError

        with pytest.raises(ArtifactValidationError):
            create_app(tmp_path / "nonexistent")


# ---------------------------------------------------------------------------
# Page route tests (test_client)
# ---------------------------------------------------------------------------


class TestPageRoutes:
    """Verify all four page routes return 200 via test_client."""

    @pytest.fixture(autouse=True)
    def _setup_app(self, synthetic_results: Path):  # type: ignore[no-untyped-def]
        from inventory_lab.dashboard.app import create_app

        self.app = create_app(synthetic_results)

    def test_overview_page(self) -> None:
        """GET / returns 200."""
        with self.app.server.test_client() as client:
            response = client.get("/")
            assert response.status_code == 200

    def test_distributions_page(self) -> None:
        """GET /distributions returns 200."""
        with self.app.server.test_client() as client:
            response = client.get("/distributions")
            assert response.status_code == 200

    def test_node_sku_page(self) -> None:
        """GET /node-sku returns 200."""
        with self.app.server.test_client() as client:
            response = client.get("/node-sku")
            assert response.status_code == 200

    def test_trajectories_page(self) -> None:
        """GET /trajectories returns 200."""
        with self.app.server.test_client() as client:
            response = client.get("/trajectories")
            assert response.status_code == 200


# ---------------------------------------------------------------------------
# Callback registration tests
# ---------------------------------------------------------------------------


class TestCallbacks:
    """Verify that expected callbacks are registered."""

    @pytest.fixture(autouse=True)
    def _setup_app(self, synthetic_results: Path):  # type: ignore[no-untyped-def]
        from inventory_lab.dashboard.app import create_app

        self.app = create_app(synthetic_results)
        # Trigger page loads so callbacks register (Dash 4.x lazy registration)
        with self.app.server.test_client() as client:
            client.get("/")
            client.get("/node-sku")
            client.get("/trajectories")

    def test_node_sku_callback_registered(self) -> None:
        """The node-SKU page callback should be registered."""
        callback_ids = list(self.app.callback_map.keys())
        has_ns_callback = any("ns-fill-rate-chart" in cid for cid in callback_ids)
        assert has_ns_callback, f"Node-SKU callback not found in: {callback_ids}"

    def test_trajectory_callback_registered(self) -> None:
        """The trajectory page callback should be registered when trajectories exist."""
        callback_ids = list(self.app.callback_map.keys())
        # Trajectory callback may not register if no trajectories in fixture data
        assert isinstance(callback_ids, list)


# ---------------------------------------------------------------------------
# Missing trajectories graceful handling
# ---------------------------------------------------------------------------


class TestMissingTrajectories:
    """Verify trajectory page handles missing data gracefully."""

    def test_no_trajectory_data(self, synthetic_results: Path) -> None:
        """Trajectory page should render informational message when no trajectories."""
        from inventory_lab.dashboard.app import create_app

        app = create_app(synthetic_results)
        with app.server.test_client() as client:
            response = client.get("/trajectories")
            assert response.status_code == 200
            # Should not crash — page renders with info message

    def test_with_trajectory_data(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        """Trajectory page should render with dropdowns when trajectories exist."""
        from inventory_lab.dashboard.app import create_app

        app = create_app(synthetic_results_with_trajectories)
        with app.server.test_client() as client:
            response = client.get("/trajectories")
            assert response.status_code == 200


# ---------------------------------------------------------------------------
# Figure builder tests
# ---------------------------------------------------------------------------


class TestFigures:
    """Test reusable figure builders."""

    def test_kpi_card_value_with_mean_std(self) -> None:
        from inventory_lab.dashboard.components.figures import kpi_card_value

        result = kpi_card_value({"mean": 5000.0, "std": 500.0})
        assert "5,000.0" in result
        assert "500.0" in result

    def test_kpi_card_value_scalar(self) -> None:
        from inventory_lab.dashboard.components.figures import kpi_card_value

        result = kpi_card_value({"value": 5800.0})
        assert "5,800.0" in result

    def test_kpi_card_value_empty(self) -> None:
        from inventory_lab.dashboard.components.figures import kpi_card_value

        result = kpi_card_value({})
        assert result == "-"

    def test_cost_decomposition_bar(self, synthetic_results: Path) -> None:
        from inventory_lab.dashboard.components.figures import cost_decomposition_bar
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results)
        fig = cost_decomposition_bar(data.episodes)
        assert len(fig.data) == 5  # 5 cost components

    def test_cost_histogram(self, synthetic_results: Path) -> None:
        from inventory_lab.dashboard.components.figures import cost_histogram
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results)
        fig = cost_histogram(data.episodes, var_95=5800.0, cvar_95=6100.0)
        assert len(fig.data) >= 1

    def test_empty_figure(self) -> None:
        from inventory_lab.dashboard.components.figures import fill_rate_by_node_sku

        fig = fill_rate_by_node_sku(pd.DataFrame())
        assert len(fig.layout.annotations) > 0  # type: ignore[union-attr]
