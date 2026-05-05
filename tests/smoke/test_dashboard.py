"""Tests for the KPI dashboard.

Uses synthetic fixture data — no GPU, no simulator required.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
        "node_labels_by_idx": [
            "supplier_0",
            "warehouse_0",
            "warehouse_1",
            "retailer_0",
            "retailer_1",
        ],
        "edge_labels_by_idx": [
            "supplier_0 \u2192 warehouse_0",
            "supplier_0 \u2192 warehouse_1",
            "warehouse_0 \u2192 retailer_0",
            "warehouse_0 \u2192 retailer_1",
            "warehouse_1 \u2192 retailer_0",
            "warehouse_1 \u2192 retailer_1",
            "warehouse_0 \u2192 warehouse_1",
        ],
        "metrics": {
            "total_cost": {
                "mean": 5000.0,
                "std": 500.0,
                "q0.05": 4200.0,
                "q0.5": 5000.0,
                "q0.95": 5800.0,
            },
            "fill_rate": {
                "mean": 0.85,
                "std": 0.05,
                "q0.05": 0.78,
                "q0.5": 0.85,
                "q0.95": 0.92,
            },
            "service_level": {
                "mean": 0.90,
                "std": 0.03,
                "q0.05": 0.85,
                "q0.5": 0.90,
                "q0.95": 0.95,
            },
            "var_95": {"value": 5800.0},
            "cvar_95": {"value": 6100.0},
            "inventory_turns": {
                "mean": 12.0,
                "std": 1.5,
                "q0.05": 9.5,
                "q0.5": 12.0,
                "q0.95": 14.5,
            },
            "working_capital_proxy": {
                "mean": 2500.0,
                "std": 300.0,
                "q0.05": 2000.0,
                "q0.5": 2500.0,
                "q0.95": 3000.0,
            },
        },
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f)

    # --- episodes.parquet ---
    episodes = pd.DataFrame(
        {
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
        }
    )
    episodes.to_parquet(results_dir / "episodes.parquet", index=False)

    # --- node_sku_kpis.parquet ---
    node_sku_records = []
    for ep in range(10):
        for node in ["retailer_0", "retailer_1"]:
            for sku in range(3):
                node_sku_records.append(
                    {
                        "episode_id": ep,
                        "node": node,
                        "node_idx": 3 + (0 if node == "retailer_0" else 1),
                        "sku_idx": sku,
                        "fill_rate": 0.80 + sku * 0.05 + ep * 0.005,
                    }
                )
    node_sku_df = pd.DataFrame(node_sku_records)
    node_sku_df.to_parquet(results_dir / "node_sku_kpis.parquet", index=False)

    return results_dir


@pytest.fixture()
def synthetic_results_with_evaluator_context(synthetic_results: Path) -> Path:
    """Add optional evaluator provenance artifacts next to dashboard data."""
    score = {
        "schema_version": 1,
        "candidate_id": "candidate_alpha",
        "status": "passed",
        "primary_metric": "mean_total_cost",
        "metrics": {
            "mean_total_cost": 4875.0,
            "fill_rate": 0.91,
            "service_level": 0.88,
            "var_95": 5600.0,
            "cvar_95": 5900.0,
        },
        "baseline_comparisons": [
            {
                "baseline_id": "ss_policy_ts1",
                "delta_mean_total_cost": -125.0,
                "percent_delta_mean_total_cost": -2.5,
                "common_random_numbers": True,
            }
        ],
        "seed_split": "validation",
        "scenario": "test_structure_1",
        "failure_category": None,
        "failure_reason": None,
        "runtime_sec": 1.5,
        "peak_memory_bytes": 1024,
        "gates": [],
        "hardware": {"device": "cpu", "gpu_visible": False},
        "artifacts": {"candidate_record": str(synthetic_results / "candidate_record.json")},
    }
    candidate_record = {
        "schema_version": 1,
        "candidate_id": "candidate_alpha",
        "family": "direct_policy",
        "representation": "centralized_mlp",
        "policy_search_representation": "centralized_mlp",
        "hypothesis": "synthetic candidate for dashboard context",
        "lineage": {"parent_ids": [], "mutation_kind": "seed"},
        "hashes": {
            "candidate_code": "code_hash",
            "candidate_config": "config_hash",
            "resolved_config": "resolved_hash",
        },
        "mdp_declaration": {},
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy"],
        "budgets": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
        "prompt_summary": "validation split summary only",
        "artifact_paths": {},
    }
    manifest = {
        "experiment_name": "test_experiment",
        "run_type": "evaluation",
        "code_revision": "abc123",
        "device": "cpu",
    }
    resolved_config = {
        "experiment": {"name": "test_experiment"},
        "evaluation": {"metrics": ["total_cost", "fill_rate"]},
    }
    candidate_summary = {
        "total_cost": {"mean": 4875.0, "std": 20.0},
        "holding_cost": {"mean": 950.0},
        "lost_sales_cost": {"mean": 1800.0},
        "fixed_cost": {"mean": 450.0},
        "variable_cost": {"mean": 780.0},
        "shipping_cost": {"mean": 895.0},
        "fill_rate": {"mean": 0.91},
        "service_level": {"mean": 0.88},
        "inventory_turns": {"mean": 12.5},
        "working_capital_proxy": {"mean": 2450.0},
        "var_95": {"value": 5600.0},
        "cvar_95": {"value": 5900.0},
    }
    baseline_summary = {
        "total_cost": {"mean": 5000.0, "std": 25.0},
        "holding_cost": {"mean": 1000.0},
        "lost_sales_cost": {"mean": 1900.0},
        "fixed_cost": {"mean": 500.0},
        "variable_cost": {"mean": 800.0},
        "shipping_cost": {"mean": 800.0},
        "fill_rate": {"mean": 0.89},
        "service_level": {"mean": 0.86},
        "inventory_turns": {"mean": 12.0},
        "working_capital_proxy": {"mean": 2500.0},
        "var_95": {"value": 5750.0},
        "cvar_95": {"value": 6100.0},
    }
    ts1_readiness = {
        "baseline_calibration_status": "limited",
        "observation_feature_choice": "current_aggregated_pipeline",
        "candidate_visible_state_policy": "search_and_validation_only",
    }
    champion_review = {
        "validation_commands": [
            'uv run python -m pytest -m "not gpu and not slow"',
            "uv run python -m ruff check src/ tests/",
        ],
        "source_artifacts": {
            "score": str(synthetic_results / "score.json"),
            "candidate_record": str(synthetic_results / "candidate_record.json"),
        },
    }

    for name, payload in (
        ("score.json", score),
        ("candidate_record.json", candidate_record),
        ("manifest.json", manifest),
        ("resolved_config.json", resolved_config),
        ("candidate_summary.json", candidate_summary),
        ("baseline_summary.json", baseline_summary),
        ("ts1_readiness.json", ts1_readiness),
        ("champion_review.json", champion_review),
    ):
        with open(synthetic_results / name, "w") as f:
            json.dump(payload, f)
    return synthetic_results


@pytest.fixture()
def synthetic_results_with_graph(tmp_path: Path) -> Path:
    """Create a synthetic results directory with graph-view metadata."""
    results_dir = tmp_path / "results" / "graph_experiment" / "20260409_120000"
    results_dir.mkdir(parents=True)

    summary = {
        "experiment_name": "graph_experiment",
        "num_episodes": 4,
        "num_seeds": 1,
        "wall_clock_seconds": 0.8,
        "node_labels_by_idx": [
            "supplier_0",
            "warehouse_0",
            "warehouse_1",
            "retailer_0",
            "retailer_1",
        ],
        "edge_labels_by_idx": [
            "supplier_0 \u2192 warehouse_0",
            "supplier_0 \u2192 warehouse_1",
            "warehouse_0 \u2192 retailer_0",
            "warehouse_0 \u2192 retailer_1",
            "warehouse_1 \u2192 retailer_0",
            "warehouse_1 \u2192 retailer_1",
            "warehouse_0 \u2192 warehouse_1",
        ],
        "retailer_node_indices": [3, 4],
        "metrics": {
            "total_cost": {
                "mean": 5000.0,
                "std": 500.0,
                "q0.05": 4200.0,
                "q0.5": 5000.0,
                "q0.95": 5800.0,
            },
            "fill_rate": {
                "mean": 0.85,
                "std": 0.05,
                "q0.05": 0.78,
                "q0.5": 0.85,
                "q0.95": 0.92,
            },
        },
        "graph_nodes": [
            {"idx": 0, "id": "supplier_0", "label": "supplier_0", "type": "supplier"},
            {"idx": 1, "id": "warehouse_0", "label": "warehouse_0", "type": "warehouse"},
            {"idx": 2, "id": "warehouse_1", "label": "warehouse_1", "type": "warehouse"},
            {"idx": 3, "id": "retailer_0", "label": "retailer_0", "type": "retailer"},
            {"idx": 4, "id": "retailer_1", "label": "retailer_1", "type": "retailer"},
        ],
        "graph_edges": [
            {
                "idx": 0,
                "source": "supplier_0",
                "target": "warehouse_0",
                "label": "supplier_0 \u2192 warehouse_0",
                "lane_type": "INBOUND",
                "lead_time_mean": 3.0,
                "lead_time_std": 0.5,
            },
            {
                "idx": 1,
                "source": "supplier_0",
                "target": "warehouse_1",
                "label": "supplier_0 \u2192 warehouse_1",
                "lane_type": "INBOUND",
                "lead_time_mean": 3.0,
                "lead_time_std": 0.5,
            },
            {
                "idx": 2,
                "source": "warehouse_0",
                "target": "retailer_0",
                "label": "warehouse_0 \u2192 retailer_0",
                "lane_type": "DELIVERY",
                "lead_time_mean": 1.0,
            },
            {
                "idx": 3,
                "source": "warehouse_0",
                "target": "retailer_1",
                "label": "warehouse_0 \u2192 retailer_1",
                "lane_type": "DELIVERY",
                "lead_time_mean": 1.0,
            },
            {
                "idx": 4,
                "source": "warehouse_1",
                "target": "retailer_0",
                "label": "warehouse_1 \u2192 retailer_0",
                "lane_type": "DELIVERY",
                "lead_time_mean": 1.0,
            },
            {
                "idx": 5,
                "source": "warehouse_1",
                "target": "retailer_1",
                "label": "warehouse_1 \u2192 retailer_1",
                "lane_type": "DELIVERY",
                "lead_time_mean": 1.0,
            },
            {
                "idx": 6,
                "source": "warehouse_0",
                "target": "warehouse_1",
                "label": "warehouse_0 \u2192 warehouse_1",
                "lane_type": "TRANSFER",
                "lead_time_mean": 2.0,
                "lead_time_std": 0.3,
            },
        ],
        "retailer_demand": [
            {"node": "retailer_0", "node_idx": 3, "sku_id": 1001, "mean": 50.0, "std": 10.0},
            {"node": "retailer_0", "node_idx": 3, "sku_id": 1002, "mean": 30.0, "std": 5.0},
            {"node": "retailer_1", "node_idx": 4, "sku_id": 1001, "mean": 40.0, "std": 8.0},
            {"node": "retailer_1", "node_idx": 4, "sku_id": 1003, "mean": 20.0, "std": 4.0},
        ],
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f)

    episodes = pd.DataFrame(
        {
            "episode_id": list(range(4)),
            "seed": [42] * 4,
            "total_cost": [5000 + i * 100 for i in range(4)],
            "holding_cost": [1000] * 4,
            "lost_sales_cost": [2000] * 4,
            "fixed_cost": [500] * 4,
            "variable_cost": [800] * 4,
            "shipping_cost": [500] * 4,
            "fill_rate": [0.85] * 4,
            "service_level": [0.90] * 4,
            "stockout_events": [0.10] * 4,
            "inventory_turns": [12.0] * 4,
            "working_capital_proxy": [2500.0] * 4,
        }
    )
    episodes.to_parquet(results_dir / "episodes.parquet", index=False)

    node_sku_records = []
    for ep in range(4):
        for node, skus in [("retailer_0", [1001, 1002]), ("retailer_1", [1001, 1003])]:
            for sku_id in skus:
                node_sku_records.append(
                    {
                        "episode_id": ep,
                        "node": node,
                        "node_idx": 3 if node == "retailer_0" else 4,
                        "sku_idx": [1001, 1002, 1003].index(sku_id),
                        "sku_id": sku_id,
                        "fill_rate": 0.85,
                    }
                )
    pd.DataFrame(node_sku_records).to_parquet(results_dir / "node_sku_kpis.parquet", index=False)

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
    torch.save(torch.ones(B, T, F, K) * 2.0, traj_dir / "lead_times.pt")

    return synthetic_results


@pytest.fixture()
def synthetic_results_legacy_node_labels(
    synthetic_results_with_trajectories: Path,
) -> Path:
    """Drop node label metadata to emulate legacy result artifacts."""
    summary_path = synthetic_results_with_trajectories / "summary.json"
    with open(summary_path) as f:
        summary = json.load(f)
    summary.pop("node_labels_by_idx", None)
    with open(summary_path, "w") as f:
        json.dump(summary, f)
    return synthetic_results_with_trajectories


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
        assert data.node_labels_by_idx[1] == "warehouse_0"
        assert data.node_display_labels_by_idx[1] == "Warehouse 0"
        assert not data.context.has_context

    def test_load_artifacts_with_trajectories(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results_with_trajectories)
        assert data.has_trajectories
        assert "inventory" in data.trajectories
        assert data.trajectories["inventory"].shape == (10, 20, 5, 3)

    def test_load_artifacts_legacy_node_label_fallback(
        self, synthetic_results_legacy_node_labels: Path
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results_legacy_node_labels)
        assert data.node_display_labels_by_idx[1] == "Node 1"
        assert data.node_display_labels_by_idx[3] == "Retailer 0"

    def test_load_artifacts_with_evaluator_context(
        self,
        synthetic_results_with_evaluator_context: Path,
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results_with_evaluator_context)

        assert data.context.has_context
        assert data.context.candidate_id == "candidate_alpha"
        assert data.context.candidate_record["representation"] == "centralized_mlp"
        assert data.context.score["seed_split"] == "validation"
        assert data.context.mean_total_cost == 4875.0
        assert data.context.baseline_comparisons[0]["baseline_id"] == "ss_policy_ts1"
        assert data.context.candidate_summary["total_cost"]["mean"] == 4875.0
        assert data.context.baseline_summary["total_cost"]["mean"] == 5000.0
        assert data.context.ts1_readiness["baseline_calibration_status"] == "limited"
        assert data.context.validation_commands == [
            'uv run python -m pytest -m "not gpu and not slow"',
            "uv run python -m ruff check src/ tests/",
        ]
        assert "score.json" in data.context.available_files
        assert data.context.referenced_artifacts["candidate_record"].endswith(
            "candidate_record.json"
        )

    def test_load_artifacts_with_separate_evaluator_context_dir(
        self,
        tmp_path: Path,
        synthetic_results: Path,
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts

        context_dir = tmp_path / "context"
        context_dir.mkdir()
        with open(context_dir / "score.json", "w") as f:
            json.dump(
                {
                    "candidate_id": "candidate_separate",
                    "primary_metric": "mean_total_cost",
                    "metrics": {"mean_total_cost": 4900.0},
                    "baseline_comparisons": [],
                },
                f,
            )

        data = load_artifacts(synthetic_results, context_dir=context_dir)

        assert data.context.candidate_id == "candidate_separate"
        assert data.context.available_files["score.json"] == str(context_dir / "score.json")

    def test_malformed_optional_context_warns_without_breaking(
        self,
        synthetic_results: Path,
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts

        (synthetic_results / "score.json").write_text("[]", encoding="utf-8")

        data = load_artifacts(synthetic_results)

        assert not data.context.has_context
        assert data.context.issues == [
            "score.json must contain a JSON object for dashboard context."
        ]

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
        assert _find_component_by_id(app.layout, "dashboard-context-empty") is not None

    def test_create_app_renders_evaluator_context(
        self,
        synthetic_results_with_evaluator_context: Path,
    ) -> None:
        from inventory_lab.dashboard.app import create_app

        app = create_app(synthetic_results_with_evaluator_context)

        assert _find_component_by_id(app.layout, "dashboard-context-panel") is not None
        assert _find_component_by_id(app.layout, "dashboard-primary-metric") is not None
        assert _find_component_by_id(app.layout, "dashboard-runtime-hardware") is not None
        assert _find_component_by_id(app.layout, "dashboard-kpi-context") is not None
        assert _find_component_by_id(app.layout, "dashboard-score-metrics") is not None
        assert _find_component_by_id(app.layout, "dashboard-baseline-comparisons") is not None
        assert _find_component_by_id(app.layout, "dashboard-ts1-readiness") is not None
        assert _find_component_by_id(app.layout, "dashboard-validation-commands") is not None
        assert _find_component_by_id(app.layout, "dashboard-artifact-provenance") is not None

    def test_create_app_uses_separate_context_dir(
        self,
        tmp_path: Path,
        synthetic_results: Path,
    ) -> None:
        from inventory_lab.dashboard.app import create_app

        context_dir = tmp_path / "context"
        context_dir.mkdir()
        with open(context_dir / "score.json", "w") as f:
            json.dump(
                {
                    "candidate_id": "candidate_separate",
                    "primary_metric": "mean_total_cost",
                    "metrics": {"mean_total_cost": 4900.0},
                    "baseline_comparisons": [],
                },
                f,
            )

        app = create_app(synthetic_results, context_dir=context_dir)

        assert _find_component_by_id(app.layout, "dashboard-context-panel") is not None
        assert _find_component_by_id(app.layout, "dashboard-primary-metric") is not None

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

    def test_realizations_page(self) -> None:
        """GET /realizations returns 200."""
        with self.app.server.test_client() as client:
            response = client.get("/realizations")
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

    def test_with_trajectory_data(self, synthetic_results_with_trajectories: Path) -> None:
        """Trajectory page should render with dropdowns when trajectories exist."""
        from inventory_lab.dashboard.app import create_app

        app = create_app(synthetic_results_with_trajectories)
        with app.server.test_client() as client:
            response = client.get("/trajectories")
            assert response.status_code == 200


class TestTrajectoryNodeLabels:
    """Verify trajectory node labels use facility names and legacy fallback."""

    def test_trajectory_dropdown_and_title_use_facility_names(
        self,
        synthetic_results_with_trajectories: Path,
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.trajectories import layout, update_trajectories

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        page = layout()
        node_dropdown = _find_component_by_id(page, "traj-node")
        assert node_dropdown is not None
        labels = [opt["label"] for opt in node_dropdown.options]
        assert labels[1] == "Warehouse 0"
        assert labels[4] == "Retailer 1"

        inv_fig, demand_fig, _cost_fig, _action_fig = update_trajectories(0, 1, 0)
        assert "Warehouse 0" in inv_fig.layout.title.text
        assert "Warehouse 0" in demand_fig.layout.title.text

    def test_trajectory_legacy_fallback_uses_node_index_labels(
        self,
        synthetic_results_legacy_node_labels: Path,
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.trajectories import update_trajectories

        data = load_artifacts(synthetic_results_legacy_node_labels)
        set_cached_data(data)
        inv_fig, _demand_fig, _cost_fig, _action_fig = update_trajectories(0, 1, 0)
        assert "Node 1" in inv_fig.layout.title.text


class TestNodeSkuLabels:
    """Verify node/SKU page uses dynamic display labels."""

    def test_node_sku_dropdown_uses_display_labels(
        self,
        synthetic_results: Path,
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.node_sku import layout

        data = load_artifacts(synthetic_results)
        set_cached_data(data)

        page = layout()
        node_dropdown = _find_component_by_id(page, "ns-node-dropdown")
        assert node_dropdown is not None
        labels = [opt["label"] for opt in node_dropdown.options]
        assert "Retailer 0" in labels
        assert "Retailer 1" in labels
        assert "retailer_0" not in labels

    def test_node_sku_figures_use_display_labels(
        self,
        synthetic_results: Path,
    ) -> None:
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.node_sku import update_node_sku

        data = load_artifacts(synthetic_results)
        set_cached_data(data)

        fill_fig, heat_fig, _table = update_node_sku(None)
        y_fill = list(fill_fig.data[0].y)
        y_heat = list(heat_fig.data[0].y)
        assert "Retailer 0" in y_fill
        assert "Retailer 1" in y_fill
        assert "Retailer 0" in y_heat
        assert "Retailer 1" in y_heat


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
        annotations = list(fig.layout.annotations or [])
        assert len(annotations) == 2
        assert {a.text for a in annotations} == {"VaR-95: 5,800.0", "CVaR-95: 6,100.0"}
        assert {a.yshift for a in annotations} == {12, -12}

    def test_empty_figure(self) -> None:
        from inventory_lab.dashboard.components.figures import fill_rate_by_node_sku

        fig = fill_rate_by_node_sku(pd.DataFrame())
        assert len(fig.layout.annotations) > 0  # type: ignore[union-attr]

    def test_format_node_display_name_not_hardcoded(self) -> None:
        from inventory_lab.dashboard.data_loader import format_node_display_name

        assert format_node_display_name("warehouse_3") == "Warehouse 3"
        assert format_node_display_name("crossdock_12") == "Crossdock 12"

    def test_percent_delta_format_uses_evaluator_percent_points(self) -> None:
        from inventory_lab.dashboard.app import _format_percent_delta

        assert _format_percent_delta(-2.5) == "-2.50%"


class TestEligibilityFiltering:
    """Verify that dashboard data loader and trajectory page respect eligibility."""

    def test_data_loader_parses_eligibility_metadata(self, tmp_path: Path) -> None:
        """DashboardData should contain sku_ids_by_idx and
        serviceable_sku_ids_by_node when present in summary.json."""
        from inventory_lab.dashboard.data_loader import load_artifacts

        results_dir = _make_eligibility_results(tmp_path)
        data = load_artifacts(results_dir)

        assert data.sku_ids_by_idx == [1001, 1002, 1003]
        assert data.serviceable_sku_ids_by_node["retailer_0"] == [1001, 1002]
        assert data.serviceable_sku_ids_by_node["retailer_1"] == [1001, 1003]

    def test_trajectory_sku_options_filtered_by_node(self, tmp_path: Path) -> None:
        """_sku_options_for_node should return only serviceable SKUs."""
        from inventory_lab.dashboard.app import create_app

        results_dir = _make_eligibility_results(tmp_path, with_trajectories=True)
        create_app(results_dir)

        from inventory_lab.dashboard.data_loader import get_cached_data
        from inventory_lab.dashboard.pages.trajectories import _sku_options_for_node

        data = get_cached_data()

        # retailer_0 (idx 3) serviceable: [1001, 1002]
        opts = _sku_options_for_node(data, 3)
        values = [o["value"] for o in opts]
        labels = [o["label"] for o in opts]
        assert 0 in values  # idx 0 = 1001
        assert 1 in values  # idx 1 = 1002
        assert 2 not in values  # idx 2 = 1003 not serviceable at retailer_0
        assert all("SKU 100" in lbl for lbl in labels)

    def test_legacy_artifacts_show_all_skus(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        """Without eligibility metadata, all SKU indices should appear."""
        from inventory_lab.dashboard.app import create_app

        create_app(synthetic_results_with_trajectories)

        from inventory_lab.dashboard.data_loader import get_cached_data
        from inventory_lab.dashboard.pages.trajectories import _sku_options_for_node

        data = get_cached_data()
        opts = _sku_options_for_node(data, 3)
        assert len(opts) >= 1


class TestDemandTrajectoryIndexing:
    """Verify demand/lost_sales trajectories use retailer dimension, not node index."""

    def test_node_to_retailer_dim_mapping(self, tmp_path: Path) -> None:
        """_node_to_retailer_dim should return the retailer dimension index."""
        from inventory_lab.dashboard.app import create_app
        from inventory_lab.dashboard.data_loader import get_cached_data

        results_dir = _make_eligibility_results(tmp_path, with_trajectories=True)
        create_app(results_dir)
        data = get_cached_data()

        from inventory_lab.dashboard.pages.trajectories import _node_to_retailer_dim

        # retailer_0 is node 3 → retailer dim 0
        assert _node_to_retailer_dim(data, 3) == 0
        # retailer_1 is node 4 → retailer dim 1
        assert _node_to_retailer_dim(data, 4) == 1
        # warehouse_0 is node 1 → not a retailer
        assert _node_to_retailer_dim(data, 1) is None
        # supplier_0 is node 0 → not a retailer
        assert _node_to_retailer_dim(data, 0) is None

    def test_demand_chart_uses_correct_retailer_dim(self, tmp_path: Path) -> None:
        """Demand chart for retailer_0 should index retailer dim 0, not clamp to 1."""
        from inventory_lab.dashboard.app import create_app
        from inventory_lab.dashboard.data_loader import get_cached_data, set_cached_data

        results_dir = _make_eligibility_results(tmp_path, with_trajectories=True)
        create_app(results_dir)
        data = get_cached_data()

        # Overwrite demand tensor with known values per retailer dimension
        import torch

        B, T, N_ret, K = 4, 10, 2, 3
        demand = torch.zeros(B, T, N_ret, K)
        demand[:, :, 0, :] = 100.0  # retailer dim 0 → all 100
        demand[:, :, 1, :] = 200.0  # retailer dim 1 → all 200
        data.trajectories["demand"] = demand
        set_cached_data(data)

        from inventory_lab.dashboard.pages.trajectories import update_trajectories

        # Select node=3 (retailer_0) which should map to retailer dim 0
        _inv, demand_fig, _cost, _action = update_trajectories(0, 3, 0)
        demand_y = list(demand_fig.data[0].y)
        assert all(v == 100.0 for v in demand_y), f"Expected retailer dim 0 (100.0), got {demand_y}"

        # Select node=4 (retailer_1) which should map to retailer dim 1
        _inv, demand_fig2, _cost, _action = update_trajectories(0, 4, 0)
        demand_y2 = list(demand_fig2.data[0].y)
        assert all(v == 200.0 for v in demand_y2), (
            f"Expected retailer dim 1 (200.0), got {demand_y2}"
        )

    def test_non_retailer_node_shows_no_demand(self, tmp_path: Path) -> None:
        """Selecting a non-retailer node should show 'not a retailer' message."""
        from inventory_lab.dashboard.app import create_app

        results_dir = _make_eligibility_results(tmp_path, with_trajectories=True)
        create_app(results_dir)

        from inventory_lab.dashboard.pages.trajectories import update_trajectories

        # Select node=1 (warehouse_0) — not a retailer
        _inv, demand_fig, _cost, _action = update_trajectories(0, 1, 0)
        annotations = demand_fig.layout.annotations
        assert any("not a retailer" in a.text for a in annotations)

    def test_retailer_node_indices_loaded(self, tmp_path: Path) -> None:
        """DashboardData should parse retailer_node_indices from summary."""
        from inventory_lab.dashboard.data_loader import load_artifacts

        results_dir = _make_eligibility_results(tmp_path)
        data = load_artifacts(results_dir)
        assert data.retailer_node_indices == [3, 4]

    def test_legacy_artifacts_without_retailer_indices(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        """Without retailer_node_indices, all nodes get generic demand display."""
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results_with_trajectories)
        assert data.retailer_node_indices == []


class TestAggregateTrajectoryView:
    """Verify aggregate (mean ± std) trajectory view works end-to-end."""

    def test_episode_dropdown_defaults_to_aggregate(
        self,
        synthetic_results_with_trajectories: Path,
    ) -> None:
        """Dropdown should default to 'aggregate' and cap individual episodes at 20."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.trajectories import layout

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        page = layout()
        episode_dropdown = _find_component_by_id(page, "traj-episode")
        assert episode_dropdown is not None
        assert episode_dropdown.value == "aggregate"

        opts = episode_dropdown.options
        assert opts[0]["value"] == "aggregate"
        assert opts[0]["label"] == "All Episodes (Mean ± Std)"
        individual_opts = [o for o in opts if o["value"] != "aggregate"]
        assert len(individual_opts) == min(data.trajectories["inventory"].shape[0], 20)

    def test_aggregate_inventory_figure_has_mean_and_band(
        self,
        synthetic_results_with_trajectories: Path,
    ) -> None:
        """Aggregate view should produce traces for the STD band + mean line."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.trajectories import update_trajectories

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        inv_fig, _demand, _cost, _action = update_trajectories("aggregate", 0, 0)
        assert len(inv_fig.data) == 2  # band trace + mean trace
        assert inv_fig.data[0].fill == "toself"
        assert inv_fig.data[1].mode == "lines"

    def test_aggregate_demand_figure_has_mean_and_band(
        self,
        tmp_path: Path,
    ) -> None:
        """Aggregate demand chart should have band + mean for each series."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data

        results_dir = _make_eligibility_results(tmp_path, with_trajectories=True)
        data = load_artifacts(results_dir)
        set_cached_data(data)

        from inventory_lab.dashboard.pages.trajectories import update_trajectories

        # retailer_0 is node 3
        _inv, demand_fig, _cost, _action = update_trajectories("aggregate", 3, 0)
        # 2 series (demand, lost_sales) x 2 traces each (band + mean) = 4
        assert len(demand_fig.data) == 4

    def test_aggregate_costs_figure(
        self,
        synthetic_results_with_trajectories: Path,
    ) -> None:
        """Aggregate cost chart should have band + mean per cost component."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.trajectories import update_trajectories

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        _inv, _demand, cost_fig, _action = update_trajectories("aggregate", 0, 0)
        # 5 cost components x 2 traces each = 10
        assert len(cost_fig.data) == 10

    def test_aggregate_actions_figure(
        self,
        synthetic_results_with_trajectories: Path,
    ) -> None:
        """Aggregate actions chart should have band + mean."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.trajectories import update_trajectories

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        _inv, _demand, _cost, action_fig = update_trajectories("aggregate", 0, 0)
        assert len(action_fig.data) == 2  # band + mean

    def test_individual_episode_still_works(
        self,
        synthetic_results_with_trajectories: Path,
    ) -> None:
        """Selecting an individual episode should still produce single-trace figures."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.trajectories import update_trajectories

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        inv_fig, _demand, _cost, _action = update_trajectories(0, 0, 0)
        assert len(inv_fig.data) == 1
        assert inv_fig.data[0].mode == "lines"

    def test_trajectory_line_aggregate_none_data(self) -> None:
        """trajectory_line_aggregate should handle None data gracefully."""
        from inventory_lab.dashboard.components.figures import trajectory_line_aggregate

        fig = trajectory_line_aggregate(None, 0, 0, "inventory", "Test")
        assert len(fig.layout.annotations) > 0

    def test_episode_cap_at_20(self, tmp_path: Path) -> None:
        """With >20 episodes, dropdown should only show 20 individual options."""
        results_dir = tmp_path / "results" / "cap_test" / "20260331_120000"
        results_dir.mkdir(parents=True)

        summary: dict = {
            "experiment_name": "cap_test",
            "num_episodes": 50,
            "num_seeds": 1,
            "wall_clock_seconds": 1.0,
            "node_labels_by_idx": ["supplier_0", "warehouse_0", "retailer_0"],
            "retailer_node_indices": [2],
            "metrics": {
                "total_cost": {
                    "mean": 100.0,
                    "std": 10.0,
                    "q0.05": 80.0,
                    "q0.5": 100.0,
                    "q0.95": 120.0,
                },
            },
        }
        with open(results_dir / "summary.json", "w") as f:
            json.dump(summary, f)

        episodes = pd.DataFrame(
            {
                "episode_id": list(range(50)),
                "seed": [42] * 50,
                "total_cost": [100.0] * 50,
                "holding_cost": [30.0] * 50,
                "lost_sales_cost": [20.0] * 50,
                "fixed_cost": [10.0] * 50,
                "variable_cost": [25.0] * 50,
                "shipping_cost": [15.0] * 50,
                "fill_rate": [0.9] * 50,
                "service_level": [0.95] * 50,
                "stockout_events": [0.05] * 50,
                "inventory_turns": [12.0] * 50,
                "working_capital_proxy": [2500.0] * 50,
            }
        )
        episodes.to_parquet(results_dir / "episodes.parquet", index=False)
        pd.DataFrame().to_parquet(results_dir / "node_sku_kpis.parquet", index=False)

        traj_dir = results_dir / "trajectories"
        traj_dir.mkdir()
        torch.save(torch.randn(50, 10, 3, 2), traj_dir / "inventory.pt")
        torch.save(torch.randn(50, 10, 1, 2).abs(), traj_dir / "demand.pt")
        torch.save(torch.randn(50, 10, 1, 2).abs(), traj_dir / "lost_sales.pt")
        torch.save(torch.randn(50, 10, 5).abs(), traj_dir / "costs.pt")
        torch.save(torch.randn(50, 10, 7).abs(), traj_dir / "actions.pt")

        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.trajectories import layout

        data = load_artifacts(results_dir)
        set_cached_data(data)

        page = layout()
        episode_dropdown = _find_component_by_id(page, "traj-episode")
        assert episode_dropdown is not None
        individual_opts = [o for o in episode_dropdown.options if o["value"] != "aggregate"]
        assert len(individual_opts) == 20


class TestEligibilityNodeSkuCharts:
    """Verify heatmap and bar chart handle ineligible (node, SKU) pairs."""

    def test_heatmap_none_for_ineligible_cells(self, tmp_path: Path) -> None:
        """Ineligible cells in the heatmap z-matrix should be None."""
        from inventory_lab.dashboard.components.figures import stockout_heatmap
        from inventory_lab.dashboard.data_loader import load_artifacts

        results_dir = _make_eligibility_results(tmp_path)
        data = load_artifacts(results_dir)
        fig = stockout_heatmap(
            data.node_sku_kpis,
            all_sku_ids=data.sku_ids_by_idx,
            serviceable_sku_ids_by_node=data.serviceable_sku_ids_by_node,
        )
        z = fig.data[0].z
        # retailer_0: serviceable [1001, 1002], ineligible 1003 (idx 2)
        # retailer_1: serviceable [1001, 1003], ineligible 1002 (idx 1)
        r0_row = z[0]  # retailer_0 sorts first
        r1_row = z[1]
        assert r0_row[2] is None, "retailer_0 / SKU 1003 should be None"
        assert r1_row[1] is None, "retailer_1 / SKU 1002 should be None"
        assert isinstance(r0_row[0], float), "eligible cell should be float"
        assert isinstance(r1_row[0], float), "eligible cell should be float"

    def test_heatmap_grey_shapes_for_ineligible(self, tmp_path: Path) -> None:
        """Ineligible cells should have grey rectangle shapes."""
        from inventory_lab.dashboard.components.figures import stockout_heatmap
        from inventory_lab.dashboard.data_loader import load_artifacts

        results_dir = _make_eligibility_results(tmp_path)
        data = load_artifacts(results_dir)
        fig = stockout_heatmap(
            data.node_sku_kpis,
            all_sku_ids=data.sku_ids_by_idx,
            serviceable_sku_ids_by_node=data.serviceable_sku_ids_by_node,
        )
        shapes = fig.layout.shapes
        assert len(shapes) == 2, f"Expected 2 grey shapes, got {len(shapes)}"
        assert all(s.fillcolor == "rgba(128,128,128,0.5)" for s in shapes)

    def test_heatmap_na_annotations_for_ineligible(self, tmp_path: Path) -> None:
        """Ineligible cells should have N/A text annotations."""
        from inventory_lab.dashboard.components.figures import stockout_heatmap
        from inventory_lab.dashboard.data_loader import load_artifacts

        results_dir = _make_eligibility_results(tmp_path)
        data = load_artifacts(results_dir)
        fig = stockout_heatmap(
            data.node_sku_kpis,
            all_sku_ids=data.sku_ids_by_idx,
            serviceable_sku_ids_by_node=data.serviceable_sku_ids_by_node,
        )
        na_annotations = [a for a in fig.layout.annotations if a.text == "N/A"]
        assert len(na_annotations) == 2

    def test_bar_chart_none_for_ineligible_skus(self, tmp_path: Path) -> None:
        """Ineligible SKUs should have None bar values (gaps)."""
        from inventory_lab.dashboard.components.figures import fill_rate_by_node_sku
        from inventory_lab.dashboard.data_loader import load_artifacts

        results_dir = _make_eligibility_results(tmp_path)
        data = load_artifacts(results_dir)
        fig = fill_rate_by_node_sku(
            data.node_sku_kpis,
            all_sku_ids=data.sku_ids_by_idx,
            serviceable_sku_ids_by_node=data.serviceable_sku_ids_by_node,
        )
        # 3 SKUs = 3 traces
        assert len(fig.data) == 3
        traces_by_name = {t.name: t for t in fig.data}
        # SKU 1003 not at retailer_0 (sorted first), eligible at retailer_1
        sku_1003 = traces_by_name["SKU 1003"]
        assert sku_1003.x[0] is None, "SKU 1003 at retailer_0 should be None"
        assert sku_1003.x[1] is not None, "SKU 1003 at retailer_1 should have value"
        # SKU 1002 eligible at retailer_0, not at retailer_1
        sku_1002 = traces_by_name["SKU 1002"]
        assert sku_1002.x[0] is not None, "SKU 1002 at retailer_0 should have value"
        assert sku_1002.x[1] is None, "SKU 1002 at retailer_1 should be None"

    def test_bar_chart_all_skus_present_as_traces(self, tmp_path: Path) -> None:
        """All SKUs from all_sku_ids should appear as traces even if only
        eligible at some nodes."""
        from inventory_lab.dashboard.components.figures import fill_rate_by_node_sku
        from inventory_lab.dashboard.data_loader import load_artifacts

        results_dir = _make_eligibility_results(tmp_path)
        data = load_artifacts(results_dir)
        fig = fill_rate_by_node_sku(
            data.node_sku_kpis,
            all_sku_ids=data.sku_ids_by_idx,
            serviceable_sku_ids_by_node=data.serviceable_sku_ids_by_node,
        )
        trace_names = {t.name for t in fig.data}
        assert trace_names == {"SKU 1001", "SKU 1002", "SKU 1003"}

    def test_legacy_heatmap_no_none_cells(
        self,
        synthetic_results: Path,
    ) -> None:
        """Without eligibility metadata, heatmap should use current behavior
        (no None cells, no shapes)."""
        from inventory_lab.dashboard.components.figures import stockout_heatmap
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results)
        fig = stockout_heatmap(data.node_sku_kpis)
        z = fig.data[0].z
        for row in z:
            for val in row:
                assert val is not None, "Legacy heatmap should have no None cells"
        assert len(fig.layout.shapes) == 0

    def test_legacy_bar_chart_no_none_values(
        self,
        synthetic_results: Path,
    ) -> None:
        """Without eligibility metadata, bar chart should use current behavior."""
        from inventory_lab.dashboard.components.figures import fill_rate_by_node_sku
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results)
        fig = fill_rate_by_node_sku(data.node_sku_kpis)
        for trace in fig.data:
            for val in trace.x:
                assert val is not None, "Legacy bar chart should have no None values"

    def test_node_sku_page_passes_eligibility(self, tmp_path: Path) -> None:
        """The node_sku page callback should produce figures with eligibility handling."""
        from inventory_lab.dashboard.app import create_app

        results_dir = _make_eligibility_results(tmp_path)
        create_app(results_dir)

        from inventory_lab.dashboard.pages.node_sku import update_node_sku

        fill_fig, heat_fig, _table = update_node_sku(None)
        # Heatmap should have grey shapes for ineligible cells
        assert len(heat_fig.layout.shapes) >= 1
        # Bar chart should have None values for ineligible SKUs
        has_none = any(val is None for trace in fill_fig.data for val in trace.x)
        assert has_none, "Bar chart should have None values for ineligible SKUs"


class TestRealizationsPage:
    """Tests for the realized demand & lead-time distributions page."""

    def test_no_trajectories_shows_info_alert(self, synthetic_results: Path) -> None:
        """Realizations page renders info alert when trajectories are absent."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.realizations import layout

        data = load_artifacts(synthetic_results)
        set_cached_data(data)

        page = layout()
        # Should not have filter dropdowns (no trajectories)
        demand_dropdown = _find_component_by_id(page, "real-demand-retailer")
        assert demand_dropdown is None, "No demand dropdown expected without trajectories"

    def test_realizations_layout_with_trajectories(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        """Realizations page renders demand and lead-time sections with trajectories."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.realizations import layout

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        page = layout()
        # Should have demand and lead-time dropdowns
        demand_dropdown = _find_component_by_id(page, "real-demand-retailer")
        lt_dropdown = _find_component_by_id(page, "real-lt-edge")
        assert demand_dropdown is not None, "Demand retailer dropdown missing"
        assert lt_dropdown is not None, "Lead-time edge dropdown missing"

    def test_demand_histogram_global(self, synthetic_results_with_trajectories: Path) -> None:
        """Demand histogram with no filters returns a valid figure."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.realizations import update_demand_histogram

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        fig = update_demand_histogram(-1, -1)
        assert len(fig.data) >= 1
        assert "Demand" in fig.layout.title.text

    def test_demand_histogram_filtered_by_retailer(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        """Demand histogram filtered by retailer includes retailer name in title."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.realizations import update_demand_histogram

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        fig = update_demand_histogram(0, -1)
        assert "Retailer 0" in fig.layout.title.text

    def test_demand_histogram_filtered_by_sku(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        """Demand histogram filtered by SKU includes SKU in title."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.realizations import update_demand_histogram

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        fig = update_demand_histogram(-1, 0)
        assert "SKU" in fig.layout.title.text

    def test_demand_histogram_excludes_ineligible_zero_demand_globally(
        self, tmp_path: Path
    ) -> None:
        """Global demand histogram should skip ineligible retailer-SKU zero entries."""
        from inventory_lab.dashboard.app import create_app
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data

        results_dir = _make_eligibility_results(tmp_path, with_trajectories=True)
        traj_dir = results_dir / "trajectories"
        demand = torch.tensor(
            [
                [
                    [[5.0, 11.0, 0.0], [17.0, 0.0, 23.0]],
                    [[7.0, 13.0, 0.0], [19.0, 0.0, 29.0]],
                ]
            ]
        )
        torch.save(demand, traj_dir / "demand.pt")

        create_app(results_dir)
        from inventory_lab.dashboard.pages.realizations import update_demand_histogram

        data = load_artifacts(results_dir)
        set_cached_data(data)

        fig = update_demand_histogram(-1, -1)
        assert len(fig.data) == 1
        assert sorted(float(x) for x in fig.data[0].x) == [
            5.0,
            7.0,
            11.0,
            13.0,
            17.0,
            19.0,
            23.0,
            29.0,
        ]

    def test_demand_histogram_excludes_ineligible_zero_demand_for_sku(self, tmp_path: Path) -> None:
        """SKU-filtered demand histogram should only include eligible retailers."""
        from inventory_lab.dashboard.app import create_app
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data

        results_dir = _make_eligibility_results(tmp_path, with_trajectories=True)
        traj_dir = results_dir / "trajectories"
        demand = torch.tensor(
            [
                [
                    [[5.0, 11.0, 0.0], [17.0, 0.0, 23.0]],
                    [[7.0, 13.0, 0.0], [19.0, 0.0, 29.0]],
                ]
            ]
        )
        torch.save(demand, traj_dir / "demand.pt")

        create_app(results_dir)
        from inventory_lab.dashboard.pages.realizations import update_demand_histogram

        data = load_artifacts(results_dir)
        set_cached_data(data)

        fig = update_demand_histogram(-1, 1)
        assert len(fig.data) == 1
        assert sorted(float(x) for x in fig.data[0].x) == [11.0, 13.0]

    def test_lead_time_histogram_global(self, synthetic_results_with_trajectories: Path) -> None:
        """Lead-time histogram with no filters returns a valid figure."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.realizations import update_lead_time_histogram

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        fig = update_lead_time_histogram(-1, -1)
        assert len(fig.data) >= 1
        assert "Lead-Time" in fig.layout.title.text

    def test_lead_time_histogram_filtered_by_edge(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        """Lead-time histogram filtered by edge includes edge label in title."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.realizations import update_lead_time_histogram

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        fig = update_lead_time_histogram(0, -1)
        title = fig.layout.title.text
        assert "\u2192" in title, f"Expected edge arrow in title, got: {title}"

    def test_lead_time_histogram_filtered_by_edge_and_sku(
        self, synthetic_results_with_trajectories: Path
    ) -> None:
        """Lead-time histogram filtered by edge and SKU."""
        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.realizations import update_lead_time_histogram

        data = load_artifacts(synthetic_results_with_trajectories)
        set_cached_data(data)

        fig = update_lead_time_histogram(0, 0)
        assert "SKU" in fig.layout.title.text

    def test_edge_labels_loaded(self, synthetic_results_with_trajectories: Path) -> None:
        """DashboardData should parse edge_labels_by_idx from summary."""
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results_with_trajectories)
        assert len(data.edge_labels_by_idx) == 7
        assert "\u2192" in data.edge_labels_by_idx[0]

    def test_distribution_histogram_empty(self) -> None:
        """distribution_histogram handles empty array gracefully."""
        import numpy as np

        from inventory_lab.dashboard.components.figures import distribution_histogram

        fig = distribution_histogram(np.array([]), "Empty", "X")
        assert len(fig.layout.annotations) > 0

    def test_realizations_no_lead_times_shows_warning(self, tmp_path: Path) -> None:
        """When trajectories exist but lead_times.pt is missing, show warning."""
        results_dir = tmp_path / "results" / "no_lt" / "20260409_120000"
        results_dir.mkdir(parents=True)
        summary = {
            "experiment_name": "no_lt",
            "num_episodes": 4,
            "num_seeds": 1,
            "wall_clock_seconds": 0.5,
            "node_labels_by_idx": ["supplier_0", "retailer_0"],
            "retailer_node_indices": [1],
            "metrics": {
                "total_cost": {
                    "mean": 100.0,
                    "std": 10.0,
                    "q0.05": 80.0,
                    "q0.5": 100.0,
                    "q0.95": 120.0,
                },
            },
        }
        import json

        with open(results_dir / "summary.json", "w") as f:
            json.dump(summary, f)
        episodes = pd.DataFrame(
            {
                "episode_id": list(range(4)),
                "seed": [42] * 4,
                "total_cost": [100.0] * 4,
                "holding_cost": [30.0] * 4,
                "lost_sales_cost": [20.0] * 4,
                "fixed_cost": [10.0] * 4,
                "variable_cost": [25.0] * 4,
                "shipping_cost": [15.0] * 4,
                "fill_rate": [0.9] * 4,
                "service_level": [0.95] * 4,
                "stockout_events": [0.05] * 4,
                "inventory_turns": [12.0] * 4,
                "working_capital_proxy": [2500.0] * 4,
            }
        )
        episodes.to_parquet(results_dir / "episodes.parquet", index=False)
        pd.DataFrame().to_parquet(results_dir / "node_sku_kpis.parquet", index=False)
        traj_dir = results_dir / "trajectories"
        traj_dir.mkdir()
        B, T, N_ret, K = 4, 10, 1, 2
        torch.save(torch.randn(B, T, 2, K), traj_dir / "inventory.pt")
        torch.save(torch.randn(B, T, N_ret, K).abs(), traj_dir / "demand.pt")
        torch.save(torch.randn(B, T, N_ret, K).abs(), traj_dir / "lost_sales.pt")
        torch.save(torch.randn(B, T, 5).abs(), traj_dir / "costs.pt")
        torch.save(torch.randn(B, T, 3).abs(), traj_dir / "actions.pt")
        # No lead_times.pt

        from inventory_lab.dashboard.data_loader import load_artifacts, set_cached_data
        from inventory_lab.dashboard.pages.realizations import layout

        data = load_artifacts(results_dir)
        set_cached_data(data)

        page = layout()
        # Demand section should exist
        demand_dropdown = _find_component_by_id(page, "real-demand-retailer")
        assert demand_dropdown is not None
        # Lead-time section should NOT exist (no dropdown)
        lt_dropdown = _find_component_by_id(page, "real-lt-edge")
        assert lt_dropdown is None


# ---------------------------------------------------------------------------
# Graph view tests
# ---------------------------------------------------------------------------


class TestGraphView:
    """Tests for network graph visualization on the overview page."""

    def test_data_loader_parses_graph_metadata(self, synthetic_results_with_graph: Path) -> None:
        """DashboardData should contain graph_nodes, graph_edges, retailer_demand."""
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results_with_graph)
        assert len(data.graph_nodes) == 5
        assert len(data.graph_edges) == 7
        assert len(data.retailer_demand) == 4
        assert data.graph_nodes[0]["type"] == "supplier"
        assert data.graph_edges[0]["lead_time_mean"] == 3.0

    def test_overview_renders_graph_component(self, synthetic_results_with_graph: Path) -> None:
        """Overview layout should include the Cytoscape graph component."""
        from inventory_lab.dashboard.app import create_app

        create_app(synthetic_results_with_graph)

        from inventory_lab.dashboard.pages.overview import layout

        page = layout()
        graph = _find_component_by_id(page, "overview-network-graph")
        assert graph is not None, "Expected Cytoscape graph component in overview layout"

    def test_overview_shows_placeholder_without_graph_metadata(
        self, synthetic_results: Path
    ) -> None:
        """Older artifacts without graph metadata should show a placeholder alert."""
        from inventory_lab.dashboard.app import create_app

        create_app(synthetic_results)

        from inventory_lab.dashboard.pages.overview import layout

        page = layout()
        alert = _find_component_by_id(page, "overview-graph-unavailable")
        assert alert is not None, "Expected fallback alert when graph metadata is missing"

    def test_cytoscape_elements_have_edge_hover_data(
        self, synthetic_results_with_graph: Path
    ) -> None:
        """Edge elements should carry lead_time_mean/std in their data."""
        from inventory_lab.dashboard.components.network_graph import (
            build_cytoscape_elements,
        )
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results_with_graph)
        elements = build_cytoscape_elements(data)

        edge_elements = [e for e in elements if "source" in e.get("data", {})]
        assert len(edge_elements) == 7

        # First edge (INBOUND) should have lead_time_mean=3.0 and lead_time_std=0.5
        inbound = edge_elements[0]
        assert inbound["data"]["lead_time_mean"] == 3.0
        assert inbound["data"]["lead_time_std"] == 0.5

        # Third edge (DELIVERY) should have mean but no std
        delivery = edge_elements[2]
        assert delivery["data"]["lead_time_mean"] == 1.0
        assert "lead_time_std" not in delivery["data"]

    def test_retailer_selection_populates_demand_detail(
        self, synthetic_results_with_graph: Path
    ) -> None:
        """Selecting a retailer node should populate the demand detail panel."""
        from inventory_lab.dashboard.app import create_app

        create_app(synthetic_results_with_graph)

        from inventory_lab.dashboard.pages.overview import update_retailer_detail

        # Simulate selecting retailer_0
        result = update_retailer_detail(
            [
                {
                    "id": "retailer_0",
                    "node_type": "retailer",
                }
            ]
        )

        # Should contain per-SKU demand table with values
        result_text = _component_text(result)
        assert "Retailer 0" in result_text
        assert "50.0" in result_text  # mean for SKU 1001
        assert "10.0" in result_text  # std for SKU 1001

    def test_non_retailer_selection_shows_guidance(
        self, synthetic_results_with_graph: Path
    ) -> None:
        """Selecting a non-retailer node should show guidance text."""
        from inventory_lab.dashboard.app import create_app

        create_app(synthetic_results_with_graph)

        from inventory_lab.dashboard.pages.overview import update_retailer_detail

        result = update_retailer_detail(
            [
                {
                    "id": "warehouse_0",
                    "node_type": "warehouse",
                }
            ]
        )
        result_text = _component_text(result)
        assert "Warehouse 0" in result_text
        assert "retailer" in result_text.lower()

    def test_empty_selection_shows_default(self, synthetic_results_with_graph: Path) -> None:
        """No selection should show the default message."""
        from inventory_lab.dashboard.app import create_app

        create_app(synthetic_results_with_graph)

        from inventory_lab.dashboard.pages.overview import update_retailer_detail

        result = update_retailer_detail(None)
        assert isinstance(result, str)
        assert "Select" in result

    def test_cytoscape_node_elements_have_display_labels(
        self, synthetic_results_with_graph: Path
    ) -> None:
        """Node elements should have formatted display labels."""
        from inventory_lab.dashboard.components.network_graph import (
            build_cytoscape_elements,
        )
        from inventory_lab.dashboard.data_loader import load_artifacts

        data = load_artifacts(synthetic_results_with_graph)
        elements = build_cytoscape_elements(data)
        node_elements = [e for e in elements if "source" not in e.get("data", {})]
        labels = [n["data"]["display_label"] for n in node_elements]
        assert "Supplier 0" in labels
        assert "Warehouse 0" in labels
        assert "Retailer 0" in labels

    def test_empty_graph_metadata_returns_empty_elements(self) -> None:
        """build_cytoscape_elements should return [] with no graph metadata."""
        from inventory_lab.dashboard.components.network_graph import (
            build_cytoscape_elements,
        )
        from inventory_lab.dashboard.data_loader import DashboardData

        data = DashboardData(results_dir=Path("/tmp"))
        assert build_cytoscape_elements(data) == []


def _component_text(component: Any) -> str:
    """Recursively extract all text from a Dash component tree."""
    if isinstance(component, str):
        return component
    parts = []
    children = getattr(component, "children", None)
    if children is None:
        return ""
    if isinstance(children, str):
        return children
    if isinstance(children, (list, tuple)):
        for child in children:
            parts.append(_component_text(child))
    else:
        parts.append(_component_text(children))
    return " ".join(parts)


def _make_eligibility_results(tmp_path: Path, *, with_trajectories: bool = False) -> Path:
    """Create synthetic results with eligibility metadata."""
    results_dir = tmp_path / "results" / "elig_test" / "20260331_120000"
    results_dir.mkdir(parents=True)

    summary = {
        "experiment_name": "elig_test",
        "num_episodes": 4,
        "num_seeds": 1,
        "wall_clock_seconds": 0.5,
        "node_labels_by_idx": [
            "supplier_0",
            "warehouse_0",
            "warehouse_1",
            "retailer_0",
            "retailer_1",
        ],
        "sku_ids_by_idx": [1001, 1002, 1003],
        "serviceable_sku_ids_by_node": {
            "supplier_0": [],
            "warehouse_0": [1001, 1002, 1003],
            "warehouse_1": [1001, 1003],
            "retailer_0": [1001, 1002],
            "retailer_1": [1001, 1003],
        },
        "retailer_node_indices": [3, 4],
        "metrics": {
            "total_cost": {
                "mean": 5000.0,
                "std": 500.0,
                "q0.05": 4200.0,
                "q0.5": 5000.0,
                "q0.95": 5800.0,
            },
            "fill_rate": {"mean": 0.85, "std": 0.05, "q0.05": 0.78, "q0.5": 0.85, "q0.95": 0.92},
        },
    }
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f)

    episodes = pd.DataFrame(
        {
            "episode_id": list(range(4)),
            "seed": [42] * 4,
            "total_cost": [5000 + i * 100 for i in range(4)],
            "holding_cost": [1000] * 4,
            "lost_sales_cost": [2000] * 4,
            "fixed_cost": [500] * 4,
            "variable_cost": [800] * 4,
            "shipping_cost": [500] * 4,
            "fill_rate": [0.85] * 4,
            "service_level": [0.90] * 4,
            "stockout_events": [0.10] * 4,
            "inventory_turns": [12.0] * 4,
            "working_capital_proxy": [2500.0] * 4,
        }
    )
    episodes.to_parquet(results_dir / "episodes.parquet", index=False)

    node_sku_records = []
    # Only serviceable pairs
    for ep in range(4):
        for sku_id in [1001, 1002]:
            node_sku_records.append(
                {
                    "episode_id": ep,
                    "node": "retailer_0",
                    "node_idx": 3,
                    "sku_idx": [1001, 1002, 1003].index(sku_id),
                    "sku_id": sku_id,
                    "fill_rate": 0.85,
                }
            )
        for sku_id in [1001, 1003]:
            node_sku_records.append(
                {
                    "episode_id": ep,
                    "node": "retailer_1",
                    "node_idx": 4,
                    "sku_idx": [1001, 1002, 1003].index(sku_id),
                    "sku_id": sku_id,
                    "fill_rate": 0.80,
                }
            )
    node_sku_df = pd.DataFrame(node_sku_records)
    node_sku_df.to_parquet(results_dir / "node_sku_kpis.parquet", index=False)

    if with_trajectories:
        traj_dir = results_dir / "trajectories"
        traj_dir.mkdir()
        B, T, N, K = 4, 10, 5, 3
        N_ret = 2
        E = 7
        torch.save(torch.randn(B, T, N, K), traj_dir / "inventory.pt")
        torch.save(torch.randn(B, T, N_ret, K).abs(), traj_dir / "demand.pt")
        torch.save(torch.randn(B, T, N_ret, K).abs(), traj_dir / "lost_sales.pt")
        torch.save(torch.randn(B, T, 5).abs(), traj_dir / "costs.pt")
        torch.save(torch.randn(B, T, E).abs(), traj_dir / "actions.pt")
        torch.save(torch.ones(B, T, E, K) * 2.0, traj_dir / "lead_times.pt")

    return results_dir


def _find_component_by_id(component: Any, component_id: str) -> Any:
    """Recursively search a Dash component tree by id."""
    if component is None:
        return None
    if getattr(component, "id", None) == component_id:
        return component

    children = getattr(component, "children", None)
    if children is None:
        return None
    if isinstance(children, (list, tuple)):
        for child in children:
            found = _find_component_by_id(child, component_id)
            if found is not None:
                return found
        return None
    return _find_component_by_id(children, component_id)
