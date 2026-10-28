# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for experiment tracking.

Covers:
- TrackingConfig: Pydantic validation, defaults
- Tracker protocol: structural subtyping check
- CompositeTracker: fan-out, error isolation
- TensorBoardTracker: scalars, hparams, summary logging
- Factory: create_tracker produces correct backends
- Tracking configuration and scenario-native reporting integration
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from inventory_lab.config.tracking import (
    TensorBoardConfig,
    TrackingConfig,
    TrackingProtocol,
)
from inventory_lab.tracking.tracker import (
    CompositeTracker,
    Tracker,
    create_tracker,
)

# ---------------------------------------------------------------------------
# TrackingConfig
# ---------------------------------------------------------------------------


class TestTrackingConfig:
    """TrackingConfig Pydantic validation."""

    def test_defaults(self) -> None:
        cfg = TrackingConfig()
        assert cfg.tensorboard.enabled is True
        assert cfg.tensorboard.log_dir == "runs"

    def test_tensorboard_only(self) -> None:
        cfg = TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=True, log_dir="/tmp/tb"),
        )
        assert cfg.tensorboard.log_dir == "/tmp/tb"

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValueError):
            TrackingConfig(unknown_field="bad")  # type: ignore[call-arg]

    def test_removed_mlflow_backend_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            TrackingProtocol.model_validate({"backends": [{"kind": "mlflow", "tracking_uri": "sqlite:///mlflow.db"}]})


# ---------------------------------------------------------------------------
# Tracker protocol
# ---------------------------------------------------------------------------


class TestTrackerProtocol:
    """Tracker protocol structural subtyping."""

    def test_tensorboard_is_tracker(self) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        tracker = TensorBoardTracker(TensorBoardConfig())
        assert isinstance(tracker, Tracker)

    def test_composite_has_tracker_methods(self) -> None:
        ct = CompositeTracker([])
        for method in (
            "start_run",
            "log_params",
            "log_metrics",
            "log_artifact",
            "log_summary",
            "end_run",
        ):
            assert hasattr(ct, method)


# ---------------------------------------------------------------------------
# CompositeTracker
# ---------------------------------------------------------------------------


class _FakeTracker:
    """Minimal tracker for testing fan-out."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def start_run(
        self,
        run_name: str | None = None,
        params: dict[str, Any] | None = None,
        log_dir: str | None = None,
    ) -> None:
        self.calls.append(
            (
                "start_run",
                (run_name,),
                {"params": params, "log_dir": log_dir},
            )
        )

    def log_params(self, params: dict[str, Any]) -> None:
        self.calls.append(("log_params", (params,), {}))

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self.calls.append(("log_metrics", (metrics,), {"step": step}))

    def log_artifact(self, local_path: str | Path) -> None:
        self.calls.append(("log_artifact", (local_path,), {}))

    def log_summary(self, summary: dict[str, dict[str, float]]) -> None:
        self.calls.append(("log_summary", (summary,), {}))

    def end_run(self) -> None:
        self.calls.append(("end_run", (), {}))


class _FailingTracker(_FakeTracker):
    """Tracker that raises on every call."""

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        raise RuntimeError("intentional failure")


class TestCompositeTracker:
    """CompositeTracker fans out and isolates errors."""

    def test_fan_out_to_two_backends(self) -> None:
        t1, t2 = _FakeTracker(), _FakeTracker()
        ct = CompositeTracker([t1, t2])
        ct.start_run(run_name="test")
        ct.log_params({"lr": 0.001})
        ct.log_metrics({"loss": 0.5}, step=1)
        ct.log_summary({"total_cost": {"mean": 100.0}})
        ct.log_artifact("/tmp/model.pt")
        ct.end_run()

        for t in (t1, t2):
            method_names = [c[0] for c in t.calls]
            assert method_names == [
                "start_run",
                "log_params",
                "log_metrics",
                "log_summary",
                "log_artifact",
                "end_run",
            ]

    def test_error_isolation(self) -> None:
        good = _FakeTracker()
        bad = _FailingTracker()
        ct = CompositeTracker([bad, good])
        # Should not raise — bad tracker's error is caught
        ct.log_metrics({"loss": 0.5}, step=1)
        # good tracker still received the call
        assert len(good.calls) == 1
        assert good.calls[0][0] == "log_metrics"

    def test_empty_composite(self) -> None:
        ct = CompositeTracker([])
        # Should not raise
        ct.start_run()
        ct.log_params({})
        ct.log_metrics({})
        ct.log_summary({})
        ct.log_artifact("/tmp/x")
        ct.end_run()

    def test_trackers_property(self) -> None:
        t1 = _FakeTracker()
        ct = CompositeTracker([t1])
        assert len(ct.trackers) == 1


# ---------------------------------------------------------------------------
# TensorBoardTracker
# ---------------------------------------------------------------------------


class TestTensorBoardTracker:
    """TensorBoard tracker logs scalars and summaries."""

    def test_start_run_creates_writer(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        tracker.start_run(run_name="run1", params={"lr": 0.001})
        assert tracker._writer is not None
        tracker.end_run()
        assert tracker._writer is None

    def test_log_metrics_writes_scalars(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        tracker.start_run()
        tracker.log_metrics({"train/loss": 0.5, "train/reward": -100.0}, step=10)
        tracker.end_run()
        # Verify event files were created
        tb_dir = tmp_path / "tb"
        assert tb_dir.exists()
        event_files = list(tb_dir.rglob("events.out.tfevents.*"))
        assert len(event_files) > 0

    def test_log_summary_writes_eval_scalars(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        tracker.start_run()
        tracker.log_summary(
            {
                "total_cost": {"mean": 1000.0, "std": 50.0},
                "var_95": {"value": 1200.0},
            }
        )
        tracker.end_run()
        event_files = list((tmp_path / "tb").rglob("events.out.tfevents.*"))
        assert len(event_files) > 0

    def test_log_artifact_adds_text(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        tracker.start_run()
        tracker.log_artifact("/tmp/summary.json")
        tracker.end_run()

    def test_ensure_writer_lazy_creates(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        # Don't call start_run — _ensure_writer should create one
        tracker.log_metrics({"x": 1.0})
        assert tracker._writer is not None
        tracker.end_run()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestCreateTracker:
    """create_tracker factory tests."""

    def test_default_config_creates_tensorboard_only(self) -> None:
        ct = create_tracker()
        assert len(ct.trackers) == 1
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        assert isinstance(ct.trackers[0], TensorBoardTracker)

    def test_none_config_creates_tensorboard_only(self) -> None:
        ct = create_tracker(None)
        assert len(ct.trackers) == 1

    def test_both_disabled_creates_empty(self) -> None:
        cfg = TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=False),
        )
        ct = create_tracker(cfg)
        assert len(ct.trackers) == 0


# ---------------------------------------------------------------------------
# Scenario-native evaluation/reporting integration
# ---------------------------------------------------------------------------


def _run_scenario_monte_carlo(
    *,
    store_trajectories: bool = False,
    episode_seeds: list[int] | None = None,
):
    from inventory_lab.config import EvaluationProtocol, RuntimeConfig, load_scenario_components
    from inventory_lab.evaluation import run_scenario_evaluation
    from inventory_lab.policies import BaselineSSPolicy

    components = load_scenario_components("baseline", device="cpu")
    resolved_seeds = episode_seeds or [42, 43]
    return run_scenario_evaluation(
        scenario_components=components,
        policy=BaselineSSPolicy(components.graph),
        runtime=RuntimeConfig(device="cpu", num_envs=len(resolved_seeds)),
        evaluation_protocol=EvaluationProtocol(
            num_episodes=len(resolved_seeds),
            episode_seeds=resolved_seeds,
            metrics=["total_cost", "fill_rate"],
        ),
        horizon=2,
        store_trajectories=store_trajectories,
    )


class TestArtifactPropagation:
    def test_save_results_logs_summary_artifact(self, tmp_path: Path) -> None:
        from inventory_lab.evaluation.reporting import save_results

        result = _run_scenario_monte_carlo()
        spy = _FakeTracker()
        run_dir = save_results(result, output_dir=tmp_path, tracker=spy)
        assert run_dir is not None
        summary_path = run_dir / "summary.json"
        assert summary_path.exists()
        assert summary_path in [c[1][0] for c in spy.calls if c[0] == "log_artifact"]
        assert not (run_dir / "trajectories").exists()

    def test_saved_trajectory_schema_exactly_describes_reloadable_tensors(
        self, tmp_path: Path
    ) -> None:
        import torch

        from inventory_lab.evaluation.reporting import save_results

        result = _run_scenario_monte_carlo(store_trajectories=True)
        run_dir = save_results(result, output_dir=tmp_path)
        assert run_dir is not None
        trajectory_dir = run_dir / "trajectories"
        schema = json.loads((trajectory_dir / "schema.json").read_text())
        expected = {
            "inventory": (
                ["episode", "period", "node", "sku"],
                "inventory_units",
                "end_of_period",
            ),
            "inventory_after_arrivals": (
                ["episode", "period", "node", "sku"],
                "inventory_units",
                "post_arrivals_pre_feasibility",
            ),
            "demand": (
                ["episode", "period", "retailer_node", "sku"],
                "inventory_units",
                "demand_realization",
            ),
            "lost_sales": (
                ["episode", "period", "retailer_node", "sku"],
                "inventory_units",
                "post_fulfillment",
            ),
            "costs": (
                ["episode", "period", "cost_component"],
                "currency_units",
                "post_cost_accounting",
            ),
            "actions": (
                ["episode", "period", "action"],
                "inventory_units",
                "pre_feasibility_request",
            ),
            "costs_by_node_sku": (
                ["episode", "period", "node", "sku", "cost_component"],
                "currency_units",
                "post_cost_accounting",
            ),
            "realized_inbound_shipments_by_node_sku": (
                ["episode", "period", "node", "sku"],
                "inventory_units",
                "post_feasibility_destination_aggregation",
            ),
            "lead_times": (
                ["episode", "period", "edge", "sku"],
                "periods",
                "pre_pipeline_insertion_realization",
            ),
        }

        assert schema["schema_version"] == 2
        entries = {entry["name"]: entry for entry in schema["tensors"]}
        assert set(entries) == set(expected)
        for name, (dimensions, units, transition_stage) in expected.items():
            tensor = torch.load(trajectory_dir / f"{name}.pt", weights_only=True)
            assert entries[name] == {
                "name": name,
                "storage_dtype": str(tensor.dtype).removeprefix("torch."),
                "shape": list(tensor.shape),
                "dimensions": dimensions,
                "units": units,
                "transition_stage": transition_stage,
            }
            assert tensor.dtype == torch.float32

        obsolete_name = "actions_" + "by_node_sku"
        assert not (trajectory_dir / f"{obsolete_name}.pt").exists()

    def test_save_results_logs_manifest_artifact(self, tmp_path: Path) -> None:
        from inventory_lab.config import EvaluationProtocol, RuntimeConfig, load_scenario_components
        from inventory_lab.evaluation.manifest import build_scenario_manifest
        from inventory_lab.evaluation.reporting import save_results

        result = _run_scenario_monte_carlo()
        components = load_scenario_components("baseline", device="cpu")
        manifest = build_scenario_manifest(
            scenario_components=components,
            execution_identity=result.metadata["execution_identity"],
            runtime=RuntimeConfig(device="cpu", num_envs=2),
            evaluation_protocol=EvaluationProtocol(
                num_episodes=2, episode_seeds=[42, 43], metrics=["total_cost"]
            ),
            base_seed=42,
            horizon=2,
        )
        manifest.finalize(wall_clock_seconds=result.wall_clock_seconds)
        spy = _FakeTracker()
        run_dir = save_results(result, output_dir=tmp_path, manifest=manifest, tracker=spy)
        assert run_dir is not None
        artifact_paths = [c[1][0] for c in spy.calls if c[0] == "log_artifact"]
        assert (run_dir / "summary.json") in artifact_paths
        assert (run_dir / "execution_identity.json") in artifact_paths
        assert (run_dir / "manifest.json") in artifact_paths

        identity = json.loads((run_dir / "execution_identity.json").read_text())
        summary = json.loads((run_dir / "summary.json").read_text())
        saved_manifest = json.loads((run_dir / "manifest.json").read_text())
        assert identity == result.metadata["execution_identity"]
        assert identity == summary["execution_identity"]
        assert identity == saved_manifest["execution_identity"]

    def test_save_results_rejects_identity_mismatch_before_first_write(
        self, tmp_path: Path
    ) -> None:
        from inventory_lab.evaluation.reporting import save_results

        result = _run_scenario_monte_carlo()
        result.metadata["execution_identity"] = {
            **result.metadata["execution_identity"],
            "execution_digest": "0" * 64,
        }

        with pytest.raises(ValueError, match="does not match result metadata"):
            save_results(result, output_dir=tmp_path)

        assert list(tmp_path.iterdir()) == []

    def test_nonempty_episodes_parquet_preserves_both_stockout_counts(
        self, tmp_path: Path
    ) -> None:
        import pandas as pd

        from inventory_lab.evaluation.reporting import save_results

        result = _run_scenario_monte_carlo()
        result.episode_records[0]["stockout_node_sku_days"] = 6.0
        result.episode_records[0]["stockout_events"] = 6.0
        result.episode_records[0]["service_level"] = 0.75

        run_dir = save_results(result, output_dir=tmp_path)
        assert run_dir is not None
        episodes = pd.read_parquet(run_dir / "episodes.parquet")

        assert "stockout_node_sku_days" in episodes.columns
        assert "stockout_events" in episodes.columns
        assert episodes.loc[0, "stockout_node_sku_days"] == 6
        assert episodes.loc[0, "stockout_events"] == 6
        assert episodes.loc[0, "stockout_events"] != 1 - episodes.loc[0, "service_level"]

    def test_episodes_parquet_preserves_exact_signed_integer_identities(
        self, tmp_path: Path
    ) -> None:
        import pandas as pd

        from inventory_lab.evaluation.reporting import save_results

        seeds = [2**53 + 1, 2**53 + 2, 2**63 - 1]
        result = _run_scenario_monte_carlo(episode_seeds=seeds)

        run_dir = save_results(result, output_dir=tmp_path)
        assert run_dir is not None
        episodes = pd.read_parquet(run_dir / "episodes.parquet")

        identity_columns = [
            "episode_id",
            "seed",
            "master_seed",
            "rollout_seed",
            "rollout_group_seed",
            "demand_seed",
            "actual_lead_time_seed",
        ]
        assert all(
            pd.api.types.is_integer_dtype(episodes[column].dtype)
            for column in identity_columns
        )
        assert episodes["seed"].tolist() == seeds
        assert episodes["master_seed"].tolist() == seeds
        assert episodes["rollout_seed"].tolist() == seeds
        assert len(set(episodes["rollout_seed"])) == len(seeds)

    def test_empty_episodes_parquet_exposes_both_stockout_count_columns(
        self, tmp_path: Path
    ) -> None:
        import pandas as pd

        from inventory_lab.evaluation.manifest import ExecutionIdentity
        from inventory_lab.evaluation.monte_carlo import MonteCarloResult
        from inventory_lab.evaluation.reporting import save_results

        result = MonteCarloResult(
            summary={},
            episode_records=[],
            node_sku_records=[],
            rollout_results=[],
            wall_clock_seconds=0.0,
            execution_identity=ExecutionIdentity(
                schema_version=1,
                algorithm="sha256",
                source_scenario_digest="a" * 64,
                execution_digest="b" * 64,
            ),
            metadata={
                "scenario_digest": "a" * 64,
                "execution_identity": {
                    "schema_version": 1,
                    "algorithm": "sha256",
                    "source_scenario_digest": "a" * 64,
                    "execution_digest": "b" * 64,
                },
            },
        )

        run_dir = save_results(result, output_dir=tmp_path)
        assert run_dir is not None
        episodes = pd.read_parquet(run_dir / "episodes.parquet")

        assert episodes.empty
        assert "total_lost_units" in episodes.columns
        assert "lost_sales_cost" in episodes.columns
        assert "stockout_node_sku_days" in episodes.columns
        assert "stockout_events" in episodes.columns
        for column in (
            "episode_id",
            "seed",
            "master_seed",
            "rollout_seed",
            "rollout_group_seed",
            "demand_seed",
            "actual_lead_time_seed",
        ):
            assert pd.api.types.is_integer_dtype(episodes[column].dtype)


class TestReportingLogToTensorboard:
    def test_log_to_tensorboard_creates_events(self, tmp_path: Path) -> None:
        from inventory_lab.evaluation.reporting import log_to_tensorboard

        result = _run_scenario_monte_carlo()
        tb_dir = tmp_path / "tb_reporting"
        log_to_tensorboard(result, log_dir=tb_dir)
        assert list(tb_dir.rglob("events.out.tfevents.*"))
