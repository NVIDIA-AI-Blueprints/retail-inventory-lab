"""Tests for Monte Carlo evaluation and reporting (Phase 2C).

Covers:
- Unit: aggregation logic, flat record extraction, summary statistics
- Integration: full Monte Carlo evaluation on small scenario
- Serialization: summary.json, episodes.parquet, node_sku_kpis.parquet
- Reporting: Rich table printing (smoke)
- Reproducibility: same seeds produce same results
- Sanity: KPI values are in sensible ranges
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from inventory_lab.config.demand import DemandConfig
from inventory_lab.config.evaluation import AggregationConfig, EvaluationConfig
from inventory_lab.config.experiment import ExperimentConfig, load_experiment
from inventory_lab.config.simulator import SimulatorConfig
from inventory_lab.evaluation.monte_carlo import (
    MonteCarloResult,
    _aggregate_summary,
    _kpi_dict_to_flat_record,
    run_monte_carlo_evaluation,
)
from inventory_lab.evaluation.reporting import print_summary_table, save_results

CONFIGS_DIR = Path(__file__).parent.parent / "configs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _available_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda:0")
    return devices


def _load_experiment_config() -> ExperimentConfig:
    """Load the baseline experiment config."""
    path = CONFIGS_DIR / "experiments" / "baseline_experiment.yaml"
    return load_experiment(path)


def _small_experiment_config(device: str = "cpu") -> ExperimentConfig:
    """Build a minimal experiment config for fast tests."""
    path = CONFIGS_DIR / "experiments" / "baseline_experiment.yaml"
    config = load_experiment(path)

    # Override simulator settings for fast testing
    sim_dict = config.simulator.model_dump()
    sim_dict["device"] = device
    sim_dict["num_envs"] = 8
    sim_dict["episode_horizon"] = 10
    config = config.model_copy(
        update={"simulator": SimulatorConfig(**sim_dict)}
    )

    # Override evaluation settings for fast testing
    eval_dict = config.evaluation.model_dump()
    eval_dict["num_episodes"] = 16
    eval_dict["seeds"] = [0, 1]
    config = config.model_copy(
        update={"evaluation": EvaluationConfig(**eval_dict)}
    )

    return config


# ---------------------------------------------------------------------------
# Unit tests: record extraction and aggregation
# ---------------------------------------------------------------------------


class TestFlatRecordExtraction:
    """Test _kpi_dict_to_flat_record."""

    def test_extracts_all_expected_keys(self):
        kpis = {
            "total_cost": torch.tensor([100.0]),
            "holding_cost": torch.tensor([20.0]),
            "lost_sales_cost": torch.tensor([30.0]),
            "fixed_cost": torch.tensor([10.0]),
            "variable_cost": torch.tensor([15.0]),
            "shipping_cost": torch.tensor([25.0]),
            "fill_rate": torch.tensor([0.85]),
            "service_level": torch.tensor([0.90]),
            "inventory_turns": torch.tensor([4.5]),
            "working_capital_proxy": torch.tensor([500.0]),
        }
        rec = _kpi_dict_to_flat_record(
            kpis, episode_id=0, master_seed=42, episode_seed=99
        )
        assert rec["episode_id"] == 0.0
        assert rec["seed"] == 42.0
        assert rec["master_seed"] == 42.0
        assert rec["episode_seed"] == 99.0
        assert rec["total_cost"] == pytest.approx(100.0)
        assert rec["fill_rate"] == pytest.approx(0.85)
        assert len(rec) == 15  # 11 KPI fields + episode_id + seed + master_seed + episode_seed


class TestAggregation:
    """Test _aggregate_summary."""

    def test_computes_mean_std_quantiles(self):
        records = [
            {"total_cost": float(i), "fill_rate": 0.8 + 0.01 * i}
            for i in range(100)
        ]
        eval_cfg = EvaluationConfig(
            name="test",
            num_episodes=100,
            seed_mode="explicit_list",
            seeds=[0],
            metrics=["total_cost", "fill_rate"],
            aggregation=AggregationConfig(
                compute_mean=True,
                compute_std=True,
                compute_quantiles=[0.05, 0.5, 0.95],
            ),
        )
        summary = _aggregate_summary(records, eval_cfg)

        assert "total_cost" in summary
        assert "fill_rate" in summary
        assert "mean" in summary["total_cost"]
        assert "std" in summary["total_cost"]
        assert "q0.05" in summary["total_cost"]
        assert "q0.5" in summary["total_cost"]
        assert "q0.95" in summary["total_cost"]

        # Mean of 0..99 = 49.5
        assert summary["total_cost"]["mean"] == pytest.approx(49.5)

    def test_var_cvar_computed(self):
        records = [{"total_cost": float(i)} for i in range(100)]
        eval_cfg = EvaluationConfig(
            name="test",
            num_episodes=100,
            seed_mode="explicit_list",
            seeds=[0],
            metrics=["var_95", "cvar_95"],
            aggregation=AggregationConfig(),
        )
        summary = _aggregate_summary(records, eval_cfg)
        assert "var_95" in summary
        assert "cvar_95" in summary
        assert summary["var_95"]["value"] >= 90  # 95th percentile of 0..99
        assert summary["cvar_95"]["value"] >= summary["var_95"]["value"]


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestMonteCarloIntegration:
    """Full Monte Carlo evaluation on small scenario."""

    @pytest.fixture(params=_available_devices(), ids=lambda d: d.replace(":", ""))
    def device(self, request):
        return request.param

    def test_runs_and_returns_result(self, device):
        """Monte Carlo evaluation completes and returns MonteCarloResult."""
        config = _small_experiment_config(device)
        result = run_monte_carlo_evaluation(config)

        assert isinstance(result, MonteCarloResult)
        assert len(result.episode_records) == 16
        assert result.wall_clock_seconds > 0
        assert result.summary  # not empty

    def test_rejects_unserviceable_demand_sku(self):
        """Evaluation fails fast when demand includes unreachable SKU-node pairs."""
        config = _small_experiment_config("cpu")
        demand_dict = config.demand.model_dump()
        demand_dict["target_nodes"]["retailer_0"]["per_sku"][1004] = {
            "mean": 24.0,
            "std": 6.0,
        }
        bad_config = config.model_copy(update={"demand": DemandConfig(**demand_dict)})

        with pytest.raises(ValueError, match="inconsistent with compiled graph"):
            run_monte_carlo_evaluation(bad_config)

    def test_kpi_values_sensible(self, device):
        """KPIs are in sensible ranges."""
        config = _small_experiment_config(device)
        result = run_monte_carlo_evaluation(config)

        for rec in result.episode_records:
            # Fill rate in [0, 1]
            assert 0.0 <= rec["fill_rate"] <= 1.0, f"fill_rate={rec['fill_rate']}"
            # Service level in [0, 1]
            assert 0.0 <= rec["service_level"] <= 1.0
            # Total cost is positive (costs should be non-negative)
            assert rec["total_cost"] >= 0.0
            # Inventory turns non-negative
            assert rec["inventory_turns"] >= 0.0

    def test_summary_has_requested_metrics(self, device):
        """Summary contains entries for all requested metrics."""
        config = _small_experiment_config(device)
        result = run_monte_carlo_evaluation(config)

        for metric in config.evaluation.metrics:
            assert metric in result.summary, f"Missing metric: {metric}"

    def test_node_sku_records_populated(self, device):
        """Node-SKU records are non-empty and contain all required fields."""
        config = _small_experiment_config(device)
        result = run_monte_carlo_evaluation(config)

        assert len(result.node_sku_records) > 0
        rec = result.node_sku_records[0]
        assert "episode_id" in rec
        assert "node" in rec
        assert "sku_idx" in rec
        assert "fill_rate" in rec
        assert "stockout_rate" in rec
        assert "cumulative_lost_sales" in rec
        assert "cumulative_demand" in rec

    def test_node_sku_records_values_sensible(self, device):
        """Node-SKU KPI values are in sensible ranges."""
        config = _small_experiment_config(device)
        result = run_monte_carlo_evaluation(config)

        for rec in result.node_sku_records:
            assert 0.0 <= rec["fill_rate"] <= 1.0
            assert 0.0 <= rec["stockout_rate"] <= 1.0
            assert rec["cumulative_lost_sales"] >= 0.0
            assert rec["cumulative_demand"] >= 0.0


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


class TestEpisodeSeedProvenance:
    """Episode records store both master and per-episode seed labels.

    ``episode_seed`` is a metadata label, not an independent replay seed.
    The rollout generator is seeded from ``seeds[0]`` only; changing later
    seeds does not alter trajectories.
    """

    def test_episode_seed_differs_from_master(self):
        config = _small_experiment_config("cpu")
        result = run_monte_carlo_evaluation(config)

        # master_seed should be one of the configured seeds
        master_seeds = set(config.evaluation.seeds)
        episode_seeds_seen: set[float] = set()
        for rec in result.episode_records:
            assert rec["master_seed"] in {float(s) for s in master_seeds}
            episode_seeds_seen.add(rec["episode_seed"])

        # episode_seed values should have more diversity than master seeds
        assert len(episode_seeds_seen) > len(master_seeds), (
            "episode_seed should have more distinct values than master_seed"
        )

    def test_shared_gen_only_first_seed_drives_randomness(self):
        """Without per_env_seeding, changing seeds after index 0 has no effect."""
        from inventory_lab.graph.compiler import compile_graph
        from inventory_lab.sim.costs import CostModule
        from inventory_lab.sim.demand import DemandSampler
        from inventory_lab.sim.lead_time import LeadTimeModule
        from inventory_lab.sim.rollout import run_rollout
        from inventory_lab.sim.state import build_initial_inventory_fn

        config = _small_experiment_config("cpu")
        graph = compile_graph(config.network, device="cpu")
        cost_module = CostModule(config.cost, graph, device="cpu")
        demand_sampler = DemandSampler(config.demand, graph, device="cpu")
        lead_time_module = LeadTimeModule(config.lead_time, graph, device="cpu")
        initial_inv_fn = build_initial_inventory_fn(
            config.simulator, graph, "cpu", policy_config=config.policy,
        )

        from inventory_lab.policies.ss_policy import SSPolicy
        policy = SSPolicy(config.policy, graph)

        seeds_a = [42, 100, 200, 300]
        seeds_b = [42, 999, 888, 777]  # same first seed, different rest

        result_a = run_rollout(
            num_envs=4, episode_horizon=10, device="cpu",
            graph=graph, policy=policy, cost_module=cost_module,
            demand_sampler=demand_sampler, lead_time_module=lead_time_module,
            num_episodes=4, seeds=seeds_a,
            initial_inventory_fn=initial_inv_fn,
            per_env_seeding=False,
        )
        result_b = run_rollout(
            num_envs=4, episode_horizon=10, device="cpu",
            graph=graph, policy=policy, cost_module=cost_module,
            demand_sampler=demand_sampler, lead_time_module=lead_time_module,
            num_episodes=4, seeds=seeds_b,
            initial_inventory_fn=initial_inv_fn,
            per_env_seeding=False,
        )

        for kpi_a, kpi_b in zip(result_a.episode_kpis, result_b.episode_kpis, strict=True):
            assert kpi_a["total_cost"].item() == pytest.approx(
                kpi_b["total_cost"].item(), rel=1e-5,
            ), "Shared-gen mode: changing seeds after index 0 should not alter trajectories"

    def test_per_env_seeding_gives_per_episode_reproducibility(self):
        """With per_env_seeding, each episode's seed independently drives its draws.

        Same seed in a different batch slot must produce the same episode KPIs.
        """
        from inventory_lab.graph.compiler import compile_graph
        from inventory_lab.sim.costs import CostModule
        from inventory_lab.sim.demand import DemandSampler
        from inventory_lab.sim.lead_time import LeadTimeModule
        from inventory_lab.sim.rollout import run_rollout
        from inventory_lab.sim.state import build_initial_inventory_fn

        config = _small_experiment_config("cpu")
        graph = compile_graph(config.network, device="cpu")
        cost_module = CostModule(config.cost, graph, device="cpu")
        demand_sampler = DemandSampler(config.demand, graph, device="cpu")
        lead_time_module = LeadTimeModule(config.lead_time, graph, device="cpu")
        initial_inv_fn = build_initial_inventory_fn(
            config.simulator, graph, "cpu", policy_config=config.policy,
        )

        from inventory_lab.policies.ss_policy import SSPolicy
        policy = SSPolicy(config.policy, graph)

        target_seed = 42

        # Run 1: target seed in env slot 0 (batch size 1)
        result_solo = run_rollout(
            num_envs=1, episode_horizon=10, device="cpu",
            graph=graph, policy=policy, cost_module=cost_module,
            demand_sampler=demand_sampler, lead_time_module=lead_time_module,
            num_episodes=1, seeds=[target_seed],
            initial_inventory_fn=initial_inv_fn,
            per_env_seeding=True,
        )

        # Run 2: target seed in env slot 0 alongside other seeds (batch size 4)
        result_batch = run_rollout(
            num_envs=4, episode_horizon=10, device="cpu",
            graph=graph, policy=policy, cost_module=cost_module,
            demand_sampler=demand_sampler, lead_time_module=lead_time_module,
            num_episodes=4, seeds=[target_seed, 100, 200, 300],
            initial_inventory_fn=initial_inv_fn,
            per_env_seeding=True,
        )

        # Episode 0 in both runs should produce identical KPIs
        cost_solo = result_solo.episode_kpis[0]["total_cost"].item()
        cost_batch = result_batch.episode_kpis[0]["total_cost"].item()
        assert cost_solo == pytest.approx(cost_batch, rel=1e-5), (
            f"Per-env seeding: same seed should produce same episode "
            f"regardless of batch size ({cost_solo} vs {cost_batch})"
        )

    def test_per_env_seeding_different_seeds_differ(self):
        """With per_env_seeding, different seeds produce different episodes."""
        from inventory_lab.graph.compiler import compile_graph
        from inventory_lab.sim.costs import CostModule
        from inventory_lab.sim.demand import DemandSampler
        from inventory_lab.sim.lead_time import LeadTimeModule
        from inventory_lab.sim.rollout import run_rollout
        from inventory_lab.sim.state import build_initial_inventory_fn

        config = _small_experiment_config("cpu")
        graph = compile_graph(config.network, device="cpu")
        cost_module = CostModule(config.cost, graph, device="cpu")
        demand_sampler = DemandSampler(config.demand, graph, device="cpu")
        lead_time_module = LeadTimeModule(config.lead_time, graph, device="cpu")
        initial_inv_fn = build_initial_inventory_fn(
            config.simulator, graph, "cpu", policy_config=config.policy,
        )

        from inventory_lab.policies.ss_policy import SSPolicy
        policy = SSPolicy(config.policy, graph)

        result = run_rollout(
            num_envs=4, episode_horizon=10, device="cpu",
            graph=graph, policy=policy, cost_module=cost_module,
            demand_sampler=demand_sampler, lead_time_module=lead_time_module,
            num_episodes=4, seeds=[42, 100, 200, 300],
            initial_inventory_fn=initial_inv_fn,
            per_env_seeding=True,
        )

        costs = [kpi["total_cost"].item() for kpi in result.episode_kpis]
        # With 4 different seeds, at least 2 episodes should differ
        assert len(set(round(c, 2) for c in costs)) >= 2, (
            "Different per-env seeds should produce at least some variation"
        )


class TestReproducibility:
    """Same seeds produce same results."""

    @pytest.fixture(params=_available_devices(), ids=lambda d: d.replace(":", ""))
    def device(self, request):
        return request.param

    def test_same_seeds_same_results(self, device):
        config = _small_experiment_config(device)

        result1 = run_monte_carlo_evaluation(config)
        result2 = run_monte_carlo_evaluation(config)

        for r1, r2 in zip(result1.episode_records, result2.episode_records, strict=True):
            assert r1["total_cost"] == pytest.approx(r2["total_cost"], rel=1e-5)
            assert r1["fill_rate"] == pytest.approx(r2["fill_rate"], rel=1e-5)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Test save_results produces expected artifacts."""

    def test_save_results_creates_files(self, tmp_path):
        config = _small_experiment_config("cpu")
        result = run_monte_carlo_evaluation(config)

        run_dir = save_results(result, output_dir=tmp_path)

        assert run_dir is not None
        assert run_dir.exists()
        assert (run_dir / "summary.json").exists()
        assert (run_dir / "episodes.parquet").exists()
        assert (run_dir / "node_sku_kpis.parquet").exists()

    def test_summary_json_structure(self, tmp_path):
        config = _small_experiment_config("cpu")
        result = run_monte_carlo_evaluation(config)

        run_dir = save_results(result, output_dir=tmp_path)
        with open(run_dir / "summary.json") as f:
            data = json.load(f)

        assert "experiment_name" in data
        assert "num_episodes" in data
        assert "metrics" in data
        assert data["num_episodes"] == 16

    def test_episodes_parquet_shape(self, tmp_path):
        import pandas as pd

        config = _small_experiment_config("cpu")
        result = run_monte_carlo_evaluation(config)

        run_dir = save_results(result, output_dir=tmp_path)
        df = pd.read_parquet(run_dir / "episodes.parquet")

        assert len(df) == 16
        assert "total_cost" in df.columns
        assert "fill_rate" in df.columns
        assert "episode_id" in df.columns
        assert "seed" in df.columns
        assert "master_seed" in df.columns
        assert "episode_seed" in df.columns

    def test_node_sku_parquet_has_data(self, tmp_path):
        import pandas as pd

        config = _small_experiment_config("cpu")
        result = run_monte_carlo_evaluation(config)

        run_dir = save_results(result, output_dir=tmp_path)
        df = pd.read_parquet(run_dir / "node_sku_kpis.parquet")

        assert len(df) > 0
        assert "node" in df.columns
        assert "sku_idx" in df.columns
        assert "fill_rate" in df.columns
        assert "stockout_rate" in df.columns
        assert "cumulative_lost_sales" in df.columns
        assert "cumulative_demand" in df.columns

    def test_save_results_skips_when_no_output_dir(self):
        config = _small_experiment_config("cpu")
        result = run_monte_carlo_evaluation(config)
        run_dir = save_results(result, output_dir=None)
        assert run_dir is None


# ---------------------------------------------------------------------------
# Reporting (smoke)
# ---------------------------------------------------------------------------


class TestReporting:
    """Smoke test for Rich table printing."""

    def test_print_summary_table_no_crash(self, capsys):
        config = _small_experiment_config("cpu")
        result = run_monte_carlo_evaluation(config)
        # Should not raise
        print_summary_table(result)


# ---------------------------------------------------------------------------
# Full experiment config integration
# ---------------------------------------------------------------------------


class TestFullExperimentConfig:
    """Test with the actual baseline_experiment.yaml config."""

    @pytest.mark.smoke
    def test_load_experiment_config(self):
        """baseline_experiment.yaml loads successfully."""
        config = _load_experiment_config()
        assert config.metadata.name == "baseline_structure_single_gpu"
        assert config.evaluation.num_episodes > 0
        assert len(config.evaluation.seeds) > 0


# ---------------------------------------------------------------------------
# Eligibility enforcement
# ---------------------------------------------------------------------------


class TestEligibilityEnforcement:
    """Verify that node-SKU KPI records contain only serviceable SKUs
    and that eligibility metadata is serialized in summary.json."""

    def test_node_sku_records_only_serviceable(self):
        """node_sku_records should not contain ineligible (node, SKU) pairs."""
        from inventory_lab.graph.compiler import compile_graph

        config = _small_experiment_config("cpu")
        graph = compile_graph(config.network, device="cpu")
        result = run_monte_carlo_evaluation(config)

        serviceable = graph.serviceable_skus_by_node()
        for rec in result.node_sku_records:
            node_name = rec["node"]
            sku_id = rec.get("sku_id")
            if sku_id is not None:
                assert sku_id in serviceable.get(node_name, set()), (
                    f"Record for {node_name} contains ineligible sku_id {sku_id}"
                )

    def test_summary_includes_eligibility_metadata(self, tmp_path):
        """summary.json should contain sku_ids_by_idx and
        serviceable_sku_ids_by_node."""
        config = _small_experiment_config("cpu")
        result = run_monte_carlo_evaluation(config)
        run_dir = save_results(result, output_dir=tmp_path)

        with open(run_dir / "summary.json") as f:
            data = json.load(f)

        assert "sku_ids_by_idx" in data
        assert len(data["sku_ids_by_idx"]) > 0
        assert "serviceable_sku_ids_by_node" in data
        assert isinstance(data["serviceable_sku_ids_by_node"], dict)

        assert "retailer_0" in data["serviceable_sku_ids_by_node"]

        assert "retailer_node_indices" in data
        assert isinstance(data["retailer_node_indices"], list)
        assert len(data["retailer_node_indices"]) == 2
        r0_skus = data["serviceable_sku_ids_by_node"]["retailer_0"]
        assert 1004 not in r0_skus

    def test_node_sku_parquet_has_sku_id_column(self, tmp_path):
        """node_sku_kpis.parquet should include a sku_id column."""
        import pandas as pd

        config = _small_experiment_config("cpu")
        result = run_monte_carlo_evaluation(config)
        run_dir = save_results(result, output_dir=tmp_path)

        df = pd.read_parquet(run_dir / "node_sku_kpis.parquet")
        assert "sku_id" in df.columns


# ---------------------------------------------------------------------------
# Code review fixes
# ---------------------------------------------------------------------------


class TestCudaFailFast:
    """CUDA-requested config must raise when CUDA is unavailable."""

    def test_cuda_device_raises_without_cuda(self, monkeypatch):
        """Evaluation raises RuntimeError (not silent fallback) when CUDA missing."""
        import torch as _torch

        monkeypatch.setattr(_torch.cuda, "is_available", lambda: False)

        config = _small_experiment_config("cuda:0")
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            run_monte_carlo_evaluation(config)


class TestDefaultAggregationSummary:
    """Summary stats are non-empty even without explicit aggregation config."""

    def test_summary_stats_populated_with_default_aggregation(self):
        records = [
            {"total_cost": float(i), "fill_rate": 0.8 + 0.01 * i}
            for i in range(20)
        ]
        eval_cfg = EvaluationConfig(
            name="test",
            num_episodes=20,
            seed_mode="explicit_list",
            seeds=[0],
            metrics=["total_cost", "fill_rate"],
            # No explicit aggregation — defaults apply
        )
        summary = _aggregate_summary(records, eval_cfg)

        assert "total_cost" in summary
        assert "mean" in summary["total_cost"]
        assert "std" in summary["total_cost"]
        assert "fill_rate" in summary
        assert "mean" in summary["fill_rate"]
