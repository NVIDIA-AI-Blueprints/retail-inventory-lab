"""Tests for Monte Carlo evaluation and reporting.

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
from inventory_lab.config.evaluation import (
    AggregationConfig,
    EvaluationConfig,
    EvaluationProtocol,
)
from inventory_lab.config.experiment import ExperimentConfig, load_experiment
from inventory_lab.config.runtime import RuntimeConfig, resolve_launcher_runtime
from inventory_lab.config.scenario import load_scenario_components
from inventory_lab.config.simulator import SimulatorConfig
from inventory_lab.distributed import DistInfo
from inventory_lab.envs import load_experiment_components
from inventory_lab.evaluation.manifest import build_scenario_manifest
from inventory_lab.evaluation.monte_carlo import (
    EpisodeSpec,
    MonteCarloResult,
    _aggregate_summary,
    _build_episode_plan,
    _kpi_dict_to_flat_record,
    _merge_distributed_record_payloads,
    _shard_episode_plan,
    _singleton_episode_plan,
    run_monte_carlo_evaluation,
    run_scenario_evaluation,
)
from inventory_lab.evaluation.reporting import print_summary_table, save_results
from inventory_lab.evaluation.runner import PolicyEvaluationConfig, run_policy_evaluation
from inventory_lab.sim.randomness import derive_named_stream_seed

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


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
    config = config.model_copy(update={"simulator": SimulatorConfig(**sim_dict)})

    # Override evaluation settings for fast testing
    eval_dict = config.evaluation.model_dump()
    eval_dict["num_episodes"] = 16
    eval_dict["seeds"] = [0, 1]
    config = config.model_copy(update={"evaluation": EvaluationConfig(**eval_dict)})

    return config


def _run_ss_monte_carlo(config: ExperimentConfig, **kwargs):
    """Run Monte Carlo with the configured dynamic policy."""
    from inventory_lab.policies import build_policy

    components = load_experiment_components(config, device=config.simulator.device)
    policy = build_policy(components.experiment.policy, components.graph)
    return run_monte_carlo_evaluation(
        components.experiment,
        policy=policy,
        graph=components.graph,
        device=components.device,
        **kwargs,
    )


def test_direct_scenario_evaluation_has_no_training_or_agent_dependency(
    tmp_path: Path,
) -> None:
    from inventory_lab.config.policy import DynamicSSPolicyConfig
    from inventory_lab.policies import build_policy

    components = load_scenario_components("baseline", device="cpu")
    runtime = RuntimeConfig(device="cpu", num_envs=2)
    protocol = EvaluationProtocol(
        num_episodes=3,
        episode_seeds=[101, 202, 303],
        metrics=["total_cost", "fill_rate"],
    )
    policy = build_policy(
        DynamicSSPolicyConfig(kind="dynamic_ss_policy"), components.graph
    )

    result = run_scenario_evaluation(
        scenario_components=components,
        policy=policy,
        runtime=runtime,
        evaluation_protocol=protocol,
        horizon=3,
        retain_rollout_results=False,
    )

    assert result.config is None
    assert len(result.episode_records) == 3
    assert result.metadata["global_num_envs"] == 2
    assert result.metadata["num_episodes"] == 3
    assert result.metadata["num_envs_per_rollout"] == 1
    assert result.metadata["rollout_batch_sizes"] == [1, 1, 1]
    assert [int(record["master_seed"]) for record in result.episode_records] == [
        101,
        202,
        303,
    ]
    manifest = build_scenario_manifest(
        scenario=components.scenario,
        runtime=runtime,
        evaluation_protocol=protocol,
        base_seed=7,
        horizon=3,
    )
    output = save_results(result, output_dir=tmp_path, manifest=manifest)
    assert output is not None
    assert (output / "summary.json").is_file()
    assert (output / "manifest.json").is_file()


def test_scenario_evaluation_rejects_incoherent_dist_info_before_rollout() -> None:
    components = load_scenario_components("baseline", device="cpu")
    runtime = RuntimeConfig(device="cpu", num_envs=1)
    resolved = resolve_launcher_runtime(runtime, launcher_environment={})
    protocol = EvaluationProtocol(
        num_episodes=1,
        episode_seeds=[101],
        metrics=["total_cost"],
    )

    with pytest.raises(ValueError, match="dist_info does not match"):
        run_scenario_evaluation(
            scenario_components=components,
            policy=lambda _state: None,
            runtime=runtime,
            resolved_runtime=resolved,
            evaluation_protocol=protocol,
            horizon=1,
            dist_info=DistInfo(rank=1),
        )


def test_scenario_evaluation_rejects_partial_zero_warmup_before_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inventory_lab.evaluation import monte_carlo

    components = load_scenario_components("baseline", device="cpu")
    runtime = RuntimeConfig(device="cpu", num_envs=1)
    protocol = EvaluationProtocol(
        num_episodes=1,
        episode_seeds=[101],
        warmup_steps=0,
        measurement_steps=1,
        metrics=["total_cost"],
    )
    monkeypatch.setattr(
        monte_carlo,
        "run_rollout",
        lambda **_kwargs: pytest.fail("run_rollout must not be reached"),
    )

    with pytest.raises(ValueError, match="must equal horizon"):
        run_scenario_evaluation(
            scenario_components=components,
            policy=lambda _state: None,
            runtime=runtime,
            evaluation_protocol=protocol,
            horizon=2,
        )


def test_scenario_evaluation_rejects_undersized_nonzero_window_before_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inventory_lab.evaluation import monte_carlo

    components = load_scenario_components("baseline", device="cpu")
    runtime = RuntimeConfig(device="cpu", num_envs=1)
    protocol = EvaluationProtocol(
        num_episodes=1,
        episode_seeds=[101],
        warmup_steps=2,
        measurement_steps=3,
        metrics=["total_cost"],
    )
    monkeypatch.setattr(
        monte_carlo,
        "run_rollout",
        lambda **_kwargs: pytest.fail("run_rollout must not be reached"),
    )

    with pytest.raises(ValueError, match="must equal horizon"):
        run_scenario_evaluation(
            scenario_components=components,
            policy=lambda _state: None,
            runtime=runtime,
            evaluation_protocol=protocol,
            horizon=10,
        )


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
        }
        rec = _kpi_dict_to_flat_record(kpis, episode_id=0, master_seed=42)
        assert rec["episode_id"] == 0.0
        assert rec["seed"] == 42.0
        assert rec["master_seed"] == 42.0
        assert rec["total_cost"] == pytest.approx(100.0)
        assert rec["fill_rate"] == pytest.approx(0.85)
        assert "working_capital_proxy" not in rec
        assert len(rec) == 13  # 10 KPI fields + episode_id + seed + master_seed


class TestAggregation:
    """Test _aggregate_summary."""

    def test_computes_mean_std_quantiles(self):
        records = [{"total_cost": float(i), "fill_rate": 0.8 + 0.01 * i} for i in range(100)]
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


class TestDistributedEpisodePlanning:
    """Test distributed Monte Carlo evaluation helpers."""

    def test_episode_plan_preserves_global_ids_and_master_seed_blocks(self) -> None:
        plan = _build_episode_plan(seeds=[10, 20], num_episodes=5)

        assert [spec.episode_id for spec in plan] == [0, 1, 2, 3, 4]
        assert [spec.master_seed for spec in plan] == [10, 10, 10, 20, 20]
        assert all(spec.rollout_seed >= 0 for spec in plan)

    def test_episode_plan_round_robin_shards_cover_all_episodes_once(self) -> None:
        plan = _build_episode_plan(seeds=[0], num_episodes=10)

        shards = [_shard_episode_plan(plan, rank=rank, world_size=3) for rank in range(3)]
        shard_ids = [[spec.episode_id for spec in shard] for shard in shards]

        assert shard_ids == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]
        merged_ids = sorted(spec.episode_id for shard in shards for spec in shard)
        assert merged_ids == list(range(10))

    def test_merge_distributed_record_payloads_sorts_and_trims(self) -> None:
        payloads = [
            {
                "rank": 0,
                "episode_records": [{"episode_id": 2.0}, {"episode_id": 0.0}],
                "node_sku_records": [{"episode_id": 2}, {"episode_id": 0}],
                "wall_clock_seconds": 1.0,
            },
            {
                "rank": 1,
                "episode_records": [{"episode_id": 3.0}, {"episode_id": 1.0}],
                "node_sku_records": [{"episode_id": 3}, {"episode_id": 1}],
                "wall_clock_seconds": 2.5,
            },
        ]

        episodes, node_sku, wall = _merge_distributed_record_payloads(
            payloads,
            num_episodes=3,
        )

        assert [int(r["episode_id"]) for r in episodes] == [0, 1, 2]
        assert [int(r["episode_id"]) for r in node_sku] == [0, 1, 2, 3]
        assert wall == 2.5

    def test_explicit_episode_plan_uses_one_seed_per_rollout(self) -> None:
        plan = [
            EpisodeSpec(episode_id=index, master_seed=seed, rollout_seed=seed)
            for index, seed in enumerate([10, 20, 30, 40, 50])
        ]

        batches = _singleton_episode_plan(plan)

        assert [len(specs) for _, specs in batches] == [1, 1, 1, 1, 1]
        assert [
            spec.rollout_seed for _, specs in batches for spec in specs
        ] == [10, 20, 30, 40, 50]

    @pytest.mark.parametrize("world_size", [1, 2, 3])
    def test_explicit_seed_assignment_is_exact_across_world_sizes(
        self, world_size: int
    ) -> None:
        seeds = [10, 20, 30, 40, 50, 60]
        plan = [
            EpisodeSpec(episode_id=index, master_seed=seed, rollout_seed=seed)
            for index, seed in enumerate(seeds)
        ]

        assigned = [
            spec
            for rank in range(world_size)
            for _, batch in _singleton_episode_plan(
                _shard_episode_plan(plan, rank=rank, world_size=world_size)
            )
            for spec in batch
        ]

        assert sorted(spec.episode_id for spec in assigned) == list(range(len(seeds)))
        assert sorted(spec.master_seed for spec in assigned) == seeds
        assert all(spec.master_seed == spec.rollout_seed for spec in assigned)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestMonteCarloIntegration:
    """Full Monte Carlo evaluation on small scenario."""

    @pytest.fixture(
        params=_available_devices(),
        ids=lambda d: d.replace(":", ""),
        scope="class",
    )
    def device(self, request):
        return request.param

    @pytest.fixture(scope="class")
    def config(self, device):
        return _small_experiment_config(device)

    @pytest.fixture(scope="class")
    def result(self, config):
        return _run_ss_monte_carlo(config)

    def test_runs_and_returns_result(self, result):
        """Monte Carlo evaluation completes and returns MonteCarloResult."""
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
            _run_ss_monte_carlo(bad_config)

    def test_kpi_values_sensible(self, result):
        """KPIs are in sensible ranges."""
        for rec in result.episode_records:
            # Fill rate in [0, 1]
            assert 0.0 <= rec["fill_rate"] <= 1.0, f"fill_rate={rec['fill_rate']}"
            # Service level in [0, 1]
            assert 0.0 <= rec["service_level"] <= 1.0
            # Total cost is positive (costs should be non-negative)
            assert rec["total_cost"] >= 0.0
            # Inventory turns non-negative
            assert rec["inventory_turns"] >= 0.0

    def test_summary_has_requested_metrics(self, config, result):
        """Summary contains entries for all requested metrics."""
        for metric in config.evaluation.metrics:
            assert metric in result.summary, f"Missing metric: {metric}"

    def test_node_sku_records_populated(self, result):
        """Node-SKU records are non-empty and contain all required fields."""
        assert len(result.node_sku_records) > 0
        rec = result.node_sku_records[0]
        assert "episode_id" in rec
        assert "node" in rec
        assert "sku_idx" in rec
        assert "fill_rate" in rec
        assert "stockout_rate" in rec
        assert "cumulative_lost_sales" in rec
        assert "cumulative_demand" in rec

    def test_detail_payloads_can_be_suppressed_for_summary_consumers(self):
        """Summary-only callers can avoid retaining rollout and node/SKU payloads."""
        config = _small_experiment_config("cpu")

        result = _run_ss_monte_carlo(
            config,
            retain_rollout_results=False,
            include_node_sku_records=False,
        )

        assert len(result.episode_records) == 16
        assert result.summary["total_cost"]["mean"] >= 0.0
        assert result.node_sku_records == []
        assert result.rollout_results == []

    def test_metadata_uses_precompiled_graph_device_when_device_omitted(self):
        """Evaluation metadata records the device actually used for execution."""
        from inventory_lab.graph.compiler import compile_graph
        from inventory_lab.policies import build_policy

        config = _small_experiment_config("cpu")
        eval_dict = config.evaluation.model_dump()
        eval_dict["num_episodes"] = 1
        eval_dict["seeds"] = [0]
        config = config.model_copy(update={"evaluation": EvaluationConfig(**eval_dict)})
        graph = compile_graph(config.network, device="cpu")

        result = run_monte_carlo_evaluation(
            config,
            policy=build_policy(config.policy, graph),
            graph=graph,
            retain_rollout_results=False,
            include_node_sku_records=False,
        )

        assert result.metadata["device"] == "cpu"

    def test_internal_graph_path_uses_public_component_loader(self, monkeypatch):
        """Internal graph compilation consumes the authoritative public assembly."""
        from inventory_lab.evaluation import monte_carlo
        from inventory_lab.policies import build_policy

        config = _small_experiment_config("cpu")
        eval_dict = config.evaluation.model_dump()
        eval_dict["num_episodes"] = 1
        eval_dict["seeds"] = [0]
        config = config.model_copy(update={"evaluation": EvaluationConfig(**eval_dict)})
        policy_components = load_experiment_components(config, device="cpu")
        policy = build_policy(
            policy_components.experiment.policy,
            policy_components.graph,
        )

        loaded_components = []
        real_loader = monte_carlo.load_experiment_components

        def recording_loader(experiment, *, device=None):
            components = real_loader(experiment, device=device)
            loaded_components.append(components)
            return components

        monkeypatch.setattr(
            monte_carlo,
            "load_experiment_components",
            recording_loader,
        )

        result = monte_carlo.run_monte_carlo_evaluation(
            config,
            policy=policy,
            device="cpu",
            retain_rollout_results=False,
            include_node_sku_records=False,
        )

        assert len(loaded_components) == 1
        assert result.config is loaded_components[0].experiment
        assert result.metadata["device"] == loaded_components[0].device
        assert result.metadata["node_labels_by_idx"] == [
            loaded_components[0].graph.node_idx_to_name[i] for i in range(loaded_components[0].graph.num_nodes)
        ]

    def test_policy_evaluation_runner_builds_env_and_policy(self):
        """The shared script runner evaluates a policy factory against a vec env."""
        from inventory_lab.policies import build_policy

        config = _small_experiment_config("cpu")
        seen_num_envs = None

        def policy_factory(env, checkpoint):
            nonlocal seen_num_envs
            assert checkpoint is None
            seen_num_envs = env.num_envs
            return build_policy(env.experiment.policy, env.graph)

        result = run_policy_evaluation(
            PolicyEvaluationConfig(
                experiment=config,
                device="cpu",
                num_envs=4,
            ),
            policy_factory=policy_factory,
            include_node_sku_records=False,
            policy_metadata={"policy_family": "ss-test"},
        )

        assert seen_num_envs == 4
        assert len(result.episode_records) == 16
        assert result.node_sku_records == []
        assert result.rollout_results == []
        assert result.metadata["policy_evaluation"]["policy_family"] == "ss-test"
        assert result.metadata["policy_evaluation"]["global_num_envs"] == 4

    def test_node_sku_records_values_sensible(self, result):
        """Node-SKU KPI values are in sensible ranges."""
        for rec in result.node_sku_records:
            assert 0.0 <= rec["fill_rate"] <= 1.0
            assert 0.0 <= rec["stockout_rate"] <= 1.0
            assert rec["cumulative_lost_sales"] >= 0.0
            assert rec["cumulative_demand"] >= 0.0


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


class TestSeedProvenance:
    """Episode records carry evaluator-owned seed provenance."""

    def test_episode_plan_seeds_propagated_to_policy_only_records(self):
        config = _small_experiment_config("cpu")
        result = _run_ss_monte_carlo(config)

        episode_plan = _build_episode_plan(
            config.evaluation.seeds,
            config.evaluation.num_episodes,
        )
        assert len(result.episode_records) == len(episode_plan)
        for rec, spec in zip(result.episode_records, episode_plan, strict=True):
            assert rec["episode_id"] == float(spec.episode_id)
            assert rec["master_seed"] == float(spec.master_seed)
            assert rec["seed"] == rec["master_seed"]
            assert rec["rollout_seed"] == float(spec.rollout_seed)
            assert isinstance(rec["demand_seed"], int)
            assert isinstance(rec["actual_lead_time_seed"], int)

    def test_explicit_seed_trajectory_and_streams_are_batch_and_shard_invariant(self):
        from inventory_lab.config.policy import DynamicSSPolicyConfig
        from inventory_lab.policies import build_policy

        components = load_scenario_components("baseline", device="cpu")
        policy = build_policy(
            DynamicSSPolicyConfig(kind="dynamic_ss_policy"), components.graph
        )
        seeds = [101, 202, 303, 404, 505, 606]
        plan = [
            EpisodeSpec(episode_id=index, master_seed=seed, rollout_seed=seed)
            for index, seed in enumerate(seeds)
        ]

        def evaluate_shards(world_size: int, num_envs: int):
            by_seed = {}
            for rank in range(world_size):
                shard = _shard_episode_plan(plan, rank=rank, world_size=world_size)
                shard_seeds = [spec.rollout_seed for spec in shard]
                protocol = EvaluationProtocol(
                    num_episodes=len(shard_seeds),
                    episode_seeds=shard_seeds,
                    metrics=["total_cost", "fill_rate"],
                )
                result = run_scenario_evaluation(
                    scenario_components=components,
                    policy=policy,
                    runtime=RuntimeConfig(device="cpu", num_envs=num_envs),
                    evaluation_protocol=protocol,
                    horizon=4,
                    store_trajectories=True,
                    include_node_sku_records=False,
                )
                assert result.metadata["rollout_batch_sizes"] == [1] * len(shard)
                for record, rollout_result in zip(
                    result.episode_records, result.rollout_results, strict=True
                ):
                    rollout_seed = int(record["rollout_seed"])
                    assert record["rollout_batch_size"] == 1
                    assert record["batch_row"] == 0
                    assert record["batch_cycle"] == 0
                    assert record["demand_seed"] == derive_named_stream_seed(
                        rollout_seed, "demand"
                    )
                    assert record["actual_lead_time_seed"] == derive_named_stream_seed(
                        rollout_seed, "actual_lead_time"
                    )
                    assert rollout_result.trajectories is not None
                    by_seed[rollout_seed] = (record, rollout_result.trajectories)
            return by_seed

        expected = evaluate_shards(world_size=1, num_envs=1)
        for world_size in (1, 2, 3):
            actual = evaluate_shards(world_size=world_size, num_envs=4)
            assert actual.keys() == expected.keys()
            for seed in seeds:
                expected_record, expected_trajectory = expected[seed]
                actual_record, actual_trajectory = actual[seed]
                assert actual_record["total_cost"] == pytest.approx(
                    expected_record["total_cost"]
                )
                assert actual_record["fill_rate"] == pytest.approx(
                    expected_record["fill_rate"]
                )
                assert actual_record["demand_seed"] == expected_record["demand_seed"]
                assert (
                    actual_record["actual_lead_time_seed"]
                    == expected_record["actual_lead_time_seed"]
                )
                assert actual_trajectory.keys() == expected_trajectory.keys()
                for name, expected_tensor in expected_trajectory.items():
                    assert torch.equal(actual_trajectory[name], expected_tensor), (
                        f"trajectory {name} drifted for rollout seed {seed} "
                        f"at world_size={world_size}"
                    )

    def test_shared_gen_only_first_seed_drives_randomness(self):
        """Changing seeds after index 0 has no effect on shared-gen rollouts."""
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
            config.simulator,
            graph,
            "cpu",
        )

        from inventory_lab.policies import build_policy

        policy = build_policy(config.policy, graph)

        seeds_a = [42, 100, 200, 300]
        seeds_b = [42, 999, 888, 777]  # same first seed, different rest

        result_a = run_rollout(
            num_envs=4,
            episode_horizon=10,
            device="cpu",
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=seeds_a,
            initial_inventory_fn=initial_inv_fn,
        )
        result_b = run_rollout(
            num_envs=4,
            episode_horizon=10,
            device="cpu",
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=seeds_b,
            initial_inventory_fn=initial_inv_fn,
        )

        for kpi_a, kpi_b in zip(result_a.episode_kpis, result_b.episode_kpis, strict=True):
            assert kpi_a["total_cost"].item() == pytest.approx(
                kpi_b["total_cost"].item(),
                rel=1e-5,
            ), "Shared-gen mode: changing seeds after index 0 should not alter trajectories"


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Test save_results produces expected artifacts."""

    def test_save_results_creates_files(self, tmp_path):
        config = _small_experiment_config("cpu")
        result = _run_ss_monte_carlo(config)

        run_dir = save_results(result, output_dir=tmp_path)

        assert run_dir is not None
        assert run_dir.exists()
        assert (run_dir / "summary.json").exists()
        assert (run_dir / "episodes.parquet").exists()
        assert (run_dir / "node_sku_kpis.parquet").exists()

    def test_summary_json_structure(self, tmp_path):
        config = _small_experiment_config("cpu")
        result = _run_ss_monte_carlo(config)

        run_dir = save_results(result, output_dir=tmp_path)
        with open(run_dir / "summary.json") as f:
            data = json.load(f)

        assert "experiment_name" in data
        assert "num_episodes" in data
        assert "metrics" in data
        assert "policy_evaluation" in data
        assert data["num_episodes"] == 16

    def test_episodes_parquet_shape(self, tmp_path):
        import pandas as pd

        config = _small_experiment_config("cpu")
        result = _run_ss_monte_carlo(config)

        run_dir = save_results(result, output_dir=tmp_path)
        df = pd.read_parquet(run_dir / "episodes.parquet")

        assert len(df) == 16
        assert "total_cost" in df.columns
        assert "fill_rate" in df.columns
        assert "episode_id" in df.columns
        assert "seed" in df.columns
        assert "master_seed" in df.columns
        assert "rollout_seed" in df.columns
        assert "episode_seed" not in df.columns
        episode_plan = _build_episode_plan(
            config.evaluation.seeds,
            config.evaluation.num_episodes,
        )
        assert df["rollout_seed"].tolist() == [float(spec.rollout_seed) for spec in episode_plan]

    def test_empty_episodes_parquet_has_stable_rollout_seed_column(self, tmp_path):
        import pandas as pd

        config = _small_experiment_config("cpu")
        result = MonteCarloResult(
            summary={},
            episode_records=[],
            node_sku_records=[],
            rollout_results=[],
            wall_clock_seconds=0.0,
            config=config,
        )

        run_dir = save_results(result, output_dir=tmp_path)
        df = pd.read_parquet(run_dir / "episodes.parquet")

        assert df.empty
        assert "rollout_seed" in df.columns

    def test_node_sku_parquet_has_data(self, tmp_path):
        import pandas as pd

        config = _small_experiment_config("cpu")
        result = _run_ss_monte_carlo(config)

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
        result = _run_ss_monte_carlo(config)
        run_dir = save_results(result, output_dir=None)
        assert run_dir is None


# ---------------------------------------------------------------------------
# Reporting (smoke)
# ---------------------------------------------------------------------------


class TestReporting:
    """Smoke test for Rich table printing."""

    def test_print_summary_table_no_crash(self, capsys):
        config = _small_experiment_config("cpu")
        result = _run_ss_monte_carlo(config)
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
        result = _run_ss_monte_carlo(config)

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
        result = _run_ss_monte_carlo(config)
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
        result = _run_ss_monte_carlo(config)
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
            _run_ss_monte_carlo(config)


class TestDefaultAggregationSummary:
    """Summary stats are non-empty even without explicit aggregation config."""

    def test_summary_stats_populated_with_default_aggregation(self):
        records = [{"total_cost": float(i), "fill_rate": 0.8 + 0.01 * i} for i in range(20)]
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
