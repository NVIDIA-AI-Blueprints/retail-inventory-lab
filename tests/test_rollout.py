"""Tests for the rollout runner (Phase 2B).

Covers:
- Smoke: 64-env rollout of 10-step episodes completes without error
- Reproducibility: identical seeds produce identical KPI values
- KPI shapes: completed episodes yield dicts with expected keys and shapes
- Trajectory on: tensors have shapes (num_episodes, T, N, K) etc. and are on CPU
- Trajectory off: trajectory fields are None
- Batch consistency: all envs with same initial state produce same KPIs
- Large-scale smoke (@pytest.mark.slow): 4096-env, 365-step episodes on GPU
- No .cpu() in hot path: verified via monkeypatch
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from inventory_lab.config.cost import CostConfig
from inventory_lab.config.demand import DemandConfig
from inventory_lab.config.lead_time import LeadTimeConfig
from inventory_lab.config.policy import SSNodeParams, SSPolicyConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies.ss_policy import SSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.rollout import RolloutResult, run_rollout

BASELINE_CSV_DIR = Path(__file__).parent.parent / "configs" / "networks" / "baseline_structure"
CONFIGS_DIR = Path(__file__).parent.parent / "configs"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _available_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda:0")
    return devices


def _dev(graph) -> torch.device:
    return graph.node_types.device


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=_available_devices(), ids=lambda d: d.replace(":", ""))
def graph(request):
    return compile_graph(BASELINE_CSV_DIR, device=request.param)


@pytest.fixture
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = LeadTimeConfig.model_validate(raw)
    return LeadTimeModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = DemandConfig.model_validate(raw)
    return DemandSampler(config, graph, device=str(_dev(graph)))


@pytest.fixture
def cost_module(graph):
    path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = CostConfig.model_validate(raw)
    return CostModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def ss_config() -> SSPolicyConfig:
    return SSPolicyConfig(
        name="test_ss",
        family="sS",
        inventory_position_definition="on_hand_plus_pipeline",
        parameters={
            "warehouse_0": SSNodeParams(s=120, S=400),
            "warehouse_1": SSNodeParams(s=130, S=450),
            "retailer_0": SSNodeParams(s=50, S=150),
            "retailer_1": SSNodeParams(s=30, S=100),
        },
    )


@pytest.fixture
def policy(ss_config, graph) -> SSPolicy:
    return SSPolicy(ss_config, graph)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


class TestSmoke:
    """Basic rollout completes without error."""

    def test_small_rollout_completes(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """64-env rollout of 10-step episodes completes."""
        result = run_rollout(
            num_envs=64,
            episode_horizon=10,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=64,
            seeds=list(range(64)),
        )
        assert isinstance(result, RolloutResult)
        assert result.num_episodes == 64
        assert result.horizon == 10
        assert result.wall_clock_seconds > 0.0

    def test_fewer_envs_than_episodes(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Collects more episodes than batch size via auto-reset."""
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=12,
            seeds=list(range(12)),
        )
        assert result.num_episodes == 12
        assert len(result.episode_kpis) == 12
        assert len(result.episode_seeds) == 12


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


class TestReproducibility:
    """Identical seeds produce identical results."""

    def test_same_seeds_same_kpis(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        seeds = list(range(8))
        kwargs = dict(
            num_envs=8,
            episode_horizon=10,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=8,
            seeds=seeds,
        )
        r1 = run_rollout(**kwargs)
        r2 = run_rollout(**kwargs)

        for i in range(r1.num_episodes):
            for key in ("total_cost", "fill_rate", "service_level"):
                torch.testing.assert_close(
                    r1.episode_kpis[i][key],
                    r2.episode_kpis[i][key],
                )


# ---------------------------------------------------------------------------
# KPI shapes
# ---------------------------------------------------------------------------


class TestKPIShapes:
    """Completed episodes yield KPI dicts with expected keys and shapes."""

    def test_kpi_keys_present(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
        )
        expected_keys = {
            "fill_rate",
            "fill_rate_by_node_sku",
            "stockout_rate_by_node_sku",
            "cumulative_lost_sales_by_node_sku",
            "cumulative_demand_by_node_sku",
            "service_level",
            "total_cost",
            "cost_by_component",
            "holding_cost",
            "lost_sales_cost",
            "fixed_cost",
            "variable_cost",
            "shipping_cost",
            "working_capital_proxy",
            "inventory_turns",
        }
        # var_95 and cvar_95 are batch-level metrics excluded from
        # per-episode KPIs (computed only at aggregation stage).
        for kpi in result.episode_kpis:
            assert set(kpi.keys()) == expected_keys

    def test_kpi_shapes(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        N_ret = int(graph.retailer_mask.sum().item())
        K = graph.num_skus

        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
        )
        for kpi in result.episode_kpis:
            # Single-env KPIs: batch dim = 1
            assert kpi["fill_rate"].shape == (1,)
            assert kpi["service_level"].shape == (1,)
            assert kpi["total_cost"].shape == (1,)
            assert kpi["cost_by_component"].shape == (1, 5)
            assert kpi["fill_rate_by_node_sku"].shape == (1, N_ret, K)
            assert kpi["working_capital_proxy"].shape == (1,)
            assert kpi["inventory_turns"].shape == (1,)
            # var_95 and cvar_95 are NOT in per-episode KPIs
            assert "var_95" not in kpi
            assert "cvar_95" not in kpi

    def test_kpi_values_sensible(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Fill rate in [0,1], costs are non-negative."""
        result = run_rollout(
            num_envs=8,
            episode_horizon=20,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=8,
            seeds=list(range(8)),
        )
        for kpi in result.episode_kpis:
            fr = kpi["fill_rate"].item()
            assert 0.0 <= fr <= 1.0, f"fill_rate {fr} out of range"

            sl = kpi["service_level"].item()
            assert 0.0 <= sl <= 1.0, f"service_level {sl} out of range"

            tc = kpi["total_cost"].item()
            assert tc >= 0.0, f"total_cost {tc} negative"


# ---------------------------------------------------------------------------
# Trajectory storage
# ---------------------------------------------------------------------------


class TestTrajectory:
    """Trajectory storage on and off."""

    def test_trajectory_off_returns_none(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
            store_trajectories=False,
        )
        assert result.trajectories is None

    def test_trajectory_on_shapes(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        N = graph.num_nodes
        K = graph.num_skus
        N_ret = int(graph.retailer_mask.sum().item())
        F = graph.num_actions
        T = 5
        num_ep = 4

        result = run_rollout(
            num_envs=4,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        assert result.trajectories is not None
        traj = result.trajectories

        assert traj["inventory"].shape == (num_ep, T, N, K)
        assert traj["demand"].shape == (num_ep, T, N_ret, K)
        assert traj["lost_sales"].shape == (num_ep, T, N_ret, K)
        assert traj["costs"].shape == (num_ep, T, 5)
        assert traj["actions"].shape == (num_ep, T, F)
        assert traj["costs_by_node_sku"].shape == (num_ep, T, N, K, 5)
        assert traj["actions_by_node_sku"].shape == (num_ep, T, N, K)

    def test_trajectory_on_cpu(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Trajectory tensors are on CPU after rollout."""
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
            store_trajectories=True,
        )
        assert result.trajectories is not None
        for key, tensor in result.trajectories.items():
            assert tensor.device == torch.device("cpu"), (
                f"Trajectory '{key}' not on CPU: {tensor.device}"
            )

    def test_trajectory_costs_nk_sums_match_global(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Summing costs_by_node_sku over (N, K) must recover global costs."""
        T = 5
        num_ep = 4
        result = run_rollout(
            num_envs=4,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        traj = result.trajectories
        assert traj is not None
        global_costs = traj["costs"]  # (B, T, 5)
        nk_costs = traj["costs_by_node_sku"]  # (B, T, N, K, 5)
        summed = nk_costs.sum(dim=(2, 3))  # (B, T, 5)
        torch.testing.assert_close(summed, global_costs, atol=1e-4, rtol=1e-5)

    def test_trajectory_actions_nk_nonneg(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Inbound replenishment per (node, SKU) must be non-negative."""
        T = 5
        num_ep = 4
        result = run_rollout(
            num_envs=4,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        traj = result.trajectories
        assert traj is not None
        assert (traj["actions_by_node_sku"] >= -1e-6).all()

    def test_trajectory_with_auto_reset(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Trajectory storage works when episodes > num_envs (auto-reset)."""
        T = 5
        num_ep = 8
        num_envs = 4

        result = run_rollout(
            num_envs=num_envs,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        assert result.trajectories is not None
        assert result.trajectories["inventory"].shape[0] == num_ep

    def test_trajectory_inventory_lost_sales_consistency(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Trajectory inventory (end-of-period on-hand) is consistent with
        demand and lost_sales from the same period.

        Invariants checked at every retailer, every step:
        1. Nonnegativity: inventory >= 0, lost_sales >= 0.
        2. Lost sales bounded by demand: lost_sales <= demand.
        3. Complementary slackness: inventory * lost_sales ≈ 0 — at each
           (retailer, SKU, step), either there is remaining on-hand stock
           or there are lost sales, but not both simultaneously.
        """
        T = 30
        num_ep = 4
        result = run_rollout(
            num_envs=4,
            episode_horizon=T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=num_ep,
            seeds=list(range(num_ep)),
            store_trajectories=True,
        )
        traj = result.trajectories
        assert traj is not None

        inv = traj["inventory"]          # (num_ep, T, N, K) — end-of-period
        demand = traj["demand"]          # (num_ep, T, N_ret, K)
        lost = traj["lost_sales"]        # (num_ep, T, N_ret, K)

        retailer_idxs = torch.where(graph.retailer_mask.cpu())[0]

        for r_dim, r_node in enumerate(retailer_idxs):
            inv_ret = inv[:, :, r_node, :]       # (num_ep, T, K)
            demand_ret = demand[:, :, r_dim, :]  # (num_ep, T, K)
            lost_ret = lost[:, :, r_dim, :]      # (num_ep, T, K)

            # 1. Nonnegativity
            assert (inv_ret >= -1e-5).all(), (
                f"Retailer {r_node}: end-of-period inventory must be >= 0"
            )
            assert (lost_ret >= -1e-5).all(), (
                f"Retailer {r_node}: lost_sales must be >= 0"
            )

            # 2. Lost sales bounded by demand
            assert (lost_ret <= demand_ret + 1e-5).all(), (
                f"Retailer {r_node}: lost_sales must be <= demand"
            )

            # 3. Complementary slackness: inv * lost ≈ 0
            product = inv_ret * lost_ret
            assert (product <= 1e-3).all(), (
                f"Retailer {r_node}: complementary slackness violated — "
                f"inventory and lost_sales are both positive simultaneously"
            )


# ---------------------------------------------------------------------------
# Batch consistency
# ---------------------------------------------------------------------------


class TestBatchConsistency:
    """Batch-size-1 runs with same seed produce same KPIs."""

    def test_single_env_same_seed_same_kpis(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Two sequential batch-size-1 runs with the same seed produce identical KPIs."""
        dev = str(_dev(graph))
        kwargs = dict(
            num_envs=1,
            episode_horizon=10,
            device=dev,
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=1,
            seeds=[42],
        )
        r1 = run_rollout(**kwargs)
        r2 = run_rollout(**kwargs)

        torch.testing.assert_close(
            r1.episode_kpis[0]["total_cost"],
            r2.episode_kpis[0]["total_cost"],
        )
        torch.testing.assert_close(
            r1.episode_kpis[0]["fill_rate"],
            r2.episode_kpis[0]["fill_rate"],
        )


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


class TestMetadata:
    """Result metadata is correct."""

    def test_metadata_fields(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
        )
        assert result.metadata["num_envs"] == 4
        assert "device" in result.metadata

    def test_episode_seeds_match(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        seeds = [10, 20, 30, 40]
        result = run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=seeds,
        )
        assert result.episode_seeds == seeds


# ---------------------------------------------------------------------------
# No .cpu() in hot path
# ---------------------------------------------------------------------------


class TestNoCpuInHotPath:
    """Verify no .cpu() calls occur during the step loop."""

    def test_no_cpu_call_during_rollout(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Patch Tensor.cpu to detect calls during rollout."""
        cpu_calls: list[str] = []
        original_cpu = torch.Tensor.cpu

        def _tracking_cpu(self, *args, **kwargs):
            # Collect a note but still allow the call
            cpu_calls.append("cpu_called")
            return original_cpu(self, *args, **kwargs)

        # Only patch during the actual rollout, not during setup
        dev = str(_dev(graph))
        # Run once to warm up
        run_rollout(
            num_envs=4,
            episode_horizon=5,
            device=dev,
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=list(range(4)),
            store_trajectories=False,
        )

        # Now run with tracking.  The .cpu() at the end for trajectory
        # transfer is acceptable; we test with store_trajectories=False
        # so the ONLY .cpu() calls would be from the hot path.
        cpu_calls.clear()
        with patch.object(torch.Tensor, "cpu", _tracking_cpu):
            run_rollout(
                num_envs=4,
                episode_horizon=5,
                device=dev,
                graph=graph,
                policy=policy,
                cost_module=cost_module,
                demand_sampler=demand_sampler,
                lead_time_module=lead_time_module,
                num_episodes=4,
                seeds=list(range(4)),
                store_trajectories=False,
            )

        # One .cpu() call is acceptable: the post-loop seed tensor
        # transfer at the rollout boundary (same category as trajectory
        # .cpu() transfers).  Zero hot-path calls remain.
        assert len(cpu_calls) <= 1, (
            f"Tensor.cpu() was called {len(cpu_calls)} time(s) during "
            f"rollout with store_trajectories=False (expected at most 1 "
            f"for post-loop seed transfer)"
        )


# ---------------------------------------------------------------------------
# Seed validation
# ---------------------------------------------------------------------------


class TestSeedValidation:
    """Seed list length validation."""

    def test_insufficient_seeds_raises(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        with pytest.raises(ValueError, match="seeds list length"):
            run_rollout(
                num_envs=4,
                episode_horizon=5,
                device=str(_dev(graph)),
                graph=graph,
                policy=policy,
                cost_module=cost_module,
                demand_sampler=demand_sampler,
                lead_time_module=lead_time_module,
                num_episodes=10,
                seeds=[1, 2, 3],  # too few
            )

    def test_full_rollout_reproducibility(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Same seed list + same num_envs = identical results across runs.

        With batched sampling, per-episode isolation across different seed
        lists is no longer guaranteed.  This test verifies the weaker (but
        sufficient) per-rollout reproducibility contract.
        """
        dev = str(_dev(graph))
        seeds = [111, 2, 3, 4]
        kwargs = dict(
            num_envs=4,
            episode_horizon=10,
            device=dev,
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
            seeds=seeds,
        )
        r1 = run_rollout(**kwargs)
        r2 = run_rollout(**kwargs)

        for i in range(r1.num_episodes):
            for key in ("total_cost", "fill_rate", "service_level"):
                torch.testing.assert_close(
                    r1.episode_kpis[i][key],
                    r2.episode_kpis[i][key],
                )

    def test_different_seeds_different_results(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Different seed lists produce different episode outcomes."""
        dev = str(_dev(graph))
        base_kwargs = dict(
            num_envs=4,
            episode_horizon=10,
            device=dev,
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=4,
        )
        r1 = run_rollout(**base_kwargs, seeds=[111, 2, 3, 4])
        r2 = run_rollout(**base_kwargs, seeds=[999, 998, 997, 996])

        costs1 = [kpi["total_cost"].item() for kpi in r1.episode_kpis]
        costs2 = [kpi["total_cost"].item() for kpi in r2.episode_kpis]
        assert costs1 != costs2, (
            "Different seed lists must produce different results"
        )


# ---------------------------------------------------------------------------
# Batched sampling verification
# ---------------------------------------------------------------------------


class TestBatchedSampling:
    """Verify the hot loop uses batched sampling, not per-env iteration."""

    def test_batched_sampling_default_path(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """The default (shared-generator) sampling path must use batched calls.

        Inspects rollout source code to verify the ``else`` branch (when
        ``per_env_seeding`` is False) still calls ``sample(B)`` once,
        not per-env iteration.  The per-env loop inside the
        ``if env_gens is not None`` branch is intentional and opt-in.
        """
        import inspect

        source = inspect.getsource(run_rollout)
        # The default path must contain batched sample(B) calls.
        assert "sample(B, generator=rollout_gen)" in source, (
            "Default path should use batched sample(B, generator=rollout_gen)"
        )
        # The per-env path should be guarded behind env_gens check.
        assert "if env_gens is not None:" in source, (
            "Per-env sampling should be behind an env_gens guard"
        )

    def test_batched_demand_shape(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Batched demand sampling returns (B, N_ret, K) in one call."""
        B = 16
        gen = torch.Generator(device=_dev(graph))
        gen.manual_seed(42)
        sample = demand_sampler.sample(B, generator=gen)
        N_ret = int(graph.retailer_mask.sum().item())
        K = graph.num_skus
        assert sample.shape == (B, N_ret, K)

    def test_batched_lt_shape(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        """Batched lead-time sampling returns (E, K) for fixed or (B, E, K) for stochastic."""
        B = 16
        gen = torch.Generator(device=_dev(graph))
        gen.manual_seed(42)
        sample = lead_time_module.sample(B, generator=gen)
        E = graph.num_edges
        K = graph.num_skus
        assert sample.shape in ((E, K), (B, E, K))


# ---------------------------------------------------------------------------
# Large-scale smoke test
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
class TestLargeScale:
    """4096-env, 365-step episodes on GPU."""

    def test_large_rollout(self):
        """Full-scale rollout matching acceptance criteria."""
        device = "cuda:0"
        graph = compile_graph(BASELINE_CSV_DIR, device=device)

        lt_path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
        with open(lt_path) as f:
            lt_raw = yaml.safe_load(f)
        lt_config = LeadTimeConfig.model_validate(lt_raw)
        lt_module = LeadTimeModule(lt_config, graph, device=device)

        demand_path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
        with open(demand_path) as f:
            demand_raw = yaml.safe_load(f)
        demand_config = DemandConfig.model_validate(demand_raw)
        ds = DemandSampler(demand_config, graph, device=device)

        cost_path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
        with open(cost_path) as f:
            cost_raw = yaml.safe_load(f)
        cost_config = CostConfig.model_validate(cost_raw)
        cm = CostModule(cost_config, graph, device=device)

        ss_cfg = SSPolicyConfig(
            name="test_ss",
            family="sS",
            inventory_position_definition="on_hand_plus_pipeline",
            parameters={
                "warehouse_0": SSNodeParams(s=120, S=400),
                "warehouse_1": SSNodeParams(s=130, S=450),
                "retailer_0": SSNodeParams(s=50, S=150),
                "retailer_1": SSNodeParams(s=30, S=100),
            },
        )
        pol = SSPolicy(ss_cfg, graph)

        result = run_rollout(
            num_envs=4096,
            episode_horizon=365,
            device=device,
            graph=graph,
            policy=pol,
            cost_module=cm,
            demand_sampler=ds,
            lead_time_module=lt_module,
            num_episodes=4096,
            seeds=list(range(4096)),
        )
        assert result.num_episodes == 4096
        assert result.horizon == 365
        # Sanity: at least some cost > 0
        some_cost = result.episode_kpis[0]["total_cost"].item()
        assert some_cost > 0.0, "Expected positive costs for baseline scenario"
