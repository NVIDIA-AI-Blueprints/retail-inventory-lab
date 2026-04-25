"""Tests for the test_structure_2 scaled network (Milestone 6).

Covers the M6 acceptance criteria from PLAN.md:
- Graph compilation succeeds with the planned (N, E, K, |F|, N_ret).
- Plants reuse NODE_TYPE_WAREHOUSE (no NODE_TYPE_PLANT introduced — M6 stays
  config-only). Plants and DCs are excluded from retailer_mask and
  supplier_mask.
- Companion ts2 YAMLs (demand, lead-time, costs, (s,S) policy) load against
  the compiled graph.
- (s,S) baseline batched rollout completes on a single GPU at smoke
  num_envs.
- 10-update PPO smoke completes on a single GPU at smoke num_envs.

The tests intentionally exercise the full ts2 dimensions so any future
graph-compiler / config-loader regression breaks here. They run on CPU
by default (parametrized via the ``device`` fixture) and add CUDA-only
GPU smoke variants behind ``@pytest.mark.gpu``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.cost import CostConfig
from inventory_lab.config.demand import DemandConfig
from inventory_lab.config.lead_time import LeadTimeConfig
from inventory_lab.config.policy import SSPolicyConfig
from inventory_lab.envs.actions import NonNegativityMethod
from inventory_lab.envs.observations import ObservationConfig, compute_obs_dim
from inventory_lab.envs.vec_env import InventoryVecEnv
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.graph.types import (
    NODE_TYPE_DC,
    NODE_TYPE_RETAILER,
    NODE_TYPE_SUPPLIER,
    NODE_TYPE_WAREHOUSE,
)
from inventory_lab.policies.mlp_policy import MLPPolicy
from inventory_lab.policies.ss_policy import SSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.rollout import RolloutResult, run_rollout
from inventory_lab.training.ppo import PPOConfig, PPOTrainer

# NOTE: Smoke marker is applied per-class so heavy classes are not promoted
# into ``pytest -m smoke``. Smoke selection covers structure, config loading,
# and short rollout/PPO smoke; large-scale stress tests stay opt-in via
# ``pytest -m performance`` or ``pytest -m slow``.

TS2_NETWORK_DIR = Path(__file__).parent.parent / "configs" / "networks" / "test_structure_2"
CONFIGS_DIR = Path(__file__).parent.parent / "configs"

# Smoke num_envs / horizon — chosen to fit comfortably on a single GPU.
# See configs/networks/test_structure_2/README.md for the memory budget.
SMOKE_B = 16
SMOKE_T = 10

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
    return compile_graph(TS2_NETWORK_DIR, device=request.param)


@pytest.fixture
def lead_time_module(graph):
    raw = yaml.safe_load((CONFIGS_DIR / "lead_times" / "fixed_ts2.yaml").open())
    return LeadTimeModule(LeadTimeConfig.model_validate(raw), graph, device=str(_dev(graph)))


@pytest.fixture
def demand_sampler(graph):
    raw = yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid_ts2.yaml").open())
    return DemandSampler(DemandConfig.model_validate(raw), graph, device=str(_dev(graph)))


@pytest.fixture
def cost_module(graph):
    raw = yaml.safe_load((CONFIGS_DIR / "costs" / "ts2_costs.yaml").open())
    return CostModule(CostConfig.model_validate(raw), graph, device=str(_dev(graph)))


@pytest.fixture
def ss_config():
    raw = yaml.safe_load((CONFIGS_DIR / "policies" / "ss_policy_ts2.yaml").open())
    return SSPolicyConfig.model_validate(raw)


@pytest.fixture
def policy(ss_config, graph) -> SSPolicy:
    return SSPolicy(ss_config, graph)


# ---------------------------------------------------------------------------
# Graph compilation and dimension tests
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestGraphDimensions:
    """ts2 compiled graph reports the planned (N, E, K, |F|, N_ret)."""

    def test_dimensions_match_plan(self, graph, ts2_scenario_dims):
        assert graph.num_nodes == ts2_scenario_dims["N"]
        assert graph.num_edges == ts2_scenario_dims["E"]
        assert graph.num_skus == ts2_scenario_dims["K"]
        assert graph.num_actions == ts2_scenario_dims["F"]
        assert graph.retailer_mask.sum().item() == ts2_scenario_dims["N_ret"]

    def test_l_max_matches_lead_time_yaml(self, lead_time_module, ts2_scenario_dims):
        assert lead_time_module.L_max == ts2_scenario_dims["L_max"]


@pytest.mark.smoke
class TestNodeTypes:
    """Plants reuse NODE_TYPE_WAREHOUSE (no NODE_TYPE_PLANT introduced).

    Per PLAN.md M6: "May need a NODE_TYPE_PLANT = 4 if introducing a tier
    between supplier and warehouse; otherwise reuse existing types. Treat
    plants like DCs (no demand, hold inventory)." This test pins the
    decision: plants reuse WAREHOUSE so M6 stays config-only.
    """

    def test_supplier_node_type(self, graph):
        # Tensor index 0 is supplier_0 (node_id=1, sorted first).
        assert graph.node_types[0].item() == NODE_TYPE_SUPPLIER

    def test_plants_and_warehouses_share_warehouse_type(self, graph):
        # Tensor indices 1..9 cover the 3 plants + 6 regional warehouses.
        for idx in range(1, 10):
            assert graph.node_types[idx].item() == NODE_TYPE_WAREHOUSE

    def test_dc_nodes_have_dc_type(self, graph):
        # Tensor indices 10..21 cover the 12 DCs.
        for idx in range(10, 22):
            assert graph.node_types[idx].item() == NODE_TYPE_DC

    def test_retailer_nodes_have_retailer_type(self, graph):
        # Tensor indices 22..81 cover the 60 retailers.
        for idx in range(22, 82):
            assert graph.node_types[idx].item() == NODE_TYPE_RETAILER

    def test_dc_nodes_excluded_from_retailer_mask(self, graph):
        for idx in range(10, 22):
            assert graph.retailer_mask[idx].item() is False

    def test_warehouse_nodes_excluded_from_retailer_mask(self, graph):
        for idx in range(1, 10):
            assert graph.retailer_mask[idx].item() is False

    def test_supplier_excluded_from_retailer_mask(self, graph):
        assert graph.retailer_mask[0].item() is False

    def test_dc_nodes_excluded_from_supplier_mask(self, graph):
        for idx in range(10, 22):
            assert graph.supplier_mask[idx].item() is False

    def test_warehouse_nodes_excluded_from_supplier_mask(self, graph):
        for idx in range(1, 10):
            assert graph.supplier_mask[idx].item() is False

    def test_supplier_mask_count(self, graph):
        assert graph.supplier_mask.sum().item() == 1


@pytest.mark.smoke
class TestEdgeTopology:
    """Edge topology — tier-by-tier sanity checks."""

    def test_inbound_supplier_to_plants(self, graph):
        """E-1, E-2, E-3: supplier -> 3 plants (warehouse_0..warehouse_2 by
        compiler-canonical naming)."""
        for eid, plant_idx in [("E-1", 1), ("E-2", 2), ("E-3", 3)]:
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_src[idx].item() == 0  # supplier
            assert graph.edge_dst[idx].item() == plant_idx

    def test_total_edges(self, graph, ts2_scenario_dims):
        assert graph.num_edges == ts2_scenario_dims["E"]

    def test_secondary_edges_have_higher_priority_rank(self, graph):
        """Cross-region T2->T3 (E-10..E-15) and lateral transfers carry
        priority_rank > 1 so the (s,S) policy routes via primaries first."""
        secondary_eids = [f"E-{i}" for i in range(10, 16)]
        for eid in secondary_eids:
            idx = graph.edge_id_to_idx[eid]
            assert graph.edge_priority[idx].item() > 1


@pytest.mark.smoke
class TestSKUEligibility:
    """SKU eligibility — broad shape + targeted spot checks."""

    def test_edge_sku_mask_shape(self, graph, ts2_scenario_dims):
        assert graph.edge_sku_mask.shape == (
            ts2_scenario_dims["E"], ts2_scenario_dims["K"]
        )

    def test_total_eligible_pairs(self, graph, ts2_scenario_dims):
        assert graph.num_actions == ts2_scenario_dims["F"]

    def test_core_skus_eligible_on_supplier_to_plants(self, graph):
        """Core SKUs (1001-1040) flow on every supplier->plant edge."""
        for eid in ("E-1", "E-2", "E-3"):
            e_idx = graph.edge_id_to_idx[eid]
            for sku_id in range(1001, 1041):
                k_idx = graph.sku_id_to_idx[sku_id]
                assert graph.edge_sku_mask[e_idx, k_idx].item(), (
                    f"core SKU {sku_id} missing from {eid}"
                )

    def test_regional_a_skus_isolated_from_region_30(self, graph):
        """Regional A SKUs (1041-1080) belong to region 10. They must not
        appear on a region-30 primary delivery edge (warehouse_4 -> dc_8 =
        E-24)."""
        e_idx = graph.edge_id_to_idx["E-24"]
        for sku_id in range(1041, 1081):
            k_idx = graph.sku_id_to_idx[sku_id]
            assert not graph.edge_sku_mask[e_idx, k_idx].item(), (
                f"regional A SKU {sku_id} should not flow on E-24 (region 30 primary)"
            )


# ---------------------------------------------------------------------------
# Config loading tests
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestConfigLoading:
    """All ts2 companion YAMLs load and produce shape-correct modules."""

    def test_cost_holding_shape(self, cost_module, graph):
        assert cost_module.holding_costs.shape == (graph.num_nodes, graph.num_skus)

    def test_dc_holding_cost_nonzero(self, cost_module):
        # DC nodes (idx 10..21) have positive holding cost (0.75 per ts2_costs).
        for idx in range(10, 22):
            assert cost_module.holding_costs[idx].max().item() > 0

    def test_demand_shape(self, demand_sampler, graph):
        N_ret = int(graph.retailer_mask.sum().item())
        assert demand_sampler.mu.shape == (N_ret, graph.num_skus)
        assert demand_sampler.sigma.shape == (N_ret, graph.num_skus)

    def test_ss_policy_covers_all_stocking_nodes(self, ss_config):
        """(s,S) policy must define parameters for every stocking node
        (3 plants + 6 warehouses + 12 DCs + 60 retailers = 81)."""
        assert len(ss_config.parameters) == 81


# ---------------------------------------------------------------------------
# Batched (s,S) baseline rollout — M6 acceptance
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestRolloutSmoke:
    """A short batched (s,S) rollout completes on the ts2 scaled network."""

    def test_small_rollout_completes(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        result = run_rollout(
            num_envs=SMOKE_B,
            episode_horizon=SMOKE_T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=SMOKE_B,
            seeds=list(range(SMOKE_B)),
        )
        assert isinstance(result, RolloutResult)
        assert result.num_episodes == SMOKE_B
        assert result.horizon == SMOKE_T

    def test_kpi_keys_present(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        result = run_rollout(
            num_envs=SMOKE_B,
            episode_horizon=SMOKE_T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=SMOKE_B,
            seeds=list(range(SMOKE_B)),
        )
        kpis = result.episode_kpis[0]
        expected_keys = {"fill_rate", "total_cost", "cost_by_component", "service_level"}
        assert expected_keys.issubset(kpis.keys())

    def test_cost_decomposition_finite(
        self, graph, policy, cost_module, demand_sampler, lead_time_module
    ):
        result = run_rollout(
            num_envs=SMOKE_B,
            episode_horizon=SMOKE_T,
            device=str(_dev(graph)),
            graph=graph,
            policy=policy,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            num_episodes=SMOKE_B,
            seeds=list(range(SMOKE_B)),
        )
        for ep_kpis in result.episode_kpis:
            cost_by_comp = ep_kpis["cost_by_component"]
            assert cost_by_comp.shape[-1] == 5
            assert torch.isfinite(cost_by_comp).all()


# ---------------------------------------------------------------------------
# 10-update PPO smoke — M6 acceptance
# ---------------------------------------------------------------------------


@pytest.mark.smoke
class TestPPOSmoke:
    """A short PPO training cycle completes on the ts2 scaled network.

    PLAN.md M6 acceptance: "10-update PPO smoke completes on single GPU at
    smoke num_envs." We run 10 updates at SMOKE_B / SMOKE_T to exercise
    the full collect/update path under ts2's 89,601-dim observations and
    7,740-dim action space.
    """

    def test_ten_update_smoke(
        self, graph, cost_module, demand_sampler, lead_time_module
    ):
        device = str(_dev(graph))
        env = InventoryVecEnv(
            num_envs=SMOKE_B,
            episode_length=SMOKE_T,
            graph=graph,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            device=device,
            seed=42,
            action_method=NonNegativityMethod.SOFTPLUS,
            action_scale=30.0,
            action_round_to_int=True,
        )
        obs_dim_val = compute_obs_dim(
            graph, ObservationConfig(episode_length=SMOKE_T)
        )
        action_dim = graph.num_actions
        # Small hidden sizes — smoke validates wiring, not capacity.
        mlp = MLPPolicy(obs_dim_val, action_dim, hidden_sizes=(64, 64)).to(device)

        n_updates = 10
        cfg = PPOConfig(
            total_steps=SMOKE_B * SMOKE_T * n_updates,
            rollout_length=SMOKE_T,
            minibatch_size=SMOKE_B * SMOKE_T,  # one minibatch per epoch
            update_epochs=1,
            gamma=0.99,
            gae_lambda=0.95,
            clip_ratio=0.2,
            value_loss_coef=0.5,
            entropy_coef=0.005,
            max_grad_norm=0.5,
            normalize_advantages=True,
            normalize_rewards=True,
            normalize_observations=True,
            lr=2.0e-4,
            device=device,
            log_every_updates=10,
            checkpoint_every_updates=10_000,  # never within the smoke run
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=mlp, config=cfg)
        metrics = trainer.train()

        assert metrics.total_updates == n_updates
        assert len(metrics.update_metrics) == n_updates
        for um in metrics.update_metrics:
            for key in ("policy_loss", "value_loss", "entropy"):
                assert torch.isfinite(torch.tensor(um[key])), (
                    f"{key} not finite in update metrics"
                )


# ---------------------------------------------------------------------------
# GPU-only smoke (selectable via pytest -m gpu)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.smoke
class TestTS2GpuSmoke:
    """Single-GPU rollout smoke at the ts2 SMOKE_B / SMOKE_T budget."""

    def test_gpu_rollout(self, gpu_device):
        graph = compile_graph(TS2_NETWORK_DIR, device=gpu_device)
        ss_cfg = SSPolicyConfig.model_validate(
            yaml.safe_load((CONFIGS_DIR / "policies" / "ss_policy_ts2.yaml").open())
        )
        policy = SSPolicy(ss_cfg, graph)
        lt_mod = LeadTimeModule(
            LeadTimeConfig.model_validate(
                yaml.safe_load((CONFIGS_DIR / "lead_times" / "fixed_ts2.yaml").open())
            ),
            graph, device=gpu_device,
        )
        dm_mod = DemandSampler(
            DemandConfig.model_validate(
                yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid_ts2.yaml").open())
            ),
            graph, device=gpu_device,
        )
        c_mod = CostModule(
            CostConfig.model_validate(
                yaml.safe_load((CONFIGS_DIR / "costs" / "ts2_costs.yaml").open())
            ),
            graph, device=gpu_device,
        )
        result = run_rollout(
            num_envs=SMOKE_B,
            episode_horizon=SMOKE_T,
            device=gpu_device,
            graph=graph,
            policy=policy,
            cost_module=c_mod,
            demand_sampler=dm_mod,
            lead_time_module=lt_mod,
            num_episodes=SMOKE_B,
            seeds=list(range(SMOKE_B)),
        )
        assert isinstance(result, RolloutResult)
        assert result.num_episodes == SMOKE_B
