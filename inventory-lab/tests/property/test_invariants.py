"""Property tests for transition kernel invariants.

Verifies the invariants guaranteed by the transition kernel contract:

1. Inventory nonnegativity (X4): I[b,n,k] >= 0 at all times.
2. Pipeline nonnegativity: P[b,e,k,tau] >= 0 at all times.
3. Lost-sales nonnegativity: lost[b,n,k] >= 0 at all times.
4. Inventory balance independently accounts for arrivals, shipments and demand fulfillment.
5. Rationing conserves stock: total shipped from non-supplier source <= pre-shipment on-hand.
6. Pipeline conservation: in the absence of demand and arrivals, units placed in the
   pipeline stay there until the correct lead time elapses.
7. Supplier inventory unchanged: no outbound shipments decrement supplier stock.

These tests run multi-step rollouts under random policies and demand to stress-test
the invariants rather than checking a single deterministic step.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.costs import CostParameters
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import PolicyInputs
from inventory_lab.sim.rationing import proportional_rationing
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "src" / "scenarios" / "baseline" / "graph"
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"

pytestmark = pytest.mark.filterwarnings("ignore:transition\\.step\\(\\) called without a CostModule.*:RuntimeWarning")

# ---------------------------------------------------------------------------
# Device parametrization
# ---------------------------------------------------------------------------


def _dev(graph) -> torch.device:
    return graph.node_types.device


def _publish_zero_policy_inputs(state: SimState, graph) -> None:
    """Publish an explicit zero-cost snapshot for transition-only invariants."""
    batch_size = state.inventory.shape[0]
    num_retailers = int(graph.retailer_mask.sum().item())
    device = state.inventory.device
    state.policy_inputs = PolicyInputs(
        ForecastMoments(
            torch.zeros(batch_size, num_retailers, graph.num_skus, device=device),
            torch.zeros(batch_size, num_retailers, graph.num_skus, device=device),
        ),
        ForecastMoments(
            torch.ones(batch_size, graph.num_edges, device=device),
            torch.zeros(batch_size, graph.num_edges, device=device),
        ),
        CostParameters(
            torch.zeros(graph.num_nodes, graph.num_skus, device=device),
            torch.zeros(num_retailers, graph.num_skus, device=device),
            torch.zeros(graph.num_edges, device=device),
            torch.zeros(graph.num_edges, graph.num_skus, device=device),
            torch.zeros(graph.num_edges, graph.num_skus, device=device),
        ),
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def graph(device):
    return compile_graph(BASELINE_CSV_DIR, device=device)


@pytest.fixture(scope="module")
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualLeadTimeConfig.model_validate(raw)
    return LeadTimeModule(config, graph, device=str(_dev(graph)))


@pytest.fixture(scope="module")
def real_demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualDemandConfig.model_validate(raw)
    return DemandSampler(config, graph, device=str(_dev(graph)))


@pytest.fixture(scope="module")
def zero_demand_sampler(graph):
    config = ActualDemandConfig.model_validate(
        {
            "family": "normal",
            "nonnegative_projection": "clamp_zero",
            "integer_projection": "round",
            "target_nodes": {
                "retailer_0": {"mean": 0.1, "std": 0.0},
                "retailer_1": {"mean": 0.1, "std": 0.0},
            },
        }
    )
    return DemandSampler(config, graph, device=str(_dev(graph)))


def _random_actions(B: int, num_actions: int, graph, generator: torch.Generator, max_qty: float = 50.0) -> torch.Tensor:
    """Random non-negative action tensor for stress testing."""
    return torch.rand(B, num_actions, device=_dev(graph), generator=generator) * max_qty


# ---------------------------------------------------------------------------
# Invariant 1: Inventory nonnegativity
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestInventoryNonnegativity:
    def _run_and_check(
        self,
        graph,
        lead_time_module,
        demand_sampler,
        seed,
        steps=20,
        B=16,
        initial_inventory=100.0,
    ):
        L_max = lead_time_module.L_max
        device = str(_dev(graph))
        st = SimState.zeros(B, graph, L_max, device=device)
        _publish_zero_policy_inputs(st, graph)
        st.inventory[:] = initial_inventory
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        action_gen = torch.Generator(device=gen.device).manual_seed((seed) ^ 0xA571)
        for _ in range(steps):
            actions = _random_actions(B, graph.num_actions, graph, action_gen)
            step(
                st,
                actions,
                graph,
                demand_sampler,
                lead_time_module,
                episode_length=steps + 1,
                generator=gen,
            )
            assert (st.inventory >= -1e-4).all(), f"Inventory went negative: min={st.inventory.min().item():.6f}"

    def test_inventory_nonneg_with_real_demand(self, graph, lead_time_module, real_demand_sampler):
        """Inventory stays >= 0 over 20 steps with real demand and random actions."""
        self._run_and_check(graph, lead_time_module, real_demand_sampler, seed=0)

    def test_inventory_nonneg_with_zero_demand(self, graph, lead_time_module, zero_demand_sampler):
        """Inventory stays >= 0 over 20 steps with zero demand and random actions."""
        self._run_and_check(graph, lead_time_module, zero_demand_sampler, seed=1)

    def test_inventory_nonneg_large_batch(self, graph, lead_time_module, real_demand_sampler):
        """Invariant holds for a large batch size."""
        self._run_and_check(graph, lead_time_module, real_demand_sampler, seed=2, steps=10, B=64)

    def test_inventory_nonneg_from_zero_start(self, graph, lead_time_module, real_demand_sampler):
        """Invariant holds even when starting from zero inventory."""
        self._run_and_check(
            graph,
            lead_time_module,
            real_demand_sampler,
            seed=3,
            steps=15,
            B=8,
            initial_inventory=0.0,
        )

    def test_supplier_inv_nonneg_always(self, graph, lead_time_module, zero_demand_sampler):
        """Supplier inventory (from stock sentinel) stays at initial value."""
        B = 8
        L_max = lead_time_module.L_max
        device = str(_dev(graph))
        st = SimState.zeros(B, graph, L_max, device=device)
        _publish_zero_policy_inputs(st, graph)
        st.inventory[:, graph.supplier_mask, :] = 1000.0
        gen = torch.Generator(device=device)
        gen.manual_seed(42)
        action_gen = torch.Generator(device=gen.device).manual_seed((42) ^ 0xA571)
        for _ in range(10):
            actions = _random_actions(B, graph.num_actions, graph, action_gen, max_qty=100.0)
            step(
                st,
                actions,
                graph,
                zero_demand_sampler,
                lead_time_module,
                episode_length=100,
                generator=gen,
            )
            # Supplier inventory must stay at sentinel (not decremented).
            assert (st.inventory[:, graph.supplier_mask, :] == 1000.0).all(), (
                f"Supplier inventory changed from 1000: {st.inventory[:, graph.supplier_mask, :].unique()}"
            )


# ---------------------------------------------------------------------------
# Invariant 2: Pipeline nonnegativity
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestPipelineNonnegativity:
    def test_pipeline_nonneg_random_actions(self, graph, lead_time_module, real_demand_sampler):
        """Pipeline never contains negative values over 20 steps."""
        B = 16
        L_max = lead_time_module.L_max
        device = str(_dev(graph))
        st = SimState.zeros(B, graph, L_max, device=device)
        _publish_zero_policy_inputs(st, graph)
        st.inventory[:] = 200.0
        gen = torch.Generator(device=device)
        gen.manual_seed(10)
        action_gen = torch.Generator(device=gen.device).manual_seed((10) ^ 0xA571)
        for _ in range(20):
            actions = _random_actions(B, graph.num_actions, graph, action_gen)
            step(
                st,
                actions,
                graph,
                real_demand_sampler,
                lead_time_module,
                episode_length=100,
                generator=gen,
            )
            assert (st.pipeline >= -1e-5).all(), f"Pipeline went negative: min={st.pipeline.min().item():.6f}"


# ---------------------------------------------------------------------------
# Invariant 3: Lost-sales nonnegativity
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestLostSalesNonnegativity:
    def test_lost_sales_nonneg(self, graph, lead_time_module, real_demand_sampler):
        """lost_sales >= 0 at every step."""
        B = 8
        L_max = lead_time_module.L_max
        device = str(_dev(graph))
        st = SimState.zeros(B, graph, L_max, device=device)
        _publish_zero_policy_inputs(st, graph)
        gen = torch.Generator(device=device)
        gen.manual_seed(20)
        action_gen = torch.Generator(device=gen.device).manual_seed((20) ^ 0xA571)
        for _ in range(15):
            actions = _random_actions(B, graph.num_actions, graph, action_gen)
            step(
                st,
                actions,
                graph,
                real_demand_sampler,
                lead_time_module,
                episode_length=100,
                generator=gen,
            )
            assert (st.lost_sales >= -1e-5).all()


# ---------------------------------------------------------------------------
# Invariant 4: Demand decomposition
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestDemandDecomposition:
    def test_inventory_balance_accounts_for_arrivals_shipments_and_fulfillment(
        self, graph, lead_time_module, real_demand_sampler
    ):
        """Independent node balances recover fulfilled demand and hence lost sales."""
        B = 8
        device = str(_dev(graph))
        st = SimState.zeros(B, graph, lead_time_module.L_max, device=device)
        _publish_zero_policy_inputs(st, graph)
        st.inventory[:] = 15.0
        # Nonzero arrivals in the first step as well as later pipeline deliveries.
        st.pipeline[:, :, 0, 0] = 3.0
        gen = torch.Generator(device=device).manual_seed(30)
        action_gen = torch.Generator(device=device).manual_seed(30 ^ 0xA571)
        saw_arrival = saw_shipment = saw_sales = saw_lost = False
        for t in range(10):
            before = st.inventory.clone()
            arrivals_due = st.pipeline[..., 0].clone()
            step(
                st,
                _random_actions(B, graph.num_actions, graph, action_gen),
                graph,
                real_demand_sampler,
                lead_time_module,
                episode_length=100,
                generator=gen,
            )
            available = before.clone()
            for edge in range(graph.num_edges):
                available[:, graph.edge_dst[edge], :] += arrivals_due[:, edge, :]
                if not graph.supplier_mask[graph.edge_src[edge]]:
                    available[:, graph.edge_src[edge], :] -= st.realized_shipments[:, edge, :]
            # Inventory decrease after physical flows independently measures sales.
            sales_from_balance = (available - st.inventory)[:, graph.retailer_mask, :]
            expected_sales = torch.minimum(available[:, graph.retailer_mask, :], st.demand)
            torch.testing.assert_close(sales_from_balance, expected_sales, atol=1e-4, rtol=1e-5, msg=f"step={t}")
            torch.testing.assert_close(st.lost_sales, st.demand - sales_from_balance, atol=1e-4, rtol=1e-5)
            torch.testing.assert_close(
                st.inventory[:, ~graph.retailer_mask], available[:, ~graph.retailer_mask], atol=1e-4, rtol=1e-5
            )
            saw_arrival |= bool(arrivals_due.sum() > 0)
            saw_shipment |= bool(st.realized_shipments.sum() > 0)
            saw_sales |= bool(sales_from_balance.sum() > 0)
            saw_lost |= bool(st.lost_sales.sum() > 0)
        assert saw_arrival and saw_shipment and saw_sales and saw_lost


# ---------------------------------------------------------------------------
# Invariant 5: Rationing conserves stock
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestRationingConservation:
    def test_total_shipped_le_available(self, graph, lead_time_module, zero_demand_sampler):
        """For every non-supplier node and SKU: sum of outbound shipments <= pre-ship inventory."""
        B = 8
        device = str(_dev(graph))

        gen = torch.Generator(device=device)
        gen.manual_seed(50)
        action_gen = torch.Generator(device=gen.device).manual_seed((50) ^ 0xA571)
        for trial in range(5):
            inventory = torch.rand(B, graph.num_nodes, graph.num_skus, device=device, generator=gen) * 100.0
            inventory[:, graph.supplier_mask, :] = 0.0

            actions = _random_actions(B, graph.num_actions, graph, action_gen, max_qty=200.0)
            a_bar = proportional_rationing(actions, inventory, graph)

            E = graph.num_edges
            K = graph.num_skus
            N = graph.num_nodes
            edge_src_exp = graph.edge_src.view(1, E, 1).expand(B, E, K)
            total_shipped = torch.zeros(B, N, K, device=device)
            total_shipped.scatter_add_(1, edge_src_exp, a_bar)

            non_supplier_mask = ~graph.supplier_mask
            shipped_non_sup = total_shipped[:, non_supplier_mask, :]
            avail_non_sup = inventory[:, non_supplier_mask, :]

            excess = (shipped_non_sup - avail_non_sup).clamp(min=0.0)
            assert excess.max().item() < 1e-4, (
                f"Trial {trial}: rationed shipment exceeded available stock by {excess.max().item():.6f}"
            )

    def test_rationing_proportional_scaling(self, graph, lead_time_module, zero_demand_sampler):
        """When total outbound is exactly 2x available stock, each request is halved.

        Uses warehouse_0 (non-supplier, no capacity pool on E-3/E-4) as source and
        directly tests the Stage 1 (T6a) proportional scaling.
        We bypass Stage 2b concerns by using a single non-pool source edge.
        """
        B = 2
        device = str(_dev(graph))
        e5_idx = graph.edge_id_to_idx["E-5"]
        src_idx = int(graph.edge_src[e5_idx].item())

        inventory = torch.zeros(B, graph.num_nodes, graph.num_skus, device=device)
        inventory[:, src_idx, 0] = 10.0

        action_idx = ((graph.action_edge == e5_idx) & (graph.action_sku == 0)).nonzero()[0, 0]
        actions = torch.zeros(B, graph.num_actions, device=device)
        actions[:, action_idx] = 20.0

        a_bar = proportional_rationing(actions, inventory, graph)

        rationed = a_bar[:, e5_idx, 0]
        torch.testing.assert_close(
            rationed,
            torch.full((B,), 10.0, device=device),
            atol=1e-4,
            rtol=0.0,
            msg=f"Expected 10.0 after 2x overcommit rationing, got {rationed.tolist()}",
        )


# ---------------------------------------------------------------------------
# Invariant 6: Pipeline conservation (no demand, no arrivals test)
# ---------------------------------------------------------------------------


@pytest.mark.property
class TestPipelineConservation:
    def test_total_in_flight_decreases_by_arrivals(self, graph, lead_time_module, zero_demand_sampler):
        """Total units in pipeline decreases exactly by arrivals each step."""
        B = 4
        L_max = lead_time_module.L_max
        device = str(_dev(graph))
        st = SimState.zeros(B, graph, L_max, device=device)
        _publish_zero_policy_inputs(st, graph)
        st.pipeline[:, :, :, 1] = 3.0
        st.pipeline[:, :, :, 2] = 5.0

        total_before = st.pipeline.sum()
        step(
            st,
            torch.zeros(B, graph.num_actions, device=device),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        total_after = st.pipeline.sum()
        assert abs(total_after.item() - total_before.item()) < 1e-4, (
            f"Pipeline total changed unexpectedly: {total_before.item()} → {total_after.item()}"
        )

    def test_units_removed_from_pipeline_match_inventory_gain(self, graph, lead_time_module, zero_demand_sampler):
        """Units leaving pipeline slot 0 equal inventory gain at destination nodes."""
        B = 4
        e5_idx = graph.edge_id_to_idx["E-5"]
        dst_idx = int(graph.edge_dst[e5_idx].item())

        L_max = lead_time_module.L_max
        device = str(_dev(graph))
        st = SimState.zeros(B, graph, L_max, device=device)
        _publish_zero_policy_inputs(st, graph)
        st.pipeline[:, e5_idx, 0, 0] = 12.0

        inv_dst_before = st.inventory[:, dst_idx, 0].clone()
        pipeline_slot0_before = st.pipeline[:, e5_idx, 0, 0].clone()

        step(
            st,
            torch.zeros(B, graph.num_actions, device=device),
            graph,
            zero_demand_sampler,
            lead_time_module,
            episode_length=100,
        )

        inv_gain = st.inventory[:, dst_idx, 0] - inv_dst_before
        torch.testing.assert_close(inv_gain, pipeline_slot0_before, atol=1e-5, rtol=0.0)


# ---------------------------------------------------------------------------
# Invariant 7: Multi-step stress rollout
# ---------------------------------------------------------------------------


@pytest.mark.smoke
@pytest.mark.property
class TestMultiStepStress:
    def test_all_invariants_hold_over_rollout(self, graph, lead_time_module, real_demand_sampler):
        """Run 30-step random rollout and check all major invariants at each step."""
        seed = 0
        B = 32
        L_max = lead_time_module.L_max
        device = str(_dev(graph))
        st = SimState.zeros(B, graph, L_max, device=device)
        _publish_zero_policy_inputs(st, graph)
        st.inventory[:] = 80.0
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        action_gen = torch.Generator(device=gen.device).manual_seed((seed) ^ 0xA571)

        for t in range(30):
            actions = _random_actions(B, graph.num_actions, graph, action_gen, max_qty=30.0)
            step(
                st,
                actions,
                graph,
                real_demand_sampler,
                lead_time_module,
                episode_length=100,
                generator=gen,
            )

            assert (st.inventory >= -1e-5).all(), f"seed={seed}, step={t}: inventory negative: {st.inventory.min():.6f}"
            assert (st.pipeline >= -1e-5).all(), f"seed={seed}, step={t}: pipeline negative: {st.pipeline.min():.6f}"
            assert (st.lost_sales >= -1e-5).all(), f"seed={seed}, step={t}: lost_sales negative"
            sales = st.demand - st.lost_sales
            assert (sales >= -1e-5).all(), f"seed={seed}, step={t}: sales negative"


# ---------------------------------------------------------------------------
# GPU-specific smoke tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.smoke
@pytest.mark.property
class TestGPUInvariants:
    """GPU-only invariant stress tests with larger batches."""

    def test_nonneg_inventory_gpu(self, gpu_device):
        """Inventory nonnegativity over 20 steps on CUDA with B=512."""
        graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
        with open(CONFIGS_DIR / "lead_times" / "fixed.yaml") as f:
            lt_cfg = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_mod = LeadTimeModule(lt_cfg, graph, device=gpu_device)
        with open(CONFIGS_DIR / "demand" / "normal_iid.yaml") as f:
            d_cfg = ActualDemandConfig.model_validate(yaml.safe_load(f))
        ds = DemandSampler(d_cfg, graph, device=gpu_device)

        B = 512
        st = SimState.zeros(B, graph, lt_mod.L_max, device=gpu_device)
        _publish_zero_policy_inputs(st, graph)
        st.inventory[:] = 100.0
        gen = torch.Generator(device=gpu_device)
        gen.manual_seed(0)
        action_gen = torch.Generator(device=gen.device).manual_seed((0) ^ 0xA571)

        for t in range(20):
            actions = torch.rand(B, graph.num_actions, device=gpu_device, generator=action_gen) * 50.0
            step(st, actions, graph, ds, lt_mod, episode_length=21, generator=gen)
            assert (st.inventory >= -1e-4).all(), f"GPU step {t}: inventory negative: {st.inventory.min().item():.6f}"

    def test_pipeline_conservation_gpu(self, gpu_device):
        """Pipeline conservation on CUDA: total unchanged without arrivals."""
        graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
        with open(CONFIGS_DIR / "lead_times" / "fixed.yaml") as f:
            lt_cfg = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_mod = LeadTimeModule(lt_cfg, graph, device=gpu_device)
        d_cfg = ActualDemandConfig.model_validate(
            {
                "family": "normal",
                "nonnegative_projection": "clamp_zero",
                "integer_projection": "round",
                "target_nodes": {
                    "retailer_0": {"mean": 0.1, "std": 0.0},
                    "retailer_1": {"mean": 0.1, "std": 0.0},
                },
            }
        )
        ds = DemandSampler(d_cfg, graph, device=gpu_device)

        B = 64
        st = SimState.zeros(B, graph, lt_mod.L_max, device=gpu_device)
        _publish_zero_policy_inputs(st, graph)
        st.pipeline[:, :, :, 1] = 3.0
        st.pipeline[:, :, :, 2] = 5.0

        total_before = st.pipeline.sum().item()
        step(
            st,
            torch.zeros(B, graph.num_actions, device=gpu_device),
            graph,
            ds,
            lt_mod,
            episode_length=100,
        )
        total_after = st.pipeline.sum().item()

        assert abs(total_after - total_before) < 1e-3, f"Pipeline total changed: {total_before:.4f} → {total_after:.4f}"
