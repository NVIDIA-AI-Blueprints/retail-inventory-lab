"""Tests for observation construction.

Covers:
- Observation dimension matches documented feature count
- Feature layout: inventory, pipeline summary, lost sales, time
- No future information leakage (demand/lead-time not in obs)
- Normalization is applied correctly
- Optional action mask appended when configured
- GPU tensor placement preserved
- Device parametrized: CPU and CUDA
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.envs.observations import (
    POLICY_INPUT_FEATURE_ORDER,
    ObservationConfig,
    build_obs,
    compute_obs_dim,
)
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.costs import CostModule, CostParameters
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import PolicyInputs
from inventory_lab.sim.state import INFINITE_SUPPLIER_INVENTORY, SimState
from inventory_lab.sim.transition import step as sim_step

BASELINE_CSV_DIR = (
    Path(__file__).resolve().parents[2] / "src" / "scenarios" / "baseline" / "graph"
)
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"

B = 8
L_MAX = 5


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
def state(graph):
    state = SimState.zeros(B, graph, L_MAX, _dev(graph))
    state.policy_inputs = _constant_policy_inputs(state, graph, 0.0)
    return state


@pytest.fixture
def default_config():
    return ObservationConfig()


@pytest.fixture
def config_with_mask():
    return ObservationConfig(include_action_mask=True)


@pytest.fixture
def config_with_normalization():
    return ObservationConfig(
        inventory_scale=100.0,
        pipeline_scale=50.0,
        lost_sales_scale=10.0,
        episode_length=30,
    )


def _constant_policy_inputs(
    state: SimState,
    graph,
    value: float,
) -> PolicyInputs:
    device = state.inventory.device
    N_ret = int(graph.retailer_mask.sum().item())
    return PolicyInputs(
        demand_forecast=ForecastMoments(
            mu=torch.full((B, N_ret, graph.num_skus), value, device=device),
            sigma=torch.full((B, N_ret, graph.num_skus), value, device=device),
        ),
        lead_time_forecast=ForecastMoments(
            mu=torch.full((B, graph.num_edges), value, device=device),
            sigma=torch.full((B, graph.num_edges), value, device=device),
        ),
        costs=CostParameters(
            holding=torch.full(
                (graph.num_nodes, graph.num_skus), value, device=device
            ),
            lost_sales_penalty=torch.full(
                (N_ret, graph.num_skus), value, device=device
            ),
            fixed_order=torch.full((graph.num_edges,), value, device=device),
            variable_order=torch.full(
                (graph.num_edges, graph.num_skus), value, device=device
            ),
            shipping=torch.full(
                (graph.num_edges, graph.num_skus), value, device=device
            ),
        ),
    )


def _physical_obs_dim(graph, config: ObservationConfig) -> int:
    dim = (
        2 * graph.num_nodes * graph.num_skus
        + int(graph.retailer_mask.sum().item()) * graph.num_skus
        + 1
    )
    return dim + (graph.num_actions if config.include_action_mask else 0)


# ---------------------------------------------------------------------------
# Tests: dimension
# ---------------------------------------------------------------------------


class TestObsDim:
    """Observation dimension matches documented feature count."""

    def test_baseline_dim_without_mask(self, graph, default_config):
        """The baseline physical state plus mandatory policy inputs is 392."""
        dim = compute_obs_dim(graph, default_config)
        assert dim == 392

    def test_baseline_dim_with_mask(self, graph, config_with_mask):
        """392 + 37 = 429 with action mask."""
        dim = compute_obs_dim(graph, config_with_mask)
        assert dim == 392 + graph.num_actions
        assert dim == 429


# ---------------------------------------------------------------------------
# Tests: shape and dtype
# ---------------------------------------------------------------------------


class TestObsShape:
    """build_obs returns correct shape, dtype, device."""

    def test_shape(self, state, graph, default_config):
        obs = build_obs(state, graph, default_config)
        expected_dim = compute_obs_dim(graph, default_config)
        assert obs.shape == (B, expected_dim)

    def test_dtype(self, state, graph, default_config):
        obs = build_obs(state, graph, default_config)
        assert obs.dtype == torch.float32

    def test_device(self, state, graph, default_config):
        obs = build_obs(state, graph, default_config)
        assert obs.device == _dev(graph)

    def test_shape_with_mask(self, state, graph, config_with_mask):
        obs = build_obs(state, graph, config_with_mask)
        expected_dim = compute_obs_dim(graph, config_with_mask)
        assert obs.shape == (B, expected_dim)


# ---------------------------------------------------------------------------
# Tests: feature content
# ---------------------------------------------------------------------------


class TestFeatureContent:
    """Individual feature groups have correct values."""

    def test_zero_state_gives_zero_obs(self, state, graph, default_config):
        """Zero-initialised state produces all-zero observation."""
        obs = build_obs(state, graph, default_config)
        assert (obs == 0.0).all()

    def test_inventory_features(self, state, graph, default_config):
        """Inventory features reflect on-hand inventory."""
        N, K = graph.num_nodes, graph.num_skus
        # Set known inventory
        state.inventory[:] = 0.0
        state.inventory[0, 0, 0] = 42.0  # env 0, node 0, SKU 0

        obs = build_obs(state, graph, default_config)
        # First N*K features are inventory
        inv_block = obs[:, : N * K]
        assert inv_block[0, 0] == 42.0
        assert inv_block[1:, 0].sum() == 0.0  # other envs unaffected

    def test_pipeline_features_aggregate_to_node(self, state, graph, default_config):
        """Pipeline features are per-node inbound totals, not per-edge."""
        N, K = graph.num_nodes, graph.num_skus

        # Set pipeline on a specific edge and lead-time slot
        state.pipeline[:] = 0.0
        # Find an edge that goes to node 1
        dst_node = 1
        edge_mask = graph.edge_dst == dst_node
        edge_idx = edge_mask.nonzero(as_tuple=False).flatten()
        if len(edge_idx) == 0:
            pytest.skip("No edges to node 1 in baseline graph")

        e = edge_idx[0].item()
        state.pipeline[0, e, 0, 0] = 10.0  # env 0, edge e, SKU 0, slot 0
        state.pipeline[0, e, 0, 2] = 5.0  # env 0, edge e, SKU 0, slot 2

        obs = build_obs(state, graph, default_config)
        pipe_block = obs[:, N * K : 2 * N * K]  # pipeline features
        pipe_reshaped = pipe_block.reshape(B, N, K)

        # Node 1 should see total of 15.0 for SKU 0
        assert pipe_reshaped[0, dst_node, 0] == 15.0
        # Other nodes/SKUs should be zero
        pipe_reshaped[0, dst_node, 0] = 0.0
        assert (pipe_reshaped == 0.0).all()

    def test_lost_sales_features(self, state, graph, default_config):
        """Lost-sales features reflect per-step lost sales."""
        N, K = graph.num_nodes, graph.num_skus
        N_ret = int(graph.retailer_mask.sum().item())

        state.lost_sales[:] = 0.0
        state.lost_sales[0, 0, 3] = 7.5  # env 0, retailer 0, SKU 3

        obs = build_obs(state, graph, default_config)
        lost_start = 2 * N * K
        lost_block = obs[:, lost_start : lost_start + N_ret * K]
        lost_reshaped = lost_block.reshape(B, N_ret, K)
        assert lost_reshaped[0, 0, 3] == 7.5

    def test_time_feature_at_zero(self, state, graph, default_config):
        """Time feature is zero at start."""
        N, K = graph.num_nodes, graph.num_skus
        N_ret = int(graph.retailer_mask.sum().item())

        obs = build_obs(state, graph, default_config)
        time_idx = 2 * N * K + N_ret * K
        assert obs[0, time_idx] == 0.0

    def test_time_feature_advances(self, state, graph):
        """Time feature reflects time_step value."""
        config = ObservationConfig(episode_length=30)
        N, K = graph.num_nodes, graph.num_skus
        N_ret = int(graph.retailer_mask.sum().item())

        state.time_step[:] = 15
        obs = build_obs(state, graph, config)
        time_idx = 2 * N * K + N_ret * K
        expected = torch.tensor(15.0 / 30.0, device=_dev(graph))
        torch.testing.assert_close(obs[0, time_idx], expected)

    def test_action_mask_all_ones(self, state, graph, config_with_mask):
        """Action mask is all ones (no padding in flat action vector)."""
        N, K = graph.num_nodes, graph.num_skus
        N_ret = int(graph.retailer_mask.sum().item())
        F = graph.num_actions

        obs = build_obs(state, graph, config_with_mask)
        mask_start = 2 * N * K + N_ret * K + 1
        mask_block = obs[:, mask_start : mask_start + F]
        assert (mask_block == 1.0).all()

    def test_policy_inputs_are_appended_in_fixed_row_major_order(
        self, state, graph, default_config
    ):
        assert POLICY_INPUT_FEATURE_ORDER == (
            "demand_mu",
            "demand_sigma",
            "lead_time_mu",
            "lead_time_sigma",
            "holding",
            "lost_sales_penalty",
            "fixed_order",
            "variable_order",
            "shipping",
        )
        inputs = _constant_policy_inputs(state, graph, 0.0)
        groups = (
            inputs.demand_forecast.mu,
            inputs.demand_forecast.sigma,
            inputs.lead_time_forecast.mu,
            inputs.lead_time_forecast.sigma,
            inputs.costs.holding,
            inputs.costs.lost_sales_penalty,
            inputs.costs.fixed_order,
            inputs.costs.variable_order,
            inputs.costs.shipping,
        )
        for index, tensor in enumerate(groups, start=1):
            tensor.fill_(float(index))
        state.policy_inputs = inputs

        obs = build_obs(state, graph, default_config)
        suffix = obs[:, _physical_obs_dim(graph, default_config) :]
        expected = torch.cat(
            [
                tensor.reshape(B, -1)
                if tensor.shape[0] == B and index < 4
                else tensor.reshape(1, -1).expand(B, -1)
                for index, tensor in enumerate(groups)
            ],
            dim=-1,
        )

        torch.testing.assert_close(suffix, expected)

    def test_missing_policy_inputs_are_rejected(self, state, graph, default_config):
        state.policy_inputs = None

        with pytest.raises(ValueError, match=r"populated state\.policy_inputs"):
            build_obs(state, graph, default_config)


# ---------------------------------------------------------------------------
# Tests: action-mask integrity on the scaled ts1 graph
# ---------------------------------------------------------------------------


TS1_CSV_DIR = Path(__file__).resolve().parents[2] / "src" / "scenarios" / "ts1" / "graph"


class TestActionMaskTS1:
    """Invariant 7 (tests/README.md): masks preserve invalid-edge exclusion.

    Baseline coverage in ``test_action_mask_all_ones`` only exercises a graph
    where |F| equals every (e, k) pair, so the all-ones expectation is trivially
    satisfied. ts1 has |F|=375 over 25*40=1000 (e, k) slots, so any future
    change introducing |F| padding or stricter eligibility must surface here.
    """

    @pytest.fixture(params=_available_devices(), ids=lambda d: d.replace(":", ""))
    def ts1_graph(self, request):
        return compile_graph(TS1_CSV_DIR, device=request.param)

    def test_F_equals_eligible_pair_count(self, ts1_graph):
        """|F| must equal the number of True slots in edge_sku_mask."""
        eligible_count = int(ts1_graph.edge_sku_mask.sum().item())
        assert ts1_graph.num_actions == eligible_count
        # Sanity: ts1 has fewer eligible pairs than the dense (E*K) space.
        assert ts1_graph.num_actions < ts1_graph.num_edges * ts1_graph.num_skus

    def test_action_indices_only_index_eligible_pairs(self, ts1_graph):
        """Every (action_edge[i], action_sku[i]) must satisfy edge_sku_mask=True."""
        eligibility = ts1_graph.edge_sku_mask[ts1_graph.action_edge, ts1_graph.action_sku]
        assert eligibility.all(), "action_edge / action_sku reference an ineligible (e, k) pair"

    def test_dense_mask_zero_on_ineligible_pairs(self, ts1_graph):
        """Expanding the |F|-mask back to (E, K) must zero out ineligible pairs."""
        device = ts1_graph.node_types.device
        E = ts1_graph.num_edges
        K = ts1_graph.num_skus
        dense_mask = torch.zeros(E, K, dtype=torch.float32, device=device)
        dense_mask[ts1_graph.action_edge, ts1_graph.action_sku] = 1.0
        # Where edge_sku_mask is False, dense_mask must be 0.
        ineligible = ~ts1_graph.edge_sku_mask
        assert (dense_mask[ineligible] == 0.0).all()
        # And where eligible, dense_mask must be 1.
        assert (dense_mask[ts1_graph.edge_sku_mask] == 1.0).all()


@pytest.mark.parametrize(
    ("graph_dir", "expected_dim"),
    [
        (BASELINE_CSV_DIR, 392),
        (TS1_CSV_DIR, 6156),
    ],
)
def test_policy_input_observation_dimensions_for_maintained_graphs(
    graph_dir: Path,
    expected_dim: int,
) -> None:
    graph = compile_graph(graph_dir, device="cpu")

    assert compute_obs_dim(graph, ObservationConfig()) == expected_dim


# ---------------------------------------------------------------------------
# Tests: normalization
# ---------------------------------------------------------------------------


class TestNormalization:
    """Normalization scales features correctly."""

    def test_infinite_supplier_inventory_is_masked(self, state, graph, default_config):
        N, K = graph.num_nodes, graph.num_skus
        supplier_idx = graph.supplier_mask.nonzero(as_tuple=False).flatten()[0].item()
        state.inventory[:] = 0.0
        state.inventory[:, supplier_idx, :] = INFINITE_SUPPLIER_INVENTORY

        obs = build_obs(state, graph, default_config)
        inv_block = obs[:, : N * K].reshape(B, N, K)
        assert torch.all(inv_block[:, supplier_idx, :] == 0.0)

    def test_finite_supplier_inventory_is_preserved(self, state, graph, default_config):
        N, K = graph.num_nodes, graph.num_skus
        supplier_idx = graph.supplier_mask.nonzero(as_tuple=False).flatten()[0].item()
        state.inventory[:] = 0.0
        state.inventory[:, supplier_idx, :] = 100.0

        obs = build_obs(state, graph, default_config)
        inv_block = obs[:, : N * K].reshape(B, N, K)
        assert torch.all(inv_block[:, supplier_idx, :] == 100.0)

    def test_infinite_supplier_inventory_mask_can_be_disabled(self, state, graph):
        N, K = graph.num_nodes, graph.num_skus
        supplier_idx = graph.supplier_mask.nonzero(as_tuple=False).flatten()[0].item()
        state.inventory[:] = 0.0
        state.inventory[:, supplier_idx, :] = INFINITE_SUPPLIER_INVENTORY
        config = ObservationConfig(mask_infinite_supplier_inventory=False)

        obs = build_obs(state, graph, config)
        inv_block = obs[:, : N * K].reshape(B, N, K)
        assert torch.all(inv_block[:, supplier_idx, :] == INFINITE_SUPPLIER_INVENTORY)

    def test_inventory_scaling(self, state, graph, config_with_normalization):
        N, K = graph.num_nodes, graph.num_skus
        state.inventory[:] = 0.0
        state.inventory[0, 0, 0] = 100.0

        obs = build_obs(state, graph, config_with_normalization)
        inv_block = obs[:, : N * K]
        assert inv_block[0, 0] == 1.0  # 100 / 100

    def test_pipeline_scaling(self, state, graph, config_with_normalization):
        N, K = graph.num_nodes, graph.num_skus
        dst_node = 1
        edge_idx = (graph.edge_dst == dst_node).nonzero(as_tuple=False).flatten()
        if len(edge_idx) == 0:
            pytest.skip("No edges to node 1")

        e = edge_idx[0].item()
        state.pipeline[:] = 0.0
        state.pipeline[0, e, 0, 0] = 50.0

        obs = build_obs(state, graph, config_with_normalization)
        pipe_block = obs[:, N * K : 2 * N * K].reshape(B, N, K)
        assert pipe_block[0, dst_node, 0] == 1.0  # 50 / 50

    def test_lost_sales_scaling(self, state, graph, config_with_normalization):
        N, K = graph.num_nodes, graph.num_skus
        state.lost_sales[:] = 0.0
        state.lost_sales[0, 0, 0] = 10.0

        obs = build_obs(state, graph, config_with_normalization)
        lost_start = 2 * N * K
        N_ret = int(graph.retailer_mask.sum().item())
        lost_block = obs[:, lost_start : lost_start + N_ret * K]
        assert lost_block[0, 0] == 1.0  # 10 / 10


# ---------------------------------------------------------------------------
# Tests: no future information leakage
# ---------------------------------------------------------------------------


class TestNoLeakage:
    """Observation includes forecasts, but not realized simulator demand."""

    def test_equal_pipeline_totals_can_have_unequal_next_arrivals(
        self, state, graph, default_config
    ):
        """Realized arrival buckets remain hidden behind pipeline totals."""
        edge = 0
        sku = 0
        destination = int(graph.edge_dst[edge].item())
        state.pipeline[:] = 0.0
        state.pipeline[0, edge, sku, 0] = 5.0
        state.pipeline[1, edge, sku, 1] = 5.0

        obs = build_obs(state, graph, default_config)
        torch.testing.assert_close(obs[0], obs[1])

        lt_path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
        with open(lt_path) as f:
            lt_config = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lead_time_module = LeadTimeModule(lt_config, graph, device=_dev(graph))

        dm_path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
        with open(dm_path) as f:
            dm_config = ActualDemandConfig.model_validate(yaml.safe_load(f))
        demand_sampler = DemandSampler(dm_config, graph, device=_dev(graph))

        sim_step(
            state=state,
            actions=torch.zeros(B, graph.num_actions, device=_dev(graph)),
            graph=graph,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            episode_length=30,
            demand_override=torch.zeros(
                B,
                int(graph.retailer_mask.sum().item()),
                graph.num_skus,
                device=_dev(graph),
            ),
        )

        assert state.inventory_after_arrivals[0, destination, sku] == 5.0
        assert state.inventory_after_arrivals[1, destination, sku] == 0.0

    def test_demand_not_in_obs(self, state, graph, default_config):
        """Changing realized demand should not change the observation."""
        obs1 = build_obs(state, graph, default_config)

        state.demand[:] = 999.0
        obs2 = build_obs(state, graph, default_config)

        assert torch.equal(obs1, obs2)

    def test_obs_only_uses_documented_state(self, state, graph, default_config):
        """Undocumented transition fields do not affect the observation."""
        # Modify fields that should NOT affect obs
        state.costs[:] = 999.0
        state.realized_shipments[:] = 999.0
        state.cumulative_cost[:] = 999.0

        obs = build_obs(state, graph, default_config)
        # The fixture also supplies a zero-valued policy snapshot.
        assert (obs == 0.0).all()


# ---------------------------------------------------------------------------
# Tests: integration with simulator step
# ---------------------------------------------------------------------------


class TestIntegration:
    """Observation changes correctly after a simulator step."""

    def test_obs_changes_after_step(self, graph):
        """Obs is different after a sim step with demand."""
        dev = str(_dev(graph))
        state = SimState.zeros(B, graph, L_MAX, dev)
        # Give some initial inventory so lost sales can occur
        state.inventory[:] = 100.0

        lt_path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
        with open(lt_path) as f:
            lt_config = ActualLeadTimeConfig.model_validate(yaml.safe_load(f))
        lt_mod = LeadTimeModule(lt_config, graph, device=dev)

        dm_path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
        with open(dm_path) as f:
            dm_config = ActualDemandConfig.model_validate(yaml.safe_load(f))
        dm_sampler = DemandSampler(dm_config, graph, device=dev)

        cost_path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
        with open(cost_path) as f:
            cost_config = ObjectiveConfig.model_validate(yaml.safe_load(f))
        cost_mod = CostModule(cost_config, graph, device=dev)
        state.policy_inputs = _constant_policy_inputs(state, graph, 0.0)

        config = ObservationConfig(episode_length=30)
        obs_before = build_obs(state, graph, config).clone()

        gen = torch.Generator(device=dev)
        gen.manual_seed(42)
        action = torch.zeros(B, graph.num_actions, device=dev)
        sim_step(
            state=state,
            actions=action,
            graph=graph,
            demand_sampler=dm_sampler,
            lead_time_module=lt_mod,
            episode_length=30,
            cost_module=cost_mod,
            generator=gen,
        )

        obs_after = build_obs(state, graph, config)
        assert not torch.equal(obs_before, obs_after)


# ---------------------------------------------------------------------------
# GPU smoke
# ---------------------------------------------------------------------------


@pytest.mark.gpu
class TestGPUSmoke:
    """GPU-specific observation tests."""

    def test_obs_on_gpu(self, gpu_device):
        graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
        state = SimState.zeros(B, graph, L_MAX, gpu_device)
        state.policy_inputs = _constant_policy_inputs(state, graph, 0.0)
        config = ObservationConfig()
        obs = build_obs(state, graph, config)
        assert obs.device.type == "cuda"
        assert obs.shape == (B, compute_obs_dim(graph, config))
