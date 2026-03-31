"""Tests for the (s, S) baseline replenishment policy.

Covers:
- Inventory position computation
- Order triggering (IP < s) and suppression (IP >= s)
- Order quantity (S - IP)
- Primary inbound edge routing
- Batched operation
- Edge bound clipping
- Config validation (s >= S rejection)
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inventory_lab.config.policy import SSNodeParams, SSPolicyConfig, SSSkuParams
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies.ss_policy import (
    SSPolicy,
    _build_primary_action_map,
    _compute_inventory_position,
)
from inventory_lab.sim.state import SimState

BASELINE_CSV_DIR = Path(__file__).parent.parent / "configs" / "networks" / "baseline_structure"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=["cpu", "cuda:0"], ids=["cpu", "cuda"])
def graph(request):
    """Compile the baseline graph on the requested device."""
    device = request.param
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return compile_graph(BASELINE_CSV_DIR, device=device)


@pytest.fixture
def ss_config() -> SSPolicyConfig:
    """Baseline (s,S) policy config."""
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


@pytest.fixture
def state(graph) -> SimState:
    """Zero-initialised state with B=4."""
    return SimState.zeros(batch_size=4, graph=graph, L_max=5, device=graph.device)


# ---------------------------------------------------------------------------
# Inventory Position
# ---------------------------------------------------------------------------


class TestInventoryPosition:
    """Test IP = on-hand + sum of inbound pipeline."""

    def test_zero_state_gives_zero_ip(self, state, graph):
        ip = _compute_inventory_position(state, graph)
        assert ip.shape == state.inventory.shape
        assert (ip == 0).all()

    def test_onhand_only(self, state, graph):
        """IP equals on-hand when pipeline is empty."""
        state.inventory[:] = 10.0
        ip = _compute_inventory_position(state, graph)
        torch.testing.assert_close(ip, state.inventory)

    def test_pipeline_adds_to_ip(self, state, graph):
        """Pipeline inbound contributes to destination node IP."""
        # Put 5 units in pipeline on edge 0 (supplier->warehouse_0),
        # SKU 0, lead-time bucket 2
        state.pipeline[:, 0, 0, 2] = 5.0

        ip = _compute_inventory_position(state, graph)

        # Edge 0 destination is warehouse_0 (node index 1)
        dst_idx = graph.edge_dst[0].item()
        assert ip[0, dst_idx, 0].item() == 5.0

        # Source node (supplier_0) should not get pipeline contribution
        src_idx = graph.edge_src[0].item()
        assert ip[0, src_idx, 0].item() == 0.0

    def test_multiple_inbound_edges_sum(self, state, graph):
        """Node with multiple inbound edges sums all pipeline contributions."""
        # retailer_0 has inbound edges E-3 and E-7
        # Find their edge indices
        e3_idx = graph.edge_id_to_idx.get("E-3")
        e7_idx = graph.edge_id_to_idx.get("E-7")
        assert e3_idx is not None and e7_idx is not None

        # SKU 0 (1001) is eligible on both E-3 and E-7
        state.pipeline[:, e3_idx, 0, 0] = 10.0
        state.pipeline[:, e7_idx, 0, 1] = 7.0

        ip = _compute_inventory_position(state, graph)

        retailer_0_idx = graph.edge_dst[e3_idx].item()
        assert ip[0, retailer_0_idx, 0].item() == 17.0

    def test_pipeline_sums_across_buckets(self, state, graph):
        """All lead-time buckets contribute to IP."""
        state.pipeline[:, 0, 0, :] = 3.0  # 3 units in each of 5 buckets
        ip = _compute_inventory_position(state, graph)

        dst_idx = graph.edge_dst[0].item()
        assert ip[0, dst_idx, 0].item() == 15.0  # 3 * 5 buckets


# ---------------------------------------------------------------------------
# Order Triggering
# ---------------------------------------------------------------------------


class TestOrderTriggering:
    """Test that orders fire when IP < s and don't fire when IP >= s."""

    def test_orders_when_ip_below_s(self, policy, state, graph):
        """All nodes start with IP=0 < s, so all should order."""
        actions = policy(state)
        assert actions.shape == (4, graph.num_actions)
        # At least some actions should be non-zero
        assert (actions > 0).any()

    def test_no_orders_when_ip_above_S(self, policy, state, graph):
        """When inventory is above S everywhere, no orders should fire."""
        state.inventory[:] = 1000.0
        actions = policy(state)
        assert (actions == 0).all()

    def test_no_orders_when_ip_equals_s(self, policy, state, graph, ss_config):
        """When IP exactly equals s, no order fires (condition is IP < s, strict)."""
        # Set warehouse_0 inventory to exactly s=120 for all SKUs
        wh0_idx = None
        for idx, name in graph.node_idx_to_name.items():
            if name == "warehouse_0":
                wh0_idx = idx
                break
        assert wh0_idx is not None

        state.inventory[:, wh0_idx, :] = 120.0  # s = 120

        # Also set other nodes high to suppress their orders
        for idx, name in graph.node_idx_to_name.items():
            if name != "warehouse_0":
                state.inventory[:, idx, :] = 1000.0

        actions = policy(state)
        # warehouse_0's primary edge actions should all be zero
        assert (actions == 0).all()

    def test_orders_when_ip_just_below_s(self, policy, state, graph, ss_config):
        """IP = s - 1 should trigger an order."""
        # Set everything high except warehouse_0
        state.inventory[:] = 1000.0

        wh0_idx = None
        for idx, name in graph.node_idx_to_name.items():
            if name == "warehouse_0":
                wh0_idx = idx
                break

        state.inventory[:, wh0_idx, :] = 119.0  # s=120, so 119 < 120

        actions = policy(state)
        # Should have some non-zero actions for warehouse_0's primary edge
        assert (actions > 0).any()


# ---------------------------------------------------------------------------
# Order Quantity
# ---------------------------------------------------------------------------


class TestOrderQuantity:
    """Test that order quantity = S - IP."""

    def test_order_quantity_equals_S_minus_IP(self, policy, state, graph, ss_config):
        """With zero inventory, order qty should be S for each node/SKU."""
        # Suppress all orders except retailer_0
        state.inventory[:] = 1000.0

        r0_idx = None
        for idx, name in graph.node_idx_to_name.items():
            if name == "retailer_0":
                r0_idx = idx
                break
        assert r0_idx is not None

        ip_value = 30.0  # below s=50
        state.inventory[:, r0_idx, :] = ip_value

        actions = policy(state)
        expected_qty = 150.0 - ip_value  # S - IP = 120

        # Find the primary action indices for retailer_0
        primary_map = policy._primary_action_idx
        for k in range(graph.num_skus):
            act_idx = primary_map[r0_idx, k].item()
            if act_idx >= 0:
                assert actions[0, act_idx].item() == pytest.approx(expected_qty)

    def test_order_quantity_with_pipeline(self, policy, state, graph, ss_config):
        """Pipeline inventory increases IP, reducing order quantity."""
        state.inventory[:] = 1000.0

        r0_idx = None
        for idx, name in graph.node_idx_to_name.items():
            if name == "retailer_0":
                r0_idx = idx
                break

        # Set retailer_0 on-hand to 20, pipeline to 10 -> IP = 30 < s=50
        state.inventory[:, r0_idx, :] = 20.0

        # Find an inbound edge for retailer_0
        e3_idx = graph.edge_id_to_idx["E-3"]
        state.pipeline[:, e3_idx, :, 0] = 10.0  # 10 units arriving next period

        actions = policy(state)
        expected_qty = 150.0 - 30.0  # S - (20 + 10) = 120

        primary_map = policy._primary_action_idx
        for k in range(graph.num_skus):
            act_idx = primary_map[r0_idx, k].item()
            if act_idx >= 0:
                assert actions[0, act_idx].item() == pytest.approx(expected_qty)


# ---------------------------------------------------------------------------
# Primary Edge Routing
# ---------------------------------------------------------------------------


class TestPrimaryEdgeRouting:
    """Test that orders route to the correct primary inbound edge."""

    def test_primary_edges_match_data_contract(self, graph, ss_config):
        """Primary edges match the table in docs/data_contract.md.

        The data contract specifies the primary inbound edge per node.
        For SKUs eligible on both the primary and alternative edges,
        the primary edge wins. For SKUs eligible on only one edge,
        that edge is the only option (regardless of its priority).
        """
        primary_map = _build_primary_action_map(ss_config, graph)

        # Expected primary inbound edges per data contract:
        # warehouse_0 -> E-1 (from supplier)
        # warehouse_1 -> E-2 (from supplier)
        # retailer_0  -> E-3 (from warehouse_0)
        # retailer_1  -> E-5 (from warehouse_1)
        expected_primary = {
            "warehouse_0": "E-1",
            "warehouse_1": "E-2",
            "retailer_0": "E-3",
            "retailer_1": "E-5",
        }

        for node_name, primary_edge_id in expected_primary.items():
            n_idx = None
            for idx, name in graph.node_idx_to_name.items():
                if name == node_name:
                    n_idx = idx
                    break
            assert n_idx is not None, f"Node {node_name} not found"

            primary_e_idx = graph.edge_id_to_idx[primary_edge_id]

            # Get all inbound edges for this node
            inbound = graph.inbound_edges[n_idx]
            valid_inbound = inbound[inbound >= 0].tolist()

            for k in range(graph.num_skus):
                act_idx = primary_map[n_idx, k].item()
                if act_idx < 0:
                    continue
                actual_edge = graph.action_edge[act_idx].item()

                # If this SKU is eligible on the primary edge, it must
                # route there. If only eligible on an alternative, that's ok.
                if graph.edge_sku_mask[primary_e_idx, k]:
                    assert actual_edge == primary_e_idx, (
                        f"{node_name} SKU {k}: eligible on primary edge "
                        f"{primary_edge_id} but routed to edge idx {actual_edge}"
                    )
                else:
                    # SKU only available on alternative edge(s) — just
                    # verify it routes to a valid inbound edge
                    assert actual_edge in valid_inbound, (
                        f"{node_name} SKU {k}: routed to non-inbound edge "
                        f"{actual_edge}"
                    )

    def test_no_orders_on_lateral_edges(self, policy, state, graph):
        """(s,S) policy should not place orders on lateral transfer edges.

        E-6 (warehouse_0->warehouse_1) is a lateral transfer.
        E-7 (warehouse_1->retailer_0) is an alternative delivery edge.
        E-4 (warehouse_0->retailer_1) is alternative for retailer_1,
        but may carry orders for SKUs not eligible on E-5 (the primary).
        """
        actions = policy(state)  # IP=0 < all s, so orders fire

        # E-6 should always be zero — lateral transfer not used by (s,S)
        e6_idx = graph.edge_id_to_idx["E-6"]
        e6_actions = (graph.action_edge == e6_idx)
        if e6_actions.any():
            assert (actions[:, e6_actions] == 0).all(), (
                "Non-zero action on lateral transfer edge E-6"
            )

        # E-7 should always be zero — alternative delivery, retailer_0's
        # primary is E-3
        e7_idx = graph.edge_id_to_idx["E-7"]
        e7_actions = (graph.action_edge == e7_idx)
        if e7_actions.any():
            assert (actions[:, e7_actions] == 0).all(), (
                "Non-zero action on alternative edge E-7"
            )

        # E-4: for SKUs also eligible on E-5 (primary for retailer_1),
        # E-4 should carry zero. For SKUs only on E-4, it's the only option.
        e4_idx = graph.edge_id_to_idx["E-4"]
        e5_idx = graph.edge_id_to_idx["E-5"]
        for k in range(graph.num_skus):
            if graph.edge_sku_mask[e5_idx, k] and graph.edge_sku_mask[e4_idx, k]:
                # Both edges eligible — primary (E-5) should be used, not E-4
                # Find the action index for (E-4, k)
                e4_k_mask = (graph.action_edge == e4_idx) & (graph.action_sku == k)
                if e4_k_mask.any():
                    assert (actions[:, e4_k_mask] == 0).all(), (
                        f"SKU {k} eligible on primary E-5 but ordered on E-4"
                    )

    def test_supplier_does_not_order(self, policy, state, graph):
        """Supplier node should not generate any orders."""
        # Supplier has no inbound edges, so no actions should be placed
        # targeting supplier as destination
        sup_idx = None
        for idx, name in graph.node_idx_to_name.items():
            if name == "supplier_0":
                sup_idx = idx
                break
        # No inbound edges for supplier, so primary_action_idx should be -1
        assert (policy._primary_action_idx[sup_idx, :] == -1).all()


# ---------------------------------------------------------------------------
# Batched Operation
# ---------------------------------------------------------------------------


class TestBatchedOperation:
    """Test that the policy operates correctly across batched environments."""

    def test_different_envs_get_different_actions(self, policy, state, graph):
        """Environments with different inventory get different actions."""
        B = state.inventory.shape[0]
        assert B >= 2

        # Env 0: low inventory (orders fire)
        state.inventory[0, :, :] = 0.0
        # Env 1: high inventory (no orders)
        state.inventory[1, :, :] = 1000.0

        actions = policy(state)

        assert (actions[0] > 0).any(), "Env 0 should have orders"
        assert (actions[1] == 0).all(), "Env 1 should have no orders"

    def test_batch_consistency(self, policy, state, graph):
        """Same inventory across batch produces identical actions."""
        state.inventory[:] = 25.0
        actions = policy(state)

        # All batch elements should be identical
        for b in range(1, state.inventory.shape[0]):
            torch.testing.assert_close(actions[0], actions[b])

    def test_large_batch(self, graph, ss_config):
        """Policy works with a larger batch size."""
        state = SimState.zeros(batch_size=64, graph=graph, L_max=5, device=graph.device)
        policy = SSPolicy(ss_config, graph)
        actions = policy(state)
        assert actions.shape == (64, graph.num_actions)


# ---------------------------------------------------------------------------
# Edge Bound Clipping
# ---------------------------------------------------------------------------


class TestEdgeBoundClipping:
    """Test that actions are clipped to edge max shipment bounds."""

    def test_actions_within_max_bounds(self, policy, state, graph):
        """All actions should be <= edge max shipment quantity."""
        actions = policy(state)

        for f_idx in range(graph.num_actions):
            e_idx = graph.action_edge[f_idx].item()
            max_ship = graph.edge_ship_bounds[e_idx, 1].item()
            if max_ship < float("inf"):
                assert actions[:, f_idx].max().item() <= max_ship + 1e-6


# ---------------------------------------------------------------------------
# Config Validation
# ---------------------------------------------------------------------------


class TestConfigValidation:
    """Test that invalid configs are rejected."""

    def test_s_ge_S_rejected(self):
        """s >= S should raise ValidationError."""
        with pytest.raises(ValueError, match="s must be strictly less than S"):
            SSNodeParams(s=100, S=100)

        with pytest.raises(ValueError, match="s must be strictly less than S"):
            SSNodeParams(s=200, S=100)

    def test_valid_config_accepted(self):
        SSNodeParams(s=50, S=100)  # should not raise


class TestPerSkuThresholds:
    """Test SKU-specific threshold behavior at the same node."""

    def test_sku_specific_thresholds_change_actions(self, graph, state):
        cfg = SSPolicyConfig(
            name="per_sku",
            family="sS",
            inventory_position_definition="on_hand_plus_pipeline",
            parameters={
                "retailer_0": SSNodeParams(
                    per_sku={
                        1001: SSSkuParams(s=10, S=40),
                        1002: SSSkuParams(s=80, S=120),
                    }
                )
            },
        )
        policy = SSPolicy(cfg, graph)

        r0_idx = next(i for i, n in graph.node_idx_to_name.items() if n == "retailer_0")
        sku_1001 = graph.sku_id_to_idx[1001]
        sku_1002 = graph.sku_id_to_idx[1002]

        # Same inventory value for both SKUs: one should trigger and one should not.
        state.inventory[:] = 1000.0
        state.inventory[:, r0_idx, sku_1001] = 20.0  # >= s=10 -> no order
        state.inventory[:, r0_idx, sku_1002] = 20.0  # < s=80 -> order

        actions = policy(state)
        primary = policy._primary_action_idx
        a1 = primary[r0_idx, sku_1001].item()
        a2 = primary[r0_idx, sku_1002].item()
        assert a1 >= 0 and a2 >= 0

        assert actions[0, a1].item() == pytest.approx(0.0)
        assert actions[0, a2].item() > 0.0


# ---------------------------------------------------------------------------
# Output Shape and Device
# ---------------------------------------------------------------------------


class TestOutputProperties:
    """Test action tensor shape, dtype, and device."""

    def test_output_shape(self, policy, state, graph):
        actions = policy(state)
        assert actions.shape == (state.inventory.shape[0], graph.num_actions)

    def test_output_dtype(self, policy, state, graph):
        actions = policy(state)
        assert actions.dtype == torch.float32

    def test_output_device(self, policy, state, graph):
        actions = policy(state)
        assert actions.device == state.inventory.device

    def test_output_nonnegative(self, policy, state, graph):
        actions = policy(state)
        assert (actions >= 0).all()


# ---------------------------------------------------------------------------
# Code review fix: unknown node names raise ValueError
# ---------------------------------------------------------------------------


class TestUnknownNodeRaises:
    """SSPolicy must raise on unknown node names in config parameters."""

    def test_unknown_node_in_parameters_raises(self, graph):
        bad_config = SSPolicyConfig(
            name="bad",
            family="sS",
            inventory_position_definition="on_hand_plus_pipeline",
            parameters={
                "nonexistent_node": SSNodeParams(s=10, S=50),
            },
        )
        with pytest.raises(ValueError, match="not found in compiled graph"):
            SSPolicy(bad_config, graph)
