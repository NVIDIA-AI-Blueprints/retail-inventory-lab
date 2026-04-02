"""Tests for Phase 1B: Graph-to-Tensor Compiler.

Acceptance criteria (from PLAN.md):
- Baseline-structure CSVs compile to N=5, E=7, K=10, |F|=37.
- Arbitrary node ordering in CSVs produces stable indexed mapping.
- Invalid edge endpoints raise a compiler error.
- Unit tests pass.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import pytest

from inventory_lab.graph import (
    LANE_TYPE_DELIVERY,
    LANE_TYPE_INBOUND,
    LANE_TYPE_TRANSFER,
    NODE_TYPE_RETAILER,
    NODE_TYPE_SUPPLIER,
    NODE_TYPE_WAREHOUSE,
    CompiledGraph,
    compile_graph,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BASELINE_CSV_DIR = Path(__file__).parent.parent / "configs" / "networks" / "baseline_structure"


@pytest.fixture(scope="module")
def baseline_graph() -> CompiledGraph:
    """Compile the baseline-structure graph on CPU."""
    return compile_graph(BASELINE_CSV_DIR, device="cpu")


# ---------------------------------------------------------------------------
# Dimension checks
# ---------------------------------------------------------------------------


class TestBaselineDimensions:
    def test_num_nodes(self, baseline_graph):
        assert baseline_graph.num_nodes == 5

    def test_num_edges(self, baseline_graph):
        assert baseline_graph.num_edges == 7

    def test_num_skus(self, baseline_graph):
        assert baseline_graph.num_skus == 10

    def test_num_actions(self, baseline_graph):
        assert baseline_graph.num_actions == 37

    def test_node_types_shape(self, baseline_graph):
        assert baseline_graph.node_types.shape == (5,)

    def test_edge_src_shape(self, baseline_graph):
        assert baseline_graph.edge_src.shape == (7,)

    def test_edge_dst_shape(self, baseline_graph):
        assert baseline_graph.edge_dst.shape == (7,)

    def test_edge_sku_mask_shape(self, baseline_graph):
        assert baseline_graph.edge_sku_mask.shape == (7, 10)

    def test_action_edge_shape(self, baseline_graph):
        assert baseline_graph.action_edge.shape == (37,)

    def test_action_sku_shape(self, baseline_graph):
        assert baseline_graph.action_sku.shape == (37,)

    def test_edge_costs_shape(self, baseline_graph):
        assert baseline_graph.edge_costs.shape == (7, 10)

    def test_edge_ship_bounds_shape(self, baseline_graph):
        assert baseline_graph.edge_ship_bounds.shape == (7, 2)

    def test_retailer_mask_shape(self, baseline_graph):
        assert baseline_graph.retailer_mask.shape == (5,)

    def test_supplier_mask_shape(self, baseline_graph):
        assert baseline_graph.supplier_mask.shape == (5,)


# ---------------------------------------------------------------------------
# Node type correctness
# ---------------------------------------------------------------------------


class TestNodeTypes:
    """Verify node tensor indices match data_contract.md table."""

    def test_node_id_1_is_supplier(self, baseline_graph):
        idx = baseline_graph.node_id_to_idx[1]
        assert baseline_graph.node_types[idx].item() == NODE_TYPE_SUPPLIER

    def test_node_id_2_is_warehouse(self, baseline_graph):
        idx = baseline_graph.node_id_to_idx[2]
        assert baseline_graph.node_types[idx].item() == NODE_TYPE_WAREHOUSE

    def test_node_id_3_is_warehouse(self, baseline_graph):
        idx = baseline_graph.node_id_to_idx[3]
        assert baseline_graph.node_types[idx].item() == NODE_TYPE_WAREHOUSE

    def test_node_id_4_is_retailer(self, baseline_graph):
        idx = baseline_graph.node_id_to_idx[4]
        assert baseline_graph.node_types[idx].item() == NODE_TYPE_RETAILER

    def test_node_id_5_is_retailer(self, baseline_graph):
        idx = baseline_graph.node_id_to_idx[5]
        assert baseline_graph.node_types[idx].item() == NODE_TYPE_RETAILER

    def test_retailer_mask_count(self, baseline_graph):
        assert baseline_graph.retailer_mask.sum().item() == 2

    def test_supplier_mask_count(self, baseline_graph):
        assert baseline_graph.supplier_mask.sum().item() == 1

    def test_node_tensor_index_order(self, baseline_graph):
        """Nodes are indexed 0..N-1 sorted by node_id per data_contract."""
        # node_id 1 -> idx 0, 2 -> 1, 3 -> 2, 4 -> 3, 5 -> 4
        expected = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
        assert baseline_graph.node_id_to_idx == expected


# ---------------------------------------------------------------------------
# SKU index ordering
# ---------------------------------------------------------------------------


class TestSKUOrdering:
    def test_sku_ids_sorted(self, baseline_graph):
        """SKU indices must be assigned by sorted sku_id."""
        mapping = baseline_graph.sku_id_to_idx
        # sorted sku_ids: 1001..1010
        expected_ids = list(range(1001, 1011))
        assert list(mapping.keys()) == expected_ids
        assert list(mapping.values()) == list(range(10))

    def test_num_unique_skus(self, baseline_graph):
        assert len(baseline_graph.sku_id_to_idx) == 10


# ---------------------------------------------------------------------------
# Edge topology
# ---------------------------------------------------------------------------


class TestEdgeTopology:
    def test_e1_supplier_to_warehouse0(self, baseline_graph):
        """E-1: supplier_0 (node_id=1) -> warehouse_0 (node_id=2)."""
        e = baseline_graph.edge_id_to_idx["E-1"]
        src = baseline_graph.edge_src[e].item()
        dst = baseline_graph.edge_dst[e].item()
        assert src == baseline_graph.node_id_to_idx[1]
        assert dst == baseline_graph.node_id_to_idx[2]

    def test_e6_is_transfer(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-6"]
        assert baseline_graph.lane_types[e].item() == LANE_TYPE_TRANSFER

    def test_e1_is_inbound(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-1"]
        assert baseline_graph.lane_types[e].item() == LANE_TYPE_INBOUND

    def test_e3_is_delivery(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-3"]
        assert baseline_graph.lane_types[e].item() == LANE_TYPE_DELIVERY

    def test_all_lane_types_valid(self, baseline_graph):
        valid = {LANE_TYPE_INBOUND, LANE_TYPE_DELIVERY, LANE_TYPE_TRANSFER}
        for v in baseline_graph.lane_types.tolist():
            assert v in valid


# ---------------------------------------------------------------------------
# edge_sku_mask correctness (per data_contract.md per-edge eligible SKU counts)
# ---------------------------------------------------------------------------


class TestEdgeSKUMask:
    def test_e1_has_9_eligible_skus(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-1"]
        assert baseline_graph.edge_sku_mask[e].sum().item() == 9

    def test_e2_has_6_eligible_skus(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-2"]
        assert baseline_graph.edge_sku_mask[e].sum().item() == 6

    def test_e3_has_5_eligible_skus(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-3"]
        assert baseline_graph.edge_sku_mask[e].sum().item() == 5

    def test_e4_has_5_eligible_skus(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-4"]
        assert baseline_graph.edge_sku_mask[e].sum().item() == 5

    def test_e5_has_5_eligible_skus(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-5"]
        assert baseline_graph.edge_sku_mask[e].sum().item() == 5

    def test_e6_has_5_eligible_skus(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-6"]
        assert baseline_graph.edge_sku_mask[e].sum().item() == 5

    def test_e7_has_2_eligible_skus(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-7"]
        assert baseline_graph.edge_sku_mask[e].sum().item() == 2

    def test_total_eligible_pairs(self, baseline_graph):
        assert baseline_graph.edge_sku_mask.sum().item() == 37

    def test_e1_does_not_carry_sku_1008(self, baseline_graph):
        """SKU 1008 is NOT eligible on E-1 per data_contract."""
        e = baseline_graph.edge_id_to_idx["E-1"]
        k = baseline_graph.sku_id_to_idx[1008]
        assert not baseline_graph.edge_sku_mask[e, k].item()

    def test_e2_carries_sku_1008(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-2"]
        k = baseline_graph.sku_id_to_idx[1008]
        assert baseline_graph.edge_sku_mask[e, k].item()


# ---------------------------------------------------------------------------
# action_map consistency
# ---------------------------------------------------------------------------


class TestActionMap:
    def test_action_count_equals_num_actions(self, baseline_graph):
        assert len(baseline_graph.action_edge) == baseline_graph.num_actions
        assert len(baseline_graph.action_sku) == baseline_graph.num_actions

    def test_all_action_edges_eligible(self, baseline_graph):
        """Every (action_edge[f], action_sku[f]) pair must be in edge_sku_mask."""
        for f in range(baseline_graph.num_actions):
            e = baseline_graph.action_edge[f].item()
            k = baseline_graph.action_sku[f].item()
            assert baseline_graph.edge_sku_mask[e, k].item(), f"pair ({e},{k}) not eligible"

    def test_action_map_covers_all_eligible(self, baseline_graph):
        """action_map must cover exactly all True cells in edge_sku_mask."""
        pairs_from_map = set(
            zip(
                baseline_graph.action_edge.tolist(),
                baseline_graph.action_sku.tolist(),
                strict=True,
            )
        )
        E, K = baseline_graph.edge_sku_mask.shape
        pairs_from_mask = {
            (e, k)
            for e in range(E)
            for k in range(K)
            if baseline_graph.edge_sku_mask[e, k].item()
        }
        assert pairs_from_map == pairs_from_mask

    def test_action_map_sorted_by_edge_then_sku(self, baseline_graph):
        edges = baseline_graph.action_edge.tolist()
        skus = baseline_graph.action_sku.tolist()
        pairs = list(zip(edges, skus, strict=True))
        assert pairs == sorted(pairs)


# ---------------------------------------------------------------------------
# Padded adjacency
# ---------------------------------------------------------------------------


class TestAdjacency:
    def test_inbound_shape(self, baseline_graph):
        N = baseline_graph.num_nodes
        assert baseline_graph.inbound_edges.shape[0] == N

    def test_outbound_shape(self, baseline_graph):
        N = baseline_graph.num_nodes
        assert baseline_graph.outbound_edges.shape[0] == N

    def test_supplier_has_no_inbound(self, baseline_graph):
        """Supplier (node_id=1, idx=0) should have no inbound edges."""
        idx = baseline_graph.node_id_to_idx[1]
        inbound = baseline_graph.inbound_edges[idx]
        assert (inbound == -1).all().item()

    def test_retailer0_has_inbound_edges(self, baseline_graph):
        """retailer_0 (node_id=4) should have inbound edges (E-3 and E-7)."""
        idx = baseline_graph.node_id_to_idx[4]
        inbound = baseline_graph.inbound_edges[idx]
        valid = inbound[inbound != -1]
        assert len(valid) == 2

    def test_supplier_has_outbound_edges(self, baseline_graph):
        idx = baseline_graph.node_id_to_idx[1]
        outbound = baseline_graph.outbound_edges[idx]
        valid = outbound[outbound != -1]
        assert len(valid) == 2  # E-1 and E-2

    def test_padding_value_is_minus_one(self, baseline_graph):
        # Padding sentinel must be -1
        assert (baseline_graph.inbound_edges >= -1).all()
        assert (baseline_graph.outbound_edges >= -1).all()


# ---------------------------------------------------------------------------
# Cost / bounds tensors
# ---------------------------------------------------------------------------


class TestCostAndBounds:
    def test_edge_costs_all_positive(self, baseline_graph):
        mask = baseline_graph.edge_sku_mask
        assert (baseline_graph.edge_costs[mask] > 0).all()

    def test_sku_cost_override_on_e3_sku1001(self, baseline_graph):
        """compiled_edge_skus has cost_per_unit=0.6 override for E-3/SKU-1001."""
        e = baseline_graph.edge_id_to_idx["E-3"]
        k = baseline_graph.sku_id_to_idx[1001]
        assert abs(baseline_graph.edge_costs[e, k].item() - 0.6) < 1e-5

    def test_sku_no_override_uses_edge_default(self, baseline_graph):
        """E-3/SKU-1002 has no override; should use edge default 0.75."""
        e = baseline_graph.edge_id_to_idx["E-3"]
        k = baseline_graph.sku_id_to_idx[1002]
        assert abs(baseline_graph.edge_costs[e, k].item() - 0.75) < 1e-5

    def test_edge_ship_bounds_min_leq_max(self, baseline_graph):
        mins = baseline_graph.edge_ship_bounds[:, 0]
        maxs = baseline_graph.edge_ship_bounds[:, 1]
        assert (mins <= maxs).all()

    def test_fixed_costs_shape(self, baseline_graph):
        assert baseline_graph.edge_fixed_costs.shape == (7,)

    def test_fixed_costs_e1(self, baseline_graph):
        e = baseline_graph.edge_id_to_idx["E-1"]
        assert abs(baseline_graph.edge_fixed_costs[e].item() - 100.0) < 1e-5


# ---------------------------------------------------------------------------
# Device placement
# ---------------------------------------------------------------------------


class TestDevicePlacement:
    def test_tensors_on_cpu(self, baseline_graph):
        assert baseline_graph.node_types.device.type == "cpu"
        assert baseline_graph.edge_sku_mask.device.type == "cpu"
        assert baseline_graph.action_edge.device.type == "cpu"


# ---------------------------------------------------------------------------
# Stable ordering with shuffled CSV input
# ---------------------------------------------------------------------------


@pytest.mark.regression
class TestStableOrdering:
    def _write_csv(self, path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def _load_csv(self, path: Path) -> list[dict]:
        rows = []
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rows.append(dict(row))
        return rows

    def test_shuffled_nodes_same_mapping(self):
        """Nodes in reversed order in CSV must produce the same tensor indices."""
        import shutil

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Copy all CSVs
            for fname in [
                "compiled_graphs.csv",
                "compiled_edges.csv",
                "compiled_edge_skus.csv",
                "compiled_capacity_constraints.csv",
                "compiled_capacity_constraint_members.csv",
            ]:
                shutil.copy(BASELINE_CSV_DIR / fname, tmp / fname)

            # Write nodes in reversed order (node_id 5,4,3,2,1)
            nodes = self._load_csv(BASELINE_CSV_DIR / "compiled_nodes.csv")
            nodes_reversed = list(reversed(nodes))
            self._write_csv(tmp / "compiled_nodes.csv", nodes_reversed)

            g = compile_graph(tmp, device="cpu")

        # The mapping must still be sorted by node_id
        expected = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
        assert g.node_id_to_idx == expected

    def test_shuffled_edges_consistent_action_map(self):
        """Shuffled edge CSV must produce same (edge,sku) eligible pairs total."""
        import shutil

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for fname in [
                "compiled_graphs.csv",
                "compiled_nodes.csv",
                "compiled_edge_skus.csv",
                "compiled_capacity_constraints.csv",
                "compiled_capacity_constraint_members.csv",
            ]:
                shutil.copy(BASELINE_CSV_DIR / fname, tmp / fname)

            edges = self._load_csv(BASELINE_CSV_DIR / "compiled_edges.csv")
            # Shuffle by reversing
            edges_reversed = list(reversed(edges))
            self._write_csv(tmp / "compiled_edges.csv", edges_reversed)

            g = compile_graph(tmp, device="cpu")

        assert g.num_edges == 7
        assert g.num_actions == 37


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


class TestErrorCases:
    def _write_csv(self, path: Path, rows: list[dict]) -> None:
        if not rows:
            path.write_text("")
            return
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def test_invalid_from_node_raises(self):
        """Edge pointing to a non-existent from_node_id must raise ValueError."""
        import shutil

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for fname in [
                "compiled_graphs.csv",
                "compiled_nodes.csv",
                "compiled_edge_skus.csv",
                "compiled_capacity_constraints.csv",
                "compiled_capacity_constraint_members.csv",
            ]:
                shutil.copy(BASELINE_CSV_DIR / fname, tmp / fname)

            # Write edges with a bad from_node_id
            bad_edges = [
                {
                    "compiled_graph_id": "06aa1e76c9bec6aa",
                    "edge_id": "E-1",
                    "lane_id": "1",
                    "from_node_id": "999",  # does not exist
                    "to_node_id": "2",
                    "lane_type": "INBOUND",
                    "transport_mode": "TRUCK",
                    "lead_time_days": "3.0",
                    "cost_per_unit": "1.5",
                    "cost_per_shipment": "100.0",
                    "min_ship_qty": "10.0",
                    "max_ship_qty": "1000.0",
                    "priority_rank": "1",
                    "active_from_ts": "2024-01-01",
                    "active_to_ts": "",
                }
            ]
            self._write_csv(tmp / "compiled_edges.csv", bad_edges)

            with pytest.raises(ValueError, match="from_node_id=999"):
                compile_graph(tmp, device="cpu")

    def test_invalid_to_node_raises(self):
        """Edge pointing to a non-existent to_node_id must raise ValueError."""
        import shutil

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for fname in [
                "compiled_graphs.csv",
                "compiled_nodes.csv",
                "compiled_edge_skus.csv",
                "compiled_capacity_constraints.csv",
                "compiled_capacity_constraint_members.csv",
            ]:
                shutil.copy(BASELINE_CSV_DIR / fname, tmp / fname)

            bad_edges = [
                {
                    "compiled_graph_id": "06aa1e76c9bec6aa",
                    "edge_id": "E-1",
                    "lane_id": "1",
                    "from_node_id": "1",
                    "to_node_id": "888",  # does not exist
                    "lane_type": "INBOUND",
                    "transport_mode": "TRUCK",
                    "lead_time_days": "3.0",
                    "cost_per_unit": "1.5",
                    "cost_per_shipment": "100.0",
                    "min_ship_qty": "10.0",
                    "max_ship_qty": "1000.0",
                    "priority_rank": "1",
                    "active_from_ts": "2024-01-01",
                    "active_to_ts": "",
                }
            ]
            self._write_csv(tmp / "compiled_edges.csv", bad_edges)

            with pytest.raises(ValueError, match="to_node_id=888"):
                compile_graph(tmp, device="cpu")

    def test_missing_csv_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir, pytest.raises(FileNotFoundError):
            compile_graph(tmpdir, device="cpu")

    def test_duplicate_lane_id_raises(self):
        """Duplicate lane_id in compiled_edges.csv must raise ValueError."""
        import shutil

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for fname in [
                "compiled_graphs.csv",
                "compiled_nodes.csv",
                "compiled_edge_skus.csv",
                "compiled_capacity_constraints.csv",
                "compiled_capacity_constraint_members.csv",
            ]:
                shutil.copy(BASELINE_CSV_DIR / fname, tmp / fname)

            # Two edges with same lane_id
            bad_edges = [
                {
                    "compiled_graph_id": "06aa1e76c9bec6aa",
                    "edge_id": "E-1",
                    "lane_id": "1",
                    "from_node_id": "1",
                    "to_node_id": "2",
                    "lane_type": "INBOUND",
                    "transport_mode": "TRUCK",
                    "lead_time_days": "3.0",
                    "cost_per_unit": "1.5",
                    "cost_per_shipment": "100.0",
                    "min_ship_qty": "10.0",
                    "max_ship_qty": "1000.0",
                    "priority_rank": "1",
                    "active_from_ts": "2024-01-01",
                    "active_to_ts": "",
                },
                {
                    "compiled_graph_id": "06aa1e76c9bec6aa",
                    "edge_id": "E-2",
                    "lane_id": "1",  # duplicate
                    "from_node_id": "1",
                    "to_node_id": "3",
                    "lane_type": "INBOUND",
                    "transport_mode": "TRUCK",
                    "lead_time_days": "2.0",
                    "cost_per_unit": "1.0",
                    "cost_per_shipment": "80.0",
                    "min_ship_qty": "5.0",
                    "max_ship_qty": "500.0",
                    "priority_rank": "2",
                    "active_from_ts": "2024-01-01",
                    "active_to_ts": "",
                },
            ]
            self._write_csv(tmp / "compiled_edges.csv", bad_edges)

            with pytest.raises(ValueError, match="Duplicate lane_id=1"):
                compile_graph(tmp, device="cpu")


# ---------------------------------------------------------------------------
# Capacity pools
# ---------------------------------------------------------------------------


class TestCapacityPools:
    def test_capacity_pools_edge_pool_idx_shape(self, baseline_graph):
        assert baseline_graph.capacity_pools.edge_pool_idx.shape == (7,)

    def test_capacity_pools_daily_cap_positive(self, baseline_graph):
        assert (baseline_graph.capacity_pools.pool_daily_cap > 0).all()

    def test_capacity_pools_e3_e4_constrained(self, baseline_graph):
        """E-3 (lane_id=3) and E-4 (lane_id=4) are members of capacity pool 1."""
        e3 = baseline_graph.edge_id_to_idx["E-3"]
        e4 = baseline_graph.edge_id_to_idx["E-4"]
        # Both should be assigned to pool index 0 (the only pool)
        assert baseline_graph.capacity_pools.edge_pool_idx[e3].item() == 0
        assert baseline_graph.capacity_pools.edge_pool_idx[e4].item() == 0

    def test_unconstrained_edge_has_minus_one(self, baseline_graph):
        """E-1 is not a capacity pool member."""
        e1 = baseline_graph.edge_id_to_idx["E-1"]
        assert baseline_graph.capacity_pools.edge_pool_idx[e1].item() == -1

    def test_bucket_daily_caps_shape(self, baseline_graph):
        """Baseline has 1 pool with 4 quarterly buckets."""
        caps = baseline_graph.capacity_pools
        assert caps.pool_bucket_daily_caps.shape == (1, 4)

    def test_bucket_day_boundaries(self, baseline_graph):
        """Bucket boundaries should cover ~365 days."""
        caps = baseline_graph.capacity_pools
        boundaries = caps.bucket_day_boundaries
        assert boundaries.shape == (5,)  # 4 buckets → 5 boundary points
        assert boundaries[0].item() == 0
        assert boundaries[-1].item() == 365  # Q1+Q2+Q3+Q4 = 365 days

    def test_bucket_daily_caps_match_expected(self, baseline_graph):
        """Verify per-bucket daily caps from the CSV data."""
        import pytest
        caps = baseline_graph.capacity_pools
        daily_caps = caps.pool_bucket_daily_caps[0].tolist()
        # All buckets have capacity_value=1e9; durations: Q1=90d, Q2=91d, Q3=92d, Q4=92d
        assert daily_caps[0] == pytest.approx(1e9 / 90, rel=1e-3)
        assert daily_caps[1] == pytest.approx(1e9 / 91, rel=1e-3)
        assert daily_caps[2] == pytest.approx(1e9 / 92, rel=1e-3)
        assert daily_caps[3] == pytest.approx(1e9 / 92, rel=1e-3)

    def test_cycle_length_matches_last_boundary(self, baseline_graph):
        """cycle_length (Python int) must equal bucket_day_boundaries[-1]."""
        caps = baseline_graph.capacity_pools
        assert caps.cycle_length == int(caps.bucket_day_boundaries[-1].item())
        assert isinstance(caps.cycle_length, int)


# ---------------------------------------------------------------------------
# CSV parser robustness (code review fix #6)
# ---------------------------------------------------------------------------


class TestCsvParserRobustness:
    """_read_csv must handle quoted fields and variable column ordering."""

    def test_quoted_fields_parsed(self, tmp_path):
        from inventory_lab.graph.compiler import _read_csv

        csv_file = tmp_path / "test.csv"
        csv_file.write_text(
            'col_a,col_b,col_c\n'
            '1,"hello, world",3\n'
            '4,"quoted ""value""",6\n'
        )
        rows = _read_csv(csv_file)
        assert len(rows) == 2
        assert rows[0]["col_b"] == "hello, world"
        assert rows[1]["col_b"] == 'quoted "value"'

    def test_variable_column_order(self, tmp_path):
        from inventory_lab.graph.compiler import _read_csv

        csv_file = tmp_path / "test.csv"
        csv_file.write_text("col_b,col_a\nval_b,val_a\n")
        rows = _read_csv(csv_file)
        assert rows[0]["col_a"] == "val_a"
        assert rows[0]["col_b"] == "val_b"
