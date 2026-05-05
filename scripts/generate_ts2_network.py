"""Generate the test_structure_2 network artefacts.

Produces:
- configs/networks/test_structure_2/{compiled_graphs, compiled_nodes,
  compiled_edges, compiled_edge_skus, compiled_capacity_constraints,
  compiled_capacity_constraint_members}.csv
- configs/demand/normal_iid_ts2.yaml
- configs/lead_times/fixed_ts2.yaml
- configs/costs/ts2_costs.yaml
- configs/policies/ss_policy_ts2.yaml
- configs/simulator/gpu_batched_ts2.yaml
- configs/training/ppo_small_ts2.yaml
- configs/experiments/ts2_smoke_experiment.yaml
- configs/experiments/ts2_experiment.yaml

The script is deterministic — re-running it overwrites the artefacts with
identical contents. Used during M6 (and to regenerate after changes).

Usage::

    python scripts/generate_ts2_network.py

See ``configs/networks/test_structure_2/README.md`` for the dimension and
memory-budget rationale that this generator embodies.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Constants — SKU groupings, node tiering, edge enumeration
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
NETWORK_DIR = REPO_ROOT / "configs" / "networks" / "test_structure_2"
GRAPH_ID = "ts2_compiled_00000001"
SCENARIO_ID = 3
GRAPH_NAME = "test_structure_2"
COMPILE_TS = "2026-04-25 00:00:00.000000+00:00"
COMPILER_VERSION = "0.1.0"
HORIZON_START = "2025-01-01"
HORIZON_END = "2026-01-01"
ACTIVE_FROM = "2024-01-01"

# SKU groupings (K = 400 total)
CORE_SKUS = list(range(1001, 1041))  # 40 SKUs
REGIONAL_A_SKUS = list(range(1041, 1081))  # 40 SKUs (region 10)
REGIONAL_B_SKUS = list(range(1081, 1121))  # 40 SKUs (region 20)
REGIONAL_C_SKUS = list(range(1121, 1161))  # 40 SKUs (region 30)
SPECIALTY_1_SKUS = list(range(1201, 1321))  # 120 SKUs
SPECIALTY_2_SKUS = list(range(1321, 1441))  # 120 SKUs
ALL_SKUS = (
    CORE_SKUS
    + REGIONAL_A_SKUS
    + REGIONAL_B_SKUS
    + REGIONAL_C_SKUS
    + SPECIALTY_1_SKUS
    + SPECIALTY_2_SKUS
)  # 400 SKUs

assert len(ALL_SKUS) == 400, f"K must be 400, got {len(ALL_SKUS)}"

# Node ID assignment (1..N)
SUPPLIER_ID = 1
PLANT_IDS = [2, 3, 4]  # 3 plants
WAREHOUSE_IDS = [5, 6, 7, 8, 9, 10]  # 6 warehouses
DC_IDS = list(range(11, 23))  # 12 DCs (11..22)
RETAILER_IDS = list(range(23, 83))  # 60 retailers (23..82)

REGION_10 = 10
REGION_20 = 20
REGION_30 = 30

# Region assignment for tier nodes
PLANT_REGION = 0  # central plants — no specific consumer region
WAREHOUSE_REGION = {
    5: REGION_10,
    6: REGION_10,
    7: REGION_20,
    8: REGION_20,
    9: REGION_30,
    10: REGION_30,
}
DC_REGION = {
    11: REGION_10,
    12: REGION_10,
    13: REGION_10,
    14: REGION_10,
    15: REGION_20,
    16: REGION_20,
    17: REGION_20,
    18: REGION_20,
    19: REGION_30,
    20: REGION_30,
    21: REGION_30,
    22: REGION_30,
}
RETAILER_REGION = {
    rid: REGION_10 if rid < 43 else (REGION_20 if rid < 63 else REGION_30) for rid in RETAILER_IDS
}

# Plant SKU assortments (what each plant produces)
PLANT_SKUS = {
    # Counts: 40 + 40 + 120 = 200
    2: CORE_SKUS + REGIONAL_A_SKUS + SPECIALTY_1_SKUS[:120],
    # Counts: 40 + 40 + 40 + 120 = 240
    3: CORE_SKUS + REGIONAL_B_SKUS + SPECIALTY_1_SKUS[80:120] + SPECIALTY_2_SKUS,
    # Counts: 40 + 40 + 80 = 160
    4: CORE_SKUS + REGIONAL_C_SKUS + SPECIALTY_2_SKUS[40:120],
}

# Warehouse SKU assortments (region-specific subset)
# Region 10 (warehouses 5, 6):  core + regA + spec1[1201-1320]   -> 200 SKUs
# Region 20 (warehouses 7, 8):  core + regB + spec1[1281-1320] + spec2[1321-1360] -> 160 SKUs
# Region 30 (warehouses 9, 10): core + regC + spec2[1361-1440]   -> 160 SKUs
WAREHOUSE_SKUS = {
    5: CORE_SKUS + REGIONAL_A_SKUS + SPECIALTY_1_SKUS,
    6: CORE_SKUS + REGIONAL_A_SKUS + SPECIALTY_1_SKUS,
    7: CORE_SKUS + REGIONAL_B_SKUS + SPECIALTY_1_SKUS[80:120] + SPECIALTY_2_SKUS[:40],
    8: CORE_SKUS + REGIONAL_B_SKUS + SPECIALTY_1_SKUS[80:120] + SPECIALTY_2_SKUS[:40],
    9: CORE_SKUS + REGIONAL_C_SKUS + SPECIALTY_2_SKUS[40:120],
    10: CORE_SKUS + REGIONAL_C_SKUS + SPECIALTY_2_SKUS[40:120],
}

# DC SKU assortments — narrower than warehouses (DC is more SKU-curated)
DC_SKUS = {
    # Region 10: core + regA[1041-1060] (20) + spec1[1201-1220] (20) = 80
    11: CORE_SKUS + REGIONAL_A_SKUS[:20] + SPECIALTY_1_SKUS[:20],
    12: CORE_SKUS + REGIONAL_A_SKUS[:20] + SPECIALTY_1_SKUS[:20],
    13: CORE_SKUS + REGIONAL_A_SKUS[:20] + SPECIALTY_1_SKUS[:20],
    14: CORE_SKUS + REGIONAL_A_SKUS[:20] + SPECIALTY_1_SKUS[:20],
    # Region 20: core + regB[1081-1100] (20) + spec1[1281-1300] (10) + spec2[1321-1330] (10) = 80
    15: CORE_SKUS + REGIONAL_B_SKUS[:20] + SPECIALTY_1_SKUS[80:90] + SPECIALTY_2_SKUS[:10],
    16: CORE_SKUS + REGIONAL_B_SKUS[:20] + SPECIALTY_1_SKUS[80:90] + SPECIALTY_2_SKUS[:10],
    17: CORE_SKUS + REGIONAL_B_SKUS[:20] + SPECIALTY_1_SKUS[80:90] + SPECIALTY_2_SKUS[:10],
    18: CORE_SKUS + REGIONAL_B_SKUS[:20] + SPECIALTY_1_SKUS[80:90] + SPECIALTY_2_SKUS[:10],
    # Region 30: core + regC[1121-1140] (20) + spec2[1361-1380] (20) = 80
    19: CORE_SKUS + REGIONAL_C_SKUS[:20] + SPECIALTY_2_SKUS[40:60],
    20: CORE_SKUS + REGIONAL_C_SKUS[:20] + SPECIALTY_2_SKUS[40:60],
    21: CORE_SKUS + REGIONAL_C_SKUS[:20] + SPECIALTY_2_SKUS[40:60],
    22: CORE_SKUS + REGIONAL_C_SKUS[:20] + SPECIALTY_2_SKUS[40:60],
}


def _retailer_assortment(retailer_id: int) -> list[int]:
    """Return the 30-SKU assortment for retailer *retailer_id*.

    Each retailer carries a deterministic slice of:
    - 15 core SKUs (rotating window)
    - 8 regional SKUs (its region's group)
    - 7 specialty SKUs (region-tiered)
    """
    region = RETAILER_REGION[retailer_id]
    # Within-region retailer index 0..19
    if region == REGION_10:
        local_idx = retailer_id - 23
    elif region == REGION_20:
        local_idx = retailer_id - 43
    else:
        local_idx = retailer_id - 63

    # 15 core SKUs (rotating window of 15 out of 40)
    core_offset = (local_idx * 7) % len(CORE_SKUS)
    core_window = [CORE_SKUS[(core_offset + i) % len(CORE_SKUS)] for i in range(15)]

    # 8 regional SKUs (rotating window from the region's regional set,
    # restricted to those carried by the region's DCs)
    if region == REGION_10:
        regional_pool = REGIONAL_A_SKUS[:20]
    elif region == REGION_20:
        regional_pool = REGIONAL_B_SKUS[:20]
    else:
        regional_pool = REGIONAL_C_SKUS[:20]
    reg_offset = (local_idx * 3) % len(regional_pool)
    regional_window = [regional_pool[(reg_offset + i) % len(regional_pool)] for i in range(8)]

    # 7 specialty SKUs (from the region's specialty subset)
    if region == REGION_10:
        spec_pool = SPECIALTY_1_SKUS[:20]
    elif region == REGION_20:
        spec_pool = SPECIALTY_1_SKUS[80:90] + SPECIALTY_2_SKUS[:10]  # mixed
    else:
        spec_pool = SPECIALTY_2_SKUS[40:60]
    spec_offset = (local_idx * 2) % len(spec_pool)
    spec_window = [spec_pool[(spec_offset + i) % len(spec_pool)] for i in range(7)]

    assortment = core_window + regional_window + spec_window
    assert len(assortment) == 30
    return assortment


# ---------------------------------------------------------------------------
# Edge enumeration
# ---------------------------------------------------------------------------


def _enumerate_edges():
    """Return a list of edge dicts with all CSV columns.

    Edge layout (E = 150):
    - 3 INBOUND   T1->T2 (supplier -> plants)
    - 12 DELIVERY T2->T3 (plants -> warehouses): 6 primary + 6 cross-region secondary
    - 24 DELIVERY T3->T4 (warehouses -> DCs): 12 primary + 12 same-region secondary
    - 102 DELIVERY T4->T5 (DCs -> retailers): 60 primary + 42 same-region secondary
    - 9 TRANSFER laterals: 3 cross-region warehouse + 6 same-region DC<->DC
    """
    edges = []
    edge_seq = 1

    def add(
        from_id,
        to_id,
        lane_type,
        transport_mode,
        lead_time,
        cost_per_unit,
        cost_per_shipment,
        min_q,
        max_q,
        priority,
    ):
        nonlocal edge_seq
        eid = f"E-{edge_seq}"
        edges.append(
            {
                "edge_id": eid,
                "lane_id": edge_seq,
                "from_node_id": from_id,
                "to_node_id": to_id,
                "lane_type": lane_type,
                "transport_mode": transport_mode,
                "lead_time_days": lead_time,
                "cost_per_unit": cost_per_unit,
                "cost_per_shipment": cost_per_shipment,
                "min_ship_qty": min_q,
                "max_ship_qty": max_q,
                "priority_rank": priority,
            }
        )
        edge_seq += 1
        return eid

    # ---- Tier 1 -> Tier 2 (3 INBOUND) ----
    for plant_id in PLANT_IDS:
        add(SUPPLIER_ID, plant_id, "INBOUND", "TRUCK", 5.0, 1.5, 200.0, 20.0, 5000.0, 1)

    # ---- Tier 2 -> Tier 3 (12 DELIVERY: 6 primary + 6 cross-region secondary) ----
    primary_t2_t3 = [
        (2, 5),
        (2, 6),  # plant_0 -> wh_0, wh_1 (region 10)
        (3, 7),
        (3, 8),  # plant_1 -> wh_2, wh_3 (region 20)
        (4, 9),
        (4, 10),  # plant_2 -> wh_4, wh_5 (region 30)
    ]
    for src, dst in primary_t2_t3:
        add(src, dst, "DELIVERY", "TRUCK", 4.0, 1.0, 150.0, 10.0, 3000.0, 1)
    secondary_t2_t3 = [
        (2, 7),
        (3, 9),
        (4, 5),  # cross 10->20, 20->30, 30->10 (set 1)
        (2, 8),
        (3, 10),
        (4, 6),  # cross 10->20, 20->30, 30->10 (set 2)
    ]
    for src, dst in secondary_t2_t3:
        add(src, dst, "DELIVERY", "TRUCK", 6.0, 1.4, 200.0, 10.0, 2000.0, 2)

    # ---- Tier 3 -> Tier 4 (24 DELIVERY: 12 primary + 12 same-region secondary) ----
    # Primary mapping: each warehouse -> 2 specific DCs in its region
    primary_t3_t4 = [
        (5, 11),
        (5, 12),  # wh_0 -> dc_0, dc_1 (region 10)
        (6, 13),
        (6, 14),  # wh_1 -> dc_2, dc_3 (region 10)
        (7, 15),
        (7, 16),  # wh_2 -> dc_4, dc_5 (region 20)
        (8, 17),
        (8, 18),  # wh_3 -> dc_6, dc_7 (region 20)
        (9, 19),
        (9, 20),  # wh_4 -> dc_8, dc_9 (region 30)
        (10, 21),
        (10, 22),  # wh_5 -> dc_10, dc_11 (region 30)
    ]
    for src, dst in primary_t3_t4:
        add(src, dst, "DELIVERY", "TRUCK", 2.0, 0.8, 80.0, 5.0, 1500.0, 1)
    # Same-region secondary: each warehouse covers the other warehouse's DCs
    secondary_t3_t4 = [
        (6, 11),
        (6, 12),  # wh_1 -> dc_0, dc_1
        (5, 13),
        (5, 14),  # wh_0 -> dc_2, dc_3
        (8, 15),
        (8, 16),  # wh_3 -> dc_4, dc_5
        (7, 17),
        (7, 18),  # wh_2 -> dc_6, dc_7
        (10, 19),
        (10, 20),  # wh_5 -> dc_8, dc_9
        (9, 21),
        (9, 22),  # wh_4 -> dc_10, dc_11
    ]
    for src, dst in secondary_t3_t4:
        add(src, dst, "DELIVERY", "TRUCK", 3.0, 1.0, 100.0, 5.0, 1500.0, 2)

    # ---- Tier 4 -> Tier 5 (102 DELIVERY: 60 primary + 42 secondary) ----
    # Primary: each DC -> 5 specific retailers
    primary_t4_t5 = []
    for i, dc_id in enumerate(DC_IDS):
        # Compute the retailer base offset for this DC
        if i < 4:
            base = 23 + i * 5
        elif i < 8:
            base = 43 + (i - 4) * 5
        else:
            base = 63 + (i - 8) * 5
        for j in range(5):
            primary_t4_t5.append((dc_id, base + j))
    for src, dst in primary_t4_t5:
        add(src, dst, "DELIVERY", "TRUCK", 1.0, 0.5, 30.0, 1.0, 500.0, 1)

    # Secondary: 14 cross-DC same-region edges per region (42 total).
    # For each region, each retailer (out of 20) gets a secondary DC chosen
    # from a *different* DC than its primary, distributed across the
    # 3 alternative DCs in the region. 14 = ceil(20 * 14/20). We pick the
    # first 14 retailers in each region for secondary coverage.
    region_retailer_groups = [
        (REGION_10, list(range(23, 43)), [11, 12, 13, 14]),  # region 10
        (REGION_20, list(range(43, 63)), [15, 16, 17, 18]),  # region 20
        (REGION_30, list(range(63, 83)), [19, 20, 21, 22]),  # region 30
    ]
    for _region, retailers, region_dcs in region_retailer_groups:
        # First 14 retailers in each region get a secondary DC
        for k, retailer_id in enumerate(retailers[:14]):
            primary_dc_idx = (retailer_id - retailers[0]) // 5
            # Pick a different DC in the same region
            alt_dc_offset = 1 + (k % 3)
            secondary_dc = region_dcs[(primary_dc_idx + alt_dc_offset) % 4]
            add(secondary_dc, retailer_id, "DELIVERY", "TRUCK", 2.0, 0.85, 50.0, 1.0, 300.0, 2)

    # ---- Transfers (9 lateral): 3 cross-region warehouse + 6 same-region DC<->DC ----
    cross_region_wh = [(5, 7), (7, 9), (9, 5)]  # 10->20, 20->30, 30->10
    for src, dst in cross_region_wh:
        add(src, dst, "TRANSFER", "TRUCK", 5.0, 1.2, 150.0, 5.0, 1000.0, 3)
    same_region_dc = [
        (11, 12),
        (12, 11),  # region 10
        (15, 16),
        (16, 15),  # region 20
        (19, 20),
        (20, 19),  # region 30
    ]
    for src, dst in same_region_dc:
        add(src, dst, "TRANSFER", "TRUCK", 2.0, 0.8, 60.0, 1.0, 500.0, 3)

    return edges


# ---------------------------------------------------------------------------
# SKU eligibility per edge
# ---------------------------------------------------------------------------


def _edge_sku_eligibility(edge: dict) -> list[int]:
    """Return the sorted list of SKU IDs eligible to flow on *edge*.

    Eligibility rule: a SKU is eligible iff it is stocked at both the source
    and destination node (intersection of the source's outbound assortment
    and the destination's inbound demand assortment), filtered for the
    edge's lane type.
    """
    src = edge["from_node_id"]
    dst = edge["to_node_id"]

    # Source SKU set
    if src == SUPPLIER_ID:
        src_skus = set(ALL_SKUS)  # supplier carries everything
    elif src in PLANT_SKUS:
        src_skus = set(PLANT_SKUS[src])
    elif src in WAREHOUSE_SKUS:
        src_skus = set(WAREHOUSE_SKUS[src])
    elif src in DC_SKUS:
        src_skus = set(DC_SKUS[src])
    else:
        raise AssertionError(f"unknown source node {src}")

    # Destination SKU set
    if dst in PLANT_SKUS:
        dst_skus = set(PLANT_SKUS[dst])
    elif dst in WAREHOUSE_SKUS:
        dst_skus = set(WAREHOUSE_SKUS[dst])
    elif dst in DC_SKUS:
        dst_skus = set(DC_SKUS[dst])
    elif dst in RETAILER_REGION:
        dst_skus = set(_retailer_assortment(dst))
    else:
        raise AssertionError(f"unknown destination node {dst}")

    return sorted(src_skus & dst_skus)


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------


def write_compiled_graphs():
    path = NETWORK_DIR / "compiled_graphs.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "compiled_graph_id",
                "scenario_id",
                "graph_name",
                "compile_ts",
                "compiler_version",
                "horizon_start_ts",
                "horizon_end_ts",
                "notes",
            ]
        )
        w.writerow(
            [
                GRAPH_ID,
                SCENARIO_ID,
                GRAPH_NAME,
                COMPILE_TS,
                COMPILER_VERSION,
                HORIZON_START,
                HORIZON_END,
                "",
            ]
        )


def write_compiled_nodes():
    path = NETWORK_DIR / "compiled_nodes.csv"
    rows = []
    rows.append((SUPPLIER_ID, "SUPPLIER", REGION_10))
    for pid in PLANT_IDS:
        rows.append((pid, "WAREHOUSE", PLANT_REGION))  # plants reuse WAREHOUSE type
    for wid in WAREHOUSE_IDS:
        rows.append((wid, "WAREHOUSE", WAREHOUSE_REGION[wid]))
    for did in DC_IDS:
        rows.append((did, "DC", DC_REGION[did]))
    for rid in RETAILER_IDS:
        rows.append((rid, "RETAILER", RETAILER_REGION[rid]))
    rows.sort(key=lambda r: r[0])
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "compiled_graph_id",
                "node_id",
                "node_type",
                "region_id",
                "active_from_ts",
                "active_to_ts",
            ]
        )
        for nid, ntype, region in rows:
            w.writerow([GRAPH_ID, nid, ntype, region, ACTIVE_FROM, ""])


def write_compiled_edges(edges: list[dict]):
    path = NETWORK_DIR / "compiled_edges.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "compiled_graph_id",
                "edge_id",
                "lane_id",
                "from_node_id",
                "to_node_id",
                "lane_type",
                "transport_mode",
                "lead_time_days",
                "cost_per_unit",
                "cost_per_shipment",
                "min_ship_qty",
                "max_ship_qty",
                "priority_rank",
                "active_from_ts",
                "active_to_ts",
            ]
        )
        for e in edges:
            w.writerow(
                [
                    GRAPH_ID,
                    e["edge_id"],
                    e["lane_id"],
                    e["from_node_id"],
                    e["to_node_id"],
                    e["lane_type"],
                    e["transport_mode"],
                    e["lead_time_days"],
                    e["cost_per_unit"],
                    e["cost_per_shipment"],
                    e["min_ship_qty"],
                    e["max_ship_qty"],
                    e["priority_rank"],
                    ACTIVE_FROM,
                    "",
                ]
            )


def write_compiled_edge_skus(edges: list[dict]):
    path = NETWORK_DIR / "compiled_edge_skus.csv"
    rows = []
    for e in edges:
        for sku in _edge_sku_eligibility(e):
            rows.append((e["edge_id"], sku))
    rows.sort(key=lambda r: (int(r[0].split("-")[1]), r[1]))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "compiled_graph_id",
                "edge_id",
                "sku_id",
                "flow_status",
                "lead_time_days",
                "cost_per_unit",
                "min_ship_qty",
            ]
        )
        for eid, sku in rows:
            w.writerow([GRAPH_ID, eid, sku, "ALLOW", "", "", ""])
    return len(rows)


def write_compiled_capacity_constraints():
    path = NETWORK_DIR / "compiled_capacity_constraints.csv"
    buckets = [
        ("CAP-1-2025-01-01T00:00:00", "2025-01-01", "2025-04-01"),
        ("CAP-1-2025-04-01T00:00:00", "2025-04-01", "2025-07-01"),
        ("CAP-1-2025-07-01T00:00:00", "2025-07-01", "2025-10-01"),
        ("CAP-1-2025-10-01T00:00:00", "2025-10-01", "2026-01-01"),
    ]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "compiled_graph_id",
                "capacity_constraint_id",
                "capacity_pool_id",
                "bucket_start_ts",
                "bucket_end_ts",
                "capacity_value",
                "unit_of_measure",
            ]
        )
        for cid, bstart, bend in buckets:
            w.writerow([GRAPH_ID, cid, 1, bstart, bend, 1_000_000_000.0, "UNITS"])


def write_compiled_capacity_constraint_members():
    """Map the 3 supplier->plant edges (lane_id 1, 2, 3) into all 4 buckets.

    Mirrors the ts1 pattern: capacity plumbing is exercised but not binding
    (1e9 capacity per bucket).
    """
    path = NETWORK_DIR / "compiled_capacity_constraint_members.csv"
    constraint_ids = [
        "CAP-1-2025-01-01T00:00:00",
        "CAP-1-2025-04-01T00:00:00",
        "CAP-1-2025-07-01T00:00:00",
        "CAP-1-2025-10-01T00:00:00",
    ]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "compiled_graph_id",
                "capacity_constraint_id",
                "member_type",
                "member_id",
                "coefficient",
            ]
        )
        for cid in constraint_ids:
            for lane_id in (1, 2, 3):
                w.writerow([GRAPH_ID, cid, "LANE", lane_id, 1.0])


# ---------------------------------------------------------------------------
# YAML config writers
# ---------------------------------------------------------------------------


def _node_name(node_id: int) -> str:
    """Compiler-canonical name: ``<type_lower>_<seq_within_type>``.

    Plants reuse ``NODE_TYPE_WAREHOUSE`` (M6 stays config-only — no new
    enum), so plants and the regional warehouses share the ``warehouse_*``
    namespace ordered by ``node_id``::

        plant_0  -> warehouse_0
        plant_1  -> warehouse_1
        plant_2  -> warehouse_2
        regional warehouse_0 -> warehouse_3
        regional warehouse_1 -> warehouse_4
        ...
        regional warehouse_5 -> warehouse_8

    The (s,S), cost, and demand YAMLs use these compiler names — they
    are the only names the runtime accepts.
    """
    if node_id == SUPPLIER_ID:
        return "supplier_0"
    if node_id in PLANT_IDS:
        return f"warehouse_{node_id - PLANT_IDS[0]}"  # warehouse_0..2
    if node_id in WAREHOUSE_IDS:
        return f"warehouse_{node_id - WAREHOUSE_IDS[0] + len(PLANT_IDS)}"  # warehouse_3..8
    if node_id in DC_IDS:
        return f"dc_{node_id - DC_IDS[0]}"
    if node_id in RETAILER_IDS:
        return f"retailer_{node_id - RETAILER_IDS[0]}"
    raise AssertionError(f"unknown node id {node_id}")


def write_demand_yaml():
    """Per-retailer per-SKU normal i.i.d. demand."""
    rng = random.Random(20260425)
    target_nodes = {}
    for rid in RETAILER_IDS:
        per_sku = {}
        assortment = _retailer_assortment(rid)
        for sku in assortment:
            # Mean depends on SKU class:
            #  core: 22-30, regional: 18-25, specialty: 12-20
            if sku in CORE_SKUS:
                mean = 22.0 + rng.uniform(0.0, 8.0)
                std = 5.0 + rng.uniform(0.0, 2.0)
            elif sku in REGIONAL_A_SKUS or sku in REGIONAL_B_SKUS or sku in REGIONAL_C_SKUS:
                mean = 18.0 + rng.uniform(0.0, 7.0)
                std = 4.5 + rng.uniform(0.0, 1.8)
            else:  # specialty
                mean = 12.0 + rng.uniform(0.0, 8.0)
                std = 3.5 + rng.uniform(0.0, 2.0)
            per_sku[sku] = {"mean": round(mean, 1), "std": round(std, 2)}
        # Sort per_sku by SKU id for deterministic output.
        per_sku_sorted = {sku: per_sku[sku] for sku in sorted(per_sku)}
        target_nodes[_node_name(rid)] = {"per_sku": per_sku_sorted}

    cfg = {
        "name": "normal_iid_ts2_demand",
        "family": "normal",
        "on_device_sampling": True,
        "nonnegative_projection": "clamp_zero",
        "integer_projection": "round",
        "seed_strategy": "per_env_stream",
        "target_nodes": target_nodes,
        "sku_broadcast": "per_sku",
        "sampling": {
            "dtype": "float32",
            "device_source": "simulator_device",
            "deterministic_replay_supported": True,
        },
    }
    out = REPO_ROOT / "configs" / "demand" / "normal_iid_ts2.yaml"
    with out.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def write_lead_time_yaml():
    """Fixed lead times. L_max = 7 (longest cross-region transfer override)."""
    cfg = {
        "name": "fixed_ts2_lead_times",
        "mode": "fixed",
        "family": "deterministic",
        "bucket_semantics": "discrete_arrival_buckets",
        "integer_projection": "round",
        "edge_groups": {
            "INBOUND": {"mean": 5},
            "DELIVERY": {"mean": 2},
            "TRANSFER": {"mean": 3},
        },
        "edge_overrides": {
            # Tier 1 -> Tier 2: 5 default; one override pushes L_max
            "E-1": {"mean": 5},
            "E-2": {"mean": 6},
            "E-3": {"mean": 5},
            # Tier 2 -> Tier 3 primary (E-4..E-9): default DELIVERY=2 but
            # plant->wh is bulk, override to 4
            "E-4": {"mean": 4},
            "E-5": {"mean": 4},
            "E-6": {"mean": 4},
            "E-7": {"mean": 4},
            "E-8": {"mean": 4},
            "E-9": {"mean": 4},
            # Tier 2 -> Tier 3 cross-region secondary (E-10..E-15): 6 days
            "E-10": {"mean": 6},
            "E-11": {"mean": 6},
            "E-12": {"mean": 6},
            "E-13": {"mean": 6},
            "E-14": {"mean": 6},
            "E-15": {"mean": 6},
            # Tier 3 -> Tier 4 secondary (E-28..E-39): 3 days
            **{f"E-{i}": {"mean": 3} for i in range(28, 40)},
            # Cross-region warehouse transfers — pin L_max=7
            "E-142": {"mean": 7},
            "E-143": {"mean": 7},
            "E-144": {"mean": 7},
        },
        "notes": (
            "Lead-time config for test_structure_2. INBOUND=5 (supplier->plant), "
            "DELIVERY=2 (default short last-mile), TRANSFER=3 (default lateral). "
            "Edge overrides cover plant->warehouse (4d), cross-region "
            "secondary (6d), DC->retailer secondary (2d), and cross-region "
            "warehouse transfers (7d). L_max = 7 days."
        ),
    }
    out = REPO_ROOT / "configs" / "lead_times" / "fixed_ts2.yaml"
    with out.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def write_costs_yaml():
    """Tiered holding + lost-sales + fixed-order costs."""
    holding_cost = {"supplier_0": 0.0}
    for pid in PLANT_IDS:
        holding_cost[_node_name(pid)] = 0.25
    for wid in WAREHOUSE_IDS:
        holding_cost[_node_name(wid)] = 0.50
    for did in DC_IDS:
        holding_cost[_node_name(did)] = 0.75
    for rid in RETAILER_IDS:
        holding_cost[_node_name(rid)] = 1.00

    lost_sales_penalty = {_node_name(rid): 50.0 for rid in RETAILER_IDS}

    fixed_order_cost = {}
    for pid in PLANT_IDS:
        fixed_order_cost[_node_name(pid)] = 200.0
    for wid in WAREHOUSE_IDS:
        fixed_order_cost[_node_name(wid)] = 100.0
    for did in DC_IDS:
        fixed_order_cost[_node_name(did)] = 75.0
    for rid in RETAILER_IDS:
        fixed_order_cost[_node_name(rid)] = 40.0

    cfg = {
        "name": "ts2_costs",
        "reward_mode": "negative_total_cost",
        "track_risk_metrics": True,
        "risk_metrics": ["var_95", "cvar_95"],
        "sku_broadcast": "uniform",
        "holding_cost": holding_cost,
        "lost_sales_penalty": lost_sales_penalty,
        "fixed_order_cost": fixed_order_cost,
        "variable_order_cost": {"default_per_unit": 1.0},
        "shipping_cost": {"default_per_unit": 0.5},
        "accounting": {
            "preserve_cost_decomposition": True,
            "aggregate_on_device": True,
        },
    }
    out = REPO_ROOT / "configs" / "costs" / "ts2_costs.yaml"
    with out.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def write_ss_policy_yaml():
    """Configurable (s,S) policy parameters per node per SKU.

    Per docs/future-work.md and PLAN.md M6: retailer-level params from demand
    directly; warehouse/DC/plant params use a simplified aggregate
    estimate (proper downstream-aggregation tuning is deferred to a later
    milestone).
    """
    rng = random.Random(20260425)
    parameters = {}

    # --- Retailers: s and S derived from per-retailer demand. Aim for
    # roughly 5 days of cycle-stock + 1.5 std safety stock at retailer.
    # (Heuristic; not optimal — sufficient for M6 acceptance.)
    for rid in RETAILER_IDS:
        per_sku = {}
        for sku in _retailer_assortment(rid):
            # Mean demand band is wider than ts1; pick safe values.
            if sku in CORE_SKUS:
                base_mean = 26.0
                base_std = 6.0
            elif sku in REGIONAL_A_SKUS or sku in REGIONAL_B_SKUS or sku in REGIONAL_C_SKUS:
                base_mean = 21.0
                base_std = 5.5
            else:
                base_mean = 16.0
                base_std = 4.5
            # Add small per-SKU jitter so the policy isn't perfectly uniform
            base_mean *= 1.0 + 0.05 * rng.uniform(-1.0, 1.0)
            s_val = round(2.0 * base_mean + 1.5 * base_std)
            S_val = round(s_val + 4.0 * base_mean)
            per_sku[sku] = {"s": s_val, "S": S_val}
        parameters[_node_name(rid)] = {"per_sku": {sku: per_sku[sku] for sku in sorted(per_sku)}}

    # --- DCs: aggregate estimate — average retailer demand x downstream
    # retailer count x lead-time (~2 days primary).
    for did in DC_IDS:
        per_sku = {}
        for sku in DC_SKUS[did]:
            if sku in CORE_SKUS:
                s_val, S_val = 220, 480
            elif sku in REGIONAL_A_SKUS or sku in REGIONAL_B_SKUS or sku in REGIONAL_C_SKUS:
                s_val, S_val = 160, 360
            else:
                s_val, S_val = 110, 260
            per_sku[sku] = {"s": s_val, "S": S_val}
        parameters[_node_name(did)] = {"per_sku": {sku: per_sku[sku] for sku in sorted(per_sku)}}

    # --- Warehouses: aggregate estimate — sum of DC demand x upstream
    # lead time (~4 days plant->wh).
    for wid in WAREHOUSE_IDS:
        per_sku = {}
        for sku in WAREHOUSE_SKUS[wid]:
            if sku in CORE_SKUS:
                s_val, S_val = 800, 1700
            elif sku in REGIONAL_A_SKUS or sku in REGIONAL_B_SKUS or sku in REGIONAL_C_SKUS:
                s_val, S_val = 500, 1100
            else:
                s_val, S_val = 280, 660
            per_sku[sku] = {"s": s_val, "S": S_val}
        parameters[_node_name(wid)] = {"per_sku": {sku: per_sku[sku] for sku in sorted(per_sku)}}

    # --- Plants: aggregate estimate — sum of all warehouse demand for the
    # SKU's region x upstream lead time (~5 days supplier->plant).
    for pid in PLANT_IDS:
        per_sku = {}
        for sku in PLANT_SKUS[pid]:
            if sku in CORE_SKUS:
                s_val, S_val = 2400, 5000
            elif sku in REGIONAL_A_SKUS or sku in REGIONAL_B_SKUS or sku in REGIONAL_C_SKUS:
                s_val, S_val = 1500, 3300
            else:
                s_val, S_val = 850, 2000
            per_sku[sku] = {"s": s_val, "S": S_val}
        parameters[_node_name(pid)] = {"per_sku": {sku: per_sku[sku] for sku in sorted(per_sku)}}

    cfg = {
        "name": "ss_baseline_ts2",
        "family": "sS",
        "inventory_position_definition": "on_hand_plus_pipeline",
        "parameters": parameters,
        "sku_broadcast": "per_sku",
    }
    out = REPO_ROOT / "configs" / "policies" / "ss_policy_ts2.yaml"
    with out.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def write_simulator_yaml():
    cfg = {
        "name": "gpu_batched_ts2",
        "device": "cuda:0",
        "dtype": "float32",
        "num_envs": 64,  # M6 smoke; production = 12288 (see notes)
        "episode_horizon": 90,
        "reset_mode": "masked_batched_reset",
        "on_device_metrics": True,
        "profile_step_timing": True,
        "strict_determinism": False,
        "initial_inventory_source": "policy_S",
        "supplier_model": {
            "mode": "uncapacitated",
            "infinite_stock": True,
        },
        "notes": (
            "Simulator settings for test_structure_2 (5-tier scaled network). "
            "M6 smoke uses num_envs=64 — fits comfortably on a single H100. "
            "Production num_envs=12288 (see configs/networks/test_structure_2/"
            "README.md memory budget) is referenced by ts2_experiment.yaml, "
            "OOMs on a single H100 by ~5x, and is the M7 acceptance target. "
            "episode_horizon=90 matches the ts1 episode-aligned convention so "
            "rollout=90 in PPO yields exactly one episode boundary per env. "
            "initial_inventory_source=policy_S derives starting on-hand from "
            "the (s,S) policy's S level. Pipeline inventory initialises to "
            "zero. Supplier uses the uncapacitated infinite-stock model."
        ),
    }
    out = REPO_ROOT / "configs" / "simulator" / "gpu_batched_ts2.yaml"
    with out.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def write_ppo_yaml():
    """Training config — derived from ppo_small_ts1.yaml.

    Memory tuning notes are deferred to M7 per PLAN.md. M6 only needs the
    config to load and to run a 10-update smoke without OOM at smoke
    num_envs.
    """
    cfg = {
        "name": "ppo_mlp_small_ts2",
        "algorithm": "ppo",
        "policy": {
            "family": "mlp",
            "hidden_sizes": [256, 256],
            "activation": "relu",
        },
        "optimizer": {
            "name": "adam",
            "lr": 2.0e-4,
            "lr_schedule": "constant",
            "eps": 1.0e-5,
        },
        "training": {
            "total_steps": 4_000_000_000,
            "rollout_length": 90,
            "minibatch_size": 1024,
            "update_epochs": 2,
            "gamma": 0.997,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "value_loss_coef": 0.5,
            "entropy_coef": 0.005,
            "max_grad_norm": 0.5,
            "normalize_advantages": True,
            "normalize_rewards": True,
            "normalize_observations": True,
            "log_std_min": -2.0,
            "log_std_max": 1.5,
        },
        "action": {
            "method": "softplus",
            "scale": 30.0,
            "round_to_int": True,
        },
        "runtime": {
            "device": "cuda:0",
            "mixed_precision": True,
            "checkpoint_every_updates": 100,
            "log_every_updates": 2,
            "eval_every_updates": 100,
            "eval_episodes": 200,
            "early_stop_patience": 0,
        },
        "notes": (
            "PPO config for the ts2 (test_structure_2) scenario. M6 only "
            "validates that this config loads and that a 10-update PPO smoke "
            "completes at smoke num_envs=64. minibatch_size=1024 keeps update "
            "activations manageable at ts2's ~89,601 obs_dim. "
            "Memory tuning (production num_envs=12288 with rollout=90) is "
            "deferred to M7 once DDP env sharding is in place. The PPO "
            "memory math projects per-rank requirement ~55 GiB at 8 GPUs; "
            "single-GPU production training is intentionally infeasible."
        ),
    }
    out = REPO_ROOT / "configs" / "training" / "ppo_small_ts2.yaml"
    with out.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def write_experiment_yamls():
    """ts2_smoke_experiment.yaml (M6) and ts2_experiment.yaml (M7)."""
    smoke_cfg = {
        "metadata": {
            "name": "test_structure_2_smoke_single_gpu",
            "description": (
                "Smoke validation of the test_structure_2 scaled network on a "
                "single GPU at low num_envs. M6 acceptance target: graph "
                "compiles, (s,S) baseline rolls out, 10-update PPO smoke "
                "completes without OOM."
            ),
            "tags": [
                "test_structure_2",
                "scaling",
                "single_gpu",
                "smoke",
                "simulator_validation",
            ],
            "owner": "jeremy",
            "seed": 42,
        },
        "network": "configs/networks/test_structure_2",
        "demand": "configs/demand/normal_iid_ts2.yaml",
        "lead_time": "configs/lead_times/fixed_ts2.yaml",
        "cost": "configs/costs/ts2_costs.yaml",
        "policy": "configs/policies/ss_policy_ts2.yaml",
        "simulator": "configs/simulator/gpu_batched_ts2.yaml",
        "training": "configs/training/ppo_small_ts2.yaml",
        "evaluation": "configs/evaluation/monte_carlo.yaml",
        "tracking": "configs/tracking/mlflow.yaml",
        "execution": {
            "mode": "train",
            "enable_training": True,
            "enable_evaluation": True,
        },
    }
    out_smoke = REPO_ROOT / "configs" / "experiments" / "ts2_smoke_experiment.yaml"
    with out_smoke.open("w") as f:
        yaml.safe_dump(smoke_cfg, f, sort_keys=False, default_flow_style=False)

    # M7 production experiment — same configs but expects num_envs=12288 to
    # be set via DDP sharding (per-rank num_envs at world_size=8 = 1536).
    # M6 ships this file; M7 wires up the launcher.
    prod_cfg = dict(smoke_cfg)
    prod_cfg["metadata"] = dict(smoke_cfg["metadata"])
    prod_cfg["metadata"]["name"] = "test_structure_2_production_8gpu"
    prod_cfg["metadata"]["description"] = (
        "Production-scale ts2 experiment for M7 (8x H100 DDP). "
        "num_envs=12288 OOMs on a single H100 by ~5x; per-rank 1536 envs "
        "fits comfortably on each GPU under DDP. References the same "
        "simulator/training YAMLs as the smoke experiment — set num_envs "
        "via the M7 launcher (CLI override or DDP-aware config)."
    )
    prod_cfg["metadata"]["tags"] = [
        "test_structure_2",
        "scaling",
        "multi_gpu",
        "ddp",
        "production",
    ]
    out_prod = REPO_ROOT / "configs" / "experiments" / "ts2_experiment.yaml"
    with out_prod.open("w") as f:
        yaml.safe_dump(prod_cfg, f, sort_keys=False, default_flow_style=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    NETWORK_DIR.mkdir(parents=True, exist_ok=True)
    write_compiled_graphs()
    write_compiled_nodes()
    edges = _enumerate_edges()
    assert len(edges) == 150, f"E must be 150, got {len(edges)}"
    write_compiled_edges(edges)
    f_count = write_compiled_edge_skus(edges)
    write_compiled_capacity_constraints()
    write_compiled_capacity_constraint_members()

    write_demand_yaml()
    write_lead_time_yaml()
    write_costs_yaml()
    write_ss_policy_yaml()
    write_simulator_yaml()
    write_ppo_yaml()
    write_experiment_yamls()

    print(
        f"ts2 generated: N=82, E={len(edges)}, K={len(ALL_SKUS)}, "
        f"|F|={f_count}, N_ret={len(RETAILER_IDS)}"
    )


if __name__ == "__main__":
    main()
