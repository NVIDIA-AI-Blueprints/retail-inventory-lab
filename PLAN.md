# Phased Development Plan

GPU-native tensorized simulator for multi-echelon inventory control.
Scoped to the baseline-structure scenario (1 supplier, 2 warehouses, 2 retailers, 7 edges, 10 SKUs), (s,S) baseline, centralized MLP, single-GPU.
Primary audience: Claude, as a working document to guide implementation sessions.

**Build order follows `CLAUDE.md`:** config schema, graph-to-tensor compilation, batched simulator state, transition kernel, demand and lead-time modules, cost and KPI accounting, baseline policies, vectorized environment interface, RL training integration, experiment orchestration.

## Current Phase

**Milestone 5 complete.** All phases through 5 are merged.

Update this marker as each phase is merged into `main`. When a phase is complete and merged, prefix its heading with `[DONE]`. This file is the single source of truth for which phase is active.

# Execution Rules

## General workflow
- Complete exactly one phase at a time.
- Do not begin the next phase until the current phase is merged into `main` with passing tests.
- Only change files required for the current phase.
- If a prerequisite is missing, stop and explain it before proceeding.

## Branching
- Branch name format: `phase-<N>-<short-name>` (from latest `main`)

## Commits
- Commit message format: `phase-<N>: <what changed>`

## Pull requests
- PR title format: `Phase <N>: <phase title>`
- PR body: summary, files changed, test plan, risks/follow-ups.

## Merge process
- Rebase onto latest `main`, prefer squash merge.
- After merge: switch to `main`, pull, delete branch, update Current Phase marker, prefix heading with `[DONE]`, create next branch.

---

## Milestone 1: Simulator Core [DONE]

## Milestone 2: Baseline Evaluation [DONE]

## Milestone 3: RL Integration [DONE]

## Milestone 4: Experiment Orchestration [DONE]

---

## Milestone 5: Scaled Network — test_structure_1 [DONE]

### Goal

Create `test_structure_1`: a 4-tier network with 1 supplier, 2 warehouses, 3 DCs, 12 retailers, and 40 SKUs to test simulator scaling beyond the baseline structure (5 nodes / 7 edges / 10 SKUs).

### Network Topology

4-tier directed graph, 3 regions, regional/sparse connectivity with limited cross-region secondary sourcing.

```
Tier 0 (Supply):     supplier_0
                      /        \
Tier 1 (Warehouse):  warehouse_0   warehouse_1
                      / \    \      / |   \
Tier 2 (DC):        dc_0  dc_2   dc_1  dc_2  dc_0
                     |           |           |
Tier 3 (Retail):   R0-R3       R4-R7       R8-R11
                   + 6 cross-region secondary edges
```

- **Region 10:** warehouse_0, dc_0, retailer_0–3
- **Region 20:** warehouse_1, dc_1, retailer_4–7
- **Region 30:** dc_2 (fed by both warehouses), retailer_8–11

### Key Dimensions

| Symbol | Value | Notes |
|--------|-------|-------|
| N | 18 | 1 supplier + 2 warehouses + 3 DCs + 12 retailers |
| E | 25 | 2 inbound + 5 wh→DC + 12 primary DC→ret + 6 secondary DC→ret |
| K | 40 | SKUs 1001–1040 |
| \|F\| | ~350–450 | Determined by SKU eligibility design |
| N_ret | 12 | |
| L_max | 5 | Longest edge lead time |

### Edge Plan (25 edges)

**INBOUND (2):** supplier_0 → warehouse_0 (E-1), supplier_0 → warehouse_1 (E-2)

**WAREHOUSE→DC (5):** warehouse_0 → dc_0 (E-3, primary), warehouse_0 → dc_2 (E-4), warehouse_1 → dc_1 (E-5, primary), warehouse_1 → dc_2 (E-6), warehouse_1 → dc_0 (E-7, secondary)

**DC→RETAILER primary (12):** dc_0 → retailer_0–3 (E-8 to E-11), dc_1 → retailer_4–7 (E-12 to E-15), dc_2 → retailer_8–11 (E-16 to E-19)

**DC→RETAILER secondary (6):** dc_0 → retailer_4 (E-20), dc_0 → retailer_8 (E-21), dc_1 → retailer_0 (E-22), dc_1 → retailer_8 (E-23), dc_2 → retailer_3 (E-24), dc_2 → retailer_7 (E-25)

### SKU Eligibility Design

40 SKUs split into 4 groups for regional specialization:
- **Core (1001–1010):** carried everywhere, demanded at all retailers
- **Region A (1011–1020):** concentrated in warehouse_0 / dc_0 / retailers 0–3
- **Region B (1021–1030):** concentrated in warehouse_1 / dc_1 / retailers 4–7
- **Region C (1031–1040):** split across both warehouses / dc_2 / retailers 8–11

Each retailer stocks 10–15 SKUs. Each DC stocks 20–25. Each warehouse stocks ~30.

### Implementation Steps

**5A. Add DC node type**
- Add `NODE_TYPE_DC = 3` and `"DC": 3` to `NODE_TYPE_MAP` in `src/inventory_lab/graph/types.py`
- Preserve existing type IDs (SUPPLIER=0, WAREHOUSE=1, RETAILER=2)
- Update `CompiledGraph.node_types` docstring to mention DC
- Update `src/inventory_lab/graph/__init__.py` to re-export `NODE_TYPE_DC`
- Safety: simulator only special-cases `supplier_mask` and `retailer_mask`; DCs are excluded from both, which is correct

**5B. Create compiled CSVs**
- Create `configs/networks/test_structure_1/` with 6 CSV files per `COMPILED_GRAPH_SPEC.md`
- `compiled_graphs.csv` — new `compiled_graph_id`, `graph_name: test_structure_1`
- `compiled_nodes.csv` — 18 rows (node_ids 1–18, types SUPPLIER/WAREHOUSE/DC/RETAILER, regions 10/20/30)
- `compiled_edges.csv` — 25 rows (E-1 through E-25, lane types INBOUND/DELIVERY, costs, bounds, priority ranks)
- `compiled_edge_skus.csv` — ~350–450 rows defining per-edge SKU eligibility
- `compiled_capacity_constraints.csv` — 4 quarterly buckets (effectively unconstrained)
- `compiled_capacity_constraint_members.csv` — member assignments

**5C. Create config YAMLs**
- `configs/demand/normal_iid_ts1.yaml` — per-retailer per-SKU demand for 12 retailers (mean 15–40, std 4–10)
- `configs/costs/ts1_costs.yaml` — holding (supplier=0, warehouse=0.50, DC=0.75, retailer=1.00), lost-sales penalty for 12 retailers, fixed ordering costs for all controllable nodes
- `configs/lead_times/fixed_ts1.yaml` — edge-group defaults (INBOUND=3, DELIVERY=2) plus edge overrides for longer cross-region edges
- `configs/policies/ss_policy_ts1.yaml` — per-node per-SKU (s,S) parameters computed from demand/lead-time/cost inputs

**5D. Create experiment config**
- `configs/experiments/ts1_experiment.yaml` composing the new network directory and config files

**5E. Tests**
- Add `TS1_NETWORK_DIR` and `ts1_network_dir` fixture to `tests/conftest.py`
- Add `ts1_scenario_dims` fixture with expected N=18, E=25, K=40, N_ret=12
- Create `tests/test_ts1_structure.py`:
  - Graph compilation and dimension assertions (N, E, K, |F|, N_ret)
  - DC nodes get `NODE_TYPE_DC` in `node_types` tensor
  - DC nodes excluded from `retailer_mask` and `supplier_mask`
  - Edge topology validation (correct sources and destinations)
  - Short batched rollout smoke test on the new structure

### Acceptance Criteria

- `compile_graph("configs/networks/test_structure_1")` succeeds with correct dimensions
- DC nodes behave correctly (hold inventory, no demand, not uncapacitated)
- All existing baseline tests still pass (no regression)
- Batched rollout completes on test_structure_1 with (s,S) baseline policy
- Cost decomposition, KPI collection, and fill-rate metrics produce valid output

---

