# test_structure_1 - TS1 discovery ranking network

Intermediate 4-tier supply chain network for the first discovery vertical slice.
TS1 is the first serious policy-representation target; `baseline_structure`
remains the cheap smoke diagnostic, and TS2 remains the scaled finalist/stress
gate.

## Topology Summary

| Tier | Node type | Count | Notes |
|------|-----------|-------|-------|
| 1 | SUPPLIER | 1 | uncapacitated infinite-stock source |
| 2 | WAREHOUSE | 2 | upstream warehouses in regions 10 and 20 |
| 3 | DC | 3 | distribution centers in regions 10, 20, and 30 |
| 4 | RETAILER | 12 | demand-bearing nodes, 4 per region |

The simulator treats `WAREHOUSE` and `DC` through their configured node types
and masks; `DC` nodes are non-retail demand aggregators in this compiled graph.

## Pinned Dimensions

| Symbol | Value | Source |
|--------|-------|--------|
| `N` | 18 | `compiled_nodes.csv` |
| `E` | 25 | `compiled_edges.csv` |
| `K` | 40 | `compiled_edge_skus.csv` |
| `\|F\|` | 375 | `compiled_edge_skus.csv` rows |
| `N_ret` | 12 | `compiled_nodes.csv` rows with `node_type=RETAILER` |
| `L_max` | 5 | `configs/lead_times/stochastic_ts1.yaml` |
| `obs_dim` | 3361 | default `ObservationConfig`, no action mask |

Candidate policies for this scenario emit simulator-compatible action tensors
with shape `(B, 375)`.

## SKU Grouping

`K=40` total SKUs:

- Core SKUs (`1001`-`1010`) are carried broadly across the TS1 network.
- Regional SKUs (`1011`-`1030`) are carried by subsets of downstream regional
  lanes.
- Specialty SKUs (`1031`-`1040`) exercise narrower upstream and downstream
  eligibility paths.

## Region Structure

- Region 10 contains warehouse node `2`, DC node `4`, and retailers `7`-`10`.
- Region 20 contains warehouse node `3`, DC node `5`, and retailers `11`-`14`.
- Region 30 contains DC node `6` and retailers `15`-`18`; it is supplied by
  upstream cross-region warehouse lanes.
- Cross-region delivery lanes connect DCs to selected retailers outside their
  primary region to exercise multi-path allocation.

## Companion YAMLs

- `configs/experiments/ts1_experiment.yaml`
- `configs/demand/normal_iid_ts1.yaml`
- `configs/lead_times/stochastic_ts1.yaml`
- `configs/costs/ts1_costs.yaml`
- `configs/policies/ss_policy_ts1.yaml`
- `configs/simulator/gpu_batched_ts1.yaml`
- `configs/training/ppo_small_ts1.yaml`
- `configs/evaluation/monte_carlo.yaml`

## Discovery Role

TS1 is the default first target for comparing `centralized_mlp`,
`decentralized_mlp`, and `gnn_policy` candidate families. The TS1 readiness
checklist is human accepted for representation-ranking claims; baseline and
observation refinements remain future-work items, not active blockers.
