# test_structure_2 — 5-tier scaled network

5-tier supply chain network sized to OOM on a single H100 at production
`num_envs` (forcing the M7 multi-GPU work) while still being smoke-runnable
on one GPU at low `num_envs`. Config-only addition; no source code changes.

## Topology summary

| Tier | Node type | Count | Notes |
|------|-----------|-------|-------|
| 1 | SUPPLIER  | 1  | uncapacitated infinite-stock source (per docs/data_contract.md) |
| 2 | WAREHOUSE | 3  | "plants" — upstream warehouses, no demand |
| 3 | WAREHOUSE | 6  | regional warehouses (2 per region: A, B, C) |
| 4 | DC        | 12 | distribution centers (4 per region) |
| 5 | RETAILER  | 60 | demand-bearing nodes (20 per region) |

Per CLAUDE.md, the simulator does not differentiate between WAREHOUSE and DC
beyond `node_types`; both are excluded from `retailer_mask` and
`supplier_mask`. The "plant" tier reuses `NODE_TYPE_WAREHOUSE` rather than
introducing a `NODE_TYPE_PLANT = 4` so M6 stays config-only — see PLAN.md M6.

## Pinned dimensions

| Symbol | Value | Source |
|--------|-------|--------|
| `N` | 82 | `compiled_nodes.csv` |
| `E` | 150 | `compiled_edges.csv` |
| `K` | 400 | `compiled_edge_skus.csv` |
| `\|F\|` | 7740 | `compiled_edge_skus.csv` rows |
| `N_ret` | 60 | `compiled_nodes.csv` rows with `node_type=RETAILER` |
| `L_max` | 7 | `lead_times/fixed_ts2.yaml` |

SKU grouping (K = 400 total):

- **Core SKUs (40, IDs 1001–1040):** carried on most edges. Mirrors the
  10 ts1 core SKUs scaled by 4×.
- **Regional SKUs (160, IDs 1041–1200):** 4 region groups of 40 SKUs each
  (Region A: 1041–1080, B: 1081–1120, C: 1121–1160, D: 1161–1200).
  Carried only on edges within the assigned region.
- **Specialty SKUs (200, IDs 1201–1400):** narrow assortment, carried on
  a small subset of edges (typically one supplier→plant pathway and a
  handful of downstream edges). Models specialty / long-tail SKUs with
  concentrated routing.

## Memory budget calculation (6A)

This is the calculation that pins production `num_envs` so a single H100
OOMs and 8 H100s have headroom. All sizes assume float32 (4 bytes/element).

### Per-environment footprint (T = 90, episode-aligned)

| Tensor | Shape | Floats | MB/env |
|--------|-------|--------|--------|
| State pipeline       | `(E, K, L_max)`        | 150·400·7 = 420,000 | 1.68 |
| State inventory      | `(N, K)`               | 82·400 = 32,800     | 0.13 |
| State lost_sales     | `(N_ret, K)`           | 60·400 = 24,000     | 0.10 |
| Rollout buffer obs   | `(T, obs_dim)`         | 90·89,601 = 8,064,090 | **32.26** |
| Rollout buffer acts  | `(T, \|F\|)`           | 90·7,740 = 696,600  | 2.79 |
| Rollout buffer scalars (logp/value/adv/ret/rew/done) | `(T, 6)` | 540 | <0.01 |
| **Total**            |                        |                     | **~36.9 MB/env** |

`obs_dim = 2·N·K + N_ret·K + 1 = 2·82·400 + 60·400 + 1 = 89,601`
(default `ObservationConfig`, `include_action_mask=False`; verified by
`compute_obs_dim`).

### OOM projection on 1× H100 (92 GiB usable)

| `num_envs` | Buffer + state | Multiple of 92 GiB |
|------------|----------------|--------------------|
| 64 (smoke) | ~2.36 GiB      | 0.026× (fits)      |
| 1,024      | ~37.8 GiB      | 0.41× (fits)       |
| 2,048      | ~75.6 GiB      | 0.82× (tight, may fit but no PPO update headroom) |
| 4,096      | ~151 GiB       | 1.64× (OOMs by ~1.6×) |
| **12,288 (production target)** | **~454 GiB** | **~4.94× (OOMs by ~5×)** |
| 16,384     | ~605 GiB       | 6.6× (OOMs)        |

Production `num_envs = 12,288` lands inside PLAN.md's stated 3–5× OOM band.

### 8× H100 DDP fit (M7 production-scale validation)

At production `num_envs = 12,288` with DDP:

- Per-rank envs: 12,288 / 8 = 1,536
- Per-rank rollout buffer + state: 1,536 · 36.9 MiB ≈ **57 GiB**
- Per-rank headroom for PPO update activations + allocator + model state:
  ≈ 92 − 57 = **35 GiB** (≥ ts1's known-good headroom on 1 GPU at 28,672
  envs / ~93 GiB peak).

This matches the M7 acceptance criterion: `ts2_experiment.yaml` (production
`num_envs`) trains end-to-end on 8 H100s but OOMs on 1.

### Comparison to ts1

| Metric | ts1 known-good | ts2 production | Ratio |
|--------|---------------:|---------------:|------:|
| `N`         | 18           | 82           | 4.6× |
| `E`         | 25           | 150          | 6.0× |
| `K`         | 40           | 400          | 10×  |
| `\|F\|`     | 375          | 7,740        | 21×  |
| `L_max`     | 5            | 7            | 1.4× |
| `obs_dim`   | 1,921        | 89,601       | 47×  |
| MB/env (T=90) | 0.85 MB    | 36.9 MB      | 43×  |
| `num_envs`  | 28,672       | 12,288       | 0.43× |
| Total budget | 24 GiB      | 454 GiB      | 18.9× |

The 47× obs_dim jump is the dominant scaling driver, not the pipeline
tensor (which only scales ~17×). PLAN.md's earlier "31–63 GiB pipeline"
projection underestimated peak by ~10× because it omitted the rollout
buffer obs term, which dominates at T = 90. Production `num_envs` was
revised down from PLAN's nominal 20k–40k target to 12,288 to land inside
the explicit "3–5× OOM" band stated in M6.

### Smoke `num_envs` (M6 acceptance)

Smoke `num_envs = 64` keeps the smoke PPO test under ~250 MiB of rollout
buffer (T_smoke ≤ 10) and total under 2.5 GiB including state and
activations, well within a single H100 even when shared with other
workloads.

## Files

- `compiled_graphs.csv`
- `compiled_nodes.csv`
- `compiled_edges.csv`
- `compiled_edge_skus.csv`
- `compiled_capacity_constraints.csv` (no binding constraints; large
  capacity values, mirroring ts1's "constraint plumbing exercised but not
  binding" pattern)
- `compiled_capacity_constraint_members.csv`

Companion YAMLs:

- `configs/demand/normal_iid_ts2.yaml`
- `configs/lead_times/fixed_ts2.yaml`
- `configs/costs/ts2_costs.yaml`
- `configs/policies/ss_policy_ts2.yaml`
- `configs/simulator/gpu_batched_ts2.yaml`
- `configs/training/ppo_small_ts2.yaml`
- `configs/experiments/ts2_smoke_experiment.yaml` (M6 acceptance)
- `configs/experiments/ts2_experiment.yaml` (M7 acceptance)
