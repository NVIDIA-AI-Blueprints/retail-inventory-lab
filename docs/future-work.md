## TODOs

### Researcher UI: Split monolithic app and artifact-browser modules
- `src/inventory_lab/researcher_ui/app.py` and
  `src/inventory_lab/researcher_ui/artifact_browser.py` are each large enough
  that future persona, launch-audit, and artifact-preview work will be harder to
  review safely.
- Split `app.py` into focused shell, layout, and callback modules while keeping
  the public app factory/import surface stable.
- Split `artifact_browser.py` into loaders, redaction, and preview/summary
  modules while preserving the documented seed-redaction and persona boundaries
  from `docs/researcher_ui_contract.md`.
- Keep the refactor behavior-preserving: no changes to simulator semantics,
  discovery ranking, seed visibility, launch permissions, or audit schemas.
- Add smoke coverage around the existing browser/app factory paths before and
  after the split so the UI contract remains traceable.

### Discovery agents: Production hardening after Deep Agents migration
- Harden asynchronous Deep Agents subagent execution for production discovery
  runs: deterministic cancellation, partial-result cleanup, retry accounting,
  trace ordering, timeout attribution, and failure classification should be
  proven under concurrent supervisor/subagent workflows before increasing
  orchestration parallelism.
- Design richer non-OpenCode candidate sandboxing for generated code beyond the
  current runtime-neutral harness checks. Candidate isolation should preserve
  GPU rollout semantics while strengthening process, filesystem, memory, and
  artifact-output boundaries without changing evaluator acceptance semantics.
- Decide whether LangSmith deployment is needed for hosted agent-trace
  observability. If adopted, it must remain separate from simulator KPI and
  MLflow tracking, and local `AgentTraceRecord` artifacts remain the source of
  truth for discovery evidence.

### Distributed validation: Real 2-node acceptance
- Run the distributed acceptance job on real two-node hardware:
  `uv run torchrun --nnodes=2 --nproc_per_node=<G> --rdzv-backend=c10d
  --rdzv-endpoint=<head_node>:<port> -m inventory_lab.cli train
  configs/experiments/ts1_experiment.yaml --output-dir <shared_fs_path>`.
- Before training, run the same launch shape with
  `-m inventory_lab.cli validate-multinode configs/experiments/ts1_experiment.yaml
  --output-dir <shared_fs_path>` to verify rank-0 write / all-rank read access
  to the shared checkpoint and log directory.
- Compare the multi-node `manifest.json`, checkpoint layout, MLflow run, and
  TensorBoard event directory against a single-node DDP run. The artifact shape
  should be indistinguishable except for distributed metadata such as
  `WORLD_SIZE`, node count, and wall-clock timing.
- Once the real two-node run passes, record the exact node count, GPU count,
  rendezvous endpoint pattern, shared filesystem, NCCL overrides, and final
  validation commands in `docs/multi_node.md`.

### Modeling: Supplier exogenous production `Y` (currently stubbed)
- Step 2 of the transition (`docs/math_appendix.md` A.5, T2) defines
  `I_tilde = I + R + Y` for supplier nodes. The current implementation in
  `src/inventory_lab/sim/transition.py` skips `Y` and instead treats supplier
  inventory as infinite by zeroing the supplier deduction in Step 5 (see
  `graph.supplier_mask`).
- When supplier capacity or finite production is needed, add a
  `supplier_production_y(state, graph, ...)` term gated by config, populate
  `inv_avail` with it, and remove the supplier-deduction skip. Update A.5 and
  A.7 (X2) to match.

### Performance: Investigate `torch.compile` for transition kernel
- `torch.compile` is applied to the MLP policy in PPO training but not to the transition `step()` function, which is called thousands of times per rollout.
- The step function consists of sequential element-wise operations (scatter_add, arithmetic, clamp, where) that are strong candidates for kernel fusion.
- May require adaptation for in-place operations and generator-based RNG.
- Profile before/after with `torch.profiler` to measure actual gain on H100.
- Start with the rollout loop in `run_rollout()` since it has a simpler call graph than the PPO training loop.

### Performance: Eliminate remaining host-device sync in rollout done-mask path
- `run_rollout()` in `src/inventory_lab/sim/rollout.py` still has one `torch.where(done_mask)` per step that forces a host-device sync (data-dependent output size).
- The trajectory recording path is now sync-free (unconditional masked indexing), but the episode-completion path needs to materialize done indices for KPI computation and seed bookkeeping.
- The fully sync-free pattern (used in `vec_env.py`) is unconditional masked operations: always compute KPIs for all envs, mask-select results, and maintain a GPU-side episode counter. This avoids `torch.where` entirely.
- Implementing this requires refactoring the KPI accumulation and seed tracking to stay on-device, deferring per-episode splitting to after the loop. The downstream consumers in `monte_carlo.py` and `reporting.py` would also need to accept batched KPI tensors.
- Profile first: the sync cost is O(1) per step regardless of batch size; at large B and short T the relative overhead may already be negligible.
- Discovery candidate AST scans report host-synchronization-risk patterns as
  static findings. Only CUDA-visible `runtime_gpu_hot_path` evidence can produce
  the `hidden_cpu_sync` failure category or satisfy GPU-sensitive promotion
  claims; CPU-only timing remains diagnostic evidence.

### Policy tuning: Refine (s,S) parameters for test_structure_1
- The `ss_policy_ts1.yaml` parameters for warehouses and DCs use a simplified aggregate demand estimate (mu=25, sigma=6) rather than computing actual downstream demand aggregation per SKU.
- For a more realistic baseline, warehouse and DC reorder points should sum the demand of all downstream retailers they serve for each SKU, accounting for lead-time accumulation through the tiers.
- Retailer-level parameters are computed correctly from per-SKU demand in `normal_iid_ts1.yaml`.
- After tuning, re-run evaluation to compare fill rates and cost decomposition against the current baseline.
- This refinement is human accepted as future work and no longer blocks TS1
  representation-ranking discovery claims. Discovery artifacts should record the
  accepted readiness status while continuing to cite this item as a possible
  future baseline-quality improvement.

### Observation: Pipeline feature is aggregated, not per-day

- `build_obs()` in `src/inventory_lab/envs/observations.py` reduces the full
  `state.pipeline` tensor of shape `(B, E, K, L_max)` down to `(B, N*K)` by
  (a) summing across the `L_max` lead-time buckets and (b) scatter-adding
  per-edge totals to destination nodes. The resulting feature is "total
  inbound quantity per (node, SKU)" — it tells the policy *how much* is in
  transit but not *when* it arrives or *which edge* it came from.
- This is a real partial-observability hole, not just a normalization
  choice. For `L_max = 5` the policy cannot distinguish a unit arriving
  next period from one arriving four periods later, even though the cost
  and stockout consequences are very different. Two upstream warehouses
  shipping the same SKU to the same retailer are also indistinguishable
  in the feature.
- Likely impact: the policy under-reacts to imminent arrivals (over-orders
  when next-period inflow is already large) and over-reacts to far-future
  arrivals (treats them as if they were available now). Expect this to
  show up as excess holding cost on long-lead-time SKUs and avoidable
  stockouts immediately after a large but late shipment lands.
- Resolution options, in increasing fidelity / dim cost:
  1. **Per-bucket per-node summary**: sum edges to destinations but keep
     the `L_max` axis → feature shape `(B, N, K, L_max)` flattened to
     `(B, N*K*L_max)`. Baseline grows from 50 → 250 pipeline features.
  2. **Time-to-arrival moments**: emit `(total_inbound, mean_eta,
     next_period_inbound)` per `(node, SKU)` → `(B, N*K*3)` features.
     Cheaper than (1) and captures the most decision-relevant signal.
  3. **Full per-edge per-bucket**: keep `(B, E, K, L_max)` flattened.
     Most informative, scales worst with topology and `L_max`.
- Whichever option is chosen, update `compute_obs_dim()`, the
  `ObservationConfig` knobs, and the feature-layout docstring at the top
  of `observations.py`. Add a regression test that asserts the policy
  observation can distinguish two `SimState`s that differ only in how
  the same total pipeline mass is distributed across `L_max`.
- Also add a benchmark: train PPO with the current aggregated feature vs.
  option (2) on `baseline_structure` and `test_structure_1`, compare cost
  and fill rate. A cleanly winning option is the default going forward.
- The current aggregated observation feature policy is human accepted for TS1
  representation-ranking discovery claims. Richer pipeline features remain
  future work, not an active readiness blocker.

### Regularization: Reduce PPO overfitting
- **Reduce update epochs**: `update_epochs` is currently 6. Reducing to 3-4 limits how many gradient steps are taken on the same rollout data — the most common fix for PPO overfitting.
- **Increase entropy coefficient**: `entropy_coef` is currently 0.01. Raising to 0.02-0.05 prevents the policy from collapsing to a narrow action distribution too early. Consider an entropy schedule (high early, decay later).
- **Tighten clip ratio**: `clip_ratio` is currently 0.2. Reducing to 0.1-0.15 constrains per-update policy change. Most impactful when combined with high `update_epochs`.
- **Target KL early stopping**: Monitor approximate KL each inner epoch and stop the update loop early if KL exceeds a threshold (e.g., 0.01-0.02). Prevents large policy changes even when clipping is insufficient.
- **Separate policy and value networks**: Currently `shared_backbone: true`. Value-function loss gradients can distort policy feature representations. Separate backbones for policy and value heads avoid this interference.
- **Reduce network capacity**: `[256, 256]` with 121 obs dims / 37 action dims gives ~100K parameters. Smaller networks (`[128, 128]` or `[64, 64]`) generalize better.
- **Weight decay**: Add small `weight_decay` (e.g., 1e-4) to Adam as L2 regularization on weights.
