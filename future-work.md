## TODOs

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

### Policy tuning: Refine (s,S) parameters for test_structure_1
- The `ss_policy_ts1.yaml` parameters for warehouses and DCs use a simplified aggregate demand estimate (mu=25, sigma=6) rather than computing actual downstream demand aggregation per SKU.
- For a more realistic baseline, warehouse and DC reorder points should sum the demand of all downstream retailers they serve for each SKU, accounting for lead-time accumulation through the tiers.
- Retailer-level parameters are computed correctly from per-SKU demand in `normal_iid_ts1.yaml`.
- After tuning, re-run evaluation to compare fill rates and cost decomposition against the current baseline.

### Regularization: Reduce PPO overfitting
- **Reduce update epochs**: `update_epochs` is currently 6. Reducing to 3-4 limits how many gradient steps are taken on the same rollout data — the most common fix for PPO overfitting.
- **Increase entropy coefficient**: `entropy_coef` is currently 0.01. Raising to 0.02-0.05 prevents the policy from collapsing to a narrow action distribution too early. Consider an entropy schedule (high early, decay later).
- **Tighten clip ratio**: `clip_ratio` is currently 0.2. Reducing to 0.1-0.15 constrains per-update policy change. Most impactful when combined with high `update_epochs`.
- **Target KL early stopping**: Monitor approximate KL each inner epoch and stop the update loop early if KL exceeds a threshold (e.g., 0.01-0.02). Prevents large policy changes even when clipping is insufficient.
- **Separate policy and value networks**: Currently `shared_backbone: true`. Value-function loss gradients can distort policy feature representations. Separate backbones for policy and value heads avoid this interference.
- **Reduce network capacity**: `[256, 256]` with 121 obs dims / 37 action dims gives ~100K parameters. Smaller networks (`[128, 128]` or `[64, 64]`) generalize better.
- **Weight decay**: Add small `weight_decay` (e.g., 1e-4) to Adam as L2 regularization on weights.

