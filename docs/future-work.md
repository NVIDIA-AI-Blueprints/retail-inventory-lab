## TODOs

### Distributed validation: Real 2-node acceptance

- Run the distributed acceptance job on real two-node hardware:
  `uv run --extra torchrl torchrun --nnodes=2 --nproc_per_node=<G> --rdzv-backend=c10d
  --rdzv-endpoint=<head_node>:<port> examples/gnn/train.py --experiment
  configs/experiments/ts1_experiment.yaml --output-dir <shared_fs_path>`.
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

- `torch.compile` is applied to the MLP policy in PPO training but not to the
  transition `step()` function, which is called thousands of times per rollout.
- The step function consists of sequential element-wise operations
  (`scatter_add`, arithmetic, clamp, where) that are strong candidates for
  kernel fusion.
- Profile before/after with `torch.profiler` to measure actual gain on H100.
- Start with the rollout loop in `run_rollout()` since it has a simpler call
  graph than the PPO training loop.

### Performance: Eliminate remaining host-device sync in rollout done-mask path

- `run_rollout()` in `src/inventory_lab/sim/rollout.py` still has one
  `torch.where(done_mask)` per step that forces a host-device sync
  (data-dependent output size).
- The trajectory recording path is now sync-free (unconditional masked
  indexing), but the episode-completion path needs to materialize done indices
  for KPI computation and seed bookkeeping.
- The fully sync-free pattern used in `InventoryVecEnv` is unconditional masked
  operations: always compute KPIs for all envs, mask-select results, and
  maintain a GPU-side episode counter. This avoids `torch.where` entirely.
- Implementing this requires refactoring KPI accumulation and seed tracking to
  stay on-device, deferring per-episode splitting to after the loop. Downstream
  consumers in `monte_carlo.py` and `reporting.py` would also need to accept
  batched KPI tensors.
- Profile first: the sync cost is O(1) per step regardless of batch size; at
  large B and short T the relative overhead may already be negligible.

### Policy tuning: Refine `(s, S)` parameters for test_structure_1

- The `ss_policy_ts1.yaml` parameters for warehouses and DCs use a simplified
  aggregate demand estimate rather than computing actual downstream demand
  aggregation per SKU.
- Add a calibration helper that reads the graph and demand config, computes
  downstream mean/variance by node and SKU, and writes reviewed `(s, S)`
  parameters back to config.
