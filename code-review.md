# Code Review — 2026-04-08

## Scope
Reviewed the full `src/` and `tests/` trees plus phase-relevant configs and docs, with extra attention on:
- `src/inventory_lab/sim/`
- `src/inventory_lab/policies/`
- `src/inventory_lab/envs/`
- `src/inventory_lab/training/`
- `src/inventory_lab/config/`
- `configs/experiments/`
- `configs/lead_times/`
- `tests/test_config.py`
- `tests/test_ts1_structure.py`
- `docs/math_appendix.md`
- `docs/simulator_tests.md`
- `docs/config_schema.md`
- `docs/data_contract.md`
- `configs/networks/COMPILED_GRAPH_SPEC.md`

## Summary
The core simulator shape contracts, 10-step transition order, thin env wrapper, and graph/action wiring are generally in good shape. The most significant issues are in two areas: the runtime still does not support two constraint classes that the formal simulator contract presents as part of the model, and the baseline rollout path still contains Python branching on CUDA tensors that will synchronize the device every step. For X1/X2 specifically, the architecture should support those constraints explicitly, even if development configs set them to very high values so they behave as effectively non-binding limits.

Scaled-network coverage is better than before, but there are still validation and automation gaps around experiment manifests. In particular, one important config validation hole can defer failures from `inventory-lab validate` to runtime, and the `test_structure_1` experiment is not covered by a full load-and-consistency test.

## Findings

### HIGH — Contracted X1/X2 constraints are not representable or enforced at runtime
- **Files:** `docs/math_appendix.md`, `src/inventory_lab/config/simulator.py`, `src/inventory_lab/sim/transition.py`, `src/inventory_lab/sim/rationing.py`
- **Evidence:** `docs/math_appendix.md:319-355` defines storage capacity `(X1)` and supplier outbound capacity `(X2)` as simulator constraints. `src/inventory_lab/config/simulator.py:31-37` only models `supplier_model.mode: "uncapacitated"`. `src/inventory_lab/sim/transition.py:149-175` and `src/inventory_lab/sim/rationing.py:138-201` enforce proportional rationing, edge bounds, and shared pool capacity `(X4)`, but there is no storage-capacity enforcement and supplier deductions are explicitly zeroed at `src/inventory_lab/sim/transition.py:172-173`.
- **Risk:** Any scenario that assumes finite node storage or capped supplier throughput will simulate with the wrong transition semantics while still looking “valid.” That breaks the simulator-as-source-of-truth contract for future scaled or constrained networks.
- **Suggested fix:** Implement `X1`/`X2` as first-class runtime constraints, including config/graph representation and tests, but allow development scenarios to set those limits to very high values so they are effectively non-binding by default, similar to the current use of very loose edge/shared-capacity settings.
- **Status:** FIXED — Added `node_storage_cap` (X1) and `supplier_out_cap` (X2) tensors to `CompiledGraph`, initialized to inf by compiler. Added `has_finite_storage_cap`/`has_finite_supplier_cap` Python-bool flags to avoid hot-path sync. `SupplierModelConfig` now accepts `mode="capacitated"` with `capacity_per_period`. `proportional_rationing()` enforces X2 (Stage 1b) and X1 (Stage 4) when finite caps are present. `run.py._apply_capacity_config()` wires experiment config to graph tensors.

### HIGH — Baseline GPU rollout path still forces host synchronization every step
- **Files:** `src/inventory_lab/sim/rollout.py`, `src/inventory_lab/policies/ss_policy.py`
- **Evidence:** `src/inventory_lab/sim/rollout.py:265-268`, `303-305`, and `329-331` branch on `valid.any()` / `done_mask.any()` inside the main rollout loop. `src/inventory_lab/policies/ss_policy.py:135-145` branches on `valid.any()` on every `(s,S)` policy call. In contrast, `src/inventory_lab/envs/vec_env.py:271-279` and `303-308` already document and avoid this exact sync pattern.
- **Risk:** On CUDA, these Python truth-value checks synchronize the device every step, throttling the very baseline rollout path used to validate scaling. The effect gets worse as larger `N`, `E`, `K`, and `|F|` increase per-step work and make hidden syncs more expensive.
- **Suggested fix:** Remove Python branching on CUDA tensors from the hot path. Use empty-index no-op paths, precomputed valid indices for static graph masks, or mask-based scatter/gather that stays entirely on device.
- **Status:** FIXED — `ss_policy.py`: precomputed valid (node, SKU, action) indices in `__init__`; removed per-step `valid.any()` sync from `__call__`. `rollout.py`: removed `valid.any()` guards on trajectory recording (unconditional masked indexing). Consolidated `done_mask.any()` + `torch.where()` double-sync into single `torch.where()` + `.numel()` check, reused `done_indices_all` for reset to avoid second `torch.where` call.

### MEDIUM — Lead-time consistency validation does not ensure every graph lane type is covered
- **Files:** `src/inventory_lab/config/experiment.py`, `src/inventory_lab/sim/lead_time.py`
- **Evidence:** `src/inventory_lab/config/experiment.py:361-371` checks that `edge_groups` names are known lane types, but it does not verify that every `graph.lane_types` value has a corresponding group in the loaded lead-time config. `src/inventory_lab/sim/lead_time.py:101-103` then does `config.edge_groups[lane_str]` unconditionally during module construction.
- **Risk:** A new compiled graph can pass `inventory-lab validate` and still fail later at simulator startup with a `KeyError` as soon as it introduces a lane type missing from the lead-time YAML. That is exactly the kind of scale-up wiring error the validation layer is supposed to catch early.
- **Suggested fix:** Extend `validate_experiment_consistency()` to compare the compiled graph’s lane types against `config.lead_time.edge_groups` and emit an explicit validation error for any missing group before runtime initialization.
- **Status:** FIXED — Added reverse lane-type coverage check to `validate_experiment_consistency()`: computes the set of lane types actually present in the graph and errors on any that lack a corresponding `edge_groups` entry.

### MEDIUM — Experiment `execution` settings are parsed but not used by runtime entry points
- **Files:** `src/inventory_lab/config/experiment.py`, `src/inventory_lab/run.py`, `configs/experiments/baseline_experiment.yaml`, `configs/experiments/ts1_experiment.yaml`
- **Evidence:** `src/inventory_lab/config/experiment.py:41-48` defines `ExecutionConfig`, and `src/inventory_lab/config/experiment.py:181-184` stores it on the loaded experiment. A repo-wide search shows no runtime use of `config.execution`; `src/inventory_lab/run.py:93-108`, `116-130`, and `138-157` dispatch purely by CLI command. Meanwhile `configs/experiments/baseline_experiment.yaml:24-34` and `configs/experiments/ts1_experiment.yaml:23-26` set execution flags that look authoritative.
- **Risk:** The experiment manifest is not actually the source of truth for whether training or evaluation is allowed. Users can read the YAML one way and get different behavior from the CLI, which is especially risky for “safe baseline” or validation-only experiments.
- **Suggested fix:** Either enforce `execution` in `run.py`/CLI entry points or remove/deprecate the field and its YAML values so manifests cannot imply behavior that runtime ignores.
- **Status:** FIXED — Added `_check_execution_mode()` in `run.py` that validates `enable_training`/`enable_evaluation` flags before proceeding. Called from `run_train()` and `run_evaluate()`. Raises `ValueError` when the execution config explicitly disables the requested run type; no-op when `execution` is absent (backwards compatible).

### MEDIUM — `test_structure_1` lacks a full experiment load-and-consistency regression
- **Files:** `tests/test_config.py`, `tests/test_ts1_structure.py`, `configs/experiments/ts1_experiment.yaml`
- **Evidence:** `tests/test_config.py:152-165` and `622-688` load and validate only `baseline_experiment.yaml`. There are no references to `ts1_experiment.yaml` in `tests/test_config.py`, while `tests/test_ts1_structure.py:67-103` loads the ts1 sub-configs piecemeal instead of validating the composed experiment manifest at `configs/experiments/ts1_experiment.yaml:1-27`.
- **Risk:** The scaled scenario can drift at the experiment-manifest layer even if the graph, demand, cost, lead-time, and policy files each still load individually. That leaves the main scale-up experiment dependent on manual CLI validation instead of an automated regression.
- **Suggested fix:** Add a `tests/test_config.py` case that loads `configs/experiments/ts1_experiment.yaml`, compiles `test_structure_1`, and asserts `validate_experiment_consistency()` returns no errors.
- **Status:** FIXED — Added `test_ts1_experiment_consistent_with_graph()` to `TestExperimentConsistency` in `tests/test_config.py`. Loads `ts1_experiment.yaml`, compiles the graph, asserts N=18/E=25, and verifies `validate_experiment_consistency()` returns no errors.

## Clean areas
- `src/inventory_lab/sim/transition.py` follows the documented 10-step event order from arrivals through time advance.
- `src/inventory_lab/sim/rationing.py` keeps non-supplier inventory nonnegative and enforces edge bounds plus shared capacity-pool scaling coherently.
- `src/inventory_lab/envs/vec_env.py` remains a thin wrapper around simulator state and transition logic instead of redefining dynamics.
- `src/inventory_lab/graph/compiler.py` preserves stable node/edge/SKU indexing and compiled action-space wiring.
- `tests/test_ts1_structure.py` does cover the scaled graph’s topology, masks, dimensions, and short rollout/KPI smoke behavior.
- `python -m ruff check src/ tests/` passes with no lint findings.
# Code Review — 2026-04-07

## Scope

Full review of `src/inventory_lab/` (61 Python files) and `tests/` (all test files).

Modules reviewed in depth:
- `sim/` — transition.py, state.py, costs.py, rationing.py, demand.py, lead_time.py, kpi.py, rollout.py, buffers.py
- `envs/` — vec_env.py, actions.py, observations.py
- `training/` — ppo.py, rollout_buffer.py
- `policies/` — mlp_policy.py, ss_policy.py
- `config/` — all 12 config modules
- `evaluation/` — monte_carlo.py, reporting.py, manifest.py
- `graph/` — types.py, compiler.py

## Summary

The codebase is in strong shape after Milestone 4. The simulator core (`sim/`) is the clear source of truth for all MDP semantics — wrappers, training, and evaluation layers consume simulator outputs without redefining transition, reward, or stochastic-process logic. The 10-step transition contract from `docs/math_appendix.md` A.5 is faithfully implemented in `transition.py` with the correct step order. All hot-path computation (transition, rationing, cost, observation construction) is fully vectorized over the batch dimension with no Python loops over environments.

No HIGH findings were identified. Six MEDIUM findings exist — primarily performance optimizations and minor code hygiene issues. The most impactful is the already-tracked `torch.compile` opportunity for the transition kernel. The architecture is clean, GPU-native, and well-tested.

## Findings

### MEDIUM — Host-device sync via `done_mask.any()` in rollout step loop

- **Files:** `src/inventory_lab/sim/rollout.py`
- **Evidence:** Line 330: `if done_mask.any():` converts a GPU bool tensor to a Python bool every step of the evaluation/baseline rollout loop. This forces a `cudaDeviceSynchronize`, blocking the GPU pipeline.
- **Risk:** Adds latency to every step of evaluation rollouts. For short episodes (T=30) with large batches (B=4096), the relative overhead is small. For longer episodes or smaller batches, the sync can become a meaningful bottleneck. The training path (`envs/vec_env.py`) correctly avoids `.any()` by using unconditional masked operations (see lines 270-279 comment).
- **Suggested fix:** Replace with unconditional `done_indices = torch.where(done_mask)[0]` and gate subsequent work on `done_indices.numel() > 0`. Note: `torch.where` on GPU also requires a sync for data-dependent output size, so the improvement is primarily in unblocking the unconditional state-reset path. A deeper fix would refactor the rollout loop to use the same unconditional masked pattern as `vec_env.py`, deferring per-episode KPI splitting entirely to after the loop.
- **Status:** DEFERRED — The suggested `torch.where` replacement still requires a host-device sync for data-dependent output size. A proper unconditional masked refactor is a significant rewrite best done as a dedicated performance PR with profiling.

### MEDIUM — `torch.compile` not applied to transition kernel (already tracked)

- **Files:** `src/inventory_lab/sim/transition.py` (entire `step()` function)
- **Evidence:** The `step()` function is called thousands of times per rollout and consists of sequential element-wise operations (scatter_add, arithmetic, clamp, where) that are strong candidates for kernel fusion. The MLP policy is compiled (ppo.py line 190) but the transition kernel is not. This is already tracked in `PLAN.md` under "Performance: Investigate `torch.compile` for transition kernel."
- **Risk:** Missing kernel fusion leaves significant single-GPU throughput on the table. Each of the 10 transition steps launches separate CUDA kernels with Python dispatch overhead between them.
- **Suggested fix:** Apply `torch.compile` to `step()` or to the rollout loop body. Start with `run_rollout()` (simpler call graph). May require adaptation for in-place operations and generator-based RNG. Profile with `torch.profiler` before/after to measure actual gain on H100.
- **Status:** DEFERRED — Already tracked in PLAN.md as a TODO. Requires profiling and careful adaptation for in-place ops and RNG.

### MEDIUM — Per-step `torch.zeros_like` allocation in SSPolicy

- **Files:** `src/inventory_lab/policies/ss_policy.py`
- **Evidence:** Line 128: `torch.zeros_like(ip)` inside `__call__` allocates a fresh `(B, N, K)` tensor every step during SS policy rollouts:
  ```python
  order_qty = torch.where(
      ip < self._s.unsqueeze(0),
      self._S.unsqueeze(0) - ip,
      torch.zeros_like(ip),  # <-- per-step allocation
  )
  ```
- **Risk:** Unnecessary GPU allocator pressure during baseline rollouts. With B=4096, N=5, K=10, this allocates and discards 204,800 floats per step.
- **Suggested fix:** Replace `torch.zeros_like(ip)` with scalar `0.0`. PyTorch's `torch.where` supports scalar broadcasting: `torch.where(ip < self._s.unsqueeze(0), self._S.unsqueeze(0) - ip, 0.0)`.
- **Status:** FIXED — Replaced `torch.zeros_like(ip)` with scalar `0.0` in `ss_policy.py` line 128.

### MEDIUM — Post-loop per-episode Python splitting in rollout.py

- **Files:** `src/inventory_lab/sim/rollout.py`
- **Evidence:** Lines 416-425: After the rollout loop completes, batch KPI tensors are split into per-episode Python dicts via nested loops:
  ```python
  for batch_kpis in collected_batch_kpis:
      n = next(iter(batch_kpis.values())).shape[0]
      for i in range(n):
          kpis = {k: v[i : i + 1].clone() for k, v in batch_kpis.items() ...}
  ```
  With ~18 KPI keys and `num_episodes` potentially in the hundreds or thousands, this creates `18 * num_episodes` tensor slice+clone operations in Python.
- **Risk:** For large `num_episodes` (e.g., 1000 Monte Carlo episodes), the Python-level loop and per-element tensor operations add measurable overhead to post-rollout processing. Not in the step hot path but can dominate total evaluation time for large episode counts.
- **Suggested fix:** Batch-split using `torch.split` or `torch.unbind` per KPI key instead of per-element Python slicing. Alternatively, keep batch KPIs in their batched form and only split when the downstream consumer requires per-episode access.
- **Status:** DEFERRED — Post-loop processing is not in the step hot path. Refactoring the KPI data structure to stay batched would require changes to downstream consumers in monte_carlo.py and reporting.py.

### MEDIUM — Unused variable in monte_carlo.py (ruff F841)

- **Files:** `src/inventory_lab/evaluation/monte_carlo.py`
- **Evidence:** Line 447: `requested = set(eval_cfg.metrics)` is assigned but never read (flagged by ruff F841).
- **Risk:** Dead code; minor confusion for maintainers.
- **Suggested fix:** Remove the assignment. If the variable was intended to filter metrics, implement the filtering or add a TODO.
- **Status:** FIXED — Removed the unused `requested` assignment.

### MEDIUM — Line too long in test_tracking.py (ruff E501)

- **Files:** `tests/test_tracking.py`
- **Evidence:** Line 109: 127 characters, exceeding the 100-character limit (ruff E501).
- **Risk:** Style violation.
- **Suggested fix:** Break the function signature across multiple lines.
- **Status:** FIXED — Broke `start_run` signature and body across multiple lines.

## Clean areas

The following modules and areas passed all review checks with no issues:

- **Transition kernel** (`sim/transition.py`): Correctly implements the 10-step contract from A.5 in exact order. All operations vectorized over batch dimension B. No Python loops over environments. No `.cpu()`/`.numpy()`/`.item()` in the function body. `StepBuffers` integration eliminates per-step allocations.

- **Cost module** (`sim/costs.py`): `compute()` matches the 5-component decomposition from A.6. Fully vectorized with no Python loops in the compute path. Init-time loops over N/E are bounded by graph topology (N≤5, E≤7) and run once.

- **Rationing module** (`sim/rationing.py`): Correctly implements proportional rationing (T6a), edge bounds (T6b), capacity pool limits (X4), and post-pool-scaling T6b re-enforcement. Supplier nodes correctly skipped. Inventory nonnegativity guaranteed by construction.

- **State module** (`sim/state.py`): Tensor shapes match A.2 and A.9. All 17 state/accumulator tensors properly documented. `zeros()` factory and `reset()` method are correct. `subset()` enables efficient batched KPI computation.

- **StepBuffers** (`sim/buffers.py`): Clean pre-allocation pattern. All 7 scratch tensors allocated once and zeroed in-place via `.zero_()`. Eliminates per-step GPU allocator pressure in the transition hot path.

- **Demand sampler** (`sim/demand.py`): Implements equation (D) correctly. In-place `normal_()` avoids allocation. Integer projection applied correctly.

- **Lead-time module** (`sim/lead_time.py`): Implements equation (L) correctly. Fixed and stochastic modes properly handled. L_max derived from config.

- **KPI module** (`sim/kpi.py`): All 14 KPIs computed on-device. VaR/CVaR correctly implemented. No host transfers.

- **Wrapper layer** (`envs/vec_env.py`): Thin wrapper. Delegates all transition/reward/stochastic semantics to `sim_step()`. No semantic duplication. Unconditional masked auto-reset avoids per-step `.any()` sync for the main reset path.

- **Actions** (`envs/actions.py`): Correctly maps raw NN outputs to non-negative simulator actions. Does not enforce inventory constraints (correctly left to transition kernel).

- **Observations** (`envs/observations.py`): All features derived from simulator state tensors. No CPU ops. Pre-allocated pipe_buffer eliminates per-step allocation.

- **PPO trainer** (`training/ppo.py`): `torch.compile` applied to policy (reduce-overhead mode). `torch.no_grad()` used during rollout collection and evaluation. Metric accumulation deferred to update boundary with single host transfer. Mixed precision support via BF16 autocast.

- **MLP policy** (`policies/mlp_policy.py`): Clean forward path. Orthogonal initialization. No CPU ops in forward/inference.

- **Config layer** (`config/`): 12 validated Pydantic models covering all config sections. No declared-but-unused fields found in runtime paths.

- **Graph layer** (`graph/`): Compiled graph is immutable after construction. Pre-computed index maps and masks. `cycle_length` stored as Python int to avoid hot-path `.item()`.
