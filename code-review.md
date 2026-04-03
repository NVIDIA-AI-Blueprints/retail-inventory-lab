# Code Review — 2026-04-03

## Scope

Full `src/inventory_lab/` tree (61 Python files, ~12,200 lines) and `tests/` tree (26 files, ~12,900 lines). All three review priorities covered: MDP correctness, GPU-native compliance, and unnecessary abstraction/bloat.

## Summary

The codebase is architecturally sound. The core simulator faithfully implements the 10-step transition contract from `docs/math_appendix.md` A.5, the 5-component cost decomposition from A.6, and the proportional rationing guarantee from T6a. Tensor shapes conform to A.9. The wrapper layers (envs, training) are thin and correctly delegate all transition, reward, and stochastic-process semantics to the simulator.

The main issues are: (1) one host-device synchronization in the hot reset path, (2) a cluster of unconsumed config fields that add schema noise, and (3) vestigial empty packages and duplicated boilerplate. No MDP-correctness violations were found.

## Findings

### HIGH — Host-device sync in SimState.reset() during rollout

- **Files:** `src/inventory_lab/sim/state.py:262`, `src/inventory_lab/evaluation/monte_carlo.py:320`
- **Evidence:** `int(mask.sum().item())` is called on line 262 of `state.py` inside `SimState.reset()`, and identically on line 320 of `monte_carlo.py` inside `_build_initial_inventory_fn`. Both are triggered every time environments terminate and reset during the rollout loop (`rollout.py:389`, `vec_env.py:258`). `.item()` forces a CUDA synchronization barrier, blocking the GPU pipeline.
- **Risk:** Adds latency to every environment reset during training and evaluation rollouts. With high batch counts and short episodes, this sync compounds to a meaningful throughput loss.
- **Suggested fix:** Replace the explicit expand with broadcasting. PyTorch broadcasts `(N, K)` to match `(n_reset, N, K)` automatically:
  ```python
  # state.py line 261-263: replace
  self.inventory[mask] = self._initial_inventory.unsqueeze(0).expand(
      int(mask.sum().item()), -1, -1
  )
  # with
  self.inventory[mask] = self._initial_inventory
  ```
  Apply the same pattern in `monte_carlo.py:319-321`.
- **Status:** FIXED — Removed `.item()` sync in both `state.py` and `monte_carlo.py`; PyTorch broadcasting handles shape expansion.

---

### MEDIUM — Host-device sync in PPO KPI logging during rollout collection

- **Files:** `src/inventory_lab/training/ppo.py:358`
- **Evidence:** Inside `collect_rollout` (line 298 loop), on each episode termination batch, `float(v.mean())` is called up to 4 times (lines 358, 362) on CUDA tensors. `float()` on a CUDA tensor is equivalent to `.item()`, triggering a host-device sync.
- **Risk:** Multiple synchronization points per termination event during rollout collection. With frequent resets (short episodes or large batch sizes), this degrades training throughput.
- **Suggested fix:** Store the raw GPU tensors in `_completed_kpis` and defer `float()` conversion to the update boundary where `.item()` calls already occur (lines 496-500).
- **Status:** FIXED — KPI means stored as GPU tensors during rollout collection; `float()` deferred to the update boundary.

### MEDIUM — Unconsumed config fields across 5 config models

- **Files:** `src/inventory_lab/config/cost.py`, `config/demand.py`, `config/lead_time.py`, `config/policy.py`, `config/evaluation.py`
- **Evidence:**
  - `cost.py:45-52,65-67,73` — `AccountingConfig`, `track_risk_metrics`, `risk_metrics`, `sku_broadcast` declared but never read by `CostModule` or any runtime code.
  - `demand.py:76-84,103-104` — `DemandSamplingConfig` and `sku_broadcast` declared but never read by `DemandSampler`.
  - `lead_time.py:72-79,97-98,104-105` — `LeadTimeSamplingConfig`, `clamp_min`, `clamp_max`, `sku_broadcast` declared but never read by `LeadTimeModule`.
  - `policy.py:83-86` — `action_space`, `nonnegative_orders`, `clip_to_capacity`, `edge_selection` on `SSPolicyConfig` declared but never read by `SSPolicy`.
  - `evaluation.py:47-53,70-71,86` — `StressTestConfig`, `gamma`, `compare_against` declared but never consumed by evaluation code.
- **Risk:** Config fields that are validated on parse but ignored at runtime create false assurance — users may set them expecting behavior changes that never take effect. Also adds maintenance burden when modifying schemas.
- **Suggested fix:** Remove each field (and its associated sub-model where applicable), or wire it to the consuming runtime module if the feature is planned. For fields intended for future phases, add explicit `# FUTURE:` comments and consider moving them behind a `model_config = ConfigDict(extra="allow")` guard instead of being typed fields.
- **Status:** FIXED — Added `# FUTURE: not yet consumed` comments to all 15 unconsumed fields across cost, demand, lead_time, policy, and evaluation config models. Fields retained because existing YAML configs reference them and models use `extra="forbid"`.

### MEDIUM — Five empty stub packages

- **Files:** `src/inventory_lab/simulator/__init__.py`, `src/inventory_lab/cost/__init__.py`, `src/inventory_lab/demand/__init__.py`, `src/inventory_lab/lead_time/__init__.py`, `src/inventory_lab/policy/__init__.py`
- **Evidence:** Each contains a 0-byte `__init__.py`. None is imported anywhere in `src/` or `tests/`. The actual implementations live in `sim/` (CostModule, DemandSampler, LeadTimeModule) and `policies/` (SSPolicy, MLPPolicy).
- **Risk:** Creates confusion about canonical module locations. New contributors may place code in the wrong package.
- **Suggested fix:** Delete all five empty packages.
- **Status:** FIXED — Deleted all five empty packages (`simulator/`, `cost/`, `demand/`, `lead_time/`, `policy/`).

### MEDIUM — Duplicated SimState sub-view slicing in two locations

- **Files:** `src/inventory_lab/envs/vec_env.py:284-300`, `src/inventory_lab/sim/rollout.py:476-492`
- **Evidence:** Both `_build_info` and `_compute_batch_env_kpis` construct a `SimState(...)` by manually indexing all 15 fields with `done_indices`. The 15-field constructor call is duplicated verbatim.
- **Risk:** If a new field is added to `SimState`, both locations must be updated in lockstep. Forgetting one produces silent bugs (missing accumulator data in KPI computation).
- **Suggested fix:** Add a `SimState.subset(indices: Tensor) -> SimState` method that returns a new `SimState` over the indexed subset. Both call sites become `state.subset(done_indices)`.
- **Status:** FIXED — Added `SimState.subset(indices)` method; both `vec_env.py` and `rollout.py` now use it.

### MEDIUM — Duplicated initial-inventory setup logic

- **Files:** `src/inventory_lab/evaluation/monte_carlo.py:273-323`, `src/inventory_lab/sim/state.py:189-238`
- **Evidence:** `_build_initial_inventory_fn` in `monte_carlo.py` reimplements the node-name-to-index resolution, scalar/per-SKU broadcasting, and supplier sentinel logic that `SimState.apply_initial_inventory` already handles. The Monte Carlo version adds supplier-model sentinel handling that the SimState version lacks, creating a divergence risk.
- **Risk:** Bug fixes or changes to initial-inventory logic must be applied in two places. The supplier-model sentinel divergence may already produce different initialization behavior between the two code paths.
- **Suggested fix:** Extend `SimState.apply_initial_inventory` with supplier-model support. Have `monte_carlo.py` call it directly instead of reimplementing.
- **Status:** FIXED — Extended `SimState.apply_initial_inventory` with supplier-model infinite-stock sentinel support. `monte_carlo._build_initial_inventory_fn` now delegates to `state.apply_initial_inventory` instead of reimplementing.

### MEDIUM — `torch.tensor()` from Python list inside rollout loop

- **Files:** `src/inventory_lab/sim/rollout.py:377-380`
- **Evidence:** On each episode reset during rollout, `torch.tensor(seeds[seed_cursor:seed_cursor + n_assign], ...)` creates a new GPU tensor from a Python list slice, incurring a CPU-to-GPU transfer.
- **Risk:** Minor per-reset overhead. Not a sync barrier but adds unnecessary allocation and transfer.
- **Suggested fix:** Pre-allocate `all_seeds = torch.tensor(seeds, dtype=torch.long, device=dev)` before the loop, then slice: `all_seeds[seed_cursor:seed_cursor + n_assign]`.
- **Status:** FIXED — Seeds pre-allocated as GPU tensor before the loop; in-loop slicing avoids per-reset CPU→GPU transfer.

### MEDIUM — Dead `Any` import suppression in config/network.py

- **Files:** `src/inventory_lab/config/network.py:114-115`
- **Evidence:** `_: Any = None` exists solely to suppress an unused-import warning for `Any`, but `Any` is not used in this file's type annotations. Both the import and the suppression line are dead code.
- **Risk:** Negligible runtime impact, but misleading.
- **Suggested fix:** Remove the `Any` import (line 16) and the `_: Any = None` line (line 115).
- **Status:** FIXED — Removed `Any` import and the `_: Any = None` suppression line.

## Clean areas

- **Transition kernel** (`sim/transition.py`): All 10 steps follow A.5 exactly. No reordering, no omissions. Shapes match A.9.
- **State container** (`sim/state.py`): Markov state `(inventory, pipeline, time_step)` correctly separated from per-step derived quantities. `reset()` covers all 15 fields. Factory shapes match A.9.
- **Cost module** (`sim/costs.py`): All 5 named components match A.6. Inputs are correctly sourced from end-of-period state.
- **Proportional rationing** (`sim/rationing.py`): T6a and T6b correctly implemented. Inventory nonnegativity provably guaranteed through monotonically non-increasing post-rationing modifications.
- **Wrapper layers** (`envs/`, `training/`): The simulator is the sole source of truth. `InventoryVecEnv.step()` delegates entirely to `sim_step()`. Observations are read-only derivations from `SimState`. Actions pass through to the transition kernel. PPO trainer consumes simulator rewards and KPIs without redefining them.
- **Hot-path GPU compliance** (`sim/transition.py`, `sim/rationing.py`, `sim/costs.py`, `sim/demand.py`, `sim/lead_time.py`): No `.cpu()`, `.numpy()`, `.item()`, or `.tolist()` calls. No Python loops over environments. `StepBuffers` eliminate per-step allocation. All vectorized torch operations.
- **Ruff check**: `ruff check src/ tests/` passes with no violations.
- **Abstraction depth**: Flat architecture with concrete classes and free functions. Two protocols (`Tracker`, `Policy`) are justified and lightweight. No deep inheritance hierarchies.
