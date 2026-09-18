# Simulator and configuration review fixes

## Execution State

**Current Phase:** Phase 1 - Enforce synchronized TorchRL reset semantics
**Status:** pending
**Next Phase:** Phase 2 - Reject scalar demand without full supply eligibility
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path
**Integration Target:** min-sim-changes

## Goal and evidence

Resolve the two confirmed findings from the simulator/configuration review of
`163e0e0b85cb44d22e059f47f4f28fcf1f8a48d9`. Keep the fixes local to their
owning boundaries; manager-agent changes are excluded.

- **SIM-01:** `InventoryTorchRLEnv._reset()` ignores `_reset` and resets all
  physical rows. After one transition, masks `[True, False]` and `[False, False]`
  both reset clocks from `[1, 1]` to `[0, 0]`. TorchRL preserves the unselected
  row's prior observation, which then disagrees with the physical state.
- **SIM-02:** `validate_scenario_consistency()` skips the scalar demand check
  when the eligible SKU set is empty. A disconnected baseline retailer with
  scalar mean 5/std 0 loads and generates 50 units/day across 10 SKUs; equivalent
  explicit per-SKU demand correctly fails with no inbound supply path.

Existing review evidence: 602 CPU tests passed; 76 CUDA tests passed with one
intentional CPU-instance skip; a two-step 2,000-SKU CUDA TorchRL smoke passed.
These are historical context, not substitutes for this run's validation.

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/math_appendix.md` sections A.5, A.6, and A.12
- `docs/config_schema.md` scenario validation and TorchRL randomness sections
- `plans/simulator-config-review-fixes.md`

## Global Constraints

- Preserve simulator ownership of transitions, feasibility, costs, rewards,
  actual distributions, and KPIs. Keep adapters thin.
- Keep synchronized fixed-horizon environments. Do not add asynchronous episode
  counters, partial physical resets, new reset modes, or new dependencies.
- Resolve SIM-01 with this fixed behavior: absent mask or all-true mask performs
  the existing full reset; all-false mask is a no-op on an initialized environment;
  a mixed mask raises `ValueError` before any state, RNG, or pending-seed mutation.
  Boolean masks have the existing TorchRL done shape `(num_envs, 1)` on the
  environment device; reject malformed masks before mutation. An all-false reset
  before initialization raises a clear `ValueError`. Seed input does not override
  an all-false mask or make a mixed mask valid. Preserve existing full-reset and
  explicit-reseed behavior.
- For a no-op reset, preserve the current observation, diagnostics, clocks,
  inventory, pipeline, metrics, generator state, pending seed, and vector-env
  episode counter. Do not resolve the provider again or fabricate reset-zero
  observations/KPIs. Follow the installed TorchRL public reset contract, including
  its merging of unselected rows; do not mutate the caller's TensorDict.
- Resolve SIM-02 by requiring scalar demand eligibility to equal the complete
  compiled SKU set. Empty eligibility is invalid just like partial eligibility.
  Preserve explicit per-SKU behavior and omitted zero-demand pairs. Do not expand
  this into supplier-to-store reachability analysis or change initial-stock rules.
- Do not edit packaged network data, catalogs, policy algorithms, training loops,
  evaluation statistics, randomness versions, or anything under `agent/` or
  `workspace/`. No broad refactoring or schema migration.
- Keep GPU step paths device-local. Mask classification may happen at an explicit
  reset boundary; do not introduce checks or transfers into every simulator step.
- All validation failures block completion. No expected-failure exemptions or
  skipped CUDA gates may be reported as passes.
- Implementation uses the skill's isolated worktree and runtime. Verify editable
  imports resolve to that worktree; never sync/install into the launching checkout's
  environment. Coordinator alone maintains this plan and its future ledger/blockers.
- No implementation, ledger initialization, commits, push, or merge occurs merely
  from authoring this plan. Later execution follows the skill's local checkpoint
  workflow; remote integration needs separate authorization.

## Runtime and validation setup

Run commands from the assigned worktree root using its verified environment with
the library's development and TorchRL dependencies. The coordinator supplies
`PLAN_RUN_DIR` according to the skill. Before baseline and subsequent validation,
apply these exports in each command shell (or source a run-private environment
file containing them):

```bash
export PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$PLAN_RUN_DIR/uv-cache"
export HYPOTHESIS_STORAGE_DIRECTORY="$PLAN_RUN_DIR/hypothesis"
export RUFF_CACHE_DIR="$PLAN_RUN_DIR/ruff-cache"
export MYPY_CACHE_DIR="$PLAN_RUN_DIR/mypy-cache"
```

CUDA checks are required for the reset boundary because it accepts device tensors.
Before GPU commands select one visible GPU UUID, export it as `PLAN_GPU_UUID`,
and record the UUID/runtime in the ledger. Set `CUDA_VISIBLE_DEVICES` to that UUID
so the test device is `cuda:0`. Hold the host-wide
`/tmp/inventory-lab-gpu-$PLAN_GPU_UUID.lock` for each GPU command; a busy lock means
wait, not skip. If sandbox discovery fails, retry discovery and a tiny allocation
with escalation as required by repository guidance. No throughput benchmark or
multi-GPU run is required.

### Prepared run environment

- Run ID: `26085a4f2f2a4106b2bcda3b4e15fd5b`.
- Worktree: `/tmp/retail-inventory-lab-review-fixes-20260918`.
- Runtime: `/tmp/implement-plan-26085a4f2f2a4106b2bcda3b4e15fd5b-4bplphzi`.
- Source the runtime's `env.sh` before commands. It selects a private Python
  3.12.3 environment, redirects caches, and selects the GB300 GPU
  `GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d` for locked GPU commands.
- Dependencies are inherited read-only from the launching environment
  (PyTorch 2.13.0+cu130, TorchRL 0.12.0); the private environment's
  `inventory_lab` package resolves to this worktree's `inventory-lab/src`.
  Do not install or sync into the inherited environment.

## Baseline Validation Commands

```bash
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider -q -m "not gpu and not slow" tests/unit/test_torchrl_env.py tests/unit/test_vec_env.py tests/unit/test_scenario_config.py tests/regression/test_torchrl_sampling.py
CUDA_VISIBLE_DEVICES="$PLAN_GPU_UUID" flock "/tmp/inventory-lab-gpu-$PLAN_GPU_UUID.lock" uv run --offline --no-sync --directory inventory-lab python -c 'import torch; assert torch.cuda.is_available(); x = torch.ones(1, device="cuda:0"); torch.cuda.synchronize(); assert x.cpu().item() == 1'
git diff --check
```

## Phase 1 - Enforce synchronized TorchRL reset semantics

**Goal:** Reset masks cannot silently alter unselected simulator rows.

**Status:** pending

**Depends on:** none

**Scope:**

- Implement the fixed mask/seed behavior in Global Constraints at the TorchRL
  adapter boundary, reusing existing observation/KPI construction where needed.
- Add public-API regressions and document the supported synchronized reset contract.

**Out of scope:**

- Supporting mixed physical resets, changing automatic episode completion, or
  redesigning vector-environment state and counters.

**Required reads:**

- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `inventory-lab/tests/regression/test_torchrl_sampling.py`
- Installed TorchRL `EnvBase.reset` and its `_reset`/mask merge contract

**Expected write surfaces:**

- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `docs/config_schema.md`
- `plans/simulator-config-review-fixes.md` (coordinator bookkeeping only)

**Implementation order:**

1. Add regressions using `env.reset(tensordict)` after a real transition in a
   two-row environment with nonzero initial inventory. Name the new tests with
   `reset_mask` so the exact CUDA selection below is meaningful; use the existing
   CPU/GPU parameterization and markers.
2. Classify and validate masks before seed handling or calling the vector reset.
   Implement no-op and rejection behavior without altering the full-reset path.
3. Exercise absent, all-true, all-false, mixed, and malformed masks; include a
   mask with explicit seed input, initialization handling, and KPIs enabled/disabled.
   Compare returned observations to physical state. Verify rejected/no-op calls
   preserve RNG continuation using a matching untouched environment, and verify
   the next episode still terminates at its original horizon after a no-op.
4. Document the rejection of mixed masks and unchanged full-reset/reseed semantics.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider -q -m "not gpu and not slow" tests/unit/test_torchrl_env.py tests/unit/test_vec_env.py tests/regression/test_torchrl_sampling.py
CUDA_VISIBLE_DEVICES="$PLAN_GPU_UUID" flock "/tmp/inventory-lab-gpu-$PLAN_GPU_UUID.lock" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider -q -rs -m gpu -k reset_mask tests/unit/test_torchrl_env.py
uv run --offline --no-sync --directory inventory-lab python -m ruff check src/envs/torchrl_env.py tests/unit/test_torchrl_env.py
uv run --offline --no-sync --directory inventory-lab python scripts/run_mypy.py inventory_lab.envs.torchrl_env
git diff --check
```

**Acceptance checks:**

- [ ] Mixed masks fail before changing any physical state, counters, RNG, or seed.
- [ ] All-false masks preserve state, diagnostics, observation, and episode length;
  explicit seed input does not reseed or consume a pending seed.
- [ ] Absent/all-true masks preserve existing reset, explicit reseed, and Collector behavior.
- [ ] Invalid masks and uninitialized no-op requests fail with clear diagnostics.
- [ ] Regression assertions pass on CPU and CUDA; GPU cases execute rather than skip.
- [ ] Documentation matches the implemented boundary and no simulator semantics move.

**Review focus:**

- TorchRL's returned-row merge must agree with physical state; no-op diagnostics
  must not be rebuilt as reset-zero values. Check double-autoreset behavior,
  provider calls, aliasing, and seed handling without broadening the design.

## Phase 2 - Reject scalar demand without full supply eligibility

**Goal:** Equivalent demand configurations enforce the same supply constraints.

**Status:** pending

**Depends on:** Phase 1 - Enforce synchronized TorchRL reset semantics

**Scope:**

- Correct the scalar eligibility predicate and add focused bundle-loading tests.
- Document that scalar demand requires inbound eligibility for every compiled SKU.

**Out of scope:**

- Changing graph serviceability definitions, stochastic sampling, initial inventory,
  network contents, or the public config shape.

**Required reads:**

- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/config/demand.py`
- `inventory-lab/src/graph/types.py`
- `inventory-lab/src/sim/demand.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/regression/test_retail_network_scenario.py`
- `inventory-lab/tests/regression/test_retail_2000sku_scenario.py`

**Expected write surfaces:**

- `inventory-lab/src/config/scenario.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `docs/config_schema.md`
- `plans/simulator-config-review-fixes.md` (coordinator bookkeeping only)

**Implementation order:**

1. Reproduce the disconnected retailer using a temporary copy of an existing bundle;
   do not modify checked-in scenario files.
2. Require the scalar target's eligible set to equal the full SKU set, including
   the empty-set case, with a useful error identifying the affected retailer.
3. Check scalar and explicit per-SKU cases for disconnected, partial, and full
   assortments. Keep valid eligible per-SKU subsets and omitted zero-demand pairs.
4. Update the configuration documentation and run both retail scenario regressions.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider -q -m "not gpu and not slow" tests/unit/test_scenario_config.py tests/unit/test_graph_compiler.py tests/regression/test_retail_network_scenario.py tests/regression/test_retail_2000sku_scenario.py
uv run --offline --no-sync --directory inventory-lab python -m ruff check src/config/scenario.py tests/unit/test_scenario_config.py
uv run --offline --no-sync --directory inventory-lab python scripts/run_mypy.py inventory_lab.config.scenario
git diff --check
```

**Acceptance checks:**

- [ ] Scalar demand for a disconnected or partial-assortment retailer fails loading.
- [ ] Equivalent explicit demand for ineligible SKUs continues to fail loading.
- [ ] Full-assortment scalar demand and eligible explicit subsets still load.
- [ ] Omitted pairs retain zero demand and all built-in scenarios remain valid.
- [ ] No bundle files, digests for unchanged scenarios, or distribution laws change.

**Review focus:**

- Remove only the empty-set validation loophole. Do not redefine serviceability
  or inadvertently reject valid partial-assortment per-SKU demand.

## Final Validation Commands

```bash
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider -q -m "not gpu and not slow" tests/unit/test_torchrl_env.py tests/unit/test_vec_env.py tests/unit/test_sim_state.py tests/unit/test_policy_inputs.py tests/unit/test_scenario_config.py tests/unit/test_graph_compiler.py tests/unit/test_scenario_catalog.py tests/unit/test_selected_scenario_parity.py tests/regression/test_torchrl_sampling.py tests/regression/test_retail_network_scenario.py tests/regression/test_retail_2000sku_scenario.py
CUDA_VISIBLE_DEVICES="$PLAN_GPU_UUID" flock "/tmp/inventory-lab-gpu-$PLAN_GPU_UUID.lock" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider -q -rs -m gpu -k reset_mask tests/unit/test_torchrl_env.py
uv run --offline --no-sync --directory inventory-lab python -m ruff check src tests examples scripts
uv run --offline --no-sync --directory inventory-lab python scripts/run_mypy.py --package inventory_lab
git diff --check
```

Done means both phases and the skill's final integration review pass. Report the
exact CPU/CUDA selections and counts. Full training, distributed execution,
packaging/release installs, performance benchmarks, and manager-agent validation
are outside this bounded repair plan.
