# Repair simulator and configuration review findings

Reviewed September 11, 2026 on `min-sim-changes` at
`fac2b98999b415f501778851e15a54f3dffa3331`. Scope: simulator and configuration
contracts, graph/scenario assembly, and targeted environment/evaluation callers.
The IDs below belong to this review. All three findings remain open. Execute
the three phases below sequentially using `implement-plan`; preparation of this
document does not mark any implementation or validation complete.


## Execution State

**Current Phase:** Phase 1 - Derive fixed support from resolved execution means
**Status:** pending
**Next Phase:** Phase 2 - Reject unsafe decoded action quantities
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with plans/code-review-findings.md
**Integration Target:** min-sim-changes

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/math_appendix.md`
- `docs/config_schema.md`
- `plans/code-review-findings.md`

## Global Constraints

- Use an isolated implementation branch/worktree and private runtime under the
  `implement-plan` ownership protocol. Keep the launching checkout and its
  environment unchanged during execution. Only the coordinator edits plan
  status, creates the new run ledger/blocker sibling, stages, or commits.
- Run phases sequentially with a fresh implementation agent per phase and
  independent fresh review/repair agents. Finish exact validation, a CLEAR
  review and checkpoint bookkeeping before starting the next phase.
- Allow up to **five repair attempts per phase**, as explicitly requested by
  the user. A repair attempt is one fresh repair-agent cycle followed by exact
  validation and fresh independent review. Repairable implementation,
  validation and review failures may enter this loop without first being
  marked blocked; they do not require a new user confirmation. This overrides
  the skill's three-cycle limit and immediate-stop rule for repairable failures
  within the approved phase contract. After five unsuccessful attempts, stop
  and preserve complete blocker evidence. Missing authorization, unavailable
  required capabilities, ownership conflicts and unspecified product decisions
  still block immediately. Final integration repairs retain the skill's
  three-cycle limit; the five-attempt request applies to phases.
- Keep simulator truth in scenario components and `src/sim`. Do not change
  transition ordering, feasibility mathematics, costs/rewards, KPIs, observation
  layout, action shape/dtype, or scenario YAML/CSV inputs. Do not introduce a
  composite experiment loader or move simulator semantics into callers.
- Preserve randomness version 4 and fixed-execution-topology replay. Device
  spelling aliases must not change physical device, named streams, episode
  membership or results within a fixed execution topology. Do not promise
  cross-device replay. Preserve authored RuntimeConfig intent and the pure,
  hardware-independent launcher resolver; normalize devices at execution setup.
- Phase 1 intentionally corrects implicit fixed pipeline shape and boundary
  delays. Explicit support and stochastic sampling remain unchanged. Existing
  scenario and execution digest algorithms/schema versions remain unchanged;
  corrected execution tensors naturally change a digest when their values or
  shapes change. Never rewrite persisted artifacts or baseline scenario inputs.
- Phase 2 tightens rejection of unsafe action scales/decoded quantities while
  preserving existing valid decode arithmetic. Do not silently saturate,
  replace nonfinite values, or change requested actions to hide overflow.
- Retain device-local batched hot paths. No per-step CUDA ordinal discovery,
  host scalar extraction, D2H transfer, or Python loops over environments.
  Constructor-time resolution may read device metadata. Do not add dependencies.
- Require CPU and real single-GPU validation; no GPU gate is deferred. An
  all-skipped CUDA selection is not a pass. Optional second-device coverage
  below is explicitly separate from mandatory single-GPU qualification.
- Before product edits, add focused independent reproductions and record their
  expected failure against the phase base. New expected-failing regression
  demonstrations are evidence, not permission to waive an existing baseline
  failure. Every prescribed baseline command must pass before a phase starts.
- No unrelated cleanup, training redesign, assistant implementation, long
  training, distributed jobs, live services, pushes, PRs, merges, rebases or
  branch/worktree deletion. Final review traces affected consumers across the
  repository; read `agent/AGENTS.md` before inspecting assistant paths.

## Validation environment and GPU ownership

All commands below start in the assigned implementation worktree root. `uv`
changes into `inventory-lab` for Python commands, so test/source arguments in
those commands are library-relative. Before every command, including commands
run by subagents, the coordinator exports:

- `PLAN_RUN_DIR`: the runtime directory returned by the run reservation.
- `UV_PROJECT_ENVIRONMENT=$PLAN_RUN_DIR/venv`.
- `UV_CACHE_DIR=$PLAN_RUN_DIR/uv-cache`.
- `PYTHONDONTWRITEBYTECODE=1`.
- `HYPOTHESIS_STORAGE_DIRECTORY=$PLAN_RUN_DIR/hypothesis`.
- `MYPY_CACHE_DIR=$PLAN_RUN_DIR/mypy-cache`.
- `RUFF_CACHE_DIR=$PLAN_RUN_DIR/ruff-cache`.

Use Python 3.12, matching the successful review runtime. The baseline sync
creates the private environment with dev and TorchRL extras; do not reuse or
modify the launching environment. Dependency downloads and GPU execution can
require `sandbox_permissions="require_escalated"`. A failed sandbox discovery
must be retried outside the sandbox before classifying hardware unavailable.
Verify imports resolve to the assigned worktree before validation. Record exact
commands, versions, source paths, results and snapshot fingerprints in the ledger;
keep logs and transient outputs in the assigned runtime directory.

The mandatory GPU target is NVIDIA GB300 UUID
`GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d`, mapped to logical `cuda:0` by the
commands below. Acquire the UUID-specific host-wide `flock` for each complete
GPU command, including subprocess children. Check competing compute processes
before execution; wait for uncoordinated workloads instead of skipping gates or
reporting timing contaminated by other jobs. A busy GPU is waiting, not a failed
repair attempt. The coordinator may substitute an available CUDA UUID and its
matching lock as an execution-only preparation adjustment, record the replacement
in the plan before baseline, and preserve all test selections and thresholds.

For nonzero-current-device coverage, the phase must include a CPU metadata test
that resolves an unqualified CUDA device with a mocked current ordinal of 1 and
preserves explicit ordinals. This is a resolution oracle, not multi-GPU runtime
validation. A separately marked `multi_gpu` test should exercise two real
visible devices and reject a mismatched template/mask/policy state. If two GPUs
are available and idle, run that optional test with both UUID locks held and
record the result; otherwise record the explicit runtime coverage gap. It is not
part of the mandatory single-GPU completion gate and must not be counted as a
successful multi-GPU check when unexecuted.

## Baseline Validation Commands

Run before adding reproductions or changing product code. No existing failure
is waived. GPU commands must run outside the sandbox when sandbox restrictions
hide the driver. The known defects use unqualified CUDA or new numerical edge
cases; existing baseline checks below must still pass.

```bash
uv sync --frozen --directory inventory-lab --python 3.12 --extra dev --extra torchrl
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -c 'from pathlib import Path; import sys, torch, torchrl, tensordict, inventory_lab; assert Path(inventory_lab.__file__).resolve() == Path("src/__init__.py").resolve(); print(sys.version, torch.__version__, torchrl.__version__, tensordict.__version__, inventory_lab.__file__)'
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m ruff check src tests examples scripts
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python scripts/run_mypy.py
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_sim_state.py tests/unit/test_env_factory.py tests/unit/test_runtime_config.py tests/unit/test_lead_time.py tests/unit/test_actions.py tests/unit/test_torchrl_env.py tests/regression/test_evaluation.py -m "not gpu and not slow and not multi_gpu and not live" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --offline --no-sync --directory inventory-lab python -c 'import torch; assert torch.cuda.is_available(); x = torch.ones(1, device="cuda:0"); torch.cuda.synchronize(); print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, x)'
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_transition.py tests/unit/test_lead_time.py tests/unit/test_actions.py tests/performance/test_rollout.py -m "gpu and not slow and not multi_gpu and not live" -q
git diff --check
```

## Final Validation Commands

Run after all phases have checkpoint commits. These are the bounded library
release selections, not an unrestricted repository suite. Assistant worker,
slow, multi-GPU and live tests are excluded. TorchRL must be installed and its
mandatory adapter cases must execute. Record any other skips with their reason;
no skip of a required changed-contract assertion or CUDA gate is acceptable.

```bash
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m ruff check src tests examples scripts
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python scripts/run_mypy.py
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "not gpu and not slow and not performance and not multi_gpu and not live" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "gpu and not slow and not multi_gpu and not live" -q
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python scripts/check_release_dependencies.py --mode minimal --output-dir "$PLAN_RUN_DIR/final-minimal"
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir "$PLAN_RUN_DIR/final-torchrl-bounds"
git diff --check
```

Final independent review must inspect the entire implementation diff and trace
source/config construction, direct rollout, environment factories, heuristic
and trusted-local policies, MLP decoding, evaluation and persistence consumers.
Verify all three findings against their original reproductions and ensure
normalization fixes and TorchRL seed lifecycle from earlier work remain intact.
Do not mark Final Review complete until validation and a fresh independent
review are CLEAR. Retain source-checkpoint identities and the coordinator ledger.

## ILCR-001 — HIGH — GPU: unresolved CUDA device rejects valid state

**Location:** `inventory-lab/src/sim/state.py:240`, `SimState.zeros`.
Callers include `src/envs/factory.py`, `src/envs/vec_env.py`, and
`src/sim/rollout.py` within `inventory-lab/`.

**Trigger and observed behavior:** A single-process
`RuntimeConfig(device="cuda", num_envs=1)` retains the unqualified device
through launcher resolution and component/environment construction. The
initial-inventory tensor has a concrete device, such as `cuda:0`, but the
state validator compares it directly with `torch.device("cuda")`. These
devices compare unequal, producing:

```text
ValueError: initial_inventory_template must be on the simulator device cuda, got cuda:0
```

**Contract and impact:** `RuntimeConfig` explicitly supports `cuda`.
Scenario-based environment reset and evaluation must accept a template on
the device selected by that setting. Instead, initialization fails before
the first transition. An explicit `cuda:0` works around the defect.

**Validation:** Confirmed on real CUDA outside the sandbox with PyTorch
2.13.0+cu130. A tiny allocation succeeded. The public environment factory
with baseline, one environment, horizon two, seed seven, default action
decoding, and observation time scale two failed at reset with `cuda`;
the identical `cuda:0` case reset and stepped successfully with zero raw
actions. An earlier FakeTensor diagnostic reproduced the same comparison.
The sandbox's lack of CUDA access was a separate execution restriction.

**Minimum repair:** Resolve the execution device to a concrete ordinal
consistently before device validation and allocation, respecting the current
CUDA device and launcher-selected rank. Inspect action-metric-mask device
checks for the same unresolved-device comparison.

**Acceptance:** Add CUDA regressions for public scenario environment reset
and evaluation using both `cuda` and explicit ordinals. Cover an unqualified
device with a nonzero current ordinal when hardware permits. Correctly placed
tensors must pass, and tensors on a different GPU must still be rejected.

## ILCR-002 — MEDIUM — Mathematical: fixed support uses unresolved means

**Location:** `inventory-lab/src/sim/lead_time.py:64`, `_compute_lmax` and
its use in `LeadTimeModule.__init__`.

**Root cause:** With fixed mode and no explicit `clamp_max`, depth uses
every authored group and override mean with Python projection. Actual lead
times instead use resolved edge means narrowed to float32. Superseded defaults
and different projection precision can therefore change implicit support.

**Executed CPU reproductions:**

- On the baseline graph, set every lane-group mean to 1,000 and override
  every edge mean to 1, with fixed/deterministic mode and round projection.
  Every actual delay is 1, but `L_max` is 1,000. At batch 4,096, seven edges
  and ten SKUs, pipeline plus pipeline scratch require 2,293,760,000 bytes
  instead of 2,293,760 bytes. These are calculated tensor-storage sizes;
  no throughput improvement or GPU peak-memory measurement is claimed.
- Set every group mean to `1.49999999`, with no overrides, fixed mode and
  round projection. Execution means become float32 `1.5`, which projects
  to 2, but Python-derived depth is 1, clipping actual delays to 1. Setting
  an otherwise nonbinding explicit `clamp_max=10` produces delays of 2.

**Contract and impact:** The configuration schema defines implicit fixed
depth using the maximum resolved mean, and execution tensors use float32.
The mismatch can allocate excessive pipeline memory and alter arrival timing
at projection boundaries.

**Minimum repair:** Derive implicit fixed support from the resolved float32
edge means using the same projection as actual fixed lead times. Preserve
explicit `clamp_max` authority and the effective lower bound. Keep resolution
at construction time, outside the transition hot path.

**Acceptance:** Add regressions for fully superseded group maxima, unused
groups, partial overrides, and float32 projection boundaries for floor,
round and ceil. Assert both depth and realized delays. Retain explicit-support
and stochastic-support behavior and test CPU/CUDA semantic parity.

## ILCR-003 — MEDIUM — Mathematical: action scaling admits nonfinite state

**Locations:** `inventory-lab/src/config/policy.py:141`,
`ActionConfig.scale_must_be_positive`, and
`inventory-lab/src/envs/actions.py:79`, `decode_actions`.

**Trigger and observed behavior:** `ActionConfig(scale=1e100)` passes
validation because the scale is finite and positive as a Python float.
With zero float32 raw actions, default softplus decoding and scaling produce
infinities. The public baseline vector environment then returns NaN reward
and nonfinite inventory on its first step. This was reproduced on CPU with
one environment, horizon two, seed seven, and observation time scale two.

**Root cause and contract:** The config does not check float32
representability, and decoding checks raw-action finiteness only before
transform/scaling. Invalid decoded quantities reach feasibility arithmetic,
where operations such as infinity times zero create NaNs. Decoding must
provide finite canonical quantities before physical state is mutated.

**Minimum repair:** Reuse `validate_finite_float32` to require an action scale
that remains finite and positive in execution dtype. Also guard decoded
quantities after transformation/scaling/projection: even representable scales
can overflow when multiplied by finite raw outputs. Keep the runtime guard
device-local and reject the action before transition mutation.

**Acceptance:** Cover unrepresentable and underflowing scales, finite-input
multiplication overflow, and ordinary valid decoding. Assert invalid requests
cannot corrupt state. Run CPU checks and existing bounded CUDA invalid-action
subprocess checks so device assertions do not poison later tests.

## Review validation and limits

Evidence below is current for the reviewed product revision. The review made
no simulator/configuration code changes.

- Configuration/core selection: 479 CPU tests passed; 157 GPU cases deselected.
- Transition, buffers, actions, observations, runtime, factory, invariants,
  rollout and trajectory selection: 245 passed, one TorchRL factory case
  skipped because the optional dependency was absent, 155 cases deselected.
- After installing the requested local RL dependencies, TorchRL 0.12.0 and
  TensorDict 0.12.2 imported successfully. The previously skipped factory test
  and `tests/unit/test_torchrl_env.py` all passed: 21 tests, no skips.
- Independent hand transition on baseline E-3/SKU 1001: warehouse inventory
  10, retailer inventory 1, next-period arrivals 2, request 4, lead time 2,
  and demand 5 yield warehouse inventory 6, retailer inventory 0, lost sales
  2, and pipeline quantity 4 in the two-period bucket. Costs are
  `[3, 100, 100, 4, 4.4]`, totaling 211.4, including the SKU shipping override.
  Buffered and unbuffered execution matched within float32 tolerance.
- Existing pipeline/reset, feasibility, warmup, policy-input isolation and
  version-4 fixed-topology replay regressions passed. These passes do not
  cover the open findings above.
- CUDA discovery and a tiny public reset/step ran outside the sandbox and
  confirmed ILCR-001. Broad CUDA profiler/scaling gates were not executed;
  reuse `tests/performance/test_rollout.py` and
  `tests/performance/test_ts1_structure.py` when validating repairs.
- Full training, distributed execution and assistant RunSpec/worker audits
  were outside this focused review. No broader qualification is claimed.

Use `uv` and the repository's test guidance for repairs. If sandboxed CUDA
discovery fails, follow the root `AGENTS.md` instruction to retry discovery
and a tiny allocation with `sandbox_permissions="require_escalated"`.

## Phase 0 - Resolve concrete execution devices

**Goal:** Resolve ILCR-001 across simulator setup and direct consumers while
preserving the physical device selected by runtime intent.

**Status:** complete

**Depends on:** none

**Scope:**

- Make unqualified CUDA resolve to the current CUDA ordinal at execution setup;
  explicit ordinals remain authoritative. Keep CPU execution free of CUDA
  discovery and keep `resolve_launcher_runtime` pure.
- Ensure graph device metadata, scenario component execution device, state
  templates, rollout action-metric masks, factory comparisons and evaluation
  validation use consistent concrete execution devices. Authored runtime intent
  remains unchanged; execution metadata may record the resolved ordinal.
- Apply the same setup rule to `PolicyBuildContext` and `ValidatedPolicy` so
  trusted-local and DynamicSS policies do not fail after state initialization
  succeeds. Validate compatibility of preloaded components by resolved physical
  device, without moving tensors to hide mismatches.
- Bind constructed execution objects to their resolved device. Later changes
  to the global current device must not silently retarget them. Prefer existing
  tensor metadata; one small private setup helper is an allowed implementation
  choice, not a new runtime/configuration abstraction.
- Add public reset/step, direct rollout and scenario evaluation regressions for
  unqualified and explicit device spelling with initial templates and explicit
  action-metric masks. Include CPU behavior and true wrong-device rejection.

**Out of scope:**

- New runtime fields, hardware discovery inside the pure launcher resolver,
  automatic device transfers, changing device selection policy, distributed
  execution redesign or RNG/provenance schema changes.

**Required reads:**

- `inventory-lab/src/config/runtime.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/src/graph/types.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/policies/factory.py`
- `inventory-lab/src/policies/local_python.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/unit/test_local_python_policy.py`
- `inventory-lab/tests/regression/test_evaluation.py`

**Expected write surfaces:**

- `inventory-lab/src/_device.py` (new private setup helper, only if used)
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/policies/factory.py`
- `inventory-lab/src/policies/local_python.py`
- `inventory-lab/tests/unit/test_device_resolution.py` (new)
- `inventory-lab/tests/unit/test_sim_state.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/unit/test_runtime_config.py`
- `inventory-lab/tests/unit/test_local_python_policy.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `docs/config_schema.md`
- `plans/code-review-findings.md` (coordinator bookkeeping only)

**Implementation order:**

1. Add a real CUDA reproduction of the original public factory reset error,
   with baseline, one environment, horizon two, seed seven, default action
   decoder and observation time scale two. Record failure before product edits.
2. Resolve execution-device aliases consistently in the owning construction
   paths. Trace every device comparison listed above; avoid fixing only the
   first failing template check or weakening mismatch detection to device type.
3. Add a CPU ordinal-resolution oracle and real single-GPU tests comparing
   `cuda` with `cuda:0` for state, DynamicSS/local-policy execution, masks,
   public factories, direct rollout and scenario evaluation. Compare matched
   seeded results on the same device, not samples across devices.
4. Add the separately marked optional two-device test described in the global
   runtime section. Verify binding survives a later change of current device
   and reject templates/masks on another device. Keep no-GPU unit tests valid.
5. Document authored intent versus concrete execution-device identity and
   run every exact phase validation command.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_device_resolution.py tests/unit/test_sim_state.py tests/unit/test_env_factory.py tests/unit/test_runtime_config.py tests/unit/test_local_python_policy.py tests/unit/test_torchrl_env.py tests/regression/test_evaluation.py -m "not gpu and not slow and not multi_gpu and not live" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_device_resolution.py tests/unit/test_sim_state.py tests/unit/test_env_factory.py tests/unit/test_local_python_policy.py tests/regression/test_evaluation.py tests/performance/test_rollout.py -m "gpu and not slow and not multi_gpu and not live" -q
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m ruff check src tests examples scripts
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [x] The original `device="cuda"` factory reset and one-step reproduction passes on real CUDA; explicit `cuda:0` and CPU behavior remain passing.
- [x] Same-device alias cases pass for scenario evaluation and direct rollout with initial templates and explicit action-metric masks, including preloaded components.
- [x] DynamicSS and trusted-local policy construction/calls accept matching resolved devices; mismatched devices remain rejected without transfers.
- [x] CPU tests verify current ordinal 1 resolution, explicit-ordinal preservation, pure launcher behavior and no CPU-path CUDA discovery; optional real two-device coverage is reported accurately.
- [x] Existing constructed objects stay bound to the originally resolved device rather than following later global device changes.
- [x] Physical-device-equivalent aliases preserve seeded results and scenario execution identity; authored runtime intent is retained.
- [x] All exact phase commands pass, required CUDA cases execute without skips, and warmed rollout profiler gates remain passing.

**Review focus:**

- Unresolved comparisons in downstream callers, policy graph/state agreement,
  semantic comparison of preloaded components, current-device changes after
  construction, metadata intent versus execution and accidental hot-path
  hardware queries. Do not accept a fix that merely hardcodes ordinal zero.

## Phase 1 - Derive fixed support from resolved execution means

**Goal:** Resolve ILCR-002 by making implicit fixed pipeline depth agree with
actual resolved float32 lead-time projection.

**Status:** pending

**Depends on:** Phase 0 - Resolve concrete execution devices

**Scope:**

- Resolve edge-group defaults and per-edge overrides first, then derive implicit
  fixed depth from the maximum projected float32 mean of actual graph edges,
  bounded below by the effective lower clamp.
- Ignore superseded defaults and known but unused lane groups when deriving
  depth. Preserve canonical group-key and graph-consistency validation.
- Preserve explicit `clamp_max` authority, stochastic support, sample shapes,
  sampling scopes and named-stream consumption. Keep scalar depth resolution
  at construction time and public constructor/property signatures unchanged.
- Update the private `_compute_lmax` helper and its direct tests to consume
  resolved execution values; do not retain a competing config-only depth
  algorithm to satisfy old private-helper expectations.
- Document the corrected implicit fixed-state shape and projection-boundary
  behavior without changing packaged scenario inputs or digest algorithms.

**Out of scope:**

- Stochastic distribution changes, support caps chosen for memory convenience,
  pipeline layout redesign, float64 simulation, RNG changes or new lead-time
  configuration fields.

**Required reads:**

- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/config/_numeric.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/buffers.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/tests/unit/test_lead_time.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_transition.py`
- `inventory-lab/tests/unit/test_selected_scenario_parity.py`
- `inventory-lab/tests/regression/test_gpu_improvement_contracts.py`
- `inventory-lab/scripts/benchmark_gpu_simulator.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/tests/unit/test_lead_time.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_transition.py`
- `docs/config_schema.md`
- `docs/math_appendix.md`
- `plans/code-review-findings.md` (coordinator bookkeeping only)

**Implementation order:**

1. Reproduce and record the original all-overridden maximum and float32
   `1.49999999` round-boundary failures before changing the module.
2. Derive implicit support from already resolved float32 edge values using the
   same projection as fixed sampling. Retain explicit support unchanged and
   avoid introducing per-sample scalar reads.
3. Add independent expected-value tests for superseded and unused groups,
   partial overrides, lower clamp, floor/ceil integer boundaries, round ties
   and adjacent authored values that narrow to those boundaries. Assert depth
   and actual delays rather than only private helper output.
4. Verify the public custom-scenario loader propagates the corrected depth to
   state and scratch allocation. Use tiny batches and storage arithmetic to
   prove the 1,000-to-1 reduction without allocating a multi-gigabyte test.
5. Use deterministic transition inputs to assert arrival timing at the corrected
   delay on CPU/CUDA. Preserve packaged stochastic scenario tensors, explicit
   support and existing pipeline/reset conservation checks. Update docs and
   run every exact phase validation command.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_lead_time.py tests/unit/test_scenario_config.py tests/unit/test_selected_scenario_parity.py tests/unit/test_transition.py tests/unit/test_rollout_randomness.py tests/regression/test_gpu_improvement_contracts.py -m "not gpu and not slow and not multi_gpu and not live" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_lead_time.py tests/unit/test_transition.py tests/unit/test_selected_scenario_parity.py tests/regression/test_gpu_improvement_contracts.py tests/performance/test_rollout.py -m "gpu and not slow and not multi_gpu and not live" -q
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m ruff check src tests examples scripts
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Group means 1,000 with all actual edges overridden to 1 produce implicit depth 1 and actual delays 1, with matching small state/scratch allocations.
- [ ] Authored mean `1.49999999` narrows to float32 1.5 and gives delay/depth 2 with round projection and no upper clamp.
- [ ] Independent floor, round and ceil boundary cases, partial overrides, unused groups and effective lower clamp all produce the specified depth and delays.
- [ ] Explicit support, stochastic scopes/draws and packaged baseline/TS1 execution tensors remain unchanged.
- [ ] Deterministic CPU/CUDA transitions insert shipments in the expected bucket and deliver them at the corrected period; pipeline alias/reset/conservation regressions pass.
- [ ] All exact phase commands pass and required CUDA cases execute without skips; support resolution adds no per-step scalar extraction.

**Review focus:**

- Authored versus resolved precision, overridden/unused defaults, explicit
  support authority, duplicated depth formulas, construction ordering,
  independent arrival-time oracles and digest changes attributable only to
  corrected implicit fixed execution tensors.

## Phase 2 - Reject unsafe decoded action quantities

**Goal:** Resolve ILCR-003 by rejecting unsafe scale configuration and
nonfinite decoded quantities before they reach simulator transitions.

**Status:** pending

**Depends on:** Phase 1 - Derive fixed support from resolved execution means

**Scope:**

- Require action scale to remain finite and strictly positive after float32
  narrowing, using the existing shared numeric validator while retaining
  authored precision in the config model.
- Check decoded quantities after nonnegativity transformation, scaling and
  optional rounding with the device-local asynchronous assertion primitive.
  Keep the existing raw-action guard. Preserve valid action arithmetic.
- Cover public vector environment integration and the action configuration
  shared by neural training/inference. On CPU, invalid decoded actions must
  raise before any physical state, clock or KPI mutation.
- On CUDA, preserve asynchronous failure semantics: surface the assertion in
  a bounded fresh subprocess at synchronization. Do not promise recovery or
  inspect state on a poisoned CUDA context, and do not introduce per-step
  synchronization to make the error synchronous.

**Out of scope:**

- Adding silent clipping/saturation, changing action shape/dtype or requested
  versus realized accounting, rewriting local Python policy validation,
  changing policy serialization schemas or broadening into other config fields.

**Required reads:**

- `inventory-lab/src/config/_numeric.py`
- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/envs/actions.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/sim/rationing.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/tests/unit/test_actions.py`
- `inventory-lab/tests/unit/test_runtime_config.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `inventory-lab/tests/performance/test_normalization.py`

**Expected write surfaces:**

- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/envs/actions.py`
- `inventory-lab/tests/unit/test_actions.py`
- `inventory-lab/tests/unit/test_runtime_config.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `inventory-lab/tests/performance/test_normalization.py`
- `docs/config_schema.md`
- `plans/code-review-findings.md` (coordinator bookkeeping only)

**Implementation order:**

1. Record pre-fix failures for accepted scale `1e100` and for multiplication
   overflow with finite float32 raw actions and a representable scale. Confirm
   the original public CPU vector-environment reproduction corrupts inventory
   and reward; keep this in diagnostics, not as desired behavior in tests.
2. Apply float32 representability/positive-survival validation to ActionConfig
   scale and add the post-decode asynchronous finiteness guard.
3. Add config cases for overflow, underflow-to-zero, nonfinite/nonpositive
   inputs and representable positive boundary values. Test all three decoder
   methods with rounding enabled/disabled, safe outputs, and finite-input
   overflow. Reuse maintained config construction/serialization tests.
4. Assert public CPU environment rejection preserves physical state, time and
   KPI accumulators. Extend the existing fresh CUDA subprocess pattern for
   decoded overflow with a timeout and an explicit expected rejection marker.
   The parent must remain usable for subsequent valid GPU tests.
5. Use the existing warmed normalized-environment step profiler gate to ensure
   the added action guard introduces no host synchronization/D2H. Update the
   configuration contract and run every exact phase validation command.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_actions.py tests/unit/test_runtime_config.py tests/unit/test_vec_env.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py -m "not gpu and not slow and not multi_gpu and not live" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --offline --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_actions.py tests/unit/test_vec_env.py tests/performance/test_normalization.py tests/performance/test_rollout.py -m "gpu and not slow and not multi_gpu and not live" -q
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python -m ruff check src tests examples scripts
CUDA_VISIBLE_DEVICES="" uv run --offline --no-sync --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] `ActionConfig(scale=1e100)` and scales that underflow to zero reject during validation; representable positive scales retain authored precision.
- [ ] Finite raw inputs that overflow after decoding/scaling reject rather than returning infinities or NaNs, for clamp/relu/softplus and either rounding setting.
- [ ] Invalid decoded actions leave CPU environment physical state, clocks and KPI accumulators unchanged.
- [ ] CUDA overflow assertions surface in bounded fresh subprocesses with explicit expected-error checks; subsequent parent-process valid GPU execution passes.
- [ ] Safe action values, shape, dtype, device and valid serialization round trips remain unchanged.
- [ ] All exact phase commands pass, required CUDA cases execute without skips and the warmed environment/rollout profiler gates show no added host synchronization or D2H.

**Review focus:**

- Validation before float32 narrowing, post-transform overflow, true pre-step
  rejection on CPU, honest asynchronous CUDA semantics, subprocess isolation,
  serialized policy reuse of ActionConfig and unchanged valid policy intent.
