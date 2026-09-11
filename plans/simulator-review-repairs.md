# Simulator Review Repairs

## Execution State

**Current Phase:** Phase 6 - Validate the combined changes for release
**Status:** complete
**Next Phase:** none
**Final Review:** complete
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

Execution progress and validated checkpoints are recorded below and in the
sibling run ledger. Historical review evidence remains separate from run validation.

- Review baseline: `min-sim-changes` at
  `8a975c00eec97a717cc44cbca8298c7b10e7ebe4`.
- Scope: the five confirmed simulator findings, the subsequent non-agent library
  test review, release validation, and documentation of changed metric and record
  semantics. Agent implementation and agent test behavior are out of scope.

## Goal

Correct empirical CVaR and episode-seed provenance, remove dynamic index
extraction from the reviewed GPU rollout path, and repair GPU tests so they
exercise current APIs without contaminating subsequent tests. Preserve physical
transitions, charged costs, policy information boundaries, and the version-4
fixed-execution-topology randomness contract.

Make the simulation/configuration suite trustworthy and maintainable for release:
repair test infrastructure, close meaningful assertion and validation gaps, and
consolidate repeated tests without losing behavioral coverage. Prefer small
fixtures and explicit parameter tables to a new testing framework. Test count
reduction is not an acceptance criterion.

## Evidence and finding map

The review ran this checkout's source on NVIDIA GB300 with Python 3.12.3 and
PyTorch 2.14.0+cu130, using an existing development environment. These results
describe the baseline only; they are not validation of future repairs.

| ID | Finding | Reproduced evidence | Phase |
| --- | --- | --- | --- |
| R001 | CVaR includes excess tail probability | For 19 zero costs and one cost of 1,000, both simulator and evaluation return 500 instead of 1,000 | 1 |
| R002 | Boolean selection creates dynamic GPU indices | The eight-step rollout profiler gate records nine `aten::nonzero` calls | 3 |
| R003 | Float conversion loses seed identity | Seeds `9007199254740992` and `9007199254740993` become identical in episode records | 2 |
| R004 | GPU tests call obsolete interfaces | Two transition tests omit policy inputs; one cost test omits cost parameters | 0 |
| R005 | Invalid-action test poisons the CUDA process | An asynchronous device assertion escapes the synchronous exception expectation and causes later CUDA failures | 0 |

Baseline validation:

- Core, invariants, rollout, and TS1 selection: 749 passed, 4 failed; 2 expensive
  tests deselected. The failures correspond to R002 and R004.
- Adapter, scenario, and evaluation selection: 241 passed, 3 failed, 7 errors.
  The failures/errors were associated with R005 and its contaminated CUDA context.
- Fresh-process action selection excluding six invalid-input cases: 72 passed.
- Both configured-resolver GPU profiler gates and the TS1 Monte Carlo batch
  scaling gate passed.
- A separate matched-input CPU/GPU transition passed: warehouse inventory 12,
  retailer inventory 0, pipeline quantity 8, lost sales 2, cost components
  `[6, 100, 80, 8, 8]`, and reward `-202`.
- Hypothesis fuzz tests, expensive rollouts, and multi-GPU execution were not run.
  The available environment lacked Hypothesis.

### Subsequent read-only test review

The separate test review inventoried 40 non-agent library test modules (744 test
functions; parameterization produces more collected cases). Its CPU selection
passed 968 tests, with 17 GPU/performance/slow cases deselected. The packaging
test initially failed to download build dependencies and passed in a separate
network-enabled run. This review did not execute GPU tests. CPU substitutions
reproduced the three obsolete-interface failures already tracked by R004.

Coverage from the CPU test process, excluding subprocess execution, was:

| Area | Covered lines | Covered branches |
| --- | --- | --- |
| Simulator | 1,025 / 1,054 (97%) | 235 / 270 (87%) |
| Configuration | 943 / 1,040 (91%) | 212 / 310 (68%) |
| Graph | 452 / 492 (92%) | 151 / 180 (84%) |
| Environment adapters | 357 / 367 (97%) | 66 / 76 (87%) |

These are baseline execution measurements, not proof that assertions detect
incorrect results or that all supported devices/dependencies work. In particular,
rationing had approximately 99% combined execution coverage while several
constraint rules lacked independent expected-output assertions.

| ID | Test-review finding | Evidence / affected area | Phase |
| --- | --- | --- | --- |
| T001 | TorchRL coverage is optional in the library CI job | `.github/workflows/pr-tests.yml` installs `[dev]`; most TorchRL tests skip without the extra, while `test_env_factory.py` has an unguarded TorchRL call | 0 |
| T002 | Device selection is inconsistent with test markers | Shared `device` silently prefers CUDA; module-local `_available_devices()` adds unmarked CUDA cases | 0 |
| T003 | Constraint execution coverage exceeds assertion coverage | `test_transition.py::TestRationing::test_rationing_scales_down_excess_requests` checks only nonnegative inventory; the direct proportional case uses one edge; shipment bounds and weighted/time-bucketed pools lack direct arithmetic checks | 4 |
| T004 | Ordinary configuration rejection paths are missing | Scenario-to-graph consistency, demand forms, lead-time combinations, evaluation protocol, and launcher validation | 4 |
| T005 | Some assertions do not establish their advertised behavior | Locally constructed reward equality, reconstructed demand identity, shuffled-edge counts, unchanged-inventory GPU parity, and repeated fixed `L_max` assertion | 0, 4, 5 |
| T006 | Randomized inputs are incompletely reproducible | Property actions use unseeded `torch.rand`; demand statistics omit standard deviation, and demand floor/ceil paths are untested | 4 |
| T007 | Duplicate tests/setup and obsolete fixtures increase maintenance | Repeated output-contract checks, duplicate lane rejection and KPI cases, legacy YAML fixtures, duplicate `ts1_network_dir`, and a large serialized-policy validation test | 5 |
| T008 | Performance checks mix test placement and implementation details | Functional tests under `performance/`, duplicate profiler helpers, whole-rollout `.cpu()` allowance, and an incidental `aten::slice` assertion | 3, 5 |

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/math_appendix.md`
- `docs/config_schema.md`
- `inventory-lab/pyproject.toml`
- `plans/simulator-review-repairs.md`

## Global Constraints

### User-approved repair policy

The user explicitly authorized resolving the Phase 1 blocker and continuing
with up to five repair attempts per phase before blocking. This overrides the
implement-plan skill's immediate stop for repairable validation/review failures
and its three-cycle limit for this run. Repair routine formatting within approved
files without asking again. Record each repair attempt and its evidence; use fresh
repair agents for review findings, rerun exact validations, and require independent
CLEAR review before checkpointing. Do not weaken acceptance criteria or extend
product semantics beyond this plan. An unavailable external capability or an
unspecified design decision still requires a genuine blocker rather than five
identical retries. Preserve all existing blocker history.


### Run isolation

This run uses branch `codex/implement-simulator-review-repairs-20260911` in
`/home/nvidia/wjcoupe/retail-inventory-lab-simulator-repairs-20260911`, based on
`f92577bf22c1d84925cb00e41cc165bfde690252`. Its integration target is
`codex/simulator-review-repair-plan`; integration requires separate authorization.
Run ID: `2bacfb9d6611409584731ae0cf12e295`.
Set `PLAN_RUN_DIR=/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs`
and `UV_PROJECT_ENVIRONMENT=$PLAN_RUN_DIR/venv` for every validation command.
All former fixed `/tmp` coverage and disposable-environment paths now resolve
under this runtime directory; test selections and acceptance criteria are unchanged.
Never use or synchronize another worktree's environment. GPU workloads must
hold a per-user host lock keyed by GPU UUID for their entire command lifetime,
including children. Observe other GPU processes before timing; occupied or
uncoordinated GPU resources require waiting, not a passing performance claim.


All commands below run from the repository root; `--directory inventory-lab`
changes the Python command's working directory to the package. Use a supported
Python 3.11–3.13 runtime. Resolve dependencies through `uv`; record resolved
versions and the actual source import path, rather than reusing historical logs.
CUDA validation is part of this run's definition of done, not a deferred gate.
Missing CUDA, dependency resolution failures, unexpected skips, and failing
validation commands block the owning phase. Do not replace them with CPU passes.
No baseline failure is exempted. Baseline commands deliberately exercise
unaffected contracts; R001–R005 are repaired and gated in their owning phases.
Phase-specific commands remain fixed through their phase; later consolidation
uses marker-based suite discovery so moving a file cannot remove it from closeout.
The coordinator owns plan status, the run ledger, and blocker bookkeeping under
the implement-plan skill. Keep all seven phases sequential, with fresh independent
implementation/review agents and local checkpoint commits. No push or PR is part
of this execution.

- Keep simulator mathematics in `inventory-lab/src/sim/`. Evaluation may reuse
  simulator helpers; do not introduce a second metric formula in the assistant.
- Keep scenario bundles authoritative and managed composition in RunSpecs.
- Add no dependencies, compatibility loaders, or generic metric framework.
- Preserve explicit seeds, stream derivation, batching, and rank assignment.
  R003 fixes record representation, not RNG behavior.
- Preserve asynchronous device validation in production. Test isolation must
  not add synchronization to ordinary action decoding or simulator steps.
- Keep edits out of generated results and `workspace/`. Temporary diagnostic
  output belongs outside the repository.
- Inspect the actual environment and source import path before testing. Do not
  assume the review machine, sibling environment, or temporary paths still exist.
- Advance each phase from `pending` to `in_progress` before implementation and
  to `complete` only after validation, independent review, and its checkpoint.
  Do not copy baseline results forward as passing repair evidence.
- Separate behavior repairs from mechanical test moves/consolidation. When
  combining tests, record which existing guarantees each replacement retains.
  Do not derive expected values from the same production calculation being tested.
- Keep named-stream, partial-batch, masked-reset, initial-inventory, warmup,
  actual-cost/forecast separation, provider timing, terminal-observation/KPI,
  TorchRL spec/episode-boundary, packaging, and artifact round-trip coverage.
  Similar assertions at different public boundaries are not automatically redundant.
- Library-only validation must not require assistant dependencies. Explicitly
  exclude the agent-owned worker integration from the library-only command/job;
  any relocation into the agent suite is a separate scoped change, not an excuse
  to expand this plan into agent behavior changes.

## Baseline Validation Commands

Run before product edits. CPU visibility is explicitly disabled for this baseline
because Phase 0 has not yet corrected hardware-dependent fixture selection.
This is a narrow passing-baseline gate, not a claim that the unrepaired suite
passes. The known CUDA reproductions in the evidence map are not executed here.
Network access for dependency installation and actual CUDA access for the later
phases must be available; inability to provision them is a blocker.

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -c "import sys, inventory_lab, torch, torchrl; print(sys.version); print(inventory_lab.__file__); print(torch.__version__); print(torchrl.__version__)"
CUDA_VISIBLE_DEVICES="" uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_sim_state.py tests/unit/test_buffers.py tests/unit/test_graph_compiler.py tests/unit/test_torchrl_env.py -m "not gpu and not slow"
git diff --check
```

## Final Validation Commands

Run these exact commands after all phase checkpoints and again for the skill's
final integration gate. The Phase 0 dependency checker must fail on unexpected
skips or unavailable supported-version environments. The CPU selection includes
the installed-wheel regression. GPU gates must report executed cases, including
profiling and TS1 scaling; a successful exit containing only skips is a failure.

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -c "import torch; assert torch.cuda.is_available(), 'CUDA required by this plan'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
COVERAGE_FILE=$PLAN_RUN_DIR/simulator-release.coverage uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "not gpu and not slow and not performance and not multi_gpu and not live" --durations=15 --cov=src/sim --cov=src/config --cov=src/graph --cov=src/envs --cov-branch --cov-report=json:$PLAN_RUN_DIR/simulator-release-coverage.json
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode minimal --output-dir $PLAN_RUN_DIR/simulator-release-minimal
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir $PLAN_RUN_DIR/simulator-release-torchrl
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
git diff --check
```

## Phase 0 - Restore trustworthy GPU validation

User-approved resume: fix the pre-existing import-order error in
`inventory-lab/examples/mlp/evaluate.py` as a Phase 0 write-surface exception,
then rerun validation and independent review. Approval: user replied "yes"
to the coordinator's explicit repair-and-resume question.

**Goal:** Repair test API calls, isolate invalid CUDA inputs, and make device and dependency coverage explicit.

**Status:** complete

**Depends on:** none

**Scope:**

- Repair test API calls, isolate invalid CUDA inputs, and make device and dependency coverage explicit. Apply every detailed item below.

**Out of scope:**

- No production simulator changes, CVaR/seed repairs, R002 gate suppression, agent-job behavior changes, or support-range narrowing.

**Required reads:**

- `inventory-lab/tests/unit/test_actions.py`
- `inventory-lab/tests/unit/test_transition.py`
- `inventory-lab/tests/unit/test_costs.py`
- `inventory-lab/tests/conftest.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `.github/workflows/pr-tests.yml`
- `inventory-lab/src/envs/actions.py`

**Expected write surfaces:**

- `inventory-lab/tests/conftest.py`
- `inventory-lab/tests/unit/test_*.py`
- `inventory-lab/tests/property/test_*.py`
- `inventory-lab/tests/regression/test_*.py`
- `inventory-lab/tests/performance/test_*.py`
- `inventory-lab/tests/smoke/test_*.py`
- `inventory-lab/tests/README.md`
- `inventory-lab/scripts/check_release_dependencies.py`
- `.github/workflows/pr-tests.yml`
- `plans/simulator-review-repairs.md`

Edits outside actions, transition, costs, environment-factory, and TorchRL adapter
test modules are limited to device fixtures and parameter marking. The agent-worker module is excluded from these
write surfaces. Add the dependency checker as a small subprocess-based script,
not a new framework. Its fixed CLI is `--mode minimal` or `--mode torchrl-bounds`,
plus `--output-dir` for disposable environments and evidence. Minimal mode builds
and installs this checkout's wheel without TorchRL, proves core imports and a CPU
vector reset/step work, and verifies the documented missing-extra error at the
TorchRL factory boundary. Bounds mode uses Python 3.11 and two fresh CPU
environments: the latest resolvable patch in TorchRL 0.8 and in TorchRL 0.12,
within the declared range. Let dependency metadata resolve compatible Torch and
TensorDict; record exact versions and run the complete adapter test module with
baseline/TS1, KPIs on/off, spec inspection and eight-step boundary rollouts.
Use uv for child environment creation/install/run, enforce finite subprocess
timeouts, and fail on install failures, missing tests, or unexpected skips.
Do not reuse the main environment to claim a minimal-install pass. Unsupported
platform wheels block this gate until it can execute on a supported runner;
report the incompatibility without narrowing the package support declaration.
Keep this endpoint check runnable locally and wire the library CI to it.

**Implementation order:**

1. Populate the transition GPU tests' policy-input snapshots using the current
   resolver or existing valid fixture helpers before calling `step()`.
2. Supply explicit scenario-owned cost parameters to the GPU cost calculation.
   Keep both sides of the parity comparison on the same cost contract.
3. Keep CPU invalid-input exception checks in process. Run each invalid CUDA
   case in a fresh subprocess using the test interpreter and the same checkout.
   Synchronize inside the child to observe the asynchronous assertion and check
   the expected rejection, rather than treating any child crash as success.
   Bound child execution time and retain useful failure output.
4. Ensure the CUDA child path cannot fall back to CPU or recursively launch the
   parent test suite. Do not initialize the child through a forked CUDA context.
5. Preserve the existing healthy-path GPU smoke/profiler tests in the parent
   process so they verify that invalid cases do not contaminate the suite.
6. Replace the unchanged-inventory transition parity case with matched,
   deterministic nonzero demand and shipments. Use explicit demand/lead-time
   overrides to isolate transition arithmetic from device RNG differences.
   Assert inventory, pipeline, lost sales, cost components, and reward, including
   the hand-computed baseline case above.
7. Use explicit CPU/CUDA parameter instances with CUDA cases marked `gpu` and
   skipped when unavailable. Keep CPU coverage present on GPU machines. Remove
   hardware-dependent unmarked selection; reuse one small fixture convention.
8. Install `[dev,torchrl]` for the library integration CI job and require the
   selected TorchRL tests to execute. Keep a separate minimal-install check for
   optional-dependency behavior; it must not accidentally invoke the unguarded
   TorchRL factory test. Exclude the agent-owned worker integration from this
   library-only job rather than installing the assistant to satisfy it.
9. Define a bounded release compatibility check for the oldest and newest
   TorchRL versions in the declared supported range, with compatible PyTorch,
   TensorDict, and Python versions. Record resolved versions and any unsupported
   combinations; the Python-version matrix alone is insufficient. Do not expand
   into an exhaustive cross-product or silently narrow support to make tests pass.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -c "import torch; assert torch.cuda.is_available(), 'CUDA required by this plan'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_actions.py tests/unit/test_transition.py tests/unit/test_costs.py tests/unit/test_env_factory.py tests/unit/test_torchrl_env.py -m "not slow and not multi_gpu"
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py --collect-only -m "not gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py --collect-only -m "gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode minimal --output-dir $PLAN_RUN_DIR/simulator-release-minimal
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir $PLAN_RUN_DIR/simulator-release-torchrl
git diff --check
```

**Acceptance checks:**

- [ ] Both `TestGPUTransition` tests and `TestGPUCosts` pass on CUDA and reach their
  intended assertions.
- [ ] All action tests pass together, including NaN, positive infinity, and negative
  infinity cases, followed by valid decoding and GPU allocation.
- [ ] The production async-assertion profiler check still passes.
- [ ] `-m "not gpu"` cannot select CUDA parameter cases, even on a GPU machine;
  `-m gpu` selects them explicitly. CPU cases remain selected on both machines.
- [ ] The integration CI job executes `check_env_specs` and eight-step rollouts on
  baseline and TS1, with KPIs enabled and disabled. Missing TorchRL in this job
  is a failure, not an all-skipped success. The minimal install has a separate
  passing optional-dependency contract check.
- [ ] Do not weaken or skip the failing rollout profiler gate from R002; its repair
  belongs to Phase 3.

**Review focus:**

- Child CUDA failure attribution and timeout handling; marker/device agreement; mandatory TorchRL execution; minimal-install isolation; bounded dependency coverage.

## Phase 1 - Correct and unify empirical CVaR

**Goal:** Compute the same correctly weighted empirical CVaR in simulation and evaluation.

**Status:** complete

**Depends on:** Phase 0

**Scope:**

- Compute the same correctly weighted empirical CVaR in simulation and evaluation. Apply every detailed item below.

**Out of scope:**

- No VaR convention, transition, RNG, persistence, or non-tail KPI changes.

**Required reads:**

- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/regression/test_evaluation.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `docs/math_appendix.md`
- `docs/config_schema.md`
- `plans/simulator-review-repairs.md`

**Implementation order:**

1. Retain the supported nearest-rank empirical VaR convention. Compute CVaR as
   the mean of the upper `1 - alpha` probability mass, including fractional
   boundary mass when necessary. For equally weighted losses and an empirical
   alpha-quantile `v`, use the equivalent expression
   `v + mean(max(loss - v, 0)) / (1 - alpha)`.
2. Own the shared calculation in the simulator and reuse it in evaluation.
   Preserve supported shapes, dtype/device behavior, and scalar outputs. Avoid
   adding device-to-host branching or dynamic indexing to the helper.
3. Replace expectations that currently encode the inclusive-slice formula with
   independent arithmetic expectations. Cover 19 zeros plus 1,000, values 0–19
   and 0–99, ties at the quantile, constant losses, one sample, and sample counts
   for which 5% is fractional. Retain any supported empty-input behavior.
4. Document empirical weighting and distinguish CVaR from the conditional mean
   of every loss greater than or equal to VaR in a discrete distribution.
   Record that historical `cvar_95` outputs can differ after this correction;
   do not silently rewrite saved experiment artifacts.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_kpi.py tests/regression/test_evaluation.py -m "not slow and not multi_gpu"
git diff --check
```

**Acceptance checks:**

- [ ] The outlier example returns CVaR 1,000; costs 0–19 return 19; costs 0–99 return
  97. The existing VaR convention is unchanged.
- [ ] Simulator and evaluation agree with an independent probability-mass oracle on
  ties and fractional tails, on CPU and GPU where applicable.
- [ ] Mean, standard deviation, other quantiles, costs, and transition semantics
  remain unchanged in focused regressions.
- [ ] The helper has one implementation and passes the rollout GPU execution gate
  once Phase 3 is complete.

Mathematical reference: Rockafellar and Uryasev,
[Conditional Value-at-Risk for General Loss Distributions](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf),
particularly the discrete-distribution definition and minimization formula.

**Review focus:**

- Discrete probability mass, ties and fractional tails; simulator ownership; dtype/device and unchanged VaR.

## Phase 2 - Preserve integer episode identity

**Goal:** Preserve exact integer episode identifiers through evaluation and persisted records.

**Status:** complete

**Depends on:** Phase 0, Phase 1

**Scope:**

- Preserve exact integer episode identifiers through evaluation and persisted records. Apply every detailed item below.

**Out of scope:**

- No RNG seed-domain expansion, stream changes, artifact migration framework, or metric arithmetic changes.

**Required reads:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/unit/test_manifest.py`
- `inventory-lab/tests/regression/test_evaluation.py`

**Expected write surfaces:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/unit/test_manifest.py`
- `docs/config_schema.md`
- `plans/simulator-review-repairs.md`

**Implementation order:**

1. Keep `episode_id`, `seed`, `master_seed`, and `rollout_seed` as integers in
   flat records. Update relevant return annotations and trace downstream table
   construction, sorting, serialization, and supported readers for coercion.
2. Preserve the same explicit identifiers through Parquet and any supported
   JSON output. Keep floating-point metric values separate from integer identity
   fields without adding a new record abstraction.
3. Test adjacent seeds above `2**53` and near the supported signed-int64 upper
   bound through actual evaluation and persisted artifact round trips.
   Verify authoritative protocol seeds, rollout labels, and episode records agree.
4. Document integer field types and the precision correction. Respect existing
   artifact-version conventions; do not add an unrelated migration layer or
   broaden the accepted RNG seed domain.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/regression/test_evaluation.py tests/unit/test_manifest.py tests/unit/test_rollout_randomness.py -m "not slow and not multi_gpu"
git diff --check
```

**Acceptance checks:**

- [ ] Seeds `9007199254740992` and `9007199254740993` remain distinct and exact after
  evaluation and serialization/readback.
- [ ] Existing small-seed workflows, grouping, ordering, summaries, and provenance
  regressions pass. Named-stream seeds and fixed-topology trajectories are unchanged.

**Review focus:**

- Coercion at every record/serialization boundary; signed-int64 limits; unchanged RNG and artifact readers.

## Phase 3 - Remove dynamic index extraction from the rollout cycle

**Goal:** Eliminate dynamic GPU index extraction inside the protected rollout cycle.

**Status:** complete

**Depends on:** Phase 0, Phase 1, Phase 2

**Scope:**

- Eliminate dynamic GPU index extraction inside the protected rollout cycle. Apply every detailed item below.

**Out of scope:**

- No physical transition changes, profiler-range relocation, performance threshold relaxation, or replay changes.

**Required reads:**

- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/unit/test_warmup_metrics.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/profiler_helpers.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_warmup_metrics.py`
- `plans/simulator-review-repairs.md`

**Implementation order:**

1. Replace the per-step Boolean selection used for non-supplier on-hand totals
   with a fixed-shape device reduction or existing precomputed indices.
2. Reuse `cumulative_on_hand_units` for the inventory-turns denominator if it
   expresses exactly the same measured-window quantity. Otherwise use an
   equivalent fixed-shape reduction. Preserve zero-inventory and warmup semantics.
3. Trace the same pattern through optional detailed-cost/trajectory calculation.
   Prefer existing `graph.retailer_indices` to recomputing indices from a mask.
   Preserve per-node/SKU attribution and aggregate/detailed cost agreement.
4. Keep the existing profiler's protected cycle and forbidden-event checks
   intact. Cover the affected optional path with a focused check if necessary.
   Do not move per-step work outside the named range to hide it.
5. Retire the whole-rollout allowance of at most three `.cpu()` calls once the
   scoped gate covers the protected loop. Such a count cannot distinguish an
   allowed boundary transfer from an accidental transfer during a step.
   Consolidate duplicated profiler helpers while preserving linked CUDA-event
   attribution and each gate's forbidden events. Keep one focused helper test
   that proves a linked D2H event and a forbidden dynamic-index event are detected.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -c "import torch; assert torch.cuda.is_available(), 'CUDA required by this plan'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/performance/test_rollout.py tests/performance/test_ts1_structure.py tests/unit/test_kpi.py tests/unit/test_warmup_metrics.py tests/unit/test_transition.py tests/unit/test_costs.py tests/unit/test_rollout_randomness.py tests/unit/test_vec_env.py tests/property -m "not slow and not multi_gpu and not live"
git diff --check
```

**Acceptance checks:**

- [ ] `test_warmed_synchronized_rollout_cycle_has_no_cuda_sync_d2h_or_nonzero` passes
  on actual CUDA hardware, with the intended events captured.
- [ ] Both configured-resolver profiler gates continue to pass.
- [ ] Conservation, masked reset, warmup, inventory-turns, trajectory, and detailed
  cost regressions pass, including the hand-computed transition/cost case.
- [ ] The existing TS1 batch-scaling gate passes. Record comparable workload,
  runtime, device, median throughput, and peak allocated memory; make no speedup
  claim beyond measured evidence. Do not weaken replay to achieve this repair.

**Review focus:**

- Protected-cycle boundaries and linked CUDA events; warmup denominators; aggregate/detailed agreement and fixed-topology replay.

## Phase 4 - Close simulation and configuration coverage gaps

**Goal:** Add discriminating arithmetic and public-validation assertions for the identified gaps.

**Status:** complete

**Depends on:** Phase 0, Phase 1, Phase 2, Phase 3

**Scope:**

- Add discriminating arithmetic and public-validation assertions for the identified gaps. Apply every detailed item below.

**Out of scope:**

- No production semantic changes or mechanical test consolidation. Newly exposed production defects require a blocker report and a scope decision.

**Required reads:**

- `inventory-lab/src/sim/rationing.py`
- `inventory-lab/src/config`
- `inventory-lab/tests/unit/test_transition.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_runtime_config.py`
- `inventory-lab/tests/property`

**Expected write surfaces:**

- `inventory-lab/tests/unit/test_rationing.py`
- `inventory-lab/tests/unit/test_transition.py`
- `inventory-lab/tests/unit/test_graph_compiler.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_runtime_config.py`
- `inventory-lab/tests/unit/test_config.py`
- `inventory-lab/tests/unit/test_demand.py`
- `inventory-lab/tests/unit/test_lead_time.py`
- `inventory-lab/tests/property/test_invariants.py`
- `inventory-lab/tests/property/test_property.py`
- `plans/simulator-review-repairs.md`

Capture pre-change coverage with the existing modules before adding assertions;
keep its report separate from the post-change report. The diagnostic command is
the validation command with the new rationing module omitted and output paths
changed to `$PLAN_RUN_DIR/simulator-phase4-before.coverage` and
`$PLAN_RUN_DIR/simulator-phase4-before-coverage.json`. The exact validation command below
is the post-change gate. Record the comparison in the phase report. No new
production defect is implicitly authorized by this phase.

**Implementation order:**

1. Add independent arithmetic cases for unequal competing shipment requests,
   zero/ample stock, edge minima/maxima, weighted shared pools, bucket boundaries,
   cycle wraparound, and minimum cancellation after pool scaling. Include
   different rows/times in a batch and buffered/unbuffered equivalence where the
   affected path differs. Keep the existing supplier-capacity regression and one
   transition integration case; do not build a reference simulator framework.
2. Make the transition proportional-allocation test assert realized quantities,
   not just nonnegative inventory. Replace the demand-decomposition identity
   with an independent inventory balance accounting for arrivals, shipments,
   fulfilled demand, and lost sales. Preserve the existing trajectory
   complementary-slackness checks.
3. Strengthen shuffled-CSV tests to compare stable mappings, action indices, and
   associated graph tensors against the original graph, rather than just counts.
4. Add a compact public-loader consistency table covering demand on non-retailers,
   unknown/unserviceable SKUs, invalid initial-inventory nodes/assortments,
   unknown objective nodes, unknown lead-time overrides/groups, and missing
   required groups. Assert the relevant diagnostic and that component assembly
   does not proceed after consistency rejection.
5. Add focused model-validation tables for incomplete/conflicting/empty demand
   forms, negative standard deviations, incompatible lead-time mode/family pairs,
   invalid support bounds and missing stochastic standard deviations, duplicate
   evaluation seeds/metrics, seed-count mismatch, invalid quantiles/windows,
   malformed/conflicting launcher variables, and local batch/minibatch derivation.
   Keep model tests cheap; use only representative public-loader cases to verify
   the validation is wired into execution. Retain executable-float32 edge cases.
6. Give property-generated actions and random initial states explicit generators
   whose seeds can be reconstructed from the Hypothesis example. Keep action
   randomness separate from the actual-process generator. Seed statistical tests
   and cover demand floor/round/ceil deterministically. Add one mean/dispersion
   check with justified tolerance and projection-aware expectations.
7. For tests titled as checking a contract, ensure the input can distinguish a
   correct implementation from the relevant error: change lead-time configuration
   to prove `L_max` follows it, and use explicit configured numeric costs when
   testing cost-parameter assembly. Existing formula tests may consume assembled
   parameters, but do not let those be the only assembly oracle.

**Validation commands:**

```bash
COVERAGE_FILE=$PLAN_RUN_DIR/simulator-phase4.coverage uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_rationing.py tests/unit/test_transition.py tests/unit/test_graph_compiler.py tests/unit/test_scenario_config.py tests/unit/test_runtime_config.py tests/unit/test_config.py tests/unit/test_demand.py tests/unit/test_lead_time.py tests/property -m "not slow and not multi_gpu and not live" --cov=src/sim --cov=src/config --cov=src/graph --cov-branch --cov-report=json:$PLAN_RUN_DIR/simulator-phase4-coverage.json
git diff --check
```

**Acceptance checks:**

- [ ] The constraint cases fail for wrong allocation ratios, wrong pool/bucket
  selection, missing shipment limits, and missing post-pool cancellation; explain
  which expected values distinguish these failures. Any mutation probes use a
  temporary checkout, not production edits or a new required tool dependency.
- [ ] Ordinary invalid configurations fail at the intended public boundary for the
  intended reason. Avoid tests that pass only because another required field is
  missing from the fixture.
- [ ] Randomized failures can be replayed from the reported example/seeds.
- [ ] Record branch-coverage changes and remaining important gaps. Do not require
  100% coverage or add tests solely to execute defensive/unreachable branches.
- [ ] If a new assertion exposes a production defect, document the reproduction and
  affected contract in a blocker report before any production repair. Do not weaken
  the test or change physical semantics as part of mechanical cleanup.

**Review focus:**

- Independent expected values, single-cause invalid inputs, reproducibility, and meaningful uncovered branches.

## Phase 5 - Consolidate and organize the test suite

**Goal:** Remove confirmed duplication while preserving every distinct behavioral guarantee.

**Status:** complete

**Depends on:** Phase 0, Phase 1, Phase 2, Phase 3, Phase 4

**Scope:**

- Remove confirmed duplication while preserving every distinct behavioral guarantee. Apply every detailed item below.

**Out of scope:**

- No production behavior changes, removal of unique boundary coverage, new generic test framework, or agent-worker edits.

**Required reads:**

- `inventory-lab/tests`
- `inventory-lab/tests/conftest.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_ppo.py`

**Expected write surfaces:**

- `inventory-lab/tests`
- `docs/simulator-test-cleanup.md`
- `plans/simulator-review-repairs.md`

Record the removal/consolidation map in `docs/simulator-test-cleanup.md`, including
old test IDs, replacement IDs/assertions, and retained guarantees. This document
also owns remaining assertion gaps and the final release evidence. Edits to the
agent-owned worker integration are excluded even though the test directory is a
write surface. Keep the Phase 0 release-checker adapter module path stable.

**Implementation order:**

Use the following disposition map. Confirm each duplicate or unused resource
against the implementation revision before deleting it.

| Area | Disposition | Coverage to preserve |
| --- | --- | --- |
| State/buffers/actions/observations/vector environments | Combine shape, dtype, device, and initial-value checks for the same operation into small explicit contract tables | Reset/mutation behavior, gradients, invalid inputs, supplier masking, and observation feature ordering remain distinct |
| Graph compiler | Remove duplicate lane-ID rejection covered by the identity table; reuse existing CSV copy/read/write helpers for older from/to-node tests; parameterize baseline/TS1 shape checks | Exact headers, invalid relations, ordering, eligibility, capacity calendars, and informative validation errors |
| Costs | Replace five identical all-zero setups with one five-component assertion; delete locally constructed `reward = -total_cost` self-comparison | Actual simulator/adapter reward, nonzero component arithmetic, per-SKU fixed charges, detailed attribution, and forecast/actual separation |
| KPIs | Remove `test_all_keys_with_cost_module`, whose cost fixture is unused; consolidate key/shape checks and obsolete with/without-cost wording | Correct denominators, zero-demand behavior, metric reset, state-reset independence, and repaired tail metrics |
| Samplers | Consolidate repeated batch/shape/device checks and identical `L_max` cases; remove the integer-valued check implied by an already-asserted int64 lead-time output | Projection order, overrides, support, sampling scope, stochastic variation, draw schedule, and seeded replay |
| Rollout | Combine repeated KPI keys/shapes and trajectory schema/device checks; remove sampler-shape tests duplicated from sampler units | Trajectory values, requested versus realized shipments, partial batches, seed provenance, and episode boundaries |
| Scenario/catalog regressions | Share a baseline/TS1 parameter table and setup; consolidate repeated packaged-dimension assertions | Source bundle identity, execution identity, semantic mutation sensitivity, and installed package loading remain separate guarantees |
| Property tests | Share the small rollout/setup runner and combine repeated randomized invariant loops where inputs are identical | Independent conservation oracles, nonnegativity, finite costs, zero-demand/zero-stock boundaries, and reproducible examples |
| Serialized policy configuration | Split the large `test_bundle_validation_rejects_incomplete_or_invalid_execution_contracts` into named parameterized cases with a valid-bundle fixture | Round trip, graph/action/observation agreement, normalization state, strict encoding, and rejection before allocation |
| Performance tests | Move ordinary graph/rollout correctness tests into unit/regression modules; reserve performance tests for profiling/scaling/stress | Protected profiler ranges, linked device-event attribution, explicit CUDA marking, and comparable workload measurements |
| Fixtures | Remove duplicate `ts1_network_dir`, unused fixtures, and confirmed-unreferenced `simulator_eval_quick.yaml`, `simulator_train_tiny.yaml`, `training_tiny_ppo.yaml` | Keep intentional fixed/stochastic test configurations distinct from shipped scenarios; do not silently substitute one for another |
| Migration/source-text guards | Consolidate removed-name checks and evaluate broad source scans for retirement or architecture-lint placement | Supported public exports, actual invalid-config rejection, CLI boundaries, and package behavior; avoid requiring agent source for library correctness |

Additional cleanup:

- Remove the incidental `aten::slice` expectation from partial KPI extraction;
  keep the test proving physical/policy state is inaccessible and output is right.
  The CUDA gates own the execution-performance contract.
- Keep independent errors as separate parameter cases; avoid a giant sequential
  test where the first failure prevents all later cases from running.
- Share construction helpers only where setup is actually repeated. Do not turn
  mutable simulator states or graphs into session-wide shared fixtures merely to
  reduce setup time; tests that modify components require fresh objects/copies.
- Update `inventory-lab/tests/README.md` and affected module descriptions for the
  actual layout, CPU/GPU selection, test fixture depths versus packaged scenario
  depths, optional dependencies, and release gates. Remove references to removed
  APIs/scenarios where no longer relevant.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "not gpu and not slow and not performance and not multi_gpu and not live" --durations=15
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check tests
git diff --check
```

**Acceptance checks:**

- [ ] Maintain a before/after map of removed or combined tests and their replacement
  assertions. All distinct behavioral guarantees remain represented.
- [ ] No duplicate fixture definitions, confirmed dead legacy fixtures, or redundant
  profiler-helper implementations remain in the reviewed scope.
- [ ] Test selection works by markers after file moves. Update combined commands and
  documentation; do not lose a test because its old path no longer exists.
- [ ] Focused checks pass after each coherent consolidation, followed by Phase 6.

**Review focus:**

- Before/after assertion map; no accidental loss through selection or file moves; fresh mutable fixtures and small helpers.

## Phase 6 - Validate the combined changes for release

**Goal:** Record combined release evidence for all original findings and test dispositions.

**Status:** complete

**Depends on:** Phase 0, Phase 1, Phase 2, Phase 3, Phase 4, Phase 5

**Scope:**

- Record combined release evidence for all original findings and test dispositions. Apply every detailed item below.

**Out of scope:**

- No product repairs, test weakening, agent work, remote publication, or new GPU CI deployment; failures return to the skill blocker process.

**Required reads:**

- `inventory-lab/tests`
- `inventory-lab/scripts/check_release_dependencies.py`
- `.github/workflows/pr-tests.yml`

**Expected write surfaces:**

- `docs/simulator-test-cleanup.md`
- `inventory-lab/tests/README.md`
- `plans/simulator-review-repairs.md`

**Implementation order:**

Run focused checks during each phase, then consolidate validation on the final
source revision. Use `uv` and an environment containing the package's development
and TorchRL dependencies; report missing tools explicitly. Final commands must
reflect Phase 5 moves. The following library-only selections avoid hard-coded
module paths and exclude the out-of-scope agent worker integration:

The exact combined commands appear in this phase’s validation block below.

Run the GPU command only on actual CUDA infrastructure. The selection includes
the bounded profiler and TS1 scaling gates, so account for their requirements.
The library-only selections cover all relevant package test paths; document the
agent integration exclusion and identify expensive, multi-GPU, live, or unavailable
checks that were not run. Do not call these a full unrestricted suite pass.
Include the installed-wheel, minimal-install, and TorchRL compatibility checks
from the earlier phases. Record branch coverage for simulation/configuration and
the assertion-gap disposition; keep reports outside the repository. Do not repeat
already-covered subsets without a new failure or change.

**Validation commands:**

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -c "import torch; assert torch.cuda.is_available(), 'CUDA required by this plan'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
COVERAGE_FILE=$PLAN_RUN_DIR/simulator-release.coverage uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "not gpu and not slow and not performance and not multi_gpu and not live" --durations=15 --cov=src/sim --cov=src/config --cov=src/graph --cov=src/envs --cov-branch --cov-report=json:$PLAN_RUN_DIR/simulator-release-coverage.json
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode minimal --output-dir $PLAN_RUN_DIR/simulator-release-minimal
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir $PLAN_RUN_DIR/simulator-release-torchrl
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] R001–R005 each have a concrete repair and passing regression evidence.
- [ ] T001–T008 each have a completed disposition with replacement coverage where
  tests were consolidated or removed; meaningful uncovered paths are documented.
- [ ] GPU tests actually execute; all-skipped runs and CPU CI are insufficient.
- [ ] Invalid-action subprocesses cannot invalidate other GPU tests in the combined run.
- [ ] Final evidence records commit/worktree identity, imported source, Python,
  PyTorch/CUDA, GPU, exact commands, pass/fail/skip counts, and remaining limitations.
- [ ] Documentation describes corrected CVaR and integer record semantics, the test
  layout, device/optional-dependency selection, and release validation commands.
- [ ] Review the final diff against the five original reproductions and subsequent
  test findings, preserving simulator ownership and avoiding unnecessary abstractions.

The current PR workflow excludes GPU tests. Reuse the bounded GPU gates on
available GPU infrastructure and attach their results to the eventual PR. A new
GPU CI deployment is a follow-up requiring a known runner/resource arrangement,
not a prerequisite infrastructure project for these code repairs.

**Review focus:**

- Exact tested revision and imports, non-skipped GPU coverage, compatibility endpoints, and complete R/T finding dispositions.
