# Simulator and configuration simplification

## Execution State

**Current Phase:** Phase 1 - Consolidate lead-time field validation and delete remnants
**Status:** pending
**Next Phase:** Phase 2 - Remove derived rollout metadata state
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path; conversion and execution authorized on 2026-09-18.
**Integration Target:** min-sim-changes

## Run environment

- Run ID: `0e48afc3095948dcb385b0a697b908a4`.
- Assigned worktree: `/home/nvidia/wjcoupe/retail-inventory-lab-simplify-20260918`.
- Runtime/output directory: `/tmp/implement-plan-0e48afc3095948dcb385b0a697b908a4-g2djefr8`.
- Source runtime environment before every command: the runtime directory's `env.sh`.
- Read-only existing venv with `--no-sync`; runtime-local import links select
  this worktree. No installs/syncs may mutate the launching environment.
- GPU gates require an exclusive UUID lock resolved after discovery.

## Review provenance

- Original review status: planned; implementation is now authorized.
- Original requested mode: simplify-code review and plan; subsequent request authorizes conversion and implement-plan execution.
- Reviewed on 2026-09-18 in `/home/nvidia/wjcoupe/retail-inventory-lab`.
- Baseline branch: `min-sim-changes`.
- Baseline HEAD: `c8d321945f269830f5a95186570d0a63deb8c535`.
- Initial index and worktree: clean, including untracked files.
- Deliverable from this review: this document, unstaged and uncommitted.
- Conversion preserves findings, scope, and validation selections; machine-readable state is above.
- Next action, only when implementation is requested: reconcile HEAD and user
  changes, create a dedicated `codex/` implementation branch or isolated worktree,
  establish its baseline, and execute phases in order.

Implementation follows the implement-plan workflow: isolated worktree, sequential
fresh implementation agents, independent review/repair gates, coordinator-owned
status and local checkpoint commits. No publishing, merging, or pull request is
authorized. Preserve unrelated work.

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/config_schema.md`
- `docs/math_appendix.md`
- `plans/simulator-configuration-simplification.md`

## Global Constraints

Primary review: `inventory-lab/src/sim/` and scenario-facing configuration in
`inventory-lab/src/config/`, including public exports, fixtures, focused tests,
configuration documentation, and package metadata. Runtime/evaluation/tracking
models and callers in environments, policies, evaluation, examples, and the
assistant were inspected where needed to assess reachability and compatibility.
This is not a full assistant, training, graph-compiler, or dependency audit.

Supported roots include `inventory_lab` convenience exports, `inventory_lab.sim`
and `inventory_lab.config` exports, direct `run_rollout`/`step` callers, scenario
loaders and environment factories, public scenario evaluation, standalone
examples, and assistant-owned treatment execution. Python 3.11–3.13 and the
documented optional TorchRL integration remain supported.

Preserve all of the following:

- Scenario bundles own topology, actual stochastic processes, initial state,
  supplier behavior, and objective. Runtime, policy, protocols, tracking, and
  output remain separately supplied. Do not restore composite experiment config.
- Current YAML shapes, defaults, strict extra-field rejection, public class
  names/exports, validation diagnostics, and serialized identities.
- Transition order, feasibility stages, shipment minima after pool scaling,
  inventory/pipeline accounting, actual charged costs, KPI arithmetic, and warmup.
- Randomness contract version 4, ordered seed hashing, named streams, sampling
  order, fixed allocated batch size, and surplus-row draws in a partial cycle.
- Integer episode identities through returned metadata and persisted artifacts.
- Tensor shapes, devices, dtypes, input ownership, pipeline view stability,
  policy-input validation/trust, and independent actual/forecast cost tensors.
- Exact scenario-byte digest framing and resolved-component digest encoding;
  initial hashing and final change detection remain separate checks.
- GPU-local hot paths, bounded trajectory ownership/cleanup, supported optional
  dependencies, and existing performance gates.

No intentional simulator correctness change was established as necessary for the
accepted simplifications. No public configuration field, supported distribution,
dependency, or behavioral test is approved for removal by this plan.

## Evidence-backed findings

Line references describe the baseline above; use symbols after edits. Unless
prefixed with `inventory-lab/`, `agent/`, `docs/`, or `plans/`, source/test paths
in the findings and phases are relative to `inventory-lab/`.

### S001 — Derive rollout identity metadata instead of maintaining device state

**Evidence:** `src/sim/rollout.py:268–274,314–318,330,444–460,489–510`
maintains `env_seed`, `seed_cursor`, `all_seeds_t`, three collections of device
tensors for seeds/rows/cycles, and batch index tensors. They label results; they
do not seed the generators. The generators were already constructed from
`derive_rollout_group_seed(episode_seeds, B)` before this bookkeeping. Collection
always takes the leading `min(B, remaining)` rows after a synchronized cycle.

Consequently, output episode `i` always has the original `episode_seeds[i]`, row
`i % B`, and cycle `i // B`. Existing assertions establish this for a partial
cycle in `tests/regression/test_rollout.py::TestSeedValidation::test_direct_partial_final_cycle_replays_with_fixed_allocated_batch`
and in `tests/unit/test_rollout_randomness.py`.

**Change:** construct the three output lists directly at result assembly. Delete
device-only identity bookkeeping and any now-unused index/cycle variables.
Keep simulation collection counts, resets, KPI storage, and RNG code intact.

**Compatibility trap:** the existing `torch.long` label allocation implicitly
rejects integers outside signed int64. A read-only baseline probe confirmed
`-2**63`, `-1`, and `2**63-1` pass that conversion, while either adjacent
out-of-range integer raises `ValueError`. The seed hash itself accepts those
out-of-range integers. Preserve this rejection explicitly before simulation when
removing label tensors. Direct rollout accepts negative and duplicate labels;
`EvaluationProtocol` separately requires nonnegative, unique labels. Do not
collapse these different contracts or tighten direct rollout to protocol rules.

**Confidence:** high for redundancy and deterministic mapping; implementation
requires boundary tests to preserve the implicit integer-domain check.
**Benefit:** removes a second representation of episode identity, its assignment
cursor, three accumulation lists, and their transfers back to CPU. No speedup is
claimed. **Disposition:** implement in phase 2.

### S002 — Give identical lead-time parameter fields one validation owner

**Evidence:** `src/config/lead_time.py:21–83` defines `EdgeGroupParams` and
`EdgeOverrideParams` with the same `extra="forbid"`, optional `mean`, optional
`std`, optional strict-integer probability map, and equivalent mean/std
validators. Group completeness and family rules live in
`ActualLeadTimeConfig.validate_lead_time`; override inheritance and categorical
replacement live in `LeadTimeModule.__init__`. Those responsibilities differ and
must remain separate.

**Change:** introduce one private, module-local parameter base holding the three
identical fields and their two validators. Keep both existing public classes as
distinct named subclasses with their existing role-specific documentation.
Do not alias one public class to the other or introduce a generic configuration
framework. Compare public JSON schemas, dumps, error locations/messages, and
construction behavior before accepting this change.

**Preserved contract:** optional values, float32 representability and positive
underflow rejection, nonnegative standard deviations, strict PMF day keys,
Normal partial overrides, and categorical whole-map replacement. Public exports
and enclosing model annotations remain unchanged.

**Confidence:** high for shared field/range rules; schema preservation must be
verified with the installed Pydantic version. If a shared base changes observable
schema or validation behavior, use small private validation functions in this
module while retaining existing model declarations and validator wrappers.
**Benefit:** one owner for a rule currently maintained twice, without merging
group/override semantics. **Disposition:** implement in phase 1.

### S003 — Scatter detailed costs directly into their output columns

**Evidence:** `src/sim/costs.py::CostModule.compute_detailed`, lines 352–367,
allocates `var_buf`, `ship_buf`, and `fixed_buf`, each `(B,N,K)`, scatters into
each, and copies each into an already-zeroed `(B,N,K,5)` result. These temporary
targets serve only that copy. The edge contributions and destination indices
already have the shapes needed to scatter into `result[..., COL_*]` views.

**Change:** replace those three allocate/scatter/copy sequences with direct
`scatter_add_` into the corresponding result views. Keep the three formulas
explicit; do not add a callback loop or generic component registry.

**Preserved contract:** destination attribution, repeated destinations, per-SKU
fixed activation, zero inactive entries, all five output columns, shape/dtype,
input nonmutation, and `compute_with_detailed` aggregation order. Keep the
separate aggregate-only implementation: routing it through detailed output would
allocate substantially more memory and change reduction order.

**Confidence:** high that the temporaries are redundant; runtime suitability is
conditional. Output-column views are strided, so fewer allocations alone do not
prove faster execution. Require CPU/CUDA arithmetic and bounded before/after
runtime/memory evidence. If the direct form changes supported numerical behavior
or materially regresses representative execution, retain the current code and
record a deferral instead of adding compensating machinery.
**Benefit:** removes three scratch tensors and three copies from the detailed
cost path. **Disposition:** phase 3, subject to its acceptance gate.

### S004 — Remove two confirmed unused internal remnants

**Evidence:** `src/config/scenario.py:12,34–35` imports `TYPE_CHECKING` solely for
an empty `if TYPE_CHECKING: pass`; `src/sim/costs.py:30,40` imports `logging` solely
to initialize `_log`, which has no reads or logging calls. Repository searches
found no consumers of either remnant. The cost module's `warnings.warn` call is
separate and remains active.

**Change:** delete the empty block and its import, and the unused logger and
its import. No behavioral tests should be added solely for these deletions.
**Confidence:** high. **Benefit:** small removal of misleading scaffolding.
**Disposition:** phase 1 alongside configuration cleanup.

## Retained complexity and deferred candidates

| ID | Evidence and disposition |
| --- | --- |
| R001 | **Retain scenario revalidation.** `scenario_bundle_digest`, `load_scenario`, and `load_scenario_components` deliberately hash before semantic parsing and again after all components are built. `test_component_loading_rejects_declared_bytes_changed_after_initial_digest`, `test_component_loading_verifies_after_final_component_construction`, and `test_component_manifest_is_parsed_after_initial_digest` protect this ordering. Do not fold these reads into a cache merely because they repeat. |
| R002 | **Retain fixed configuration literals.** `reward_mode`, `nonnegative_projection`, `bucket_semantics`, and strict `infinite_stock=True` communicate/reject unsupported semantics and participate in authored bundle identity. A single supported value does not authorize deleting a public field. |
| R003 | **Retain actual/forecast cost separation and policy-input provenance.** `CostModule` clones policy-visible costs to isolate charging. `policies/dynamic_ss.py` consumes `_configured_trusted_source`; the provenance is active, not dead state. Provider validation and configured hot-path handling have different guarantees. |
| R004 | **Retain lead-time representations and compatibility branches.** `(E,K)` public moments participate in execution identity and sampling; `(E,)` moments serve edge-day sampling and forecasts. `sample()` accepts two scratch shapes for edge-day operation. Changing aliases, storage, shapes, or supported scratch forms needs a separate compatibility decision. |
| D001 | **Defer removing `SimState.cumulative_inventory`.** It is still allocated, accumulated and reset, although current KPI production reads the scalar `cumulative_on_hand_units`. `SimState` is public and custom policies receive it; the field is documented and tests exercise it. Internal read scarcity cannot establish that external consumers do not use the per-node/SKU statistic. Removal requires an explicit API/support decision and caller migration. Correct its stale “for turns” description only if separately in scope. |
| D002 | **Defer eliminating per-cycle tail-risk computation.** Rollout discards `var_95`/`cvar_95` through `_BATCH_LEVEL_KPI_KEYS`, but public `compute_episode_kpis` and environment info expose them. Avoid adding a public boolean or parallel KPI implementation for an unmeasured optimization. A future proposal must identify all callers and justify a smaller internal contract without changing public results. |
| R005 | **Retain direct tracking config and explicit tracking protocol.** Both have active tracker/example/assistant callers and intentionally different defaults and destination requirements. No obsolete config family or dependency was established by this focused review. |
| R006 | **Retain separate buffered/unbuffered transitions and aggregate/detailed costs.** These support direct callers, scratch ownership, resource limits, and different recorded reduction paths. Preserve tests of each behavior rather than consolidating them as apparent duplicates. |

No existing test was established obsolete. Tests that inspect deleted private
bookkeeping may be adapted, but their behavioral assertions must survive. The
prior cleanup ledger in `docs/simulator-test-cleanup.md` is historical evidence,
not a license to delete tests or reuse old pass counts.

## Baseline validation from this review

The existing environment imports the reviewed worktree's
`inventory-lab/src/__init__.py`, using Python 3.12.3 and pytest 9.0.3.
No dependency installation or synchronization was performed. Default `uv` cache
access failed because `/home/nvidia/.cache/uv` was read-only; redirecting
`UV_CACHE_DIR` to `/tmp/codex-simplify-uv-cache` resolved it.

Commands below ran from the repository root:

```bash
UV_CACHE_DIR=/tmp/codex-simplify-uv-cache uv run --no-sync --directory inventory-lab python -m ruff check src/sim src/config
UV_CACHE_DIR=/tmp/codex-simplify-uv-cache uv run --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_config.py tests/unit/test_scenario_config.py tests/unit/test_scenario_catalog.py tests/unit/test_runtime_config.py tests/unit/test_lead_time.py tests/unit/test_new_distribution_families.py tests/unit/test_costs.py tests/unit/test_rollout_randomness.py tests/regression/test_rollout.py -m 'not gpu and not slow and not performance and not multi_gpu and not live' -q
```

- Ruff: passed.
- Focused CPU tests: **496 passed, 141 deselected, zero skipped**, 9.14 seconds.
- Signed-int64 conversion probe: both endpoints and negative labels accepted;
  adjacent out-of-range integers rejected with `ValueError`.
- GPU, full package typing/tests, wheel compatibility, and performance were not
  run in this planning task. No GPU-availability conclusion was drawn.
- Review was performed by the coordinating agent; no independent review or
  implementation validation gate has been claimed.

## Baseline Validation Commands

Run from the assigned worktree root with its resolved runtime environment.

```bash
uv run --no-sync --directory inventory-lab python -m ruff check src/sim src/config
uv run --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_config.py tests/unit/test_scenario_config.py tests/unit/test_scenario_catalog.py tests/unit/test_runtime_config.py tests/unit/test_lead_time.py tests/unit/test_new_distribution_families.py tests/unit/test_costs.py tests/unit/test_rollout_randomness.py tests/regression/test_rollout.py -m 'not gpu and not slow and not performance and not multi_gpu and not live' -q
```

## Final Validation Commands

Run from the assigned worktree root. PLAN_RUN_DIR is the reserved external run
runtime directory. GPU commands hold the shared UUID-specific flock; the
coordinator resolves the lock before execution and preserves every test selection.
No GPU gate is deferred beyond completion. Unavailable required checks block.
The original phase 4 CPU/GPU/package selections and thresholds are unchanged.

```bash
uv run --no-sync --directory inventory-lab python -m ruff check src tests examples scripts
uv run --no-sync --directory inventory-lab python scripts/run_mypy.py
uv run --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m 'not gpu and not slow and not performance and not multi_gpu and not live' --durations=15
uv run --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m 'gpu and not slow and not multi_gpu and not live'
uv run --no-sync ruff check inventory-lab/src inventory-lab/tests inventory-lab/examples agent/src agent/tests
git diff --check
uv run --no-sync --directory inventory-lab python scripts/check_release_dependencies.py --mode minimal --output-dir "$PLAN_RUN_DIR/minimal"
uv run --no-sync --directory inventory-lab python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir "$PLAN_RUN_DIR/torchrl-bounds"
```

## Runtime and execution preparation

Run commands from the repository root. During execution set a writable
`UV_CACHE_DIR` and, if using a worktree, its private `UV_PROJECT_ENVIRONMENT`.
Verify imports point to that worktree. `--no-sync` below assumes a ready dev plus
TorchRL environment; if dependencies are missing, record that fact and prepare
the environment deliberately rather than silently changing the shared one.

The coordinator may use a read-only existing environment with --no-sync only
when PYTHONPATH resolves package imports to this assigned worktree. Otherwise
prepare a private environment. UV_CACHE_DIR and diagnostics live under PLAN_RUN_DIR.
GPU discovery/allocation must be retried with escalation when sandbox discovery
fails. Acquire the UUID-specific flock for the complete GPU command lifetime;
wait for occupied resources and never count skipped CUDA tests as a pass.

## Phase 1 - Consolidate lead-time field validation and delete remnants

**Goal:** Preserve public lead-time parameter behavior with one validation owner and remove unused remnants.

**Status:** pending

**Depends on:** none

**Scope:**

- S002 and S004 only.

**Out of scope:**

- Public API removals, distribution/RNG changes, scenario bytes, dependencies,
  assistant changes, and all retained/deferred candidates outside this phase.

**Required reads:**

- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/config/_numeric.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/tests/unit/test_config.py`
- `inventory-lab/tests/unit/test_new_distribution_families.py`

**Expected write surfaces:**

- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/tests/unit/test_config.py`
- `docs/config_schema.md`
- `plans/simulator-configuration-simplification.md` (coordinator bookkeeping only).
- `plans/simulator-configuration-simplification.run.json` (coordinator bookkeeping only).

**Implementation order:**


1. Capture baseline schemas/dumps and representative validation errors for both
   public parameter classes and `ActualLeadTimeConfig` outside the repository.
2. Apply the small shared-owner refactor in S002, preserving public class
   identities. Keep completeness/family checks in `ActualLeadTimeConfig` and
   inheritance/replacement in the sampler.
3. Remove only the two remnants in S004.
4. Add missing behavioral coverage for each class: accepted absent mean/std,
   invalid finite/range/float32-underflow values, extra fields, and strict PMF
   keys. Retain partial Normal override and categorical replacement coverage.
   Do not test the private inheritance layout.
5. Compare public schemas/dumps/error behavior with the captured baseline and
   recheck imports/references. Use the local-function fallback when schema comparison requires the documented fallback.

**Validation commands:**

```bash
uv run --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_config.py tests/unit/test_scenario_config.py tests/unit/test_scenario_catalog.py tests/unit/test_lead_time.py tests/unit/test_new_distribution_families.py -m 'not gpu and not slow and not performance and not multi_gpu and not live' -q
uv run --no-sync --directory inventory-lab python -m ruff check src/config src/sim/costs.py tests/unit/test_config.py
```

**Acceptance checks:**

- [ ] Public schemas, dumps and representative validation errors match captured baseline.
- [ ] Targeted commands pass and packaged execution digests are unchanged.
- [ ] Both public classes cover absent parameters, float32/range failures, extra fields and strict probability keys.

**Review focus:**

- Schema/dump/error compatibility, independent public class names, optional values and override semantics.

## Phase 2 - Remove derived rollout metadata state

**Goal:** Return unchanged episode identity metadata without redundant device bookkeeping.

**Status:** pending

**Depends on:** Phase 1 - Consolidate lead-time field validation and delete remnants

**Scope:**

- S001 only.

**Out of scope:**

- Public API removals, distribution/RNG changes, scenario bytes, dependencies,
  assistant changes, and all retained/deferred candidates outside this phase.

**Required reads:**

- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/randomness.py`
- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/regression/test_rollout.py`
- `inventory-lab/tests/regression/test_evaluation.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/regression/test_rollout.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `plans/simulator-configuration-simplification.md` (coordinator bookkeeping only).
- `plans/simulator-configuration-simplification.run.json` (coordinator bookkeeping only).

**Implementation order:**


1. Capture deterministic baseline rollout outputs outside the repo for a full
   cycle, multiple cycles, and a partial final cycle, with recording off/on.
   Compare metadata, episode labels, all KPI tensors, and selected trajectories;
   exclude wall-clock timing from equality.
2. Preserve existing input validation, adding explicit signed-int64 label-domain
   rejection at the rollout boundary before deleting its implicit tensor check.
   Do not modify the hash encoding or tighten the direct API to protocol rules.
3. Return a copied Python seed list and derive row/cycle lists by modulo/division
   at assembly. Delete `env_seed`, `seed_cursor`, `all_seeds_t`, the three label
   tensor lists, their clone/cat/cpu operations, and newly orphaned indices.
4. Keep allocated simulation batch, policy call count, sampling, final-cycle
   surplus rows, reset placement, metric/trajectory collection, and output keys
   unchanged. Do not alter the `B <= num_episodes` restriction in seed derivation.
5. Cover nonsequential, negative, duplicate, and signed-int64 boundary labels in
   direct rollout; overflow on either side; exact row/cycle mapping for B=1,
   divisible multi-cycle counts, and a non-divisible final cycle. Evaluation
   retains its stricter seed checks and exact integer artifact round trip.

**Validation commands:**

```bash
uv run --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_rollout_randomness.py tests/unit/test_rollout_forecast.py tests/unit/test_warmup_metrics.py tests/unit/test_new_distribution_families.py tests/regression/test_rollout.py tests/regression/test_evaluation.py tests/regression/test_forecast_monte_carlo_pairing.py -m 'not gpu and not slow and not performance and not multi_gpu and not live' -q
```

**Acceptance checks:**

- [ ] Seed labels and row/cycle metadata exactly match reference outputs for full and partial cycles.
- [ ] Direct label domain checks preserve signed-int64 endpoints, negatives and duplicates; reject overflow before simulation.
- [ ] KPI and trajectory baselines match excluding timing; named RNG streams and surplus-row draws are unchanged.
- [ ] CPU phase commands pass; required CUDA release validation is a later phase 4 integration gate, not a claim made at this checkpoint.

**Review focus:**

- Signed-int64 implicit rejection, negative/duplicate direct labels, exact metadata mapping and unchanged RNG consumption.

## Phase 3 - Remove detailed-cost scratch copies

**Goal:** Preserve detailed cost attribution while removing scratch copies, or record the evidence-based S003 deferral.

**Status:** pending

**Depends on:** Phase 2 - Remove derived rollout metadata state

**Scope:**

- S003 only; retain baseline code and record deferral if numerical/runtime acceptance fails.

**Out of scope:**

- Public API removals, distribution/RNG changes, scenario bytes, dependencies,
  assistant changes, and all retained/deferred candidates outside this phase.

**Required reads:**

- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/tests/unit/test_costs.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/costs.py`
- `inventory-lab/tests/unit/test_costs.py`
- `inventory-lab/tests/regression/test_rollout.py`
- `plans/simulator-configuration-simplification.md` (coordinator bookkeeping only).
- `plans/simulator-configuration-simplification.run.json` (coordinator bookkeeping only).

**Implementation order:**


1. Before editing, collect deterministic detailed-cost reference results and a
   bounded CPU/CUDA runtime/memory baseline on the actual available hardware.
   Include baseline and a retail graph, repeated destinations, nonzero costs,
   and trajectory-enabled rollout. Use identical workloads after editing.
2. Scatter the existing variable, shipping, and fixed edge contributions into
   their zeroed result-column views. Keep column order and formulas unchanged.
3. Preserve aggregate-only calculation and aggregation from detailed output;
   do not remove `compute_with_detailed` or merge the two arithmetic paths.
4. Add an independent, hand-computed multi-edge/same-destination case for all
   three scatter columns, including unequal contributions and an inactive SKU.
   Assert unaffected nodes/columns and inputs. Existing aggregate agreement is
   useful but cannot replace destination-attribution assertions.
5. Run focused checks and matched before/after comparisons. Investigate any
   repeated material runtime regression or numerical difference; do not loosen
   replay/correctness tolerances or profiler thresholds to accept the change.
   If it fails the gate, defer S003 with evidence and retain its baseline code.

**Validation commands:**

```bash
uv run --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider tests/unit/test_costs.py tests/unit/test_transition.py tests/regression/test_rollout.py tests/regression/test_gpu_improvement_contracts.py -m 'not gpu and not slow and not performance and not multi_gpu and not live' -q
```

**Acceptance checks:**

- [ ] Independent destination/column arithmetic and nonmutation assertions pass.
- [ ] Matched before/after CPU/CUDA numerical and runtime/memory evidence accepts the direct-scatter change, or S003 is explicitly deferred with baseline code retained.
- [ ] Required phase commands pass; final CUDA profiler and recording gates run in phase 4.

**Review focus:**

- Repeated destination attribution, strided scatter numerical behavior, input ownership, and matched CUDA runtime/memory evidence.

## Phase 4 - Independent integration validation and completion ledger

**Goal:** Validate integrated source and provide complete acceptance evidence for the coordinator final review.

**Status:** pending

**Depends on:** Phase 3 - Remove detailed-cost scratch copies

**Scope:**

- Verify S001–S004 and retained/deferred findings; produce a runtime validation report without changing coordinator artifacts.

**Out of scope:**

- Public API removals, distribution/RNG changes, scenario bytes, dependencies,
  assistant changes, and all retained/deferred candidates outside this phase.

**Required reads:**

- `inventory-lab/src/sim/__init__.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/pyproject.toml`
- `docs/simulator-test-cleanup.md`

**Expected write surfaces:**

- `inventory-lab/tests/README.md`
- `plans/simulator-configuration-simplification.md` (coordinator bookkeeping only).
- `plans/simulator-configuration-simplification.run.json` (coordinator bookkeeping only).

**Implementation order:**

1. Read the complete branch diff and the phase evidence in PLAN_RUN_DIR.
2. Verify accepted findings and all retained/deferred contracts across callers.
3. Run every command below, including actual CUDA and disposable packaging gates.
4. Write the full command/results and acceptance report to PLAN_RUN_DIR/phase4-report.md.
5. Report to the coordinator, who independently reruns commands and dispatches review-plan-diff. Do not edit plan, ledger, or blocker history.

**Validation commands:**

```bash
uv run --no-sync --directory inventory-lab python -m ruff check src tests examples scripts
uv run --no-sync --directory inventory-lab python scripts/run_mypy.py
uv run --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m 'not gpu and not slow and not performance and not multi_gpu and not live' --durations=15
uv run --no-sync --directory inventory-lab python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m 'gpu and not slow and not multi_gpu and not live'
uv run --no-sync ruff check inventory-lab/src inventory-lab/tests inventory-lab/examples agent/src agent/tests
git diff --check
uv run --no-sync --directory inventory-lab python scripts/check_release_dependencies.py --mode minimal --output-dir "$PLAN_RUN_DIR/minimal"
uv run --no-sync --directory inventory-lab python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir "$PLAN_RUN_DIR/torchrl-bounds"
```

**Acceptance checks:**

- [ ] Every exact validation command passes with GPU cases actually executed and packaging endpoints unskipped.
- [ ] Runtime report includes actual source/import identity, commands, results, versions and S001–S004 dispositions.
- [ ] No unapproved public/configuration/dependency removal or generated artifact changes remain.

**Review focus:**

- Cross-phase compatibility, provenance, all required executed checks, and truthful deferral/limitation reporting.

## Completion and review gates

Use fresh review-plan-diff agents with CLEAR/FINDINGS/BLOCKED verdicts and fresh
repair-plan-diff agents for actionable findings, following implement-plan's
checkpoint and final review workflow. Phase 4 evidence does not substitute for
the separate coordinator-owned final validation and fresh repository-wide review.
Record exact commands, results, snapshots, write-surface exceptions, local
checkpoint commits and explicit deferrals in the run ledger. Do not weaken tests
or thresholds. Required unavailable checks remain blocked, never passed.

The run completes on its dedicated branch. Report the branch, worktree, validated
source commit, integration target, accepted changes and remaining limitations.
No merge, push, or PR is part of this run.
