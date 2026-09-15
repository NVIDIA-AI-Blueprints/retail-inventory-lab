# Simplify Simulation Configuration and Dependencies

## Execution State

**Current Phase:** Phase 2 - Reject unallocatable initial inventory
**Status:** in_progress
**Next Phase:** Phase 3 - Verify scenario identity after component construction
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Goal

Repair the accepted CPU-executable correctness, provenance, and dependency-
surface findings from the 2026-08-27 `simplify-code` review. Preserve simulator
semantics, fixed-execution-topology randomness, and the assistant-to-simulator
ownership boundary. GPU production changes that require comparable pre-edit
CUDA evidence are explicitly deferred to a separate CUDA-host plan so this plan
has no mid-run hardware blocker.

## Finding Disposition

| Finding | Evidence and decision | Disposition | Owning phase |
| --- | --- | --- | --- |
| `SIMCFG-001` | `local_python.py` loads source through a live path while `examples/policy/evaluate.py` hashes it later, so recorded identity need not name executed bytes. | accepted | Phase 1 |
| `SIMCFG-002` | `monte_carlo.py` converts integer episode and seed identities to floats, losing distinctions above `2**53`. | accepted as a documented public dtype correction | Phase 0 |
| `SIMCFG-003` | `InitialStateConfig` checks finiteness and nonnegativity but permits values that overflow the float32 state tensor. | accepted | Phase 2 |
| `SIMCFG-004` | External-provider validation performs repeated tensor-to-Python predicates on the decision path. Safe fail-closed validation cannot be replaced by `torch._assert_async`; a CUDA baseline and a bounded synchronous-validation design are required. | deferred to separate CUDA-host plan | none |
| `SIMCFG-005` | The scenario digest is computed before later semantic YAML and graph reads and is not rechecked after component construction. | accepted | Phase 3 |
| `SIMCFG-006` | Monte Carlo result conversion transfers KPI data per episode instead of per rollout group. Comparable CUDA measurements are required before changing transfer granularity. | deferred to separate CUDA-host plan | none |
| `SIMCFG-007` | Core metadata includes unused OmegaConf and setuptools-scm and makes MLflow unconditional. | accepted | Phase 5 |
| `SIMCFG-D001` | Tracking-model consolidation would change exported compatibility surfaces without evidence that external consumers are absent. | deferred pending explicit public-compatibility authority | none |

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `plans/simplify-simulation-configuration.md`
- `plans/simplify-simulation-configuration.run.json`

## Global Constraints

- The reviewed product-source base is
  `9f7548586a680f412ec7b32a31afd7b2a780affd` on branch
  `min-sim-changes`. A future coordinator must record and reconcile any source
  drift before Phase 0.
- Preserve these current pre-existing user changes outside every phase write
  surface: deleted `plans/general-policy-experimentation.md` and deleted
  `plans/general-policy-experimentation.run.json`. Reconcile and record any
  later dirty-state change before Phase 0 rather than relying on this snapshot.
- `inventory-lab/src/sim/` remains the sole owner of physical state, actual
  demand and lead times, transition order, feasibility, charged costs, rewards,
  and KPIs. Policies, examples, adapters, and assistant code may not duplicate
  or replace those semantics.
- Preserve separate actual-cost tensors and policy-visible cost snapshots,
  atomic policy-input publication, configured-source trust provenance, and
  separate execution and policy components where trusted local code can mutate
  policy-side graph objects.
- Preserve separate source-scenario and materialized-execution digests; each
  continues to identify its existing provenance layer.
- Preserve randomness contract version 4, its canonical encoding, named demand
  and actual-lead-time streams, ordered episode plans, rank sharding, bounded
  rollout grouping, and maintained seed vectors.
- Preserve `StepBuffers`, construction-time host topology processing, the POMDP
  observation boundary, six-table graph compilation, duplicate-key YAML
  rejection, containment and symlink checks, pre-allocation numeric validation,
  thin VecEnv and TorchRL adapters, optional trajectory and node/SKU detail
  flags, and DynamicSS construction-time reachability checks.
- Preserve the DynamicSS formula exactly, including its deliberate omission of
  the lead-time-variance term. Do not change stochastic lead-time truth.
- Preserve public behavior by default. Do not consolidate `TrackingConfig`,
  `TensorBoardConfig`, `MLflowConfig`, `TrackingProtocol`, `create_tracker(None)`
  defaults, or protocol-to-config translators. `SIMCFG-D001` remains deferred
  because the repository does not prove that the exported older family has no
  external consumers.
- Add no new runtime, build, test, or tooling dependency. Use the standard
  library and existing PyTorch, Pydantic, PyArrow, and repository helpers.
- No phase may edit generated outputs, caches, benchmark artifacts, experiment
  results, or `workspace/`.
- No phase may stage, commit, stash, reset, switch branches, push, merge, rebase,
  or open a pull request. Coordinator-owned plan and ledger checkpoint commits
  occur only under the separately invoked `$implement-plan` workflow.
- This plan contains no GPU production edit or GPU performance claim. CPU
  validation is not GPU evidence. `SIMCFG-004` and `SIMCFG-006` remain deferred
  until a separate plan is prepared and executed on one real CUDA GPU with
  comparable pre-edit and post-edit measurements.

## Baseline Validation Commands

Run from the repository root before Phase 0. Record branch, commit, Python,
PyTorch, platform, CUDA availability, exact command results, and the protected
dirty paths in the ledger. Do not install or update dependencies during this
gate.

```bash
git branch --show-current
git rev-parse HEAD
git status --short
git diff --cached --stat
uv lock --check
uv run --directory inventory-lab python -m pytest --collect-only -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check --no-cache src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
uv run --directory agent python -m pytest --collect-only -q -p no:cacheprovider
uv run --directory agent python -m ruff check --no-cache src tests
uv run --directory agent python -m mypy --config-file pyproject.toml
uv run --directory agent python -m pytest -q -p no:cacheprovider
git diff --check
```

A failure in an affected test, import, lock check, Ruff, mypy, or diff check
blocks implementation unless the coordinator proves and records that the exact
failure predates the reviewed source base and is outside every planned contract.
Staged changes, unexplained overlap with a write surface, or changed protected
plan paths also block.

## Phase 0 - Preserve exact executable seed identity

**Goal:** Every schema-valid episode seed executes through `torch.long`, and
all persisted seed and episode identity fields retain exact signed-integer
values.

**Status:** complete

**Depends on:** none

**Scope:**

- Define the supported episode-seed label domain as nonnegative signed 64-bit:
  `0 <= seed <= 2**63 - 1`.
- Reject Boolean, floating-point, string, negative, duplicate, and out-of-range
  seed labels during `EvaluationProtocol` validation; do not rely on Pydantic
  integer coercion for identity fields.
- Preserve episode IDs, explicit seeds, master seeds, rollout seeds, group
  seeds, and named-stream seeds as integers in memory and persisted tables.
- Treat the identity-column change from floating-point to signed integer as an
  intentional public Parquet dtype correction, not as schema-preserving
  behavior. Document the exact domain, the limitation of historical float seed
  columns above `2**53`, and the legacy-reader compatibility boundary.

**Out of scope:**

- Changing randomness contract version 4, its JSON encoding, seed derivation,
  group construction, or rank sharding.
- Migrating or rewriting historical result artifacts.
- Adding a compatibility writer that continues to emit floating identity
  columns. New artifacts use signed integer identity columns; historical
  artifacts remain readable only to the precision they originally retained.

**Required reads:**

- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/sim/randomness.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/unit/test_runtime_config.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `inventory-lab/tests/smoke/test_local_python_policy_run.py`
- `docs/config_schema.md`

**Expected write surfaces:**

- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/unit/test_runtime_config.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `inventory-lab/tests/smoke/test_local_python_policy_run.py`
- `docs/config_schema.md`
- `plans/simplify-simulation-configuration.md` phase bookkeeping
- `plans/simplify-simulation-configuration.run.json` phase bookkeeping

**Implementation order:**

1. Add failing boundary coverage for `0`, `2**63 - 1`, `2**63`, negative
   values, Boolean values, integral floats, numeric strings, and duplicates.
2. Enforce strict integers and the exact domain in `EvaluationProtocol` before
   rollout tensor construction.
3. Remove float conversion of `episode_id`, `seed`, `master_seed`, and
   `rollout_seed`; correct only annotations that describe identity-bearing
   records.
4. Make `episodes.parquet` identity columns signed integer columns for both
   populated and empty result tables. Add reload coverage for `2**53 + 1`,
   `2**53 + 2`, and `2**63 - 1`, proving exact dtype and distinctness.
5. Update pairing assertions that intentionally encoded float identities.
6. Add compatibility coverage proving maintained consumers accept the new
   integer records and that an existing legacy float artifact within the exact
   range can still be read and normalized by those consumers.
7. Update `docs/config_schema.md` with the public dtype correction and legacy
   precision limit without changing version-4 replay scope.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_runtime_config.py tests/unit/test_rollout_randomness.py tests/regression/test_evaluation.py tests/regression/test_forecast_monte_carlo_pairing.py tests/regression/test_tracking.py tests/smoke/test_local_python_policy_run.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check --no-cache src/config/evaluation.py src/evaluation/monte_carlo.py src/evaluation/reporting.py tests/unit/test_runtime_config.py tests/regression/test_evaluation.py tests/regression/test_forecast_monte_carlo_pairing.py tests/regression/test_tracking.py tests/smoke/test_local_python_policy_run.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Every accepted seed converts to `torch.long`; `2**63`, negative values,
      Boolean labels, floats, strings, and duplicates fail during schema
      validation.
- [ ] Adjacent seeds above `2**53` remain distinct in memory and after Parquet
      reload, including `2**63 - 1`.
- [ ] Identity columns are persisted as integers; no identity field is cast to
      float.
- [ ] Empty and populated `episodes.parquet` tables expose the documented signed
      integer identity dtypes.
- [ ] Maintained consumers accept new integer identities and legacy float
      identities within the historical exact range; values already rounded in
      historical artifacts are not claimed recoverable.
- [ ] Maintained group and named-stream seed vectors, ordering, and sharding are
      unchanged for supported inputs.
- [ ] The public dtype correction is documented explicitly; no claim that the
      physical Parquet schema is unchanged is made.

**Review focus:**

- Exact identity across Pydantic, Torch, Python records, PyArrow/Parquet, and
  distributed merge paths without changing fixed-topology replay semantics.

## Phase 1 - Bind local-policy provenance to executed bytes

**Goal:** A standalone local-policy result records the exact source and asset
bytes used for construction and execution or fails before publishing output.

**Status:** complete

**Depends on:** Phase 0 - Preserve exact executable seed identity

**Scope:**

- Read, hash, compile, and execute one source-byte snapshot.
- Hash all validated assets before factory invocation, verify immediately after
  construction, and verify again on every rank after evaluation.
- Build standalone manifest identity only from a private immutable
  builder-owned snapshot with sanitized digest fields.

**Out of scope:**

- Changing the factory signature, managed RunSpec or receipt schemas, trusted
  code status, policy action validation, source-package discovery, sandboxing,
  or copying assets into result directories.
- Defending against a malicious trusted process that restores identical bytes
  between verification boundaries.

**Required reads:**

- `inventory-lab/src/policies/local_python.py`
- `inventory-lab/src/policies/factory.py`
- `inventory-lab/src/policies/__init__.py`
- `inventory-lab/examples/policy/evaluate.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/unit/test_local_python_policy.py`
- `inventory-lab/tests/smoke/test_local_python_policy_run.py`
- `docs/config_schema.md`
- `agent/src/experiments/service.py`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`

**Expected write surfaces:**

- `inventory-lab/src/policies/local_python.py`
- `inventory-lab/src/policies/__init__.py`
- `inventory-lab/examples/policy/evaluate.py`
- `inventory-lab/tests/unit/test_local_python_policy.py`
- `inventory-lab/tests/smoke/test_local_python_policy_run.py`
- `docs/config_schema.md`
- `plans/simplify-simulation-configuration.md` phase bookkeeping
- `plans/simplify-simulation-configuration.run.json` phase bookkeeping

**Implementation order:**

1. Add regressions for source mutation during construction and asset mutation
   during evaluation; require fail-closed behavior and no published output.
2. Resolve source and assets, read source bytes once, compute SHA-256 from those
   bytes, compile them with the resolved filename, and execute them under the
   existing deterministic module registration.
3. Preserve pre-execution `sys.modules` registration, postponed annotations,
   dataclass behavior, and cleanup on failure.
4. Hash each asset before factory invocation and store resolved paths and
   digests in one private frozen snapshot owned by the validated policy.
5. Verify source and assets immediately after construction and expose one
   narrow operation that re-verifies live paths while returning only sanitized
   digests.
6. Remove live-path hashing from the standalone evaluator and construct
   `manifest.extra.local_policy` from validated config plus the snapshot.
7. Reverify after evaluation on every rank, before nonzero-rank return and
   before rank-zero output or persistence.
8. Preserve manifest fields `config`, `source_sha256`, and name-sorted
   `asset_sha256`; document the exact guarantee and exclusion.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_local_python_policy.py tests/smoke/test_local_python_policy_run.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check --no-cache src/policies/local_python.py src/policies/__init__.py examples/policy/evaluate.py tests/unit/test_local_python_policy.py tests/smoke/test_local_python_policy_run.py
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --package inventory-lab-assistant python -m pytest agent -q -k "run_spec or experiment_service" -p no:cacheprovider
git diff --check
```

**Acceptance checks:**

- [ ] The recorded source SHA-256 identifies the exact bytes compiled and
      executed.
- [ ] Source or asset mutation during construction fails before rollout.
- [ ] Mutation during evaluation fails on every rank before output creation.
- [ ] Successful metadata contains no absolute paths and retains all existing
      field names.
- [ ] Factory signature, module cleanup, trusted-code boundary, action checks,
      managed RunSpec, and receipt schemas remain unchanged.
- [ ] No new dependency or provenance format is introduced.

**Review focus:**

- Exact-byte identity, mutation timing, distributed rank ordering, fail-closed
  persistence, sanitized metadata, and separation from managed provenance.

## Phase 2 - Reject unallocatable initial inventory

**Goal:** Every schema-valid initial inventory quantity can be represented in
the simulator's float32 state tensor.

**Status:** in_progress

**Depends on:** Phase 1 - Bind local-policy provenance to executed bytes

**Scope:**

- Apply the existing `validate_finite_float32()` boundary to scalar and per-SKU
  initial inventory values before component construction.
- Retain authored precision, nonnegativity, and positive underflow-to-zero
  behavior.

**Out of scope:**

- Changing defaults, supplier sentinel semantics, node/SKU consistency, state
  dtype, reset behavior, clamping, saturation, or rounding.

**Required reads:**

- `inventory-lab/src/config/_numeric.py`
- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_sim_state.py`
- `docs/config_schema.md`

**Expected write surfaces:**

- `inventory-lab/src/config/simulator.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `docs/config_schema.md`
- `plans/simplify-simulation-configuration.md` phase bookkeeping
- `plans/simplify-simulation-configuration.run.json` phase bookkeeping

**Implementation order:**

1. Add failing scalar and per-SKU coverage for float32 overflow and existing
   non-finite/nonnegative rules.
2. Apply `validate_finite_float32()` to every initial inventory quantity while
   preserving node-specific error context and authored Python precision.
3. Cover valid float32 extrema and positive underflow-to-zero.
4. Document initial inventory among pre-allocation float32-validated values.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_scenario_config.py tests/unit/test_sim_state.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check --no-cache src/config/simulator.py tests/unit/test_scenario_config.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] `1e40`, `-1e40`, NaN, and infinities fail during schema validation.
- [ ] Valid float32 extrema and positive underflow behave consistently with the
      shared validator.
- [ ] Scalar and per-SKU values receive equivalent validation while authored
      precision remains in the validated model.
- [ ] Supplier sentinel, state construction, reset behavior, and simulator
      semantics are unchanged.
- [ ] No clamping or replacement value is introduced.

**Review focus:**

- Numeric-boundary correctness, shared-validator reuse, error context, and no
  change to allocation or supplier semantics.

## Phase 3 - Verify scenario identity after component construction

**Goal:** The source scenario digest names the declared bytes used to construct
the returned executable components, or loading fails before evaluation.

**Status:** pending

**Depends on:** Phase 2 - Reject unallocatable initial inventory

**Scope:**

- Recompute the declared bundle digest after all YAML and graph component
  construction and compare it with the initially loaded digest.
- Add concurrent-mutation regressions across the root YAML, semantic YAML, and
  graph CSV input classes.

**Out of scope:**

- Changing digest algorithms, persisted identity, component schemas, graph
  compiler interfaces, or adding byte-snapshot adapters and caches.
- Defending against a malicious process that changes and restores identical
  bytes between verification boundaries.

**Required reads:**

- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_graph_compiler.py`
- `inventory-lab/tests/regression/test_packaged_scenarios.py`
- `inventory-lab/tests/unit/test_selected_scenario_parity.py`
- `docs/config_schema.md`

**Expected write surfaces:**

- `inventory-lab/src/config/scenario.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/regression/test_packaged_scenarios.py`
- `docs/config_schema.md`
- `plans/simplify-simulation-configuration.md` phase bookkeeping
- `plans/simplify-simulation-configuration.run.json` phase bookkeeping

**Implementation order:**

1. Add regressions that mutate `scenario.yaml`, each semantic YAML class, and
   graph CSV inputs between initial digesting and their later read.
2. Keep existing parsing/compiler boundaries and construct components normally.
3. Recompute `scenario_bundle_digest()` after component construction and fail
   before return when it differs from `LoadedScenario.digest`.
4. Preserve separate source and materialized execution digests, packaged and
   workspace resolution, existing digest vectors, and containment checks.
5. Document the boundary guarantee and change-and-restore exclusion.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_scenario_config.py tests/unit/test_graph_compiler.py tests/regression/test_packaged_scenarios.py tests/unit/test_selected_scenario_parity.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check --no-cache src/config/scenario.py tests/unit/test_scenario_config.py tests/regression/test_packaged_scenarios.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Every covered mid-load mutation fails before evaluation or policy
      construction.
- [ ] Built-in and workspace scenario digest vectors remain unchanged.
- [ ] No undeclared path is parsed and no compatibility loader, cache, or
      second component representation is added.
- [ ] Source and materialized execution digests retain distinct meanings.

**Review focus:**

- TOCTOU boundary placement, declared-input completeness, deterministic digest
  behavior, and preservation of packaged scenario loading.

## Phase 4 - Establish accelerator benchmark contracts

**Goal:** Comparable test-only measurements exist for external-provider
decision validation and Monte Carlo result materialization before either
production path is changed.

**Status:** pending

**Depends on:** Phase 3 - Verify scenario identity after component construction

**Scope:**

- Add test-only CUDA benchmark and profiler harnesses with fixed TS1 workloads,
  exact seeds, explicit warmup/trial counts, and stable JSON output.
- Collect the tests honestly on non-CUDA hosts without modifying production
  behavior or writing benchmark artifacts.

**Out of scope:**

- Editing production source, changing workloads to make a threshold pass,
  persisting generated benchmark output, or treating collection/skip as GPU
  evidence.

**Required reads:**

- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/README.md`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/policies/dynamic_ss.py`

**Expected write surfaces:**

- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/README.md`
- `plans/simplify-simulation-configuration.md` phase bookkeeping
- `plans/simplify-simulation-configuration.run.json` phase bookkeeping

**Implementation order:**

1. Add an external-provider DynamicSS TS1 workload with 32 episodes, horizon
   64, batch sizes 1/8/32, seeds `0..31`, one warmup, and five timed trials.
2. Record all trial values, median environment-steps/s, speedup versus batch 1,
   peak CUDA allocation, host CPU-time/wall-time ratio, and profiler counts for
   synchronization, D2H, `_local_scalar_dense`, and dynamic `nonzero`.
3. Add a Monte Carlo materialization workload for 32 and 512 episodes, horizon
   64, fixed batch size 32, configured DynamicSS, trajectories and rollout
   retention disabled, and node/SKU detail both disabled and enabled.
4. Record total wall time, profiler-attributed boundary work, synchronization
   and transfer counts, process CPU utilization, peak CUDA allocation, and peak
   host RSS with units.
5. Keep profiler runs separate from timing trials and print one stable
   key-sorted JSON object to stdout with software, hardware, topology, seeds,
   shapes, and measurement identity.
6. Document the benchmark contract and honest skip behavior.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest --collect-only tests/performance/test_rollout.py tests/performance/test_ts1_structure.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py::test_accelerator_benchmark_payload_is_stable_without_cuda -q -s -p no:cacheprovider
uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py::test_external_provider_dynamic_ss_has_bounded_cuda_validation tests/performance/test_ts1_structure.py::TestTS1ExternalProviderMonteCarloScaling::test_dynamic_ss_external_provider_batch_scaling tests/performance/test_ts1_structure.py::TestTS1MonteCarloMaterialization::test_group_materialization_scaling -q -s -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check --no-cache tests/performance/test_rollout.py tests/performance/test_ts1_structure.py
git diff --check
```

**Acceptance checks:**

- [ ] Workload, seeds, topology, versions, hardware identity, units, warmup,
      trials, and measurement method are explicit.
- [ ] Profiler execution is separate from timing trials.
- [ ] Harnesses do not edit production behavior or write repository artifacts.
- [ ] Stable JSON construction executes on CPU; CUDA-dependent measurements run
      on CUDA and skip honestly without CUDA, making no baseline or speed claim.
- [ ] A future pre-edit and post-edit run can use identical commands and shapes.
- [ ] The plan states that exact key-sorted JSON stdout, command, exit code, and
      concise interpretation must be stored in the future CUDA plan ledger;
      collection, a skip, or an unpersisted terminal result is not evidence.

**Review focus:**

- Measurement comparability, profiler observer effects, workload relevance,
  stable output, memory accounting, and absence of product-path changes.

## Deferred CUDA Acceleration Follow-Up

This section is not an executable phase, is not part of this plan's definition
of done, and is not post-completion GPU validation. It records the fixed design
decisions that a separately prepared plan must implement entirely on a CUDA
host, beginning from an unmodified eligible source commit so pre-edit evidence
is captured before either production path changes.

### SIMCFG-004 - Bound external-provider validation synchronization

**Goal:** Preserve fail-closed external-provider and DynamicSS validation while
reducing valid-path CUDA synchronization to explicit, measured boundaries.

**Status:** deferred to a separate CUDA-host plan

**Prerequisite:** Phase 4 - Establish accelerator benchmark contracts must be
complete and its harness checkpoint available on the selected CUDA host.

**Scope:**

- Capture a real-CUDA pre-edit benchmark and profiler result before changing
  production source.
- Preserve synchronous fail-closed host knowledge before a generic external
  snapshot is published. Do not use `torch._assert_async` for regular input
  validation because failure can surface later and poison the CUDA context.
- Aggregate valid-path tensor-content predicates so the resolver makes one
  synchronized validity decision per external snapshot. On failure, run
  diagnostic checks to retain the existing field-specific exception behavior.
- Replace `graph.retailer_mask.sum().item()` with existing construction-time
  topology metadata such as `graph.retailer_indices.numel()`.
- Aggregate DynamicSS state, active-cost, and derived-result predicates into at
  most one additional synchronized policy validity decision before actions are
  returned. Generic snapshot invalidity fails before publication; policy-
  specific invalidity fails before actions reach transition.
- Preserve synchronous Python type, shape, dtype, and device validation,
  configured-source trust caching, publication order, and DynamicSS math.
- Compare matched post-edit measurements without claiming unsupported speedup.

**Out of scope:**

- Caching or trusting external inputs, weakening validation, asynchronous
  failure semantics, changing formulas or streams, provider serialization, or
  multi-GPU claims.

**Required reads:**

- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/tests/unit/test_policy_inputs.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/README.md`
- `inventory-lab/README.md`
- `docs/math_appendix.md`

**Expected write surfaces:**

- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/tests/unit/test_policy_inputs.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/README.md`
- `inventory-lab/README.md`
- `docs/math_appendix.md`
- A separately selected CUDA plan and ledger for lifecycle bookkeeping

**Implementation order:**

1. On one selected CUDA GPU, record hardware/runtime identity and run the exact
   Phase 4 external-provider benchmark and profiler before source edits.
2. Add CPU and CUDA-subprocess regressions for synchronized clocks, moment
   tensors, zero-demand sigma, all cost tensors, state finiteness, active
   positive costs, and derived results. Prove generic invalid data is not
   published and policy-specific invalidity reaches neither returned actions nor
   transition.
3. Add one private predicate aggregator in the existing policy-input module and
   reuse it from DynamicSS; do not add a package, registry, wrapper, or new
   validation layer.
4. Keep configured snapshots on the warmed trusted path and replace only
   repeated valid-path scalar decisions at the external trust boundary.
5. Add the named profiler regression for the full resolver-plus-policy path.
6. Rerun the exact benchmark and profiler on the same GPU/runtime.
7. Store exact key-sorted JSON stdout, command, exit code, hardware/runtime
   identity, and concise interpretation in the CUDA plan ledger. Claim speedup
   only when two matched post-edit runs each improve median throughput by at
   least 5%. Two matched post-edit medians below 95% of baseline block
   completion.
8. Document CPU and CUDA synchronous failure compatibility and the exact number
   of valid-path scalar decisions.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_policy_inputs.py tests/unit/test_rollout_forecast.py tests/unit/test_dynamic_ss_policy.py -q -p no:cacheprovider
CUDA_VISIBLE_DEVICES=0 uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py::test_external_provider_dynamic_ss_has_bounded_cuda_validation -q -p no:cacheprovider
CUDA_VISIBLE_DEVICES=0 uv run --directory inventory-lab python -m pytest tests/performance/test_ts1_structure.py::TestTS1ExternalProviderMonteCarloScaling::test_dynamic_ss_external_provider_batch_scaling -q -s -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check --no-cache src/sim/policy_inputs.py src/policies/dynamic_ss.py tests/unit/test_policy_inputs.py tests/unit/test_rollout_forecast.py tests/unit/test_dynamic_ss_policy.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] A comparable real-CUDA pre-edit baseline is durably recorded before
      production edits; otherwise the phase is blocked.
- [ ] Generic external snapshots are synchronously validated before publication;
      policy-specific invalidity fails before actions are returned; CPU error
      types remain compatible.
- [ ] The valid CUDA path performs no D2H tensor copy or dynamic `nonzero` and
      uses no more than one resolver plus one policy scalar validity decision
      per decision step inside the named range.
- [ ] Configured-source actions are bitwise identical for the same state and
      inputs, and formula, randomness, transitions, and costs are unchanged.
- [ ] If the pre-edit baseline already satisfies 1.25x batch-32 versus batch-1
      scaling, the post-edit result preserves it. Otherwise 1.25x remains a
      reported target rather than an unrelated completion blocker.
- [ ] Any speedup claim is supported by two matched runs; the repeated 5%
      regression blocker is enforced.

**Review focus:**

- No validation weakening or publication-before-generic-validation, bounded
  synchronization, field-specific failure diagnostics, CPU/CUDA error
  compatibility, and scientifically comparable measurements.

### SIMCFG-006 - Batch Monte Carlo result materialization

**Goal:** Result transfer and synchronization count scales with rollout groups
and tensor classes rather than episode count, without changing result identity,
ordering, schema, or replay.

**Status:** deferred to the same separate CUDA-host plan

**Prerequisite:** the SIMCFG-004 checkpoint and its post-edit evidence must be
complete so this finding receives a fresh pre-edit baseline against that exact
source state.

**Scope:**

- Capture a real-CUDA materialization baseline on the completed SIMCFG-004
  source state before editing the SIMCFG-006 production path.
- Transfer scalar KPI columns and each optional node/SKU tensor once per rollout
  group, then construct records from CPU batch data.
- Retain the public single-row conversion path by delegating to the batch
  primitive and delete the unused `_scalar()` helper.

**Out of scope:**

- Changing rollout grouping, randomness, public fields, record ordering,
  summaries, distributed merge semantics, or optional detail flags.
- Adding a second parallel conversion implementation or persistent benchmark
  output.

**Required reads:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_ppo.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/README.md`

**Expected write surfaces:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_ppo.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/README.md`
- A separately selected CUDA plan and ledger for lifecycle bookkeeping

**Implementation order:**

1. On the same selected GPU/runtime, run and record the Phase 4 materialization
   workload against the final SIMCFG-004 source state before SIMCFG-006 source
   edits.
2. Add behavior tests for exact integer identity and episode order, scalar KPI
   values, node/SKU row order, empty optional tensors, and artifact reload.
3. Add one group materializer that stacks scalar KPI columns, makes one scalar
   host transfer, transfers each node/SKU tensor once, and constructs records
   from CPU data.
4. Keep the exported single-row conversion operation by delegating to the batch
   primitive; remove the superseded episode-level transfer loop and `_scalar()`.
5. Preserve `include_node_sku_records`, all fields and order, randomness
   metadata, summaries, and distributed merging.
6. Rerun the identical workload and compare reloaded Parquet/JSON identity
   exactly and floating results at unchanged tensor precision.
7. Store the exact JSON evidence in the CUDA plan ledger and apply the same
   two-run 5% speedup claim and repeated 5% regression blocker as SIMCFG-004.
   Report peak host/GPU memory for every workload case.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/regression/test_evaluation.py tests/regression/test_tracking.py tests/unit/test_kpi.py tests/unit/test_torchrl_native_mlp_ppo.py -q -p no:cacheprovider
CUDA_VISIBLE_DEVICES=0 uv run --directory inventory-lab python -m pytest tests/performance/test_ts1_structure.py::TestTS1MonteCarloMaterialization::test_group_materialization_scaling -q -s -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check --no-cache src/evaluation/monte_carlo.py tests/regression/test_evaluation.py tests/regression/test_tracking.py tests/unit/test_kpi.py tests/unit/test_torchrl_native_mlp_ppo.py tests/performance/test_ts1_structure.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] A comparable real-CUDA pre-edit materialization baseline is durably
      recorded before production edits; otherwise the phase is blocked.
- [ ] Synchronization and transfer counts scale with rollout groups and tensor
      classes rather than episode count.
- [ ] Public fields, integer identities, row order, pairing, replay scope,
      summaries, and persisted schemas are unchanged.
- [ ] Optional node/SKU detail remains behind its current flag and peak memory
      is bounded and reported for every case.
- [ ] `_scalar()` and the superseded episode-level transfer loop are removed.
- [ ] Any speedup claim and regression decision use the matched two-run rule.

**Review focus:**

- Exact artifact parity, single-source conversion logic, transfer granularity,
  memory growth, TorchRL caller compatibility, and measurement comparability.

## Phase 5 - Reduce mandatory dependency surface

**Goal:** Core Inventory Lab installations omit unused OmegaConf and
setuptools-scm and do not require MLflow, while assistant-managed and explicit
MLflow workflows retain current support.

**Status:** pending

**Depends on:** Phase 4 - Establish accelerator benchmark contracts

**Scope:**

- Remove unused OmegaConf and setuptools-scm metadata.
- Move the existing MLflow requirement unchanged to an Inventory Lab `mlflow`
  extra and make the assistant select that extra explicitly.
- Regenerate the lockfile with `uv` and verify isolated base/extra/assistant
  wheel metadata and imports.

**Out of scope:**

- Tracking configuration consolidation, version relaxation, new dependencies,
  compatibility adapters, tracker behavior changes, or hand-editing `uv.lock`.

**Required reads:**

- `pyproject.toml`
- `inventory-lab/pyproject.toml`
- `agent/pyproject.toml`
- `uv.lock`
- `inventory-lab/src/config/tracking.py`
- `inventory-lab/src/tracking/tracker.py`
- `inventory-lab/src/tracking/mlflow_tracker.py`
- `agent/tests/test_inventory_lab_dependency.py`
- `inventory-lab/tests/regression/test_tracking.py`
- `README.md`
- `inventory-lab/README.md`
- `docs/config_schema.md`
- `docs/agent_experiment_process.md`

**Expected write surfaces:**

- `inventory-lab/pyproject.toml`
- `agent/pyproject.toml`
- `uv.lock`
- `inventory-lab/src/tracking/tracker.py`
- `agent/tests/test_inventory_lab_dependency.py`
- `README.md`
- `inventory-lab/README.md`
- `docs/config_schema.md`
- `docs/agent_experiment_process.md`
- `plans/simplify-simulation-configuration.md` phase bookkeeping
- `plans/simplify-simulation-configuration.run.json` phase bookkeeping

**Implementation order:**

1. Reconfirm that OmegaConf and setuptools-scm have no runtime, build,
   configuration, documentation, or packaging consumer.
2. Add or update wheel metadata coverage for unconditional dependencies,
   Inventory Lab's named MLflow extra, and the assistant's selected extra.
3. Remove setuptools-scm from build requirements and OmegaConf from core
   dependencies.
4. Move the existing MLflow specifier unchanged into an `mlflow` optional
   extra; update the assistant dependency to request it without loosening the
   Inventory Lab version.
5. Update the missing-package warning and installation documentation to name
   `inventory-lab[mlflow]` for package consumers and
   `uv sync --directory inventory-lab --extra mlflow` for repository users.
6. Regenerate `uv.lock` using `uv lock`; never edit it manually.
7. Run isolated wheel/install checks in test-managed temporary directories for
   base Inventory Lab, Inventory Lab with MLflow, and the assistant.

**Validation commands:**

```bash
uv lock
uv lock --check
uv run --package inventory-lab-assistant python -m pytest agent -q -k inventory_lab_dependency -p no:cacheprovider
uv run --directory inventory-lab python -m pytest tests/regression/test_tracking.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check --no-cache src tests examples scripts
uv run --directory agent python -m ruff check --no-cache src tests
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory agent python -m mypy --config-file pyproject.toml
git diff --check
```

**Acceptance checks:**

- [ ] Base Inventory Lab wheel metadata has no unconditional MLflow or
      OmegaConf dependency, its build-system requirements omit setuptools-scm,
      and core scenario execution imports without those optional packages.
- [ ] Inventory Lab's explicit MLflow extra works at the existing version floor.
- [ ] Assistant wheel metadata selects Inventory Lab's MLflow extra and managed
      tracking tests retain MLflow availability.
- [ ] `uv.lock` is generated by `uv`; `uv lock --check` passes.
- [ ] Missing optional MLflow retains the existing informative behavior.
- [ ] The missing-package warning names an installation command that actually
      selects the MLflow extra.
- [ ] No tracking model, adapter, or new dependency is introduced.

**Review focus:**

- Packaging markers, isolated wheel behavior, assistant compatibility,
  lockfile provenance, installation documentation, and absence of a hidden
  unconditional dependency.

## Final Validation Commands

Run from the repository root after every phase passes its independent review.
The full suite may report only hardware-marked skips already documented by the
test configuration. A collected or skipped CUDA test is not GPU evidence and
does not complete either deferred CUDA finding.

```bash
uv lock --check
uv run --directory inventory-lab python -m ruff check --no-cache src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -v -p no:cacheprovider
uv run --directory agent python -m ruff check --no-cache src tests
uv run --directory agent python -m mypy --config-file pyproject.toml
uv run --directory agent python -m pytest -v -p no:cacheprovider
uv run ruff check --no-cache inventory-lab/src inventory-lab/tests inventory-lab/examples agent/src agent/tests
git diff --check
git status --short
```

The deferred CUDA follow-up is not eligible for
`$validate-single-gpu-runtime`: it requires production implementation and
pre-edit evidence, while that skill validates already completed source without
repair. Prepare a new executable plan on the selected CUDA host after this
plan's Phase 4 benchmark checkpoint exists. Its claims qualify only the tested
single-GPU workloads, not multi-GPU, multi-node, other device classes, or a
different PyTorch/CUDA runtime.
