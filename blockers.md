# Implement Plan Blockers

## 2026-08-18T21:48:23Z - Phase 0 - Establish scenario bundle contract

- Branch: `min-sim-changes`
- HEAD: `e9248dbfedbb17e5ab8450c4654aa506825cce3d`
- Phase base: `e9248dbfedbb17e5ab8450c4654aa506825cce3d`
- Classification: `REVIEW`

### Blocking condition

The fresh review after the third and final permitted repair cycle found a new
actionable scenario-consistency defect. `validate_scenario_consistency()`
normalizes configured lead-time group keys for comparison, but
`LeadTimeModule` indexes the original mapping using canonical graph group names.
Lowercase or surrounding-whitespace keys can therefore pass validation and
then fail component construction with `KeyError`. The skill permits at most
three repair cycles, so no fourth repair was attempted.

The exact decision required to resume is authorization to resume this blocked
phase and run a fresh repair agent for the lead-time group-key contract,
followed by exact Phase 0 validation and a fresh independent review.

### Implementation report

- Completion: `COMPLETE` before review gating.
- Implemented strict `ScenarioConfig`, `ScenarioReference`, catalog, bundle
  hashing, scenario loading, component construction, packaged `baseline` and
  `ts1` bundles, path-loaded unpackaged TS2 fixtures, package resources,
  semantic parity tests, path and digest negative tests, and documentation.
- All implementation changes remained within Phase 0 expected write surfaces.
- No write-surface exceptions were reported.
- Initial exact validation: Ruff passed; Pytest reported 203 passed, 1 skipped,
  and 2 deselected; Mypy passed for 59 package sources and 1 script source;
  `git diff --check` passed.

### Review and repair history

#### Review 1 - FINDINGS

- R001, MEDIUM, `inventory-lab/src/config/scenario.py`: public
  `scenario_bundle_digest(bundle_root, config=...)` trusted a caller-supplied
  validated model rather than the exact on-disk `scenario.yaml`, allowing a
  digest over a different declared-input set. Required the public helper to
  derive identity from the bundle manifest and regression coverage.
- R002, MEDIUM, `inventory-lab/src/config/scenario.py`: relative paths were
  normalized before raw syntax checks, so `bundle`, `bundle/`, `./bundle`, and
  repeated-separator variants could alias the same catalog bundle while passing
  uniqueness validation. Required canonical POSIX-relative spelling and alias
  rejection coverage.

#### Repair 1 - REPAIRED

- Removed the public manifest override so digest calculation always parses the
  bundle manifest; added a regression proving callers cannot influence the
  manifest-derived digest.
- Required canonical `PurePosixPath` spelling and added trailing-separator,
  dot-segment, repeated-separator, and catalog-alias negative tests.
- No write-surface exceptions. Exact Phase 0 validations passed.

#### Review 2 - FINDINGS

- R002, MEDIUM, remained incomplete because the standalone `"."` value still
  validated through `ScenarioReference`, `ScenarioCatalog`, and all scenario
  child-path fields, allowing a bundle or compiled graph to collapse onto its
  containing root.

#### Repair 2 - REPAIRED

- Explicitly rejected the `"."` bundle-root alias in the shared relative-path
  validator.
- Added coverage through `ScenarioReference`, every `ScenarioConfig` child path
  including `compiled_graph`, and `ScenarioCatalog`.
- No write-surface exceptions. Exact Phase 0 validations passed.

#### Review 3 - FINDINGS

- R003, LOW, `inventory-lab/tests/performance/test_ts2_structure.py`: module
  documentation still claimed single-GPU execution, device parametrization,
  and CUDA-only variants after the fixture was intentionally made CPU-only.

#### Repair 3 - REPAIRED

- Updated the TS2 test module documentation and sizing comments to describe the
  actual explicit CPU-only fixture, rollout, and routine smoke budget.
- No write-surface exceptions. Exact Phase 0 validations passed.

#### Post-repair fresh review - FINDINGS

- R001, MEDIUM, `inventory-lab/src/config/scenario.py:448`:
  `validate_scenario_consistency()` compares canonicalized lead-time group keys
  but does not canonicalize the stored mapping or reject noncanonical authored
  keys. The reviewer reproduced a lowercase-key configuration that produced no
  validation errors and then raised `KeyError: 'INBOUND'` in
  `inventory-lab/src/sim/lead_time.py:125`.
- Contract violated: graph/config consistency must reject invalid lane types and
  missing lane-type coverage explicitly before component construction.
- Impact: a workspace or future catalog scenario can pass validation yet fail
  construction with an unstructured exception.
- Root-cause repair direction: either reject lowercase/whitespace lane-group
  keys in `ActualLeadTimeConfig`, or normalize once with collision detection,
  and make consistency validation and `LeadTimeModule` share that contract.
- Required proof: tests for lowercase, surrounding whitespace, and normalized
  collisions, plus proof that a validated scenario cannot reach this
  `KeyError` during `load_scenario_components()`.

### Validation evidence

- Baseline `git status --short`: exit 0, clean worktree.
- Baseline Inventory Lab pytest command: exit 0; 177 passed, 1 skipped, 1
  deselected in 18.45s.
- Baseline Assistant pytest command: exit 0; 288 passed in 31.30s.
- Final Phase 0 Ruff command after repair cycle 3: exit 0; all checks passed.
- Final Phase 0 pytest command after repair cycle 3: exit 0; 216 passed, 1
  skipped, 2 deselected in 9.91s.
- Final Phase 0 Mypy command after repair cycle 3: exit 0; 59 package sources
  and 1 script source clean. A prior sandbox attempt failed only because uv's
  shared cache was inaccessible; the exact command passed when permitted to
  access that cache.
- Final `git diff --check`: exit 0.
- Fresh review verdict after repair cycle 3: `FINDINGS` due to the lead-time
  group-key consistency defect above.

### Current files and diff summary

Tracked modifications are present in scenario/config owners, environment
assembly, packaging, docs, TS2 tests, and coordinator plan/ledger bookkeeping.
Untracked additions contain the scenario API, packaged scenario bundles, TS2
fixture bundle, and focused scenario tests. `blockers.md` is the only
coordinator-owned write-surface exception.

Changed tracked paths:

- `docs/config_schema.md`
- `inventory-lab/pyproject.toml`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/config/cost.py`
- `inventory-lab/src/config/demand.py`
- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/tests/README.md`
- `inventory-lab/tests/conftest.py`
- `inventory-lab/tests/performance/test_ts2_structure.py`
- `inventory-lab/tests/unit/test_observations.py`
- `plans/config-ownership-migration.md`
- `plans/config-ownership-migration.run.json`

Untracked additions include:

- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/scenarios/**`
- `inventory-lab/tests/fixtures/scenarios/ts2/**`
- `inventory-lab/tests/regression/test_packaged_scenarios.py`
- `inventory-lab/tests/unit/test_scenario_catalog.py`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_selected_scenario_parity.py`

No partial Phase 0 work, blocker evidence, plan state, or ledger state is staged
or committed. Later phases have not started.

### Recovery attempted and remaining risk

Three root-cause repair cycles were completed and independently re-reviewed.
The digest override, canonical path aliases including standalone dot, and stale
TS2 GPU documentation are repaired. The remaining risk is that scenario
validation can certify a lead-time group mapping that component construction
cannot consume. Until repaired and reviewed, Phase 0 cannot be checkpointed and
no later phase may begin.

## 2026-08-19T01:15:08Z - Phase 2 - Add agent-owned run specifications

- Branch: `min-sim-changes`
- HEAD: `ac3c07185663524b517e422082e448104f069ee4`
- Phase base: `ac3c07185663524b517e422082e448104f069ee4`
- Classification: `REVIEW`

### Blocking condition

The mandatory fresh review after the fifth and final user-authorized repair
cycle found one new HIGH workspace-identity defect. Draft writing, claiming,
and successful finalization validate authoritative content before separately
opening the workspace directory used for mutation. An external replacement of
the workspace during either gap can separate the inputs or immutable claim that
were checked from the workspace receiving `run.yaml`, the run snapshot, or the
final report and terminal registry state. The user set a maximum of five repair
cycles per phase, so no sixth repair was attempted and Phase 3 was not started.

The exact decision required to resume is explicit authorization to resume this
blocked phase and run a sixth fresh repair agent for descriptor-pinned workspace
transactions, followed by every exact Phase 2 validation and a fresh independent
full-diff review. The alternative is direction to abandon or revise the partial
Phase 2 implementation.

### Implementation report

- Completion: `COMPLETE` before review gating.
- Added a strict schema-version-1 discriminated `RunSpec` supporting only
  `evaluate` and `train`, composing Inventory Lab scenario, runtime, policy,
  protocol, and tracking models with agent-owned identity, treatment,
  provenance, and artifact routing.
- Added canonical JSON bytes and SHA-256 identity; strict safe file references;
  digest-bound treatments, drivers, schedules, masks, policy bundles, resume
  checkpoints, and scenarios; and mode, protocol, seed, and world-size checks.
- Added a dedicated repository-keyed experiment workspace root separate from
  the private experiment registry. New creation exclusively claims the
  workspace and creates repository source/plan plus workspace `runs/` and
  `reports/` with rollback.
- Extended `Experiment` with optional historical-compatible workspace and
  run-spec fields and run claims. Startup remains read-only, and explicit
  attachment is required for eligible historical records.
- Added atomic validated `run.yaml` replacement, immutable exclusive
  `runs/<run-id>/run-spec.json` claims, input revalidation, approved-plan digest
  capture, claim loading, complete local scenario-bundle installation, and
  manager tools for draft, claim, attachment, and install operations.
- Made SUCCESS finalization require a claimed run, route the report into the
  workspace, and preserve repository plan content and paths. Ordinary
  development dispatch remains ungated; Phase 2 adds no simulator execution.
- Advanced both public package versions to `0.2.0`, pinned the assistant base
  dependency to `inventory-lab==0.2.0`, added a TorchRL extra pinned to
  `inventory-lab[torchrl]==0.2.0`, and added isolated wheel installation tests.
- Documented the one-way dependency, clean break, workspace ownership, claims,
  manager workflow, and plan preservation.

### Review and repair history

#### Review 1 - FINDINGS

- R001: output-directory validation followed symlinks or did not bind directory
  identity through mutation, allowing run/report output to escape its approved
  workspace location.
- R002: SUCCESS finalization accepted an unbound run identifier rather than
  requiring and validating an immutable registered claim.
- R003: draft/claim validation could persist credential-shaped metadata and
  expose raw validation material in errors or manager responses.
- R004: the wheel dependency test still imported through the checkout and did
  not prove both distributions worked from isolated installed wheels.

#### Repair 1 - REPAIRED

- Added output-root identity validation, required a valid immutable claim for
  SUCCESS, rejected credential-shaped content with sanitized errors, and built
  and installed both wheels into fresh isolated environments for API/import
  assertions.
- Updated the existing direct API service finalization fixture to create and
  claim a valid RunSpec.
- Exact Phase 2 validations passed; the CPU suite reported 318 tests passed.

#### Review 2 - FINDINGS

- R001: secret rejection covered only an incomplete credential-key vocabulary
  and some parse/validation failures could still echo sensitive raw input.
- R002: output-root validation and later mutation remained separated by
  check/use races, including directory replacement and symlink swaps.
- R003: report publication and terminal registry persistence were not one
  rollback-safe service operation, allowing report/record divergence.

#### Repair 2 - REPAIRED

- Centralized normalized credential detection and sanitized claim/validation
  failures, changed filesystem operations to descriptor-relative stable-identity
  mutations, and added report rollback around terminal registry persistence.
- Added focused regressions for credential variants, directory swaps, and
  report persistence failure.
- Exact Phase 2 validations passed; the CPU suite reported 330 tests passed.

#### Review 3 - FINDINGS

- R001: cyclic YAML aliases could make the recursive secret scanner loop or
  recurse indefinitely.
- R002: concurrent claims performed stale whole-record saves, so successful
  claims could erase one another.
- R003: digest verification of bound inputs and immutable snapshot reads still
  reopened pathnames, permitting symlink or replacement races between check and
  use.

#### Repair 3 - REPAIRED

- Made secret traversal cycle-safe, introduced transactional registry
  read-update-write for claim merges, and used descriptor-relative
  `O_NOFOLLOW` reads with identity checks for bound files and snapshots.
- Added concurrency, YAML-cycle, and input/snapshot replacement regressions.
- Exact Phase 2 validations passed; the CPU suite reported 336 tests passed.

#### Review 4 - FINDINGS

- R001: other existing-record mutations still saved stale whole `Experiment`
  instances and could erase concurrently persisted claims.
- R002: approved-plan capture used pathname predicates and `Path.read_bytes()`,
  allowing plan symlink, parent swap, and file-replacement races.
- R003: non-string or unhashable YAML mapping keys could raise raw `TypeError`
  before sanitized validation.
- R004: credential scanning did not inspect URI query or fragment parameter
  names.

#### Repair 4 - REPAIRED

- Converted existing-record mutations to field-owned transactional updates,
  captured the approved plan through repository-rooted no-follow descriptors,
  rejected every non-string YAML key before dictionary operations, and scanned
  URI query/fragment credential parameter names.
- Added deterministic two-service, plan-swap, malformed-YAML, and URI credential
  regressions.
- Exact Phase 2 validations passed; the CPU suite reported 352 tests passed.

#### Review 5 - FINDINGS

- R001, HIGH: credential URI scanning returned early without a scheme, allowing
  relative or protocol-relative query/fragment credentials and
  protocol-relative user-info to enter persisted provenance.
- R002, HIGH: draft/report file replacement and registry mutation were separate
  across service instances. A failing draft writer could restore stale bytes
  after another service claimed its transient draft; concurrent finalizers
  could leave a successful terminal record without its winning report.

#### Repair 5 - REPAIRED

- Scanned query and fragment components for all URI references and rejected
  protocol-relative user-info without exposing candidate values.
- Added a cross-process per-record registry lock shared by draft writes, claims,
  and finalization. Rollback now acts only when the current path still identifies
  the exact inode and payload written by the failing operation.
- Added deterministic tests for a failed draft overlapping a claim, concurrent
  finalizers, and stale draft/report rollback.
- Exact post-repair validation passed: Ruff; 360 CPU tests; Mypy over 53 source
  files; lock verification; and whitespace verification.

#### Mandatory post-repair fresh review - FINDINGS

- R001, HIGH, `agent/src/experiments/service.py:285`, `:331-340`, and
  `:680-696`: draft writing validates bound inputs before opening the workspace
  used for `run.yaml`; claiming loads and verifies the draft and inputs and reads
  the plan before reopening `runs`; successful finalization validates the claim
  before reopening `reports`. Later inode assertions detect only replacement
  after the mutation descriptor is open. Existing swap tests cover only that
  later interval.
- Contract violated: a valid draft must return a currently verified scenario
  identity; a claim must atomically revalidate all declared inputs and freeze
  their matching snapshot; SUCCESS must remain bound to the exact validated
  immutable claim and workspace.
- Impact: replacement between validation and mutation can persist a snapshot in
  a workspace whose bound inputs were never checked or have disappeared, or
  record SUCCESS with a report in a workspace different from the claim that was
  validated.
- Root-cause repair direction: open the non-symlink workspace once at the start
  of each draft, claim, and finalization transaction; derive all authoritative
  reads and `runs`/`reports` mutations from that held descriptor; verify the
  pathname still names the same inode before registry persistence and rollback.
- Required proof: deterministic swaps immediately after draft input
  verification, after claim draft/input verification, and after SUCCESS claim
  validation. Each must fail without draft, snapshot, report, or registry
  mutation; the claim case must include a workspace-local bound input.

### Files changed and write-surface exceptions

Tracked Phase 2 product, test, documentation, dependency, and coordinator-state
changes:

- `agent/pyproject.toml`
- `agent/src/config.py`
- `agent/src/experiments/{__init__,middleware,models,service}.py`
- `agent/src/utilities/registry.py`
- `agent/tests/{test_api_service,test_config,test_experiment_middleware,test_experiment_service,test_registry}.py`
- `docs/{agent_experiment_process,assistant_configuration}.md`
- `inventory-lab/pyproject.toml`
- `inventory-lab/src/__init__.py`
- `plans/config-ownership-migration.md`
- `plans/config-ownership-migration.run.json`
- `uv.lock`

Untracked Phase 2 additions:

- `agent/src/experiments/{run_claim,run_spec}.py`
- `agent/tests/{test_inventory_lab_dependency,test_run_claim,test_run_spec}.py`

Necessary write-surface exceptions:

- `inventory-lab/pyproject.toml`: owning distribution-version declaration for
  the explicit Phase 2 `0.2.0` acceptance requirement.
- `inventory-lab/src/__init__.py`: owning public `inventory_lab.__version__`
  declaration for the same requirement.
- `agent/tests/test_api_service.py`: existing direct finalization caller that
  must establish the now-required claimed run.
- `agent/src/utilities/registry.py`: owning durable per-record transaction and
  cross-process lock needed for file/registry serialization.
- `blockers.md`: coordinator-owned append-only blocker evidence.

The full diff adds the RunSpec and claim contracts and materially extends the
experiment service and its tests. No Phase 3 file has been changed. The partial
Phase 2 product diff, blocked plan/ledger state, and this blocker entry remain
uncommitted and unstaged for inspection.

### Validation evidence

- `uv run --directory agent python -m ruff check .`: exit 0; `All checks
  passed!`.
- `uv run --directory agent python -m pytest -m "not gpu and not multi_gpu" -q
  -p no:cacheprovider`: exit 0; 360 passed in 76.62 seconds.
- `uv run --directory agent python -m mypy src`: exit 0; 53 source files clean.
- `uv lock --check`: exit 0; resolved 240 packages in 3 milliseconds.
- `git diff --check`: exit 0; no whitespace errors.
- Mandatory fresh review verdict: `FINDINGS`, one HIGH workspace-inode
  continuity defect.

Earlier cycle validation counts were 318, 330, 336, and 352 passing CPU tests;
each repair report also recorded passing Ruff, Mypy, lock, and diff checks.

### Recovery attempted and remaining risk

Five root-cause repair cycles were completed and independently re-reviewed.
They closed the prior symlink escapes, claim-binding gaps, secret-handling gaps,
isolated-wheel gap, stale-record races, plan/input/snapshot read races, YAML
robustness defects, and cross-service file/registry rollback races. The
remaining risk is the broader transaction boundary: the per-record lock
serializes service instances, but a held workspace descriptor does not yet pin
authoritative validation to the exact directory inode receiving the mutation.
Until that is repaired and reviewed, Phase 2 cannot be checkpointed and no later
phase may begin.

## 2026-08-24T20:45:15Z - Phase 1 - Remove configured-path CUDA synchronization

- Branch: `min-sim-changes`
- HEAD: `5f2acba1fe524f011d6f71d9abfe7c9b335ed93b`
- Phase base: `5f2acba1fe524f011d6f71d9abfe7c9b335ed93b`
- Classification: `SCOPE`

### Blocking condition

The second fresh review found that the new configured-trusted hot path relies
on configured component outputs being validated once at construction, but the
current `DemandSampler` and `CostModule` construction boundaries can still
produce nonfinite `float32` tensors. The repair agent reproduced accepted
`NaN` demand and a finite configured cost (`1e40`) that overflows to infinity
when materialized as `float32`. A complete repair therefore requires minimal
one-time checks in two unlisted owning files:
`inventory-lab/src/sim/demand.py` and `inventory-lab/src/sim/costs.py`.

The phase-mode contract allows one additional owning-contract file. Repairing
only one constructor would knowingly leave the other trusted source invalid,
so repair cycle 2 returned `BLOCKED` without edits. The user additionally
directed that the solution not be over-engineered. The proposed recovery is
therefore deliberately narrow: authorize exactly those two constructor files
plus focused regressions in already-declared Phase 1 test surfaces. Add no
generalized validation framework, caching layer, resolver checks, broad config
cleanup, or unrelated refactor.

The exact decision required to resume is authorization for that two-file
owning-boundary exception. Without it, Phase 1 and all later phases remain
blocked.

### Implementation report

- Completion reported `COMPLETE` before review gating.
- Configured snapshots now publish as resolver-owned `configured_trusted`
  values without repeated generic validation, synchronized-clock extraction,
  or repeated DynamicSS state/input/output guards.
- External provider candidates remain completely validated and publish only as
  `external_validated`; provider origin markers and direct snapshot replacement
  cannot select configured trust.
- Origin is bound to resolver-published snapshot identity, propagated safely
  through state subsetting, cleared on reset, and excluded from observations,
  serialization, and rollout/scientific metadata.
- Contract-compliant provider failures preserve the prior snapshot and trust
  identity; no rollback is claimed for arbitrary provider mutation.
- Configured DynamicSS output parity is protected while `.item()`, tensor truth
  extraction, and `.cpu()` are patched to fail.
- Warmed CUDA profiler tests cover resolver-only default/MLP and
  resolver-plus-DynamicSS ranges and skip honestly without CUDA.
- Files changed by implementation:
  `docs/math_appendix.md`, `inventory-lab/README.md`,
  `inventory-lab/src/policies/dynamic_ss.py`,
  `inventory-lab/src/sim/policy_inputs.py`,
  `inventory-lab/src/sim/state.py`,
  `inventory-lab/tests/performance/test_rollout.py`,
  `inventory-lab/tests/performance/test_ts1_structure.py`,
  `inventory-lab/tests/unit/test_dynamic_ss_policy.py`,
  `inventory-lab/tests/unit/test_policy_inputs.py`, and
  `inventory-lab/tests/unit/test_rollout_forecast.py`.
- No implementation write-surface exception was reported.
- Initial exact validation: 82 passed and 6 deselected; Ruff, Mypy, and
  `git diff --check` passed; two CUDA profiler tests skipped on the CPU host.

### Review and repair history

#### Review 1 - FINDINGS

- R001, MEDIUM, both performance-test profiler helpers: selecting events only
  through `cpu_parent` omitted parentless CUDA device events linked through
  profiler correlation IDs. A linked `Memcpy DtoH` could therefore escape
  detection and make the no-D2H acceptance gate falsely pass.
- All other Phase 1 acceptance checks passed in review 1.

#### Repair 1 - REPAIRED

- Retained CPU-parent traversal for runtime synchronization calls and added
  transitive `linked_correlation_id` attribution for CUDA activities.
- Added DtoH/D2H device-event detection, required named-range presence, and
  added CPU-runnable synthetic `FunctionEvent` regressions in both declared
  performance-test files.
- No write-surface exception. Exact post-repair validation passed with 84 tests
  passed and 6 deselected; Ruff, Mypy, and `git diff --check` passed; actual
  CUDA tests skipped honestly.

#### Review 2 - FINDINGS

- R002, MEDIUM, `inventory-lab/src/sim/policy_inputs.py:80`: configured inputs
  are now trusted without repeated boundary validation, but equivalent
  one-time construction validation is incomplete.
- Evidence: a maintained baseline demand fixture changed to `NaN` was accepted
  by configuration and `DemandSampler`; the resolver published it with
  configured trust while its mean tensor was nonfinite. A cost value of `1e40`
  can likewise overflow when `CostModule` assembles `float32` policy-visible
  tensors, including graph-derived configured costs.
- Contract violated: configured values must already be finite, nonnegative,
  valid `float32` scenario-module outputs, and Phase 1 explicitly leaves
  first-boundary validation in scope.
- Impact: malformed scenarios can publish nonfinite trusted snapshots while
  DynamicSS correctly skips repeated hot-path guards.
- Root-cause direction: perform complete validation once in each owning
  constructor, retaining the synchronization-free resolver and policy path.

#### Repair 2 - BLOCKED

- The repair agent verified two independent owning construction boundaries:
  `DemandSampler` and `CostModule`.
- No changes were made because complete correction requires two unlisted files,
  while the phase-mode exception permits one. A partial one-file repair was
  rejected.
- The current partial diff still passes the exact Phase 1 commands: 84 passed,
  6 deselected; Ruff passed; Mypy passed for 57 source files plus 1 additional
  source file; `git diff --check` passed.

### Current files and full-diff summary

Tracked modifications from `phase_base` are:

- `docs/math_appendix.md`
- `inventory-lab/README.md`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`
- `inventory-lab/tests/unit/test_policy_inputs.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `plans/inventory-lab-code-review-fixes.md`
- `plans/inventory-lab-code-review-fixes.run.json`

The diff contains 592 insertions and 43 deletions across 12 tracked files before
this coordinator-owned blocker entry. There are no other untracked files.
`blockers.md` is the only coordinator-owned write-surface exception. The full
Phase 1 product diff, blocked plan/ledger state, and blocker evidence remain
uncommitted and unstaged for inspection. Phase 2 has not started.

### Validation evidence

- `uv run --directory inventory-lab python -m pytest tests/unit/test_policy_inputs.py tests/unit/test_rollout_forecast.py tests/unit/test_dynamic_ss_policy.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py -m "not gpu and not slow" -q -p no:cacheprovider`: exit 0; 84 passed, 6 deselected in 2.19s after repair cycle 1.
- `uv run --directory inventory-lab python -m ruff check src/sim/policy_inputs.py src/sim/state.py src/policies/dynamic_ss.py tests/unit/test_policy_inputs.py tests/unit/test_rollout_forecast.py tests/unit/test_dynamic_ss_policy.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py`: exit 0; all checks passed.
- `uv run --directory inventory-lab python scripts/run_mypy.py`: exit 0; no
  issues in 57 source files plus 1 additional checked source file.
- `git diff --check`: exit 0.
- Direct CUDA profiler tests: 2 skipped because CUDA is unavailable; no GPU
  result is claimed.

### Recovery attempted and remaining risk

Repair cycle 1 closed profiler attribution R001 without expanding product
scope. Repair cycle 2 reproduced and classified R002 but made no edits because
the minimum complete solution crosses two owning constructors. Until both
configured sources receive one-time finite/range validation and the full phase
is revalidated and freshly reviewed, trusted configured snapshots can contain
nonfinite values. No later phase may begin.

## 2026-08-24T20:59:22Z - Phase 1 - Remove configured-path CUDA synchronization

- Branch: `min-sim-changes`
- HEAD: `5f2acba1fe524f011d6f71d9abfe7c9b335ed93b`
- Phase base: `5f2acba1fe524f011d6f71d9abfe7c9b335ed93b`
- Classification: `REVIEW`

### Blocking condition

After the user authorized the exact two-file owning-boundary exception, repair
cycle 3 closed the configured-demand and configured-cost construction defect.
The mandatory fresh whole-phase review then found a new actionable DynamicSS
semantic regression. This was the third and final automatic repair cycle, so a
fourth repair was not launched.

Generic configured costs correctly allow zero because zero is valid for
charging and non-DynamicSS policies. DynamicSS has a stronger documented
contract: positive-demand active rows require strictly positive fixed order
cost `K`, holding cost `h`, and lost-sales penalty `p`. The configured-trusted
branch skips both repeated generic validation and these policy-specific guards
without establishing the stronger invariant once. The reviewer reproduced
configured zero holding and zero penalty cases that previously raised but now
returned all-zero actions; zero holding also produced nonfinite internal reorder
levels.

The exact decision required to resume is explicit authorization for a fourth
fresh repair cycle and direction to establish the DynamicSS-specific
`K`/`h`/`p` compatibility invariant once at a configured policy-composition
boundary. The repair must preserve globally valid zero-cost semantics, avoid
per-step validation/synchronization, and add no generalized validation or
caching framework. Without that authorization, Phase 1 and later phases remain
blocked.

### Implementation report

- Completion reported `COMPLETE` before review gating.
- Resolver-owned configured trust removes repeated numeric validation,
  synchronized clock extraction, and repeated DynamicSS state/input/output
  guards from the warmed path.
- External provider candidates remain fully validated and cannot spoof
  configured trust; direct snapshot replacement also loses trust.
- Snapshot origin is internal, identity-bound, subset/reset safe, and excluded
  from observations, persistence, and scientific metadata.
- Contract-compliant provider failures preserve the prior snapshot.
- Configured maintained-policy output parity is exact, and warmed profiler
  ranges cover resolver-only and resolver-plus-DynamicSS paths.
- The user-approved constructor exceptions now validate configured demand and
  cost tensors once before trusted publication.
- No caching layer, generalized validation framework, resolver-time check, or
  unrelated refactor was added.

### Review and repair history

The preceding `2026-08-24T20:45:15Z` Phase 1 blocker entry contains the complete
implementation report, review 1 R001 profiler-correlation finding, repair 1,
review 2 R002 configured-construction finding, and the initially blocked repair
2 scope audit. That history remains unchanged.

#### User-authorized resume

- Authorized exactly two owning-boundary exceptions:
  `inventory-lab/src/sim/demand.py` and
  `inventory-lab/src/sim/costs.py`.
- Required focused regressions and explicitly prohibited over-engineering.

#### Repair 3 - REPAIRED R002

- `DemandSampler` now checks its fully assembled demand mean and standard
  deviation tensors once for finite `float32`, nonnegative values, and zero
  standard deviation wherever mean is zero.
- `CostModule` now checks all five fully assembled configured cost tensors once
  for finite `float32` and nonnegative values, including graph-derived fixed
  and shipping costs.
- `inventory-lab/tests/unit/test_policy_inputs.py` adds focused construction
  regressions for NaN/infinite/negative demand, float32-overflowing configured
  costs, and nonfinite/negative graph-derived costs.
- Approved write-surface exceptions:
  `inventory-lab/src/sim/demand.py` and
  `inventory-lab/src/sim/costs.py` only.
- No other exception or new abstraction was introduced.

#### Mandatory review 3 - FINDINGS

- R003, MEDIUM, `inventory-lab/src/policies/dynamic_ss.py:128`:
  configured trust skips `_require_positive_when_active` and finite-output
  checks, although constructor validation proves only generic nonnegativity.
- Evidence: configured positive demand with zero holding cost produced
  nonfinite `q0`, `alpha`, `Q`, `s`, and `S`, then silently emitted finite
  all-zero actions. Zero lost-sales penalty likewise returned all-zero actions.
  Before Phase 1, both cases raised the documented positive-demand formula-cost
  error.
- Contract violated: simulator semantics and DynamicSS math/actions must remain
  unchanged; positive-demand active rows require positive `K`, `h`, and `p`.
- Impact: a schema-valid DynamicSS scenario can silently change from explicit
  configuration failure to incorrect replenishment behavior.
- Required root-cause direction: keep generic zero costs legal, but establish
  DynamicSS-specific compatibility once before actions at an existing
  configured composition boundary. Do not restore per-step generic validation
  or add generalized validation/caching.
- Required proof: configured-trusted positive-demand cases with zero active
  `K`, `h`, and `p` each fail before actions, while external-provider failures,
  maintained output parity, exact Phase 1 validation, and profiler coverage
  remain intact.

### Current files and full-diff summary

Tracked modifications from the immutable phase base are:

- `blockers.md` (coordinator-owned append-only exception)
- `docs/math_appendix.md`
- `inventory-lab/README.md`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/src/sim/costs.py` (user-approved owning exception)
- `inventory-lab/src/sim/demand.py` (user-approved owning exception)
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`
- `inventory-lab/tests/unit/test_policy_inputs.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `plans/inventory-lab-code-review-fixes.md`
- `plans/inventory-lab-code-review-fixes.run.json`

Before this new blocker section, the full diff contained 826 insertions and 44
deletions across 15 tracked files. There are no other untracked files. The
partial Phase 1 diff, blocked plan/ledger state, and blocker history remain
uncommitted and unstaged. Phase 2 has not started.

### Validation evidence

- Exact Phase 1 pytest command: exit 0; 90 passed, 6 deselected in 2.10s.
- Exact Phase 1 Ruff command: exit 0; all checks passed.
- Targeted approved-exception Ruff command for `demand.py`, `costs.py`, and
  `test_policy_inputs.py`: exit 0; all checks passed.
- Existing demand/cost unit suites: exit 0; 60 passed, 1 CUDA-dependent test
  skipped.
- Exact Phase 1 Mypy command: exit 0; no issues in 57 source files plus 1
  additional checked source file.
- `git diff --check`: exit 0.
- CUDA profiler tests: skipped honestly because CUDA is unavailable; no GPU
  result is claimed.
- Mandatory review 3 verdict: `FINDINGS`, R003 as documented above.

### Recovery attempted and remaining risk

Three repair cycles were completed or audited. They closed profiler attribution
and configured construction validation while preserving the no-over-engineering
constraint. The remaining risk is policy-specific: generic constructor trust
does not prove the stronger DynamicSS formula preconditions, so invalid
configured policy/scenario combinations can silently alter actions. Until a
user-authorized fourth repair establishes that invariant once and a fresh review
returns `CLEAR`, Phase 1 cannot be checkpointed and no later phase may begin.

## 2026-08-25T20:07:39Z — Phase 6 - Consolidate policy construction config

- Branch: `implement-plan-simulator-config-simplification`
- HEAD: `c0ff7283a611f889287906f8e5ad0042c703d7fe`
- Phase base: `c0ff7283a611f889287906f8e5ad0042c703d7fe`
- Classification: `REVIEW`
- Status: blocked after the maximum three repair cycles; partial Phase 6 work is uncommitted.

### Implementation report

The phase implementation completed the intended clean cutover: required strict
positive `ObservationConstructionConfig.time_scale_steps`; frozen authoritative
observation and action models; direct model propagation through envs, factories,
adapters, examples, YAML, and RunSpecs; removal of `ObservationConfig`,
`NonNegativityMethod`, loose action scalars, and policy-owned episode length;
`torch._assert_async` finite-action checks; and schema-4-only native MLP bundle
serialization with exact config and learned transform state. CUDA-only checks
remain deferred as allowed by the plan.

### Review and repair history

1. R001 MEDIUM: schema-4 bundles accepted transform state contradicting the
   observation model. Repair required or forbade normalization/clip state from
   the model, enforced exact symmetric clip bounds, validated constructed
   bundles, and added missing/extra/mismatch and numeric-equivalence tests.
2. R002 MEDIUM: the authoritative time scale coercively accepted booleans,
   floats, and strings. Repair used a strict positive integer field and added
   direct-model, YAML, RunSpec, and bundle rejection tests.
3. R003 MEDIUM: `transform_torchrl_training_env()` retained independent loose
   normalization and clip parameters. Repair removed those parameters and
   derived transforms solely from the environment's frozen observation model.
4. R004 MEDIUM: schema-4 graph loading retained missing-field synthesis and did
   not reconcile policy-input feature dimension. Repair enforced exact graph
   and feature fields, removed retailer-index fallback synthesis, validated
   feature dimension, and validated public context loading before allocation.
5. R005 MEDIUM: schema-4 validation accepted unknown top-level/model fields,
   action-dimension mismatch, and malformed graph encodings after coercion.
   Repair enforced exact schema fields and model dimensions plus raw graph
   dtype, domain, shape, length, and range checks before actor/environment
   allocation.
6. R006 MEDIUM, unresolved: `_validate_graph_contract()` still does not
   validate the five persisted mapping fields. An empty `node_id_to_idx`
   passes standalone bundle validation. List/tuple graph encodings are also
   converted to tensors before their declared length and index range are
   rejected. The final reviewer requires structural and semantic validation of
   every mapping (complete contiguous ranges, uniqueness, cardinality, inverse
   node-name agreement) and raw sequence length/range validation before tensor
   construction or copying.

### Changed files and scope

The full uncommitted diff contains 27 modified files with 1,098 insertions and
744 deletions. Product changes are confined to the Phase 6 policy config,
environment, adapter, MLP example/bundle, maintained config, RunSpec, tests, and
documentation surfaces, plus coordinator plan/ledger state.

Authorized write-surface exceptions:

- `inventory-lab/tests/unit/test_runtime_config.py` — direct authoritative
  policy-config migration and frozen/strict validation coverage.
- `agent/tests/test_run_spec.py` — maintained inline fresh-MLP RunSpec scale
  migration and strict managed validation coverage.

No files are staged. No partial Phase 6 commit was created.

### Validation evidence

- `uv run --directory inventory-lab python -m pytest tests/unit/test_actions.py tests/unit/test_observations.py tests/unit/test_vec_env.py tests/unit/test_env_factory.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py -q -p no:cacheprovider` — exit 0; 129 passed, 4 CUDA-only skipped, 4 existing TorchRL deprecation warnings.
- `uv run --package inventory-lab-assistant python -m pytest agent -q -k "reference_run_specs or run_spec" -p no:cacheprovider` — exit 0; 27 passed, 279 deselected.
- Exact Phase 6 Ruff command — exit 0; all checks passed.
- `uv run --directory inventory-lab python scripts/run_mypy.py` — exit 0; 58 package files and 1 example target passed.
- `git diff --check` — exit 0.
- Repair-focused schema-4 bundle tests — exit 0; 17 passed.

### Recovery attempted and required decision

Three fresh repair agents addressed R001 through R005, and every repair was
followed by the exact phase validation and a fresh whole-diff review. R006
remains after the third permitted repair cycle.

To resume, the user must explicitly authorize another Phase 6 repair cycle.
That repair should stay within `inventory-lab/examples/mlp/policy/bundle.py`
and `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`, validate all
mapping semantics, and prove malformed raw sequences fail before tensor
conversion. After repair, rerun every exact Phase 6 command and launch another
fresh whole-diff review before checkpointing.
