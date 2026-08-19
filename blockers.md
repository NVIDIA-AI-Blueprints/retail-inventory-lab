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
