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
