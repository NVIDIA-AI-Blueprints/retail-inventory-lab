# Modular Experiment KPIs Executable Plan

## Goal

Replace the assistant's fixed Inventory Lab result fields with one configured
numeric metric catalog consumed by the experiment service, manager tools, API,
and Dashboard. Preserve the five Inventory Lab metrics as defaults. This plan
changes assistant result recording and presentation, not simulator KPI semantics.

## Execution State

**Current Phase:** Phase 3 - Render metric-driven Dashboard views
**Status:** pending
**Next Phase:** Phase 4 - Verify cross-layer profiles and finish documentation
**Final Review:** pending
**Integration Target:** min-sim-changes
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

Preparation alone does not start implementation. The coordinator creates
`plans/modular-experiment-kpis.run.json` at execution time and owns all status,
ledger, review, and checkpoint bookkeeping. Execute phases sequentially with the
implementation, independent review, and repair gates required by implement-plan.
Do not push, open a PR, or merge as part of this plan.

## Required Reads For Every Phase

- `AGENTS.md`
- `agent/AGENTS.md`
- `plans/modular-experiment-kpis.md`
- `docs/inventory_lab_assistant_architecture.md`
- `docs/agent_experiment_process.md`
- `agent/src/experiments/models.py`
- `agent/src/experiments/service.py`

## Global Constraints

### Ownership and scope

- Keep configuration and metric validation in the assistant. Do not change
  `inventory-lab/`, RunSpec/claim/receipt schemas, evaluator output, training,
  policy, simulator, or environment semantics.
- Services remain the only runtime consumers of their registries. API and
  middleware obtain definitions through ExperimentService. Dashboard obtains
  definitions through the API; neither defines fallback Inventory Lab metrics.
- Use existing Pydantic, configuration, event, persistence, and static Dashboard
  patterns. Do not add a frontend framework, dependency, plugin system, generic
  evaluator, artifact store, profile migration, or product rename.
- Do not edit `workspace/`, local experiments, generated outputs, or unrelated
  dirty plans. Tests create isolated fixtures. Do not migrate or delete real
  experiment stores. The fixed KPI schema is intentionally replaced without a
  compatibility loader; document that existing stores require separate manual
  handling. Keep only the explicitly specified legacy Dashboard URL alias.
- Catalog/profile identity and evaluation context are not persisted on each
  experiment. A future policy model may own them. Configuration is fixed for
  the service lifetime; live configuration mutation is out of scope.

### Fixed metric definition and configuration contract

- Define a pure model module `agent/src/experiment_metrics.py` to avoid circular
  imports through the experiments package. It owns MetricDefinition,
  MetricCatalog, direction/format types, and a single Inventory Lab default
  factory. Config and service both use this module.
- Add `AssistantConfig.experiments` with an ExperimentConfig containing
  `metric_catalog`. Its JSON/YAML shape is `experiments.metric_catalog.metrics`,
  an ordered list of definitions. Omission uses the default factory; an explicit
  empty list disables metrics. Never treat an empty list as omitted.
- Each definition has `key`, `label`, optional `description`, optional `unit`,
  `format` (`number` or `percentage`), optional finite `minimum` and `maximum`,
  `direction` (`minimize`, `maximize`, `none`), nonnegative integer
  `display_order`, and optional positive integer `leaderboard_priority`.
  Reject extra fields. Keys match `^[a-z][a-z0-9_]*$`; labels and supplied
  descriptions/units are nonblank. Reject inverted bounds, duplicate keys,
  duplicate display orders, and duplicate non-null leaderboard priorities.
- A nonempty catalog has exactly one priority-1 primary metric; priority gaps
  are allowed. Direction `none` cannot have a leaderboard priority. An empty
  catalog has no primary metric. Display order and leaderboard priority are
  independent; smaller numbers appear first.
- Percentage values are percentage points: 98.7 renders as 98.7%, without
  multiplying by 100. Percentage definitions require bounds within [0, 100]
  and cannot specify a separate unit. Number values display at most two decimal
  places with locale grouping and an optional unit suffix; no implied currency
  symbol. Percentages also use at most two decimal places. Missing values render
  as an em dash and zero is a recorded value.
- The initial defaults below have minimum 0; percentage definitions have maximum
  100, others have no maximum. Units are absent. Labels are human-readable
  versions of the keys. Defaults remain in configuration only.

| Key | Direction | Format | Display order | Leaderboard priority |
| --- | --- | --- | --- | --- |
| mean_total_cost | minimize | number | 0 | 1 |
| mean_fill_rate_percentage | maximize | percentage | 1 | 2 |
| mean_service_level_percentage | maximize | percentage | 2 | 3 |
| total_cost_std | minimize | number | 3 | none |
| cvar_95_total_cost | minimize | number | 4 | none |

### Fixed values, lifecycle, and transport contract

- Replace Experiment.kpis and ExperimentKPIs with top-level
  `Experiment.metrics: dict[str, float]`, defaulting to an independent empty
  mapping. Remove the old model export, tool argument, and response field;
  there is no nested `metrics.metrics` wrapper or deprecated alias.
- Accept real JSON numbers, including integers normalized to floats. Reject
  booleans, numeric strings, null values, unknown keys, NaN, infinities, and
  out-of-bounds values. Bounds are inclusive. Service validates against its
  injected catalog before any report, registry, timestamp, or event mutation.
- `finalize(..., metrics: dict[str, float] | None = None, ...)` merges supplied
  keys over existing values; omitted/empty mappings preserve them. There is no
  deletion sentinel and no new standalone update tool or endpoint. Validate the
  entire merged mapping. Preserve terminal transition rules: finalization does
  not become repeatable after SUCCESS or FAIL.
- SUCCESS requires every configured metric in the merged mapping plus the
  existing claimed-run and registered-receipt checks. FAIL accepts partial or
  empty metrics and retains its existing optional claimed-run rules. Empty
  catalogs impose no metric requirement, but SUCCESS still requires its receipt.
- Preserve atomic report replacement and rollback when registry persistence
  fails. Build and validate a detached replacement record before persistence;
  failures leave observable record/report state and emitted events unchanged.
- After successful persistence, publish the existing results-changed and
  status-changed events with mapped values and existing lifecycle metadata.
  Do not introduce metric-specific event names or redesign SSE transport.
- Add `ExperimentService.list_metric_definitions()` returning typed definitions
  in display order without exposing mutable internal configuration. Bootstrap
  passes the validated ExperimentConfig into `from_config`. No-argument worker
  construction must resolve the same configured catalog, not silently default
  when the active configuration overrides it. Direct test construction may use
  the shared default factory or an explicit catalog.
- Add read-only `GET /api/experiment-metrics` returning a typed
  `list[MetricDefinition]`. List/detail experiment responses expose `metrics`.
  Status metadata remains at its existing endpoint. OpenAPI is generated from
  response models, including enums, optional fields, and numeric mappings.

### Fixed Dashboard behavior

- Cards, leaderboard cells, and details use every definition in display order.
  Ranking uses only prioritized metrics, ascending priority, and each metric's
  direction. Missing values always sort last, including when users reverse
  sorting. Ties fall through to the next priority, then experiment ID ascending.
  Direction-none columns are display-only; default ranking has no domain keys.
- Keep existing experiment status/filter behavior. Replace KPI-based eligibility
  with presence of at least one configured ranked value; records with no ranked
  values have no winner. No primary/empty catalog yields a clear unranked state.
- Rename the cost view, DOM/CSS identifiers, functions, and labels to metric
  evolution; canonical route is `/metric-evolution`. Preserve `/cost-evolution`
  as a served alias resolving to the same view because current navigation and
  API tests establish existing links. Only that alias may retain cost-specific
  routing text.
- Plot the configured primary metric by the existing lineage generation. Use
  its label, unit/format, direction hint, tooltip, accessible name, winner, and
  empty-state text. Minimize chooses the smallest value; maximize the largest.
  Exclude missing points and links whose endpoints lack values while preserving
  generation positions. Cover zero, a single point, and equal-value domains.
- Initial and SSE-triggered reloads fetch definitions, statuses, and experiments
  together before rendering consistent state. Catalog fetch failure follows the
  existing error path; never substitute fixed definitions. Escape configured
  labels, descriptions, units, and keys wherever interpolated into HTML.

## Baseline Validation Commands

Run from the assigned worktree root with the isolated uv environment and Node.js 18+
(for dependency-free JavaScript behavioral tests). Set `PLAN_RUN_DIR` to this
run’s reserved runtime directory and `UV_PROJECT_ENVIRONMENT` to its `venv`
subdirectory; install the declared development extra there before baseline.
All failures block execution;
no baseline failures are preapproved. Do not install new dependencies or waive
checks to conceal failures. No GPU or live external service is required.

```bash
node --version
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest -q
git diff --check
```

## Final Validation Commands

Run from the repository root. The full suite must collect the new Python tests;
The bounded Node path globs resolve to the agent source and test directories.
Node runs actual production JavaScript helpers with built-in node:test and no
browser, CDN, or new npm dependencies. These gates are the definition of done;
GPU/training/live-service validation is outside this assistant-only change.

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest -q
node --check agent/*/api/static/dashboard.js
node --test agent/*/dashboard_metrics.test.cjs
git diff --check
```

## Phase 0 - Remove the packaging cache prerequisite

**Goal:** Run the wheel-install regression without requiring a previously populated dependency cache.

**Status:** complete

**Depends on:** none

**Scope:**

- User-authorized prerequisite repair: remove `--offline` from the isolated wheel installation in the existing packaging regression.
- Explain that the test verifies built-wheel dependency direction and installed APIs, while allowing dependency resolution as its build steps already do.

**Out of scope:**

- No dependency pin changes, test skipping, wheel assertion removal, production source changes, or changes to another agent's worktree.

**Required reads:**

- `agent/tests/test_inventory_lab_dependency.py`
- `agent/pyproject.toml`

**Expected write surfaces:**

- `agent/tests/test_inventory_lab_dependency.py`
- `plans/modular-experiment-kpis.md`

**Implementation order:**

1. Remove the offline install restriction and add a concise explanation at the install boundary.
2. Preserve fresh-environment construction, both built wheel inputs, package metadata, and installed API assertions.
3. Run the exact validation commands below.

**Validation commands:**

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m pytest -k 'test_built_wheels_expose_versioned_one_way_dependency_and_installed_apis' -q
git diff --check
```

**Acceptance checks:**

- [ ] The install allows uncached declared dependencies to resolve from the configured index.
- [ ] The test still installs both newly built wheels into a fresh environment and verifies package metadata and installed APIs.
- [ ] The focused packaging regression and lint pass without removing assertions or substituting source imports.

**Review focus:**

- Preserve actual wheel installation and the one-way dependency/API contract; no cache warming requirement remains hidden in the test.

## Phase 1 - Configure the metric catalog

**Goal:** Validate and inject one catalog without changing the existing result schema.

**Status:** complete

**Depends on:** Phase 0 - Remove the packaging cache prerequisite

**Scope:**

- Add the metric models, defaults, and experiments configuration described above.
- Wire bootstrap and service construction; expose ordered definitions through the service.
- Document configuration shape, defaults, explicit empty catalogs, and validation rules.

**Out of scope:**

- Do not replace ExperimentKPIs, finalize arguments, API responses, or Dashboard rendering yet.

**Required reads:**

- `agent/src/config.py`
- `agent/src/core.py`
- `agent/src/experiments/__init__.py`
- `agent/tests/test_config.py`
- `agent/tests/test_core.py`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `docs/assistant_configuration.md`

**Expected write surfaces:**

- `agent/src/experiment_metrics.py`
- `agent/src/config.py`
- `agent/src/core.py`
- `agent/src/experiments/service.py`
- `agent/tests/test_metric_catalog.py`
- `agent/tests/test_config.py`
- `agent/tests/test_core.py`
- `agent/tests/test_experiment_service.py`
- `docs/assistant_configuration.md`
- `docs/config_schema.md`
- `plans/modular-experiment-kpis.md` (coordinator-owned phase bookkeeping)

**Implementation order:**

1. Implement pure definition/catalog validation and the shared default factory.
2. Add ExperimentConfig and wire explicit and no-argument service construction without import cycles.
3. Add focused model/bootstrap tests and configuration examples.

**Validation commands:**

Run from the repository root.

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest -k 'test_metric_catalog or test_config or test_core or test_experiment_service' -q
git diff --check
```

**Acceptance checks:**

- [ ] All five defaults, bounds, display ordering, priorities, and percentage-point semantics match the contract.
- [ ] Invalid catalogs fail at configuration loading; empty catalogs remain empty.
- [ ] A non-inventory custom catalog reaches bootstrap and no-argument from_config; mutating returned definitions cannot alter service validation.
- [ ] Existing KPI persistence/finalization tests still pass unchanged in behavior.

**Review focus:**

- Circular imports, global-config leakage into isolated tests, default factory isolation, and duplicated catalog sources.

## Phase 2 - Replace the result contract across backend consumers

**Goal:** Persist validated generic metric mappings and expose them through manager tools and the API.

**Status:** complete

**Depends on:** Phase 1 - Configure the metric catalog

**Scope:**

- Replace fixed model/export/service/tool fields atomically across Python consumers and their fixtures.
- Implement merged metric validation, configured SUCCESS completeness, rollback, and generic event payloads.
- Add the typed metric endpoint and dynamic middleware guidance for keys, bounds, format, direction, and completeness.
- Update lifecycle/schema documentation and the experiment-workflow skill only where it describes promoted results; retain its domain workflow.

**Out of scope:**

- Dashboard JavaScript/HTML still transitions in Phase 3; this intermediate checkpoint is not a releasable UI.
- No new metric update endpoint, receipt schema change, compatibility parser, or bundled domain-skill generalization.

**Required reads:**

- `agent/src/experiments/__init__.py`
- `agent/src/experiments/middleware.py`
- `agent/src/experiments/events.py`
- `agent/src/utilities/registry.py`
- `agent/src/api/service.py`
- `agent/src/assistant/prompts.py`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/tests/test_run_claim.py`
- `agent/tests/test_run_receipt.py`
- `agent/tests/test_api_service.py`

**Expected write surfaces:**

- `agent/src/experiments/models.py`
- `agent/src/experiments/__init__.py`
- `agent/src/experiments/service.py`
- `agent/src/experiments/middleware.py`
- `agent/src/api/service.py`
- `agent/src/assistant/prompts.py`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_middleware.py`
- `agent/tests/test_api_service.py`
- `agent/tests/test_run_claim.py`
- `agent/tests/test_run_receipt.py`
- `agent/tests/test_experiment_workflow_skill.py`
- `docs/agent_experiment_process.md`
- `docs/inventory_lab_assistant_architecture.md`
- `plans/modular-experiment-kpis.md` (coordinator-owned phase bookkeeping)

**Implementation order:**

1. Replace the result model and implement detached merge/validation before report persistence.
2. Update middleware schema/callers and publish configured guidance while preserving error conversion and lifecycle checks.
3. Add the catalog endpoint with typed response models and update all affected backend fixtures/assertions.
4. Document the breaking result schema and configured SUCCESS requirement; run the focused regression gates.

**Validation commands:**

Run from the repository root.

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest -k 'test_experiment_service or test_experiment_middleware or test_api_service or test_run_claim or test_run_receipt or test_experiment_workflow_skill' -q
git diff --check
```

**Acceptance checks:**

- [ ] Model, registry round-trip, tool, event, list, detail, and OpenAPI schemas expose metrics and no kpis/ExperimentKPIs contract.
- [ ] Tests cover unknown keys, boolean/string/null inputs, NaN/infinity, inclusive bounds, invalid merged state, partial/empty merges, and zero.
- [ ] SUCCESS requires the whole catalog and its verified receipt; FAIL permits partial results; empty-catalog SUCCESS still requires a receipt.
- [ ] Validation and injected registry-write failures preserve prior metrics, status, timestamp, report bytes, and event count.
- [ ] Custom catalog definitions and metric values pass through the actual service/tool/API; invalid tool calls return clear errors without writes.
- [ ] Run claim, receipt verification, and terminal-transition regressions pass.

**Review focus:**

- Pydantic coercion before service checks, shallow model copies, report rollback, premature event emission, and receipt-gate bypass.
- Breaking-schema call sites and OpenAPI accuracy; no direct API/manager registry access.

## Phase 3 - Render metric-driven Dashboard views

**Goal:** Render and compare arbitrary configured metrics throughout the Dashboard.

**Status:** pending

**Depends on:** Phase 2 - Replace the result contract across backend consumers

**Scope:**

- Implement the fixed Dashboard behavior above in cards, details, leaderboard, and primary-metric evolution.
- Extract reusable production formatting/comparison/plot-data helpers into a plain browser-loadable metrics.js exposing a CommonJS export for Node tests.
- Load helpers before dashboard.js; serve the new asset through existing API static routing.
- Add dependency-free behavioral JavaScript tests and update route/static-serving assertions and Dashboard documentation.

**Out of scope:**

- No branding change, browser framework, chart-library replacement, or artifact-view redesign.

**Required reads:**

- `agent/src/api/service.py`
- `agent/src/api/static/dashboard.js`
- `agent/src/api/static/index.html`
- `agent/tests/test_api_service.py`
- `agent/README.md`

**Expected write surfaces:**

- `agent/src/api/service.py`
- `agent/src/api/static/dashboard.js`
- `agent/src/api/static/index.html`
- `agent/src/api/static/metrics.js`
- `agent/tests/dashboard_metrics.test.cjs`
- `agent/tests/test_api_service.py`
- `agent/README.md`
- `docs/agent_experiment_process.md`
- `plans/modular-experiment-kpis.md` (coordinator-owned phase bookkeeping)

**Implementation order:**

1. Extract production helpers and implement tests for formatting, direction-aware ranking, and plot-data preparation.
2. Fetch definitions as part of initial/SSE reload and convert card/detail/leaderboard renderers.
3. Rename/generalize evolution view and route while retaining the legacy alias.
4. Verify production renderer integration, asset ordering, escaping, empty states, and route behavior.

**Validation commands:**

Run from the repository root.

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest -k 'test_api_service' -q
node --check agent/*/api/static/dashboard.js
node --test agent/*/dashboard_metrics.test.cjs
git diff --check
```

**Acceptance checks:**

- [ ] Production JavaScript has no fixed Inventory Lab KPI keys or cost-specific view behavior except the legacy URL alias.
- [ ] Behavior tests cover both directions, priority ties, deterministic ID fallback, missing-last in both sort directions, zero, nonranked definitions, and an empty catalog.
- [ ] 98.7 renders as 98.7%; number units and untrusted metadata are handled without HTML injection.
- [ ] Evolution uses a custom maximize primary metric and handles missing endpoints, single/equal-valued points, accessible labels, and empty state.
- [ ] Both evolution routes serve the same view; canonical navigation uses /metric-evolution; metrics.js is served and loaded first.
- [ ] Initial and SSE reload paths use the same definitions/statuses/values fetch path and preserve existing error reporting.

**Review focus:**

- Hardcoded rendering assumptions, missing-versus-zero logic, reversed missing ordering, HTML escaping, and chart-domain edge cases.
- Behavior tests invoke production helpers; static-string checks alone are insufficient.

## Phase 4 - Verify cross-layer profiles and finish documentation

**Goal:** Prove both the default Inventory Lab profile and a non-inventory profile work across the completed implementation.

**Status:** pending

**Depends on:** Phase 3 - Render metric-driven Dashboard views

**Scope:**

- Add cross-layer regression fixtures using isolated registries/workspaces and real service, middleware, and API boundaries.
- Exercise default, custom maximize-primary, and empty catalogs; keep receipt evidence requirements real in local fixtures.
- Reconcile affected documentation and audit remaining fixed KPI references, distinguishing simulator/skill domain content from assistant result contracts.

**Out of scope:**

- No broad new product work or cleanup of legitimate domain-specific evaluation fields.
- Do not edit production source in this phase to conceal integration defects; report owning-contract findings through the review/repair workflow.

**Required reads:**

- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_middleware.py`
- `agent/tests/test_api_service.py`
- `agent/tests/test_run_receipt.py`
- `agent/tests/dashboard_metrics.test.cjs`
- `docs/assistant_configuration.md`
- `docs/config_schema.md`
- `agent/README.md`

**Expected write surfaces:**

- `agent/tests/test_metric_integration.py`
- `agent/tests/dashboard_metrics.test.cjs`
- `docs/agent_experiment_process.md`
- `docs/assistant_configuration.md`
- `docs/config_schema.md`
- `docs/inventory_lab_assistant_architecture.md`
- `agent/README.md`
- `plans/modular-experiment-kpis.md` (coordinator-owned phase bookkeeping)

**Implementation order:**

1. Build isolated default/custom/empty-catalog fixtures using existing receipt/claim test patterns.
2. Verify finalization, persistence reload, API definitions/values, event payloads, and matching Dashboard helper inputs.
3. Audit documentation and all result-field consumers, run full final commands, and report any remaining owning-contract defects.

**Validation commands:**

Run from the repository root.

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest -k 'test_metric_integration' -q
node --check agent/*/api/static/dashboard.js
node --test agent/*/dashboard_metrics.test.cjs
uv run --directory agent python -m pytest -q
git diff --check
```

**Acceptance checks:**

- [ ] Default-profile fixture records and round-trips all five values with the configured bounds and cost-primary ordering.
- [ ] A catalog containing reward (maximize primary), latency (minimize secondary), and a display-only metric traverses tool/service/registry/API without Inventory Lab keys.
- [ ] Empty catalogs retain lifecycle/receipt enforcement and produce valid empty definitions and values.
- [ ] Integration fixtures feed serialized API definitions/values to production JavaScript tests rather than maintaining a second independently invented schema.
- [ ] Configuration, lifecycle, API, and Dashboard docs agree on fields, percentages, SUCCESS completeness, routes, and the intentional schema break.
- [ ] All final validation commands pass; deferred follow-up seams remain unimplemented.

**Review focus:**

- Cross-layer agreement, fixture realism, stale docs, catalog source consistency, and absence of simulator or local-workspace changes.

## Inventory Lab-Specific Follow-Up Seams

Identify these now, but do not abstract them as part of the KPI change:

1. **Bundled skills**
   - `inventory-policy-development` is explicitly tied to Inventory Lab policy
     contracts, baseline comparison, inventory KPIs, and portable bundles.
   - `sequential-decision-analytics` is a reusable research capability but its
     default routing is inventory-policy oriented.
   - Bundled skills are always loaded from the package. A general assistant
     will need configurable domain skill profiles rather than renaming these
     skills or weakening their useful domain instructions.

2. **Manager prompt**
   - `agent/src/assistant/prompts.py` names Inventory Lab, its simulator path,
     supply-chain policies, Monte Carlo evaluation, and tensorized rollout
     expectations.
   - Split general experiment-management instructions from a domain/runtime
     prompt supplied by the active assistant profile.

3. **Experiment artifact conventions**
   - `ExperimentService.create()` assumes `src/<slug>`, `plans/<slug>.md`, and private experiment workspaces
     containing `run.yaml`, `runs/`, and `reports/final-report.md`.
   - A general assistant will need a configurable artifact-layout strategy, but
     the experiment service should continue owning path creation and safety.

4. **Dashboard and API branding**
   - API title, page title, navigation, local-storage keys, cost route, and
     Inventory Lab/NVIDIA presentation are product-specific.
   - Separate product branding from generic experiment views without coupling
     branding configuration to metric semantics.

5. **Runtime identity and defaults**
   - Package/import names, CLI command and banner, ACP implementation identity,
     LangGraph graph name, `~/.inventory-lab-assistant`, and log/config defaults
     identify the current product.
   - Treat a future rename or multi-profile runtime as its own migration.

6. **Documentation and tests**
   - Architecture, workflow, configuration, ACP, and experiment-process docs
     assume Inventory Lab.
   - Many tests assert current names and defaults. Update them only alongside a
     deliberate product-profile abstraction.

The subagent service, event bus, registry, lifecycle statuses, API health and
readiness checks, and SSE transport are already largely domain-neutral. Keep
those boundaries generic.
