# Modular Experiment KPIs Plan

## Goal

Replace Inventory Lab-specific result fields with a configurable experiment
metric system. The experiment service, manager tools, REST API, and Dashboard
should understand metric definitions and values without knowing what total cost,
fill rate, or any other domain KPI means.

This is a prerequisite for evolving Inventory Lab Assistant into a general
purpose reinforcement-learning assistant. Keep the current Inventory Lab
metrics as the initial configured profile.

## Current Coupling

- `Experiment.kpis` persists five Inventory Lab KPIs in a fixed nested model.
- `ExperimentService.finalize()` and its manager tool accept that typed model.
- Dashboard cards, leaderboard ranking, detail views, and cost-evolution chart
  read those fields directly.
- The API exposes experiment values but no metadata describing labels, units,
  formatting, validation bounds, or whether lower or higher is better.
- The manager prompt describes result recording in Inventory Lab terms.

## Metric Model

### Definitions

Add a configuration-owned metric catalog. Each definition should contain only
presentation, validation, and comparison metadata needed by every consumer:

- stable `key`
- human-readable `label` and optional `description`
- display `unit` or format, including percentage handling
- optional minimum and maximum values
- comparison direction: `minimize`, `maximize`, or `none`
- display order
- optional leaderboard priority, with one primary comparison metric

Keep metric values numeric for the first implementation. Do not turn the metric
system into a general artifact or arbitrary metadata store.

### Values

Replace the five fixed fields on `ExperimentKPIs` with:

```python
metrics: dict[str, float]
```

The experiment service must validate keys and values against its injected
catalog before persistence. Reject unknown keys, non-finite values, and values
outside configured bounds. Allow partial updates without erasing other metrics.

Evaluation context belongs to the policy lineage rather than being duplicated
on every experiment. Until a policy model owns that context, use the globally
configured metric catalog and keep the experiment representation compatible
with moving the catalog/profile reference to the policy later.

### Initial Inventory Lab Profile

Configure these first-class metrics:

| Key | Direction | Format |
| --- | --- | --- |
| `mean_total_cost` | minimize | number/currency-like |
| `mean_fill_rate_percentage` | maximize | percentage |
| `mean_service_level_percentage` | maximize | percentage |
| `total_cost_std` | minimize | number |
| `cvar_95_total_cost` | minimize | number/currency-like |

Use `mean_total_cost` as the primary leaderboard and evolution metric. Keep
cost decomposition, lost sales, inventory turns, working-capital proxy, and
node/SKU breakdowns in detailed evaluation artifacts.

## Implementation

### 1. Add metric configuration and domain models

- Add focused Pydantic models for metric definitions, direction, and format.
- Add the metric catalog to assistant/experiment configuration and populate the
  Inventory Lab defaults above.
- Validate unique keys, display order, leaderboard priority, and exactly one
  primary metric when metrics are configured.
- Pass the validated catalog into `ExperimentService.from_config()`; do not let
  API or Dashboard code create a second source of truth.

### 2. Make experiment persistence metric-neutral

- Replace the fixed `ExperimentKPIs` fields with the `metrics` mapping.
- Replace the fixed KPI model on `finalize()` with a metric mapping while
  preserving atomic report writing and terminal status updates.
- Publish the existing experiment-results-changed event after a successful
  update; keep event payloads metric-neutral.
- Preserve atomic model validation and registry writes.
- Replace the stored schema directly; this unreleased fixture does not require
  compatibility migration code.

### 3. Update the manager tool surface

- Replace the fixed `finalize_experiment` KPI model with a metric mapping.
- Include the configured metric catalog in experiment middleware guidance so
  the manager knows valid keys, bounds, and comparison direction.
- Return a clear tool error for unknown or invalid values.
- Keep experiment lifecycle and subagent dispatch behavior unchanged.

### 4. Expose metric definitions through the API

- Add a read-only endpoint for the metric catalog.
- Return experiment metric values as a mapping in list and detail responses.
- Keep status metadata separate from metric metadata.
- Document the API schema in OpenAPI through typed response models rather than
  handwritten descriptions.

### 5. Make the Dashboard data-driven

- Fetch metric definitions alongside experiment and status data.
- Render cards and details from configured display order and formatting.
- Build leaderboard columns and sorting from leaderboard priorities and metric
  directions; place missing values last.
- Generalize cost evolution into primary-metric evolution using the configured
  primary metric for the axis, tooltip, direction hint, and empty state.
- Rename internal view identifiers and user-facing labels so JavaScript does
  not contain cost-specific behavior. Preserve `/cost-evolution` temporarily as
  a compatibility route if existing links depend on it.
- Refresh metric definitions and values through the same SSE-triggered reload
  path used for experiment changes.

### 6. Test cross-layer behavior

- Model tests for catalogs, bounds, percentage formatting, uniqueness, and
  comparison direction.
- Service tests for partial updates, invalid metrics, and event publication.
- Middleware tests for the generic tool schema and generated metric guidance.
- API tests for metric definitions and mapped values.
- Dashboard tests or focused JavaScript checks for generic formatting,
  direction-aware sorting, missing values, and primary-metric plotting.
- An integration fixture using the five Inventory Lab metrics to prove the
  current product behavior survives the abstraction.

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
   - `ExperimentService.create()` assumes `src/<slug>`, `runs/<slug>`,
     `plans/<slug>.md`, and `src/<slug>/README.md`.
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

## Non-Goals

- Do not rename Inventory Lab Assistant or its Python package.
- Do not generalize or replace the bundled skills yet.
- Do not add a plugin framework or a generic evaluator integration.
- Do not move evaluation context onto experiments when the policy parent owns
  it.
- Do not change simulator, environment, policy, or training semantics.
- Do not store detailed evaluation artifacts in the metric map.

## Validation

Run from the repository root:

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest \
  tests/test_experiment_service.py \
  tests/test_experiment_middleware.py \
  tests/test_api_service.py -q
git diff --check
```

Run the full agent test suite after focused checks pass.

## Completion Checklist

- [ ] Experiment records contain no fixed Inventory Lab KPI fields.
- [ ] One configured catalog defines metric validation and presentation.
- [ ] Service finalization and the manager tool accept validated metric mappings.
- [ ] API exposes definitions and values independently.
- [ ] Dashboard cards, leaderboard, details, and evolution plot are metric-driven.
- [ ] The five Inventory Lab metrics remain the default profile.
- [ ] Focused and full agent validation passes.
- [ ] Inventory-specific follow-up work remains deferred and separately scoped.
