# Remove the Forecast SS Evaluation Convenience API

Remove the specialized `run_forecast_ss_evaluation` convenience entry point
from the live package, tests, and public documentation. Preserve forecast-aware
simulation and evaluation through the existing general contracts:
`ForecastSSPolicy`, `StaticMeanLeadTimeForecaster`, and
`run_monte_carlo_evaluation(..., lead_time_forecaster=...)`.

## Execution State

**Current Phase:** Phase 0 - Retire the convenience API and preserve core coverage
**Status:** pending
**Next Phase:** Phase 1 - Remove public references and close the repository contract
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `plans/remove-forecast-ss-evaluation.md`
- `inventory-lab/src/evaluation/__init__.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `README.md`
- `inventory-lab/README.md`

## Global Constraints

- This is an immediate public API removal. Do not add a deprecation alias,
  compatibility import, forwarding wrapper, module tombstone, or replacement
  convenience evaluator.
- Delete `inventory-lab/src/evaluation/forecast.py` and remove its package-root
  import and `__all__` entry.
- Preserve `run_monte_carlo_evaluation`, including its trailing
  `lead_time_forecaster` parameter and in-memory `MonteCarloResult` behavior.
- Preserve the policy-agnostic structural contract of
  `run_monte_carlo_evaluation`: any callable policy that maps `SimState` to the
  simulator-compatible dense action `Tensor` remains supported without a
  required policy base class or wrapper.
- Preserve forecast-aware rollout order on every simulation step: call the
  optional forecaster with the current state, validate and assign
  `state.lead_time_forecast`, and only then call the policy with that state.
- Preserve `ForecastSSPolicy`, `StaticMeanLeadTimeForecaster`,
  `StaticMeanLeadTimeForecastConfig`, forecast rollout tensors, named random
  streams, pairing provenance, and randomness contract version 3.
- Preserve `ForecastSSPolicy` behavior that reads the current
  `state.lead_time_forecast` on every invocation and recomputes both the reorder
  point `s` and order-up-to level `S` from that forecast; do not cache
  forecast-derived thresholds across calls or batch rows.
- Preserve `run_policy_evaluation`; changing or renaming the example/CLI
  workflow runner is outside this plan.
- Do not change simulator transition, cost, demand, lead-time, policy, KPI, or
  distributed-execution semantics.
- Retain meaningful low-level and end-to-end forecast evaluation coverage. Only
  wrapper-specific signature, forwarding, and path-loading assertions are
  removed.
- Remove the target symbol and module path from live source, tests, and public
  documentation. This plan and its future run ledger remain as the durable
  implementation record; Git history is not rewritten.
- Use only the listed write surfaces. Do not edit generated artifacts,
  experiment outputs, caches, `workspace/`, or dependency metadata.
- All completion gates are CPU-only. GPU validation is unnecessary because no
  tensor, simulator, policy, or device-routing behavior changes.

## Baseline Validation Commands

Run from the repository root before Phase 0:

```bash
uv run --directory inventory-lab python -m ruff check src/evaluation tests/unit/test_forecast_evaluation_api.py tests/regression/test_static_forecast_evaluation.py
uv run --directory inventory-lab python -m pytest tests/unit/test_forecast_ss_policy.py tests/unit/test_forecast_evaluation_api.py tests/regression/test_static_forecast_evaluation.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
```

## Phase 0 - Retire the convenience API and preserve core coverage

**Goal:** The package no longer defines or exports the specialized convenience
evaluator, while the general forecast-aware Monte Carlo contract and paired
treatment regression remain directly tested.

**Status:** pending

**Depends on:** none

**Scope:**

- Delete the convenience implementation module.
- Remove the package-root import and public export.
- Remove wrapper-only unit tests and migrate the remaining low-level contract
  tests to a name that reflects the retained Monte Carlo API.
- Rewrite the paired static-treatment regression to assemble the existing
  policy and forecaster explicitly and call `run_monte_carlo_evaluation`.

**Out of scope:**

- Removing or redesigning forecast policies, forecast configuration,
  forecasters, rollout forecast state, or random-stream provenance.
- Adding a new public component factory or evaluation wrapper.
- Modifying example-policy evaluation or checkpoint workflows.

**Required reads:**

- `inventory-lab/src/evaluation/forecast.py`
- `inventory-lab/src/evaluation/__init__.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/policies/forecast_ss.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/tests/unit/test_forecast_ss_policy.py`
- `inventory-lab/tests/unit/test_forecast_evaluation_api.py`
- `inventory-lab/tests/regression/test_static_forecast_evaluation.py`

**Expected write surfaces:**

- `inventory-lab/src/evaluation/forecast.py` (delete)
- `inventory-lab/src/evaluation/__init__.py`
- `inventory-lab/tests/unit/test_forecast_evaluation_api.py` (delete after migration)
- `inventory-lab/tests/unit/test_forecast_monte_carlo_api.py` (create from retained tests)
- `inventory-lab/tests/regression/test_static_forecast_evaluation.py`
- `plans/remove-forecast-ss-evaluation.md` phase bookkeeping

**Implementation order:**

1. Delete `inventory-lab/src/evaluation/forecast.py` completely.
2. Remove the deleted module import and target symbol from
   `inventory-lab/src/evaluation/__init__.py` and its `__all__` list.
3. Replace `test_forecast_evaluation_api.py` with
   `test_forecast_monte_carlo_api.py`: retain the assertion that
   `lead_time_forecaster` is the final optional Monte Carlo parameter and retain
   the custom protocol-provider rollout test; remove the convenience signature,
   forwarding, path-loading, monkeypatch, and helper-config coverage that only
   existed for the deleted wrapper.
4. Update `test_static_forecast_evaluation.py` to build one resolved component
   set with `_load_env_components`, construct `ForecastSSPolicy`, construct a
   `StaticMeanLeadTimeForecaster` for each bias treatment, and invoke
   `run_monte_carlo_evaluation` directly with the resolved experiment, graph,
   device, trajectories enabled, and the treatment forecaster. Do not create a
   new wrapper-shaped test helper.
5. Preserve the regression's assertions that treatments share demand and
   actual lead-time draws, forecasts and actions respond to bias, ordering
   frequency is consistent, no forecast-noise stream exists, and evaluation
   performs no filesystem writes.
6. Treat the existing `test_forecast_ss_policy.py` coverage as a retention
   gate, without editing that file: it must continue to verify the exact `s`
   and `S` formula, independent forecasts per batch row, and threshold
   recomputation after the forecast changes between successive policy calls.

**Validation commands:**

```bash
test ! -e inventory-lab/src/evaluation/forecast.py
! rg -n "run_forecast_ss_evaluation|inventory_lab\.evaluation\.forecast" inventory-lab/src inventory-lab/tests
uv run --directory inventory-lab python -m ruff check src/evaluation tests/unit/test_forecast_monte_carlo_api.py tests/regression/test_static_forecast_evaluation.py
uv run --directory inventory-lab python -m pytest tests/unit/test_forecast_ss_policy.py tests/unit/test_forecast_monte_carlo_api.py tests/regression/test_static_forecast_evaluation.py -q -p no:cacheprovider
```

**Acceptance checks:**

- [ ] `inventory-lab/src/evaluation/forecast.py` is absent.
- [ ] `inventory_lab.evaluation` neither imports nor lists the target symbol in
      `__all__`.
- [ ] Live source and tests contain no target-symbol or deleted-module-path
      references.
- [ ] The retained unit tests exercise the low-level forecaster signature and a
      custom provider reaching rollout.
- [ ] `ForecastSSPolicy` tests still prove the exact forecast-driven `s` and
      `S` formula, per-batch forecast handling, and recomputation after a
      forecast change between successive calls.
- [ ] The paired-treatment regression passes through the general Monte Carlo
      API and retains every pairing, responsiveness, provenance, trajectory,
      and no-write assertion.

**Review focus:**

- Confirm the removal does not accidentally delete forecast runtime capability
  or weaken common-random-number regression coverage. Check especially that the
  migrated regression passes the precompiled graph and resolved device so it
  retains the former wrapper's execution context. Confirm the Monte Carlo
  evaluator remains policy-agnostic, forecast assignment still precedes the
  policy call on every step, and `ForecastSSPolicy` still derives both
  thresholds from the current forecast on every invocation.

## Phase 1 - Remove public references and close the repository contract

**Goal:** Public documentation presents only the retained evaluation APIs, and
the live repository contains no stale import, usage example, or prose reference
to the removed convenience surface.

**Status:** pending

**Depends on:** Phase 0 - Retire the convenience API and preserve core coverage

**Scope:**

- Remove the convenience API from the root primary-entry-point list.
- Replace convenience-specific paired-treatment cookbook material with concise
  guidance for the retained low-level forecast-aware Monte Carlo contract.
- Audit all live Python and Markdown surfaces for stale references.

**Out of scope:**

- Adding a new full paired-treatment tutorial.
- Changing policy, simulator, environment, or evaluation behavior.
- Rewriting historical commits or removing this plan's durable record.

**Required reads:**

- `README.md`
- `inventory-lab/README.md`
- `inventory-lab/src/evaluation/__init__.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/policies/forecast_ss.py`
- `inventory-lab/src/sim/lead_time_forecast.py`

**Expected write surfaces:**

- `README.md`
- `inventory-lab/README.md`
- `plans/remove-forecast-ss-evaluation.md` phase bookkeeping

**Implementation order:**

1. Remove the target convenience entry from the root README's primary API list.
2. Replace the root README's convenience-function example and no-write claim
   with a short statement that callers assemble a compatible policy and
   `LeadTimeForecaster`, then pass the provider to
   `run_monte_carlo_evaluation`; do not introduce an equivalent wrapper in the
   documentation.
3. Apply the same documentation contract to `inventory-lab/README.md`, retaining
   only guidance that is true for the existing low-level API and forecast
   classes.
4. Audit `README.md`, `inventory-lab/`, `agent/`, and `docs/` for the target
   symbol and deleted module path. Remove every live-code or public-document
   occurrence found within the authorized surfaces; if an occurrence appears
   outside the listed write surfaces, stop and record a write-surface exception
   before editing it.

**Validation commands:**

```bash
! rg -n "run_forecast_ss_evaluation|inventory_lab\.evaluation\.forecast" README.md inventory-lab agent docs --glob '*.py' --glob '*.md'
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] The root README no longer advertises or demonstrates the removed API.
- [ ] The package README no longer advertises or demonstrates the removed API.
- [ ] Remaining forecast documentation points to the existing Monte Carlo
      forecaster injection contract without presenting a replacement wrapper.
- [ ] No live Python or Markdown file under the audited public surfaces contains
      the target symbol or deleted module path.
- [ ] Ruff, Mypy, and whitespace validation pass.

**Review focus:**

- Confirm documentation is accurate for the retained low-level API and does not
  smuggle the deleted convenience abstraction back as copy-pasted helper code.
  Confirm the search excludes only the durable plan/ledger record, not a live
  source, test, example, or public documentation directory.

## Final Validation Commands

Run from the repository root after both phases and their independent reviews
are complete:

```bash
test ! -e inventory-lab/src/evaluation/forecast.py
! rg -n "run_forecast_ss_evaluation|inventory_lab\.evaluation\.forecast" README.md inventory-lab agent docs --glob '*.py' --glob '*.md'
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest tests/unit/test_forecast_ss_policy.py tests/unit/test_forecast_monte_carlo_api.py tests/regression/test_static_forecast_evaluation.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
git diff --check
```
