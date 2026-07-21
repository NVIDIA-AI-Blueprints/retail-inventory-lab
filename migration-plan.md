# Minimum Simulator Forecast Migration

## Execution State

**Current Phase:** Phase 4 - Package the forecast-aware sS policy
**Status:** pending
**Next Phase:** Phase 5 - Expose paired forecast evaluation as a public API
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

This plan migrates only the installable `inventory-lab` functionality required
for an external agent to run static lead-time-bias experiments by supplying
configuration values. The external agent and its skills live in a different
repository, install `inventory-lab` as a Python package, own treatment loops and
reporting, and must never patch simulator code to change a forecast treatment.

The migration source is commit
`30eb39da795abf8e5cc6d3bf5bc44e8eef3b4b78` on
`codex/run-bias-experiment`. The fixed target base is commit
`ff22ada559bff09aa6d0461ad5b2ce0a04ab6e20`, which was `main` and
`origin/main` when this plan was prepared. Source commits are implementation
references only; do not merge or wholesale cherry-pick them.

## Migration Bootstrap

Perform this bootstrap before invoking `$implement-plan`. It is not an
implementation phase. Run it from the existing source worktree while
`min-sim-changes` does not already exist:

```bash
git worktree add -b min-sim-changes /Users/jcoupe/Documents/git/retail-inventory-lab-min-sim ff22ada559bff09aa6d0461ad5b2ce0a04ab6e20
cp /Users/jcoupe/Documents/git/retail-inventory-lab/migration-plan.md /Users/jcoupe/Documents/git/retail-inventory-lab-min-sim/migration-plan.md
cd /Users/jcoupe/Documents/git/retail-inventory-lab-min-sim
git branch --show-current
git rev-parse HEAD
```

The final two commands must report `min-sim-changes` and
`ff22ada559bff09aa6d0461ad5b2ce0a04ab6e20`. Invoke
`$implement-plan migration-plan.md` only from that target worktree. Its normal
preflight will track and commit the plan before product work begins.

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/math_appendix.md`
- `migration-plan.md`

## Global Constraints

- Work only on branch `min-sim-changes` descended from fixed base
  `ff22ada559bff09aa6d0461ad5b2ce0a04ab6e20`. Use
  `30eb39da795abf8e5cc6d3bf5bc44e8eef3b4b78` only through read-only
  inspection such as `git show` and `git diff`.
- Do not merge or wholesale cherry-pick the source branch. Port behavior in the
  bounded phases below so synthetic-forecast and unrelated refactor hunks
  cannot enter the target branch.
- Do not edit any path under `agent/`. Agent skills, skill manifests, prompts,
  orchestration logic, and assistant tests are owned by a different repository
  and are out of scope.
- The deliverable is an installable Python-library surface under
  `inventory-lab/src/`. Do not make an installed consumer depend on
  repository-local `examples/`, `configs/`, `runs/`, or uninstalled source
  files.
- Phase 0's `inventory-lab/scripts/run_mypy.py`, scoped mypy configuration, and
  `inventory-lab/AGENTS.md` command update are the sole developer-tooling
  exception. They enable later coding agents and are not runtime dependencies
  of the installed library.
- The external orchestrator owns treatment enumeration, treatment identifiers,
  raw artifact layout, statistical analysis, figures, PDFs, and narrative
  reporting. This repository returns structured Monte Carlo results and
  episode provenance only.
- `SimState.lead_time_forecast` is the sole policy-visible forecast value. It
  has shape `(B, E)`, uses the simulator device, contains finite positive
  `float32` lead-time values, and contains no model parameters, noise buffers,
  future actuals, or provider-private history.
- Define a public `LeadTimeForecaster` protocol with exactly one forecasting
  operation shaped as `forecast(state: SimState) -> Tensor`. The protocol must
  not accept an actual lead-time realization, random forecast noise, a future
  state, or a simulator transition callback.
- The rollout order is fixed: build the forecast from the state at time `t`,
  validate and assign `state.lead_time_forecast`, call the policy, sample the
  stochastic actual lead time and demand from their independent streams, then
  execute the transition. No code path may sample the actual lead time before
  the forecast-aware policy selects its action.
- A custom future ML forecaster may implement `LeadTimeForecaster` outside this
  repository and be passed to the low-level Monte Carlo API without changing
  simulator code. The simulator owns only protocol validation and the current
  forecast tensor.
- The only bundled provider is `StaticMeanLeadTimeForecaster`. Its config kind
  is the literal `static_mean`. `StaticMeanLeadTimeForecastConfig` has exactly
  two fields: `kind` and `bias_fractions`; `bias_fractions` contains exactly the
  keys `supplier_warehouse`, `warehouse_dc`, and `dc_retailer`, with finite
  values strictly greater than `-1.0`. Extra top-level fields, missing or extra
  echelon keys, Boolean values, and nonfinite values fail validation. The
  provider is constructed as
  `StaticMeanLeadTimeForecaster(config, lead_time_module)`, reads only the
  module's configured edge means, semantic echelon indices, and inclusive
  support, computes `mean * (1 + bias_fraction)`, applies `torch.round` before
  support clipping, and returns `float32` projected values. It never reads a
  realized lead time or a standard-Normal draw. The serialized config shape is:

  ```yaml
  kind: static_mean
  bias_fractions:
    supplier_warehouse: 0.0
    warehouse_dc: 0.0
    dc_retailer: 0.0
  ```
- Do not define or accept forecast configuration fields or modes named
  `actual`, `oracle`, `perfect`, `noisy`, `error_scale`, `bias_days`, or
  `forecast_noise`. Unknown forecast fields must fail Pydantic validation.
- The installed convenience API has the exact public signature
  `run_forecast_ss_evaluation(experiment: ExperimentConfig | str | Path,
  forecast_config: StaticMeanLeadTimeForecastConfig, *, store_trajectories:
  bool = False, retain_rollout_results: bool = True,
  include_node_sku_records: bool = True) -> MonteCarloResult`. It builds the
  packaged forecast-aware policy and static provider, forwards the three
  keyword options unchanged to Monte Carlo evaluation, and does not write
  files. A path identifies a consumer-owned experiment YAML and uses the
  existing `load_experiment` path-resolution contract.
- The existing low-level `run_monte_carlo_evaluation` signature gains one
  trailing optional keyword,
  `lead_time_forecaster: LeadTimeForecaster | None = None`. Supplying `None`
  preserves the main-branch rollout behavior and random draw schedule; all
  existing parameters and defaults remain unchanged.
- `ForecastSSPolicy` is public from `inventory_lab.policies`, is included in
  the built wheel, reads `state.lead_time_forecast` on every call, and
  recomputes forecast-dependent reorder and order-up-to thresholds at every
  time step. It may cache graph, demand, and cost terms that do not depend on
  the current forecast.
- Keep shipment feasibility, demand realization, actual lead-time realization,
  costs, and KPIs in `inventory-lab/src/sim/`. Policy code emits requests and
  must not duplicate simulator transition or constraint logic.
- The static-bias path uses exactly two named exogenous random streams:
  `demand` and `actual_lead_time`. For rollout-group seed `s` and stream name
  `r`, encode the UTF-8 payload
  `inventory-lab-lead-time-v1:{s}:{r}`, compute SHA-256, interpret the first
  eight digest bytes as an unsigned little-endian integer, and mask it with
  `(1 << 63) - 1`. The forecast-aware path reports randomness contract version
  `3` and scope `rollout_group`. Golden seeds for rollout-group seed `123` are
  `8737960286747311091` for `demand` and `3422607105998775249` for
  `actual_lead_time`. Reusing experiment seeds, batch size, and topology across
  treatments must reproduce identical demand and actual-lead-time draws. No
  forecast RNG stream or seed exists.
- Default configurations and ordinary policies remain backward compatible:
  edge/SKU/day lead-time sampling remains the default, evaluation without a
  warmup measures the full horizon, and rollout without a forecaster preserves
  the legacy random generator path.
- Keep hot-path work tensorized on the simulator device. Do not add per-step
  `.cpu()`, `.numpy()`, `.tolist()`, or `.item()` calls.
- Do not migrate generic forecast-demo runners, forecast matrices, synthetic
  actual-derived treatments, static-bias report generators, analysis modules,
  PNG/PDF dependencies, device-routing refactors, training changes, or broad
  simulator cleanup from the source branch.
- GPU, multi-rank execution, and performance benchmarking are not completion
  gates for this migration. New code must remain device-correct, but the exact
  validation contract is CPU-only.

## Baseline Validation Commands

Run from the repository root at the recorded pre-phase commit:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest --collect-only -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src tests examples
```

The legacy direct `python -m mypy src` command is intentionally excluded from
the pre-phase baseline because the repository's nonstandard package mapping
makes it fail before the Phase 0 harness exists. Phase 0 introduces and
validates the logical-package mypy runner, and Final Validation Commands require
that runner after all implementation phases.

## Phase 0 - Port the logical-package mypy harness

**Goal:** Every later implementation and review agent can type-check the
logical `inventory_lab` package and focused modules through one portable,
documented command despite the repository's nonstandard `src` package mapping.

**Status:** complete

**Depends on:** none

**Scope:**

- Port `inventory-lab/scripts/run_mypy.py` from the source reference so it
  creates a temporary `inventory_lab` package view, preserves an existing
  `MYPYPATH`, defaults to `--package inventory_lab`, and forwards explicit mypy
  arguments unchanged.
- Preserve the source runner's symlink-first behavior and cache-free copy
  fallback for environments where directory symlinks are unavailable.
- Port only the mypy-specific `inventory-lab/pyproject.toml` override changes:
  add missing-import overrides for `torchrl.*` and `tensordict`, and remove the
  obsolete `hypothesis.*` override. Do not port unrelated dependency changes.
- Update `inventory-lab/AGENTS.md` so later agents lint `scripts`, invoke
  `scripts/run_mypy.py`, and use that runner for focused mypy checks.
- Port only the four strict-mypy repair hunks from source commit
  `00c45c4ef7cb9a30c4cfbb72a24927949406941b` in training normalization, the
  vector environment, Monte Carlo evaluation, and the evaluation runner. These
  narrow repairs are authorized because the logical-package harness exposes 15
  pre-existing errors that otherwise prevent the required full-package check.

**Out of scope:**

- Product-code changes beyond the four exact `00c45c4` mypy repair hunks,
  simulator semantics, dependencies, the `analysis` extra, `reportlab`,
  formatter changes, and broad developer-tooling refactors.

**Required reads:**

- `inventory-lab/AGENTS.md`
- `inventory-lab/pyproject.toml`
- `inventory-lab/src/__init__.py`
- `inventory-lab/src/training/normalization.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/runner.py`

**Expected write surfaces:**

- `inventory-lab/AGENTS.md`
- `inventory-lab/pyproject.toml`
- `inventory-lab/scripts/run_mypy.py`
- `inventory-lab/src/training/normalization.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/runner.py`
- `migration-plan.md` phase bookkeeping

**Implementation order:**

1. Inspect the three mypy-specific source changes with `git show` and `git diff`
   against commits fixed in Global Constraints.
2. Port the runner without changing its subprocess, temporary-directory, or
   package-view semantics.
3. Apply only the mypy override changes to `pyproject.toml`.
4. Update the scoped agent commands so all later phases discover the runner.
5. Port only the four `00c45c4` strict-mypy repair hunks and preserve normal
   runtime behavior; do not take later or neighboring source changes.
6. Run the complete logical-package check and a focused forwarded-argument
   smoke check.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py --version
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_vec_env.py tests/regression/test_evaluation.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_ppo.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check scripts/run_mypy.py src/training/normalization.py src/envs/vec_env.py src/evaluation/monte_carlo.py src/evaluation/runner.py
```

**Acceptance checks:**

- [ ] The no-argument runner checks logical package `inventory_lab` and returns
  mypy's exit code without identifying product modules as `src.*`.
- [ ] Explicit arguments are forwarded unchanged, and `--version` exits
  successfully through the same runner.
- [ ] The package view uses a temporary symlink when allowed and a cache-free
  copied tree when symlink creation raises `OSError`.
- [ ] Existing `MYPYPATH` entries remain after the temporary package root, and
  temporary resources are removed on every exit path.
- [ ] `inventory-lab/AGENTS.md` names the runner as the canonical package mypy
  command and includes `scripts` in its ruff command.
- [ ] `pyproject.toml` contains only the scoped mypy override changes from this
  phase and no unrelated source-branch dependency changes.
- [ ] The four authorized product files contain only the corresponding
  `00c45c4` repair hunks, the focused regression suite passes, and the complete
  logical-package mypy check reports no errors.

**Review focus:**

- Check logical module identity, argument forwarding, environment preservation,
  portable fallback behavior, subprocess exit propagation, strict exclusion of
  unrelated `pyproject.toml` changes, and runtime compatibility of the four
  narrowly authorized upstream repair hunks.

## Phase 1 - Port edge-day actual lead-time sampling

**Goal:** The simulator can opt into one stochastic actual lead-time draw per
environment, edge, and day while preserving the main-branch edge/SKU/day
default and exposing configured edge moments needed by forecast providers.

**Status:** complete

**Depends on:** Phase 0 - Port the logical-package mypy harness

**Scope:**

- Add validated `clamp_max` and `sampling_scope` fields to lead-time config;
  `sampling_scope` accepts exactly `edge_sku_day` and `edge_day` and defaults to
  `edge_sku_day`.
- Make maximum pipeline support explicit from configured lead-time support so
  stochastic draws cannot exceed allocated pipeline depth.
- Resolve configured mean and standard deviation per edge and expose read-only
  edge mean, semantic echelon-index, and inclusive support values on
  `LeadTimeModule` without exposing or caching a future realization.
- Implement tensorized edge/day sampling as one `(B, E)` draw expanded across
  eligible SKUs; retain the existing `(B, E, K)` independent draw behavior for
  `edge_sku_day`.
- Validate nearest-integer projection, lower and upper clipping, output dtype,
  device, shared-SKU values in edge/day mode, and legacy default behavior.

**Out of scope:**

- Forecast state, forecast providers, policies, evaluation windows, treatment
  loops, and changes to demand sampling.

**Required reads:**

- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/graph/types.py`
- `inventory-lab/tests/unit/test_lead_time.py`

**Expected write surfaces:**

- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/tests/unit/test_lead_time.py`
- `inventory-lab/tests/unit/test_config.py`
- `migration-plan.md` phase bookkeeping

**Implementation order:**

1. Inspect the matching source implementation with `git show
   30eb39da795abf8e5cc6d3bf5bc44e8eef3b4b78:<path>` and isolate only actual
   lead-time support and edge/day sampling behavior.
2. Extend config validation while retaining the main-branch defaults.
3. Add edge moment/echelon resolution and explicit maximum support to
   `LeadTimeModule`.
4. Implement the alternate edge/day sampling shape and SKU expansion without
   changing fixed or default stochastic behavior.
5. Add focused config and sampler regressions, including a fixed-seed test.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_lead_time.py tests/unit/test_config.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src/config/lead_time.py src/sim/lead_time.py tests/unit/test_lead_time.py tests/unit/test_config.py
```

**Acceptance checks:**

- [ ] Omitting `sampling_scope` produces the main-branch edge/SKU/day sampling
  behavior under a fixed seed.
- [ ] Edge/day mode produces identical realized lead times across eligible SKUs
  on the same environment/edge/day and permits different edges and environments
  to differ.
- [ ] All stochastic samples are integral tensors within configured
  `[clamp_min, clamp_max]`, and pipeline depth covers `clamp_max`.
- [ ] Public edge means, semantic echelon indices, and inclusive support match
  hand-checked tiny graph expectations and contain no realized samples.

**Review focus:**

- Check random draw counts, tensor shapes, pipeline bucket safety, and backward
  compatibility of the default sampling path.

## Phase 2 - Add measured evaluation windows

**Goal:** Monte Carlo evaluation can warm up physical simulator state and then
measure an exact subsequent window without resetting inventory, pipeline, or
time.

**Status:** complete

**Depends on:** Phase 1 - Port edge-day actual lead-time sampling

**Scope:**

- Add optional nonnegative `warmup_steps` and positive
  `measurement_steps` evaluation fields with consistency validation against
  `simulator.episode_horizon`.
- Add `SimState.reset_metrics(mask=None)` that resets only KPI accumulators and
  preserves inventory, pipeline, time, done flags, step values, and forecast
  state.
- Track measured step count, average on-hand and pipeline units, requested and
  accepted quantities, positive requested and accepted action lines, and
  constraint-binding action lines needed for episode comparisons.
- Let transition accept an optional action-line metric mask so a policy can
  exclude structurally inactive dense action slots from ordering frequencies.
- Reset metrics exactly once after warmup and compute daily/average KPIs from
  the measured-step denominator rather than the full episode horizon.
- Preserve full-horizon measurement when warmup is omitted or zero.

**Out of scope:**

- Forecast construction, changes to inventory or cost semantics, statistical
  reports, and changes to the configured episode count.

**Required reads:**

- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/config/experiment.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_transition.py`

**Expected write surfaces:**

- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/config/experiment.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/kpi.py`
- `inventory-lab/tests/unit/test_config.py`
- `inventory-lab/tests/unit/test_sim_state.py`
- `inventory-lab/tests/unit/test_transition.py`
- `inventory-lab/tests/unit/test_kpi.py`
- `inventory-lab/tests/unit/test_warmup_metrics.py`
- `migration-plan.md` phase bookkeeping

**Implementation order:**

1. Port only the evaluation-window config contract and cross-config horizon
   validation from the source reference.
2. Add the minimal metric accumulators and masked metric-only reset lifecycle to
   `SimState`.
3. Accumulate ordering and inventory measures in transition without changing
   feasibility, costs, or physical state updates.
4. Insert the one-time warmup metric reset into rollout and update KPI
   denominators.
5. Cover zero-warmup compatibility, exact warmup/measurement boundaries,
   partial masked resets, and hand-computed KPIs.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_sim_state.py tests/unit/test_transition.py tests/unit/test_kpi.py tests/unit/test_warmup_metrics.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src/config/evaluation.py src/config/experiment.py src/sim/state.py src/sim/transition.py src/sim/rollout.py src/sim/kpi.py tests/unit/test_config.py tests/unit/test_sim_state.py tests/unit/test_transition.py tests/unit/test_kpi.py tests/unit/test_warmup_metrics.py
```

**Acceptance checks:**

- [ ] Invalid negative, zero-measurement, and horizon-mismatched windows fail
  config validation with explicit errors.
- [ ] Metric reset preserves physical state and time byte-for-byte while
  zeroing only selected rows' accumulators.
- [ ] A deterministic warmup-plus-measurement rollout matches hand-computed
  measured-window cost, service, inventory, and ordering metrics.
- [ ] Zero or omitted warmup reproduces legacy full-horizon KPI values.

**Review focus:**

- Check the off-by-one boundary around the final warmup transition, partial
  batch resets, KPI denominators, and accidental mutation of physical state.

## Phase 3 - Add the modular forecast state and provider

**Goal:** Each policy call can consume a validated current lead-time forecast
from `SimState`, produced through a provider interface that has no access to the
current actual lead-time realization.

**Status:** complete

**Depends on:** Phase 2 - Add measured evaluation windows

**Scope:**

- Add `SimState.lead_time_forecast` as an optional policy-visible `(B, E)`
  `float32` tensor and support it in state construction, batch subsetting, full
  reset, and metric-only reset preservation.
- Add a public `LeadTimeForecaster` protocol in the simulator package with
  `forecast(state) -> Tensor` and no actual/noise arguments.
- Add the strict Pydantic `StaticMeanLeadTimeForecastConfig` shape fixed in
  Global Constraints, including exact echelon-key and value validation.
- Implement `StaticMeanLeadTimeForecaster` from configured edge means,
  echelon indices, and lead-time support using the constructor fixed in Global
  Constraints. Apply fractional bias, `torch.round`, and clipping without
  consuming randomness or actual samples.
- Extend `run_rollout` with an optional forecaster. Immediately before each
  policy call, request, validate, and assign the forecast; only after policy
  action selection sample actual lead time and demand.
- Preserve the exact legacy rollout path when no forecaster is supplied.

**Out of scope:**

- Actual-derived, oracle, perfect, noisy, replay, learned, or stochastic
  bundled providers; forecast-error diagnostics; model training; and exposing
  forecasts through Gymnasium or TorchRL observations.

**Required reads:**

- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/sim/__init__.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/tests/unit/test_sim_state.py`

**Expected write surfaces:**

- `inventory-lab/src/config/lead_time_forecast.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/sim/forecast.py`
- `inventory-lab/src/sim/lead_time_forecast.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/__init__.py`
- `inventory-lab/tests/unit/test_lead_time_forecast.py`
- `inventory-lab/tests/unit/test_rollout_forecast.py`
- `inventory-lab/tests/unit/test_sim_state.py`
- `migration-plan.md` phase bookkeeping

**Implementation order:**

1. Define the protocol and strict static provider config without porting the
   source branch's `ForecastSourceMode`, `error_scale`, `bias_days`, result
   diagnostics, or `construct(actual_e, standard_normal_e)` API.
2. Add the forecast tensor lifecycle to `SimState` while preserving it across
   `reset_metrics`.
3. Implement the deterministic static provider using only configuration and
   distribution moments from Phase 1.
4. Add the optional rollout hook and enforce shape, device, dtype, positivity,
   and finiteness before assigning state.
5. Place actual lead-time and demand sampling after policy execution on the
   forecast-aware path; leave the no-forecaster random path unchanged.
6. Add spy-based ordering tests and negative provider-contract tests.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_lead_time_forecast.py tests/unit/test_rollout_forecast.py tests/unit/test_sim_state.py tests/unit/test_lead_time.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src/config/lead_time_forecast.py src/config/__init__.py src/sim/forecast.py src/sim/lead_time_forecast.py src/sim/state.py src/sim/rollout.py src/sim/__init__.py tests/unit/test_lead_time_forecast.py tests/unit/test_rollout_forecast.py tests/unit/test_sim_state.py
! rg -n "ForecastSourceMode|error_scale|bias_days|forecast_noise|standard_normal|construct\(actual|source.*actual|oracle|perfect|noisy" inventory-lab/src/config/lead_time_forecast.py inventory-lab/src/sim/forecast.py inventory-lab/src/sim/lead_time_forecast.py
```

**Acceptance checks:**

- [ ] The provider protocol exposes only the current `SimState` and returns a
  tensor; no actual realization or forecast-noise input exists.
- [ ] Static forecasts equal hand-computed biased means after round-then-clip
  projection for every semantic echelon.
- [ ] The documented baseline config validates, while missing or extra echelon
  keys, extra top-level fields, Boolean fractions, nonfinite fractions, and
  fractions less than or equal to `-1.0` fail validation.
- [ ] A rollout spy proves event order is forecast, state assignment, policy,
  actual lead-time sampling, demand sampling, transition.
- [ ] Wrong-shaped, wrong-device, wrong-dtype, nonfinite, or nonpositive
  provider outputs fail before policy execution.
- [ ] With no forecaster, a fixed-seed legacy rollout remains identical to the
  Phase 2 baseline.
- [ ] Prohibited forecast modes and fields are absent from the new public and
  internal APIs.

**Review focus:**

- Check the information boundary for future-data leakage, state lifecycle,
  provider validation, temporal ordering, and preservation of the legacy path.

## Phase 4 - Package the forecast-aware sS policy

**Goal:** The built `inventory-lab` distribution exposes a forecast-aware
`(s, S)` policy that recomputes forecast-dependent thresholds from state on
every call and has no dependency on repository examples.

**Status:** pending

**Depends on:** Phase 3 - Add the modular forecast state and provider

**Scope:**

- Create the installable `inventory_lab.policies` package and add it to the
  explicit setuptools package list.
- Port the forecast-aware dynamic safety-stock policy into
  `inventory_lab.policies.forecast_ss`, removing imports from
  `examples/ss/policy.py` and removing TS1-specific hard-coded action-count
  assertions.
- Resolve and cache only graph mappings, rolled-up demand moments, economic
  order quantities, service levels, and other forecast-independent terms.
- On every `__call__`, read `state.lead_time_forecast`, calculate reorder and
  order-up-to levels for that batch, compute inventory position, and emit dense
  nonnegative shipment requests for active primary action lines.
- Keep feasibility clipping and shipment realization in simulator transition.
- Export `ForecastSSPolicy` from `inventory_lab.policies` and verify its module
  is present in the wheel package manifest.

**Out of scope:**

- Moving or rewriting the existing example `(s, S)` policy, policy retuning,
  learned policy training, and changing action feasibility semantics.

**Required reads:**

- `inventory-lab/examples/ss/policy.py`
- `inventory-lab/src/graph/types.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/sim/demand.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/pyproject.toml`

**Expected write surfaces:**

- `inventory-lab/src/policies/__init__.py`
- `inventory-lab/src/policies/forecast_ss.py`
- `inventory-lab/pyproject.toml`
- `inventory-lab/tests/unit/test_forecast_ss_policy.py`
- `migration-plan.md` phase bookkeeping

**Implementation order:**

1. Inspect the source policy at
   `30eb39da795abf8e5cc6d3bf5bc44e8eef3b4b78:inventory-lab/examples/ss/forecast_policy.py`.
2. Port its graph-generic calculation into the installable policies package,
   supplying private helpers locally so runtime imports never reach
   `examples/`.
3. Remove TS1 identity/count guards while retaining shape, positivity, and
   topology validation.
4. Ensure forecast-dependent terms are calculated inside each policy call.
5. Add unit tests on tiny graphs for ordering thresholds, inventory position,
   inactive lines, batch variation, and successive forecast changes.
6. Add `inventory_lab.policies` to setuptools' explicit package list.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_forecast_ss_policy.py tests/unit/test_ss_policy.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src/policies tests/unit/test_forecast_ss_policy.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -c "from inventory_lab.policies import ForecastSSPolicy; assert ForecastSSPolicy.__module__ == 'inventory_lab.policies.forecast_ss'"
```

**Acceptance checks:**

- [ ] Changing only `state.lead_time_forecast` between two policy calls changes
  the computed thresholds according to the documented formula.
- [ ] Batch rows with different forecasts receive independently computed
  thresholds in one tensorized call.
- [ ] The policy emits zero on inactive lines and leaves over-request clipping
  to simulator feasibility.
- [ ] Importing `ForecastSSPolicy` never imports or reads `examples/`.
- [ ] The policy contains no TS1 graph-name or fixed action-count contract.

**Review focus:**

- Check mathematical parity with the source policy, per-time recomputation,
  graph generality, tensorization, and package independence from examples.

## Phase 5 - Expose paired forecast evaluation as a public API

**Goal:** A separately installed external agent can pass experiment and
static-forecast config values to `inventory-lab`, receive paired Monte Carlo
results from the forecast-aware policy, and vary treatments without simulator
changes.

**Status:** pending

**Depends on:** Phase 4 - Package the forecast-aware sS policy

**Scope:**

- Add stable named random-stream helpers using the fixed namespace and stream
  contract from Global Constraints.
- Extend `run_monte_carlo_evaluation` with the trailing public
  `lead_time_forecaster` keyword fixed in Global Constraints and forward it to
  rollout. When present, use named demand and actual-lead-time generators and
  record only those stream seeds in episode provenance.
- Add `run_forecast_ss_evaluation` under `inventory_lab.evaluation` with the
  exact signature fixed in Global Constraints. It resolves normal environment
  components, builds `ForecastSSPolicy` and `StaticMeanLeadTimeForecaster`,
  applies the policy's active-action metric mask, forwards the three result and
  trajectory options, and returns `MonteCarloResult` without filesystem writes.
- Export the convenience API, protocol, config, provider, and policy from their
  owning installed packages.
- Document a pip-installed consumer example that constructs multiple static
  configs, calls the API once per treatment, labels returned episode records in
  external orchestration, and pairs rows using episode/provenance columns.
- Add an integration regression with baseline and biased configs proving common
  demand/actual streams, different forecast tensors, policy responsiveness, and
  absence of a forecast-noise seed.
- Build the wheel and verify every new public module is packaged.

**Out of scope:**

- Treatment-matrix runners, CLIs, repository-owned experiment YAMLs, artifact
  writers, analysis/report generation, agent skills, distributed orchestration,
  and GPU validation.

**Required reads:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/__init__.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/forecast.py`
- `inventory-lab/src/sim/lead_time_forecast.py`
- `inventory-lab/src/policies/forecast_ss.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/README.md`
- `README.md`

**Expected write surfaces:**

- `inventory-lab/src/sim/randomness.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/__init__.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/forecast.py`
- `inventory-lab/src/evaluation/__init__.py`
- `inventory-lab/tests/unit/test_rollout_randomness.py`
- `inventory-lab/tests/unit/test_forecast_evaluation_api.py`
- `inventory-lab/tests/regression/test_static_forecast_evaluation.py`
- `inventory-lab/README.md`
- `README.md`
- `migration-plan.md` phase bookkeeping

**Implementation order:**

1. Port and narrow the source named-stream derivation to exactly `demand` and
   `actual_lead_time`; implement contract version `3`, the exact byte-level
   derivation, and both golden seeds from Global Constraints; do not create a
   forecast generator.
2. Thread the optional provider through Monte Carlo while retaining its legacy
   `None` path and episode planning behavior.
3. Record pairing provenance with `episode_id`, master and rollout-group seeds,
   randomness contract version/scope, rank/world size, batch row/cycle, rollout
   batch size, demand seed, and actual-lead-time seed. Do not record
   `forecast_noise_seed`.
4. Implement the no-write convenience API around existing environment
   component construction and the Phase 3/4 provider and policy.
5. Add a reduced CPU integration test that calls only installed-package
   namespaces with two config objects and compares exogenous trajectories and
   policy results.
6. Document the low-level custom-forecaster extension point and the high-level
   static-config path for external repositories.
7. Build the wheel and inspect its contents for the new modules.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_rollout_randomness.py tests/unit/test_forecast_evaluation_api.py tests/regression/test_static_forecast_evaluation.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src/sim/randomness.py src/sim/rollout.py src/evaluation/monte_carlo.py src/evaluation/forecast.py src/evaluation/__init__.py tests/unit/test_rollout_randomness.py tests/unit/test_forecast_evaluation_api.py tests/regression/test_static_forecast_evaluation.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -c "from inventory_lab.config.lead_time_forecast import StaticMeanLeadTimeForecastConfig; from inventory_lab.evaluation import run_forecast_ss_evaluation; from inventory_lab.policies import ForecastSSPolicy; from inventory_lab.sim import LeadTimeForecaster, StaticMeanLeadTimeForecaster; assert all((StaticMeanLeadTimeForecastConfig, run_forecast_ss_evaluation, ForecastSSPolicy, LeadTimeForecaster, StaticMeanLeadTimeForecaster))"
uv build --package inventory-lab
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -c "from pathlib import Path; import zipfile; wheels=list(Path('dist').glob('inventory_lab-*.whl')); assert len(wheels)==1, wheels; names=set(zipfile.ZipFile(wheels[0]).namelist()); required={'inventory_lab/policies/__init__.py','inventory_lab/policies/forecast_ss.py','inventory_lab/sim/forecast.py','inventory_lab/sim/lead_time_forecast.py','inventory_lab/evaluation/forecast.py'}; assert required <= names, sorted(required-names)"
```

**Acceptance checks:**

- [ ] Two evaluations with identical experiment seeds and different static
  forecast configs have identical episode IDs, demand streams, and actual
  lead-time streams.
- [ ] The same two evaluations expose different policy-visible forecasts and a
  controlled scenario demonstrates different forecast-driven thresholds or
  actions.
- [ ] Episode provenance contains demand and actual-lead-time stream seeds and
  reports randomness contract version `3` and scope `rollout_group`, and
  contains no forecast-noise stream or seed.
- [ ] Seed derivation for rollout-group seed `123` matches both golden values in
  Global Constraints exactly.
- [ ] The convenience API accepts config objects and consumer-owned YAML paths,
  forwards `store_trajectories`, `retain_rollout_results`, and
  `include_node_sku_records`, returns `MonteCarloResult`, and performs no
  filesystem writes.
- [ ] A custom object satisfying `LeadTimeForecaster` can be passed through the
  low-level Monte Carlo API without changes to simulator source.
- [ ] The built wheel contains the config, protocol, provider, policy, and
  evaluation modules and imports them without reaching `examples/` or
  repository config files.
- [ ] No file under `agent/` differs from the fixed target base.

**Review focus:**

- Check package usability from another repository, common-random-number
  integrity, preservation of legacy Monte Carlo behavior, absence of hidden
  writes, and the strict boundary between library execution and external agent
  orchestration.

## Final Validation Commands

Run from the repository root after all phases are complete:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src tests examples scripts
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -c "from inventory_lab.config.lead_time_forecast import StaticMeanLeadTimeForecastConfig; from inventory_lab.evaluation import run_forecast_ss_evaluation; from inventory_lab.policies import ForecastSSPolicy; from inventory_lab.sim import LeadTimeForecaster, StaticMeanLeadTimeForecaster; assert all((StaticMeanLeadTimeForecastConfig, run_forecast_ss_evaluation, ForecastSSPolicy, LeadTimeForecaster, StaticMeanLeadTimeForecaster))"
! rg -n "ForecastSourceMode|error_scale|bias_days|forecast_noise|standard_normal|construct\(actual|source.*actual|oracle|perfect|noisy" inventory-lab/src/config/lead_time_forecast.py inventory-lab/src/sim/forecast.py inventory-lab/src/sim/lead_time_forecast.py inventory-lab/src/evaluation/forecast.py inventory-lab/src/policies/forecast_ss.py
git diff --exit-code ff22ada559bff09aa6d0461ad5b2ce0a04ab6e20 -- agent
uv build --package inventory-lab
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -c "from pathlib import Path; import zipfile; wheels=list(Path('dist').glob('inventory_lab-*.whl')); assert len(wheels)==1, wheels; names=set(zipfile.ZipFile(wheels[0]).namelist()); required={'inventory_lab/policies/__init__.py','inventory_lab/policies/forecast_ss.py','inventory_lab/sim/forecast.py','inventory_lab/sim/lead_time_forecast.py','inventory_lab/evaluation/forecast.py'}; assert required <= names, sorted(required-names)"
```

There is no deferred GPU gate. CPU validation, wheel inspection, and a clear
repository-wide review define completion for this migration.
