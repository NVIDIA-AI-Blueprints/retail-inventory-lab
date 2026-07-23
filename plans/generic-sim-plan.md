# Generic Agent-Orchestrated Simulator Experiment POC

## Execution State

**Current Phase:** Phase 0 - Migrate the reusable base experiment configs
**Status:** pending
**Next Phase:** Phase 1 - Persist generic episode pairing provenance
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Goal

Enable an external agent to run reproducible, matched Inventory Lab treatments
without adding a dedicated CLI or checked-in treatment matrix for each research
question. Migrate and neutralize the four requested TS1 base configs, add one
experiment-neutral agent-owned treatment worker for policy and lead-time
information variants, and prove the boundary with a small CPU demo.

This is a proof of concept. It establishes a usable contract and evidence path,
not a hardened production execution platform.

The four config sources are fixed at source commit
`30eb39da795abf8e5cc6d3bf5bc44e8eef3b4b78` from
`codex/run-bias-experiment`. Inspect that commit with `git show`; do not merge or
wholesale cherry-pick the source branch.

## CLI Explanation

The new CLI is the bundled agent-skill script:

```text
agent/src/skills/experiment-workflow/scripts/run_treatment.py
```

This POC command is repository-local: invoke it from a checkout containing both
the `agent/` and `inventory-lab/` workspace projects. Installed-skill path
discovery and standalone consumer packaging are deferred.

It is a stateless worker for exactly one treatment. The manager agent enumerates
treatments, chooses execution order, launches one worker process per treatment,
monitors them, retries failed treatments into new directories, validates paired
artifacts, and creates the cross-treatment report.

The worker accepts:

```text
--experiment PATH
--base-dir PATH                 optional
--driver FILE:CALLABLE
--treatment-id ID
--parameters-json JSON_OBJECT
--output-dir PATH               required for execution; forbidden with --validate-only
--validate-only
```

The driver is trusted local Python authored or selected by the agent. Its
factory receives resolved `ExperimentComponents` and the decoded parameter
object, then returns a policy, optional information provider, optional action
metric mask, and JSON metadata. The worker does not understand forecast
accuracy, bias, policy families, or sweep dimensions.

Worker contract version 1 supports matched runtime policy variants and
lead-time-information variants expressed through the existing forecast
protocol. It does not support arbitrary configuration-backed factor changes or
general simulator plugins.

The CLI deliberately omits device, seed, horizon, episode, and KPI overrides.
Those remain owned by the base experiment so matched treatments cannot silently
diverge. It also omits scheduling, concurrency, retries, aggregation, and report
generation; those remain agent workflow responsibilities.

## Required Reads For Every Phase

- `AGENTS.md`
- `agent/AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `README.md`
- `docs/inventory_lab_assistant_architecture.md`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `plans/generic-sim-plan.md`

## Global Constraints

- Work on `min-sim-changes`. Use source commit
  `30eb39da795abf8e5cc6d3bf5bc44e8eef3b4b78` only through read-only inspection.
- Do not merge or wholesale cherry-pick `codex/run-bias-experiment`.
- Keep simulator semantics in `inventory-lab/src/sim/`. Do not change
  transition order, actual stochastic processes, feasibility, costs, rewards,
  KPIs, or random-stream derivation.
- The four migrated configs describe a reusable base world and evaluation
  context. Preserve their numerical, stochastic, and runtime values, but
  neutralize experiment-specific names, notes, tags, comparison targets, and
  forecast-value language. They do not enumerate treatments or define forecast
  accuracy.
- Do not migrate `static_bias_matrix.yaml`, specialized forecast matrices,
  experiment-specific evaluators, static-bias analysis/report modules, or the
  old `run-bias-experiment` skill.
- The generic worker belongs to the agent skill under
  `agent/src/skills/experiment-workflow/scripts/`; do not add an Inventory Lab
  package CLI or a treatment-specific assistant command.
- Run one treatment per worker process. The worker never enumerates a sweep,
  launches another worker, or compares treatments.
- Use a trusted local `FILE:CALLABLE` driver. The POC does not sandbox,
  authenticate, sign, download, or remotely discover driver code.
- The driver factory receives resolved `ExperimentComponents` and an opaque JSON
  object. It returns a mapping with exactly `policy`,
  `lead_time_forecaster`, `action_metric_mask`, and `metadata`.
- Limit worker contract version 1 to runtime policy variants and
  lead-time-information variants. Arbitrary configuration-backed factors,
  simulator component replacement, and general plugin extension points require
  a separate contract and plan.
- The worker passes the driver-produced policy, provider, and action mask to
  `run_monte_carlo_evaluation` without reimplementing simulator behavior.
- The worker does not accept device, seed, horizon, warmup, measurement,
  episode-count, topology, cost, or KPI overrides. The experiment config remains
  authoritative.
- Require `--output-dir` to name an absent path during execution and reject it
  with `--validate-only`. Validate-only performs no worker-owned filesystem
  writes. The driver is trusted local code and remains responsible for avoiding
  import-time or factory side effects. The POC never overwrites, resumes, or
  cleans a partial run.
- Persist one `ExperimentManifest` per treatment with
  `worker_contract_version: 1`, treatment ID, absolute driver reference,
  decoded parameters, and driver metadata in `extra`.
- Use Inventory Lab's existing `save_results` layout. Do not add a second
  serializer, combined treatment table, figure generator, or PDF report.
- Persist the evaluator-owned `rollout_seed` in every episode record and in the
  stable empty `episodes.parquet` schema. This is generic evaluation provenance,
  not a treatment-specific simulator feature.
- The agent owns treatment enumeration, output-root selection, bounded
  monitoring, retries, pairing checks, analysis, narrative reporting, and
  experiment-service lifecycle updates.
- Matched treatments must preserve experiment config, topology, device class,
  seeds, episode assignment, horizon, measured window, costs, actual stochastic
  processes, and KPI definitions.
- When a treatment supplies a lead-time forecaster, pairing validation requires
  identical named demand and actual-lead-time stream provenance. Policy-only
  treatments without a forecaster instead require identical config snapshots,
  episode IDs, master and rollout seeds, device class, horizon, and measured
  window; they must not claim unavailable named-stream evidence.
- The POC driver and worker must not expose a current or future realized
  stochastic value to the policy. Oracle treatments are outside worker contract
  version 1 and require a separate plan and contract.
- Worker success output is one newline-terminated JSON object on stdout using
  the exact version-1 schemas in `worker-contract.md`. Diagnostics and failures
  go to stderr with a nonzero exit code and no success object on stdout.
- CPU validation is the definition of done. GPU, multi-rank, Slurm, performance,
  scheduler durability, production security, remote artifacts, automatic
  retries, and compatibility migrations are deferred.
- Do not stage, commit, push, open a pull request, merge, rebase, or modify
  unrelated user work outside the normal `$implement-plan` checkpoint workflow.

## Baseline Validation Commands

Run from the repository root at the recorded pre-phase commit:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_forecast_monte_carlo_api.py tests/regression/test_installed_agent_orchestration.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src tests
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m pytest -q -k "test_cli or test_experiment_service"
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m ruff check src tests
```

## Phase 0 - Migrate the reusable base experiment configs

**Goal:** The requested TS1 experiment, actual lead-time, evaluation, and
simulator configs load and assemble on `min-sim-changes` without carrying a
treatment matrix or specialized runner.

**Status:** pending

**Depends on:** none

**Scope:**

- Inspect
  `inventory-lab/configs/experiments/ts1_static_lead_time_bias_experiment.yaml`
  at the fixed source commit, then port it as
  `inventory-lab/configs/experiments/ts1_lead_time_evaluation_base.yaml`.
  Preserve its reusable component references and evaluation context, but replace
  the experiment name, description, and tags with treatment-neutral TS1
  lead-time evaluation metadata. Do not retain static-forecast, bias-range, or
  treatment-matrix language.
- Port
  `inventory-lab/configs/evaluation/monte_carlo_lead_time.yaml`. Preserve 1,000
  episodes, seeds `[0, 1, 2, 3, 4]`, 365 warmup steps, 730 measurement steps,
  undiscounted evaluation, metrics, and aggregation. Replace the source name,
  notes, and `compare_against` value with treatment-neutral TS1 evaluation
  metadata; omit the unused experiment-specific comparison target.
- Port
  `inventory-lab/configs/lead_times/actual_lead_time_distribution.yaml` and add
  the target schema fields `family: normal`,
  `bucket_semantics: discrete_arrival_buckets`, `on_device_sampling: true`, and
  `seed_strategy: per_env_stream`. Preserve edge-day sampling, support
  `[1, 95]`, configured means/standard deviations, and edge overrides. Replace
  the source name and notes with treatment-neutral TS1 actual-process metadata.
- Port
  `inventory-lab/configs/simulator/gpu_batched_ts1_multigpu_my_run1_repro_lead_time.yaml`
  as `inventory-lab/configs/simulator/ts1_lead_time_evaluation.yaml`
  and add `dtype: float32`, `reset_mode: masked_batched_reset`,
  `on_device_metrics: true`, `profile_step_timing: true`, and
  `strict_determinism: false`. Preserve 16,384 environments and the 1,095-step
  horizon. Replace the source name and notes with treatment-neutral TS1
  evaluation metadata.
- Add a focused config test that loads the top-level experiment, checks the
  evaluation window, resolves the configured device, compiles TS1, and
  constructs all experiment components without running episodes.

**Out of scope:**

- Treatment enumeration, forecast-provider construction, simulation execution,
  matrix configs, report generation, and changes to config schemas.

**Required reads:**

- `inventory-lab/src/config/experiment.py`
- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/configs/demand/normal_iid_ts1.yaml`
- `inventory-lab/configs/policies/ss_policy_ts1.yaml`
- `inventory-lab/tests/unit/test_config.py`

**Expected write surfaces:**

- `inventory-lab/configs/experiments/ts1_lead_time_evaluation_base.yaml`
- `inventory-lab/configs/evaluation/monte_carlo_lead_time.yaml`
- `inventory-lab/configs/lead_times/actual_lead_time_distribution.yaml`
- `inventory-lab/configs/simulator/ts1_lead_time_evaluation.yaml`
- `inventory-lab/tests/unit/test_config.py`
- `plans/generic-sim-plan.md` phase bookkeeping

**Implementation order:**

1. Inspect each source file with `git show
   30eb39da795abf8e5cc6d3bf5bc44e8eef3b4b78:<path>`.
2. Add the treatment-neutral experiment YAML with the source component
   references updated to the neutral target paths.
3. Add the evaluation YAML with preserved runtime values and neutral metadata.
4. Add the actual lead-time YAML with the four explicit target-schema fields and
   neutral metadata.
5. Add the simulator YAML at its neutral target path with the five explicit
   target-schema fields and neutral metadata.
6. Add `test_agent_orchestrated_ts1_lead_time_base_config` to
   `inventory-lab/tests/unit/test_config.py`.
7. Load and assemble the experiment on the configured CPU device without
   allocating rollout state or executing episodes.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_config.py -q -k agent_orchestrated_ts1_lead_time_base_config -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check tests/unit/test_config.py
git diff --check -- inventory-lab/configs inventory-lab/tests/unit/test_config.py plans/generic-sim-plan.md
```

**Acceptance checks:**

- [ ] All four requested configs exist at the target paths and no forecast
      treatment matrix is added.
- [ ] The top-level experiment filename and metadata describe a reusable TS1
      lead-time evaluation base and contain no static-bias treatment semantics.
- [ ] The evaluation, lead-time, and simulator config names and notes contain no
      forecast-value, bias-range, baseline-comparison, multi-GPU reproduction, or
      treatment-specific language.
- [ ] `load_experiment` accepts the top-level config with no in-memory schema
      patches.
- [ ] Warmup plus measurement equals the simulator horizon:
      `365 + 730 = 1095`.
- [ ] The lead-time module resolves edge-day stochastic actuals, support
      `[1, 95]`, 25 TS1 edges, and 40 SKUs.
- [ ] The simulator resolves its device exclusively through the referenced
      compute config.
- [ ] Component assembly succeeds without running the 1,000-episode evaluation.

**Review focus:**

- Verify numerical/runtime source-value preservation, neutral metadata across
  every migrated config, explicit target-schema compatibility, config-path
  resolution, and no accidental rollout allocation in the test.

## Phase 1 - Persist generic episode pairing provenance

**Goal:** Every saved episode record exposes the evaluator-owned rollout seed
needed to verify matched policy-only treatments without changing simulator
randomness or treatment semantics.

**Status:** pending

**Depends on:** Phase 0 - Migrate the reusable base experiment configs

**Scope:**

- Add `rollout_seed` to every Monte Carlo episode record from the existing
  `EpisodeSpec`; do not derive a second seed or alter episode assignment.
- Preserve `episode_id`, `seed`, and `master_seed` compatibility and leave named
  demand and actual-lead-time fields conditional on an active forecaster.
- Add `rollout_seed` to the stable empty `episodes.parquet` schema.
- Add focused tests proving policy-only records persist the exact episode-plan
  rollout seeds and forecaster-aware records retain their existing named-stream
  evidence.

**Out of scope:**

- Random-stream derivation changes, new named streams, treatment logic, worker
  implementation, artifact-format versioning, and simulator transition changes.

**Required reads:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py`

**Expected write surfaces:**

- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py`
- `plans/generic-sim-plan.md` phase bookkeeping

**Implementation order:**

1. Thread each `EpisodeSpec.rollout_seed` into its flat episode record without
   changing the episode plan or rollout invocation.
2. Add `rollout_seed` to the documented record contract and empty Parquet
   schema.
3. Extend policy-only evaluation coverage to compare persisted rollout seeds
   with the deterministic episode plan.
4. Confirm forecaster-aware pairing fields remain unchanged apart from the new
   generic rollout seed.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/regression/test_evaluation.py tests/regression/test_forecast_monte_carlo_pairing.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src/evaluation/monte_carlo.py src/evaluation/reporting.py tests/regression/test_evaluation.py tests/regression/test_forecast_monte_carlo_pairing.py
git diff --check -- inventory-lab/src/evaluation inventory-lab/tests/regression plans/generic-sim-plan.md
```

**Acceptance checks:**

- [ ] Every nonempty episode record contains the exact `rollout_seed` assigned
      by its `EpisodeSpec`.
- [ ] An empty saved `episodes.parquet` contains a `rollout_seed` column.
- [ ] Policy-only records contain episode, master-seed, and rollout-seed evidence
      without claiming named-stream provenance.
- [ ] Forecaster-aware records retain identical named demand and
      actual-lead-time provenance under matched treatments.
- [ ] Random-stream derivation and simulator behavior are unchanged.

**Review focus:**

- Verify the seed is persisted from the existing episode plan rather than
  re-derived, record compatibility is preserved, and no simulator or treatment
  semantics enter the evaluation layer.

## Phase 2 - Add the generic single-treatment worker

**Goal:** A trusted agent-authored driver can execute or validate one runtime
policy or lead-time-information treatment through one experiment-neutral
skill-owned CLI without treatment-specific code in the worker.

**Status:** pending

**Depends on:** Phase 1 - Persist generic episode pairing provenance

**Scope:**

- Add
  `agent/src/skills/experiment-workflow/scripts/run_treatment.py` using standard
  library argument parsing and importlib file loading.
- Implement the exact CLI and driver-factory contracts in
  `agent/src/skills/experiment-workflow/references/worker-contract.md`.
- Resolve `--experiment` through `load_experiment`; pass `--base-dir` only when
  supplied; build one `ExperimentComponents` object.
- Parse `--parameters-json` as a JSON object. Reject arrays, scalars, duplicate
  JSON keys, non-JSON values, empty treatment IDs, malformed `FILE:CALLABLE`
  references, missing files, and non-callable factories.
- Call the driver factory exactly once and require the exact result keys
  `policy`, `lead_time_forecaster`, `action_metric_mask`, and `metadata`.
  Reject missing or extra result keys, a non-callable policy, a non-callable
  forecaster protocol, an invalid action mask, and non-finite or otherwise
  non-JSON metadata.
- In `--validate-only` mode, resolve the complete treatment, print one
  deterministic version-1 validation object defined in `worker-contract.md`,
  and perform no worker-owned writes or simulation. Reject `--output-dir` in
  this mode.
- In execution mode, require an absent output root, build the manifest
  immediately before evaluation, call `run_monte_carlo_evaluation` with the
  resolved graph/device and driver values, finalize the manifest after
  evaluation, call `save_results`, and print one JSON completion object
  containing the absolute run directory using the exact version-1 completion
  schema in `worker-contract.md`.
- Record `worker_contract_version: 1`, treatment ID, absolute
  `FILE:CALLABLE`, decoded parameters, driver metadata, and worker-controlled
  booleans identifying whether a forecaster and action metric mask were active
  in manifest `extra`.
- Emit success JSON only on stdout as one compact, sorted,
  newline-terminated object. Send diagnostics to stderr; failures exit nonzero
  without printing a success object.
- Add unit coverage for argument validation, driver loading, exact result keys,
  JSON metadata, validate-only no-write behavior, output collision rejection,
  and forwarding into the Inventory Lab evaluator.

**Out of scope:**

- Sweep enumeration, subprocess management, concurrency, retries, report
  generation, assistant service mutation, untrusted-code isolation, remote
  drivers, package entry points, and treatment-specific factory code.

**Required reads:**

- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/src/sim/forecast.py`
- `inventory-lab/tests/regression/test_installed_agent_orchestration.py`

**Expected write surfaces:**

- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/tests/test_experiment_treatment_worker.py`
- `plans/generic-sim-plan.md` phase bookkeeping

**Implementation order:**

1. Implement pure helpers for JSON parsing, `FILE:CALLABLE` resolution, exact
   driver-result validation, structural runtime-object validation, and canonical
   JSON output.
2. Load the experiment and components once, then invoke the driver once.
3. Implement validate-only behavior before adding execution.
4. Build the treatment manifest, then wire the returned runtime objects directly
   into Monte Carlo evaluation.
5. Finalize the treatment manifest after evaluation, save through
   `save_results`, and print the resolved run directory.
6. Add focused agent-owned tests using temporary trusted driver files and mocked
   evaluator boundaries; do not execute a full treatment in this phase.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m pytest -q -k experiment_treatment_worker -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m ruff check src tests
git diff --check
```

**Acceptance checks:**

- [ ] `--help` documents only the fixed generic POC arguments.
- [ ] A valid local driver is loaded and called exactly once with resolved
      components and the unchanged decoded parameter object.
- [ ] Invalid JSON, driver references, result mappings, metadata, treatment
      IDs, and output collisions fail before simulation.
- [ ] `--validate-only` performs no worker-owned filesystem writes and does not
      call Monte Carlo evaluation; the trusted-driver side-effect limitation is
      documented.
- [ ] Validate-only rejects an output directory, a non-callable policy or
      forecaster, and an action mask with the wrong type, dtype, shape, or
      device.
- [ ] Execution forwards policy, provider, and action mask unchanged to
      `run_monte_carlo_evaluation`.
- [ ] The manifest records the complete resolved treatment contract and
      `worker_contract_version: 1`, including worker-controlled runtime-presence
      flags.
- [ ] Validation and completion stdout match the exact version-1 JSON schemas;
      error paths produce no success object.
- [ ] The worker contains no treatment names, factor names, forecast formulas,
      policy registry, or sweep enumeration.

**Review focus:**

- Check arbitrary-code boundary clarity, exact mapping validation, no-write
  validation, output collision safety, config authority, unchanged runtime
  object forwarding, and absence of hidden experiment semantics.

## Phase 3 - Prove and document the POC workflow

**Goal:** One forecaster-aware pair and one policy-only pair of tiny matched
treatments execute through the generic worker on CPU, produce attributable
artifacts, and demonstrate both supported pairing-evidence paths without a
dedicated CLI or repository treatment matrix.

**Status:** pending

**Depends on:** Phase 2 - Add the generic single-treatment worker

**Scope:**

- Add a regression test that creates a temporary one-step CPU experiment and a
  temporary driver exposing one numeric provider-scale parameter. The driver
  multiplies resolved edge means by the parameter, applies `torch.round`, clips
  to the lead-time module's inclusive support, broadcasts the result to
  `(batch, edge)`, constructs `ForecastSSPolicy`, and returns the policy's
  active action mask.
- Execute two treatments through separate worker subprocesses with identical
  base config, seeds, topology, and evaluation window. Use treatment IDs
  `baseline` and `candidate`, with provider scales `1.0` and `1.1`.
- Verify the two provider scales resolve to distinct forecast tensors and
  produce different `total_requested_quantity` values in `episodes.parquet`.
  This is a POC wiring assertion that the declared treatment factor reaches
  policy behavior; it is not a requirement that either treatment improve a
  business KPI.
- Verify each output root contains one simulator run with `summary.json`,
  `episodes.parquet`, `node_sku_kpis.parquet`, and `manifest.json`.
- Verify treatment IDs, parameter objects, driver references, config snapshots,
  commit provenance, episode IDs, master seeds, and, because this demo supplies
  a lead-time forecaster, paired named-stream provenance.
- Verify the two artifact bundles share the fixed experiment and paired
  provenance fields while allowing treatment identity, parameters, driver
  metadata, timestamps, wall-clock duration, and measured results to differ.
- Add a second focused subprocess case with two policy-only treatments using an
  explicit numeric `order_quantity` parameter. The temporary driver returns a
  dense constant-order policy, using `0.0` for `baseline` and `1.0` for
  `candidate`, with no forecaster. Verify the two parameter objects and
  `total_requested_quantity` values differ while both artifact bundles have
  identical episode IDs, master seeds, and persisted rollout seeds, omit
  named-stream fields, and record `lead_time_forecaster_active: false`.
- Add a skill contract test covering frontmatter, UI metadata, generic
  terminology, required reference links, lifecycle stages, and the explicit POC
  boundary.
- Update the root agentic quickstart and `inventory-lab/README.md` to explain
  the generic worker, one-treatment-per-process model, driver ownership, and
  generated manifest. Do not document a forecast-bias command.
- Reconcile `SKILL.md`, `agents/openai.yaml`, and `worker-contract.md` with the
  implemented CLI.
- Document the provider-aware pairing rule: require named-stream evidence when a
  forecaster is active, and the config/episode/seed fallback contract for
  policy-only treatments.

**Out of scope:**

- Statistical significance testing, large experiments, GPUs, Slurm execution,
  production packaging guarantees, assistant lifecycle automation, combined
  reports, figures, treatment-specific example drivers, and an end-to-end
  manager-agent orchestration demonstration.

**Required reads:**

- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/agents/openai.yaml`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py`
- `README.md`
- `inventory-lab/README.md`

**Expected write surfaces:**

- `README.md`
- `inventory-lab/README.md`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/agents/openai.yaml`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/tests/test_experiment_workflow_skill.py`
- `inventory-lab/tests/regression/test_agent_treatment_worker.py`
- `plans/generic-sim-plan.md` phase bookkeeping

**Implementation order:**

1. Add the two-treatment CPU subprocess regression using temporary config and
   forecaster-aware driver assets.
2. Assert that the resolved `1.0` and `1.1` provider treatments produce
   different forecast tensors and `total_requested_quantity` values.
3. Add the two-treatment policy-only subprocess case using the same temporary
   base config and a constant-order driver parameterized with `0.0` and `1.0`.
4. Assert the policy-only treatments differ in `total_requested_quantity`.
5. Assert the exact artifact and manifest contracts before comparing each
   pairing-evidence path.
6. Add the skill structure/content contract test.
7. Update the skill and reference to match the implemented CLI byte-for-byte.
8. Add concise root and package documentation for agent consumers.
9. Run the complete focused workflow twice to prove output-root isolation.

**Validation commands:**

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/regression/test_agent_treatment_worker.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m pytest -q -k experiment_workflow_skill
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check tests/regression/test_agent_treatment_worker.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m ruff check src tests
git diff --check
```

**Acceptance checks:**

- [ ] Four separate worker processes complete the two forecaster-aware and two
      policy-only tiny CPU treatments.
- [ ] Each treatment has exactly one run directory containing the four required
      files and no combined analysis artifact.
- [ ] Both manifests preserve identical base experiment and paired evaluation
      provenance while retaining distinct treatment identity and parameters.
- [ ] The `1.0` and `1.1` forecaster treatments resolve distinct forecast
      tensors and produce different `total_requested_quantity` values.
- [ ] Two policy-only treatment artifacts preserve identical episode IDs,
      master seeds, and rollout seeds without named-stream claims, while their
      `0.0` and `1.0` order-quantity parameters produce different
      `total_requested_quantity` values.
- [ ] The skill and worker reference distinguish forecast-aware named-stream
      pairing from policy-only config/episode/seed pairing.
- [ ] The worker command and driver contract are documented consistently in the
      root README, package README, skill, and reference.
- [ ] Skill metadata triggers for matched runtime policy and lead-time
      information treatment design, execution, monitoring, analysis, and
      reporting without claiming arbitrary configuration-factor support or
      naming the forecast-bias experiment.
- [ ] Documentation labels the worker trusted-local and POC-only and does not
      claim scheduler, sandbox, retry, remote-artifact, or production support.

**Review focus:**

- Check that the demo exercises the public boundary rather than test-only
  shortcuts, each declared treatment factor changes measured ordering behavior,
  pairing claims are evidence-backed, docs match the actual command, and no
  treatment-specific semantics leaked into the experiment-neutral skill or
  worker.

## Final Validation Commands

Run from the repository root after all phases complete:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/regression/test_evaluation.py tests/regression/test_forecast_monte_carlo_pairing.py tests/regression/test_agent_treatment_worker.py tests/regression/test_installed_agent_orchestration.py -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m pytest -q -k experiment_treatment_worker -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m pytest -q
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check src tests
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m ruff check src tests
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python -m mypy src
git diff --check
```

No deferred GPU validation is required for this POC. A later production plan
must define security, packaging, scheduler, retry, remote execution, and
hardware validation contracts before claiming operational readiness.
