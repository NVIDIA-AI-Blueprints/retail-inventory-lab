# Config Ownership Migration Plan

Migrate the `min-sim-changes` configuration contract so Inventory Lab owns one
immutable simulator scenario definition while Inventory Lab Assistant owns each
run's policy selection, execution resources, training or evaluation protocol,
tracking, provenance, and artifact routing. This is a clean-break migration:
the completed repository exposes only the new contracts, while a bounded
one-time migration command converts legacy experiment YAMLs into new workspace
artifacts.

## Execution State

**Current Phase:** Phase 0 - Establish scenario bundle contract

**Status:** pending

**Next Phase:** Phase 1 - Decouple runtime and run protocols

**Final Review:** pending

**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `agent/AGENTS.md`
- `plans/config-ownership-migration.md`
- `docs/config_schema.md`
- `docs/agent_experiment_process.md`
- `inventory-lab/configs/networks/COMPILED_GRAPH_SPEC.md`
- `inventory-lab/src/config/experiment.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`

## Global Constraints

- Inventory Lab remains authoritative for topology, state, actual demand,
  actual lead times, constraints, feasibility, actual costs, rewards, and KPI
  definitions. Agent code must not duplicate those semantics.
- Inventory Lab Assistant owns run identity, policy selection, resource shape,
  seeds, training and evaluation protocols, treatments, retries, tracking,
  provenance, comparisons, reports, and artifact routing.
- A simulator scenario is an atomic bundle containing `scenario.yaml`, its
  referenced files, and its compiled graph. A run selects one scenario bundle;
  it cannot independently mix network, demand, lead-time, cost, initial-state,
  or supplier files from different scenarios.
- Scenario identity is SHA-256 over every regular file in the bundle. Sort
  POSIX-relative paths lexicographically and hash, for each file, the UTF-8
  relative path, one NUL byte, the raw file bytes, and one NUL byte. Reject
  symlinks and paths that escape the bundle root.
- Ship exactly three built-in scenario IDs: `baseline`, `ts1`, and `ts2`.
  Workspace-local scenario variants use a path relative to `run.yaml` and the
  same digest algorithm.
- `RunSpec` schema version 1 is strict and uses a discriminated `mode` of
  `simulate`, `evaluate`, or `train`. It contains metadata and seed, a scenario
  reference and digest, policy selection, runtime shape, the mode-owned
  protocol, tracking, and safe relative artifact metadata. It contains no
  simulator truth.
- `evaluate` requires an evaluation protocol and no training protocol.
  `train` requires a training protocol and may contain a post-training
  evaluation protocol. `simulate` requires neither PPO nor checkpoint fields.
- `runtime` exposes only `device`, positive global `num_envs`, and optional
  positive `world_size`. When `world_size` is present, `num_envs` must be
  divisible by it. Inventory Lab remains fixed to float32 and its implemented
  reset and on-device metric behavior.
- Dynamic `(s, S)` emits simulator-compatible quantities directly. Neural
  action decoding (`method`, `scale`, and integer rounding) belongs to the
  trainable policy or serialized policy bundle, never to simulator or
  evaluation configuration.
- Decision-time context contains demand forecasts, lead-time forecasts, and
  policy-visible cost forecasts. Transition charging always uses actual
  `CostModule` parameters. A decision-context provider cannot change actual
  demand, actual lead times, charged costs, feasibility, rewards, or KPIs.
- An actual-cost treatment must materialize a workspace-local scenario variant
  with a new digest before execution. The treatment worker cannot accept an
  actual-cost override.
- Production run specifications live at
  `$AGENT_ROOT/projects/<repo-key>/experiment-workspaces/<slug>/run.yaml`.
  Implement this as a dedicated `EXPERIMENT_WORKSPACE_ROOT` beside, not inside,
  the private `EXPERIMENT_STORE` registry directory.
- Preserve the current repository-local `src/<slug>`, `plans/<slug>.md`,
  `runs/<slug>`, and report paths. This migration adds the agent-state run-spec
  workspace but does not relocate implementation source or existing artifacts.
- Existing experiment registry records remain loadable. A record without a
  valid `run_spec_path` cannot dispatch new development or evaluation work
  until the service validates and writes a run specification.
- Run-spec writes go through `ExperimentService`, validate before mutation,
  use an exclusive temporary file in the target directory, atomically replace
  `run.yaml`, and never expose secret values. No runtime component writes the
  private registry directly.
- The legacy public APIs `ExperimentConfig`, `load_experiment`,
  `ExperimentComponents`, `load_experiment_components`, `PolicyInputs`, and
  `PolicyInputProvider` have no final compatibility aliases. Internal
  coexistence is permitted only while earlier phases prepare the cutover.
- Remove and reject the currently inert configuration keys rather than
  silently preserving them: simulator dtype/reset/metric/profiling/determinism
  declarations; demand and lead-time device/sampling capability declarations;
  cost risk/accounting declarations; evaluation gamma/comparison/stress-test
  declarations; training mixed precision/evaluation cadence/early stopping;
  and redundant execution enable flags.
- The migration command recognizes only the legacy schema committed at the
  plan's run base. It fails on unknown fields, records every known dropped inert
  field in `migration.json`, refuses an existing destination, and never edits
  the source tree.
- No dependency additions, GPU execution, remote services, registry deletion,
  result deletion, Git push, pull request, rebase, stash, or destructive cleanup
  are authorized by this plan.
- CPU tests and static distributed-shape tests define completion. GPU and
  multi-node performance qualification are outside the current definition of
  done because the migration must not change tensorized simulator behavior.
- Preserve unrelated dirty work. Every phase may update only its listed write
  surfaces plus coordinator-owned plan and run-ledger bookkeeping.

## Baseline Validation Commands

Run from the repository root before Phase 0:

```bash
git status --short
uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_env_factory.py tests/unit/test_dynamic_ss_policy.py tests/regression/test_evaluation.py -q -p no:cacheprovider
uv run --directory agent python -m pytest -q -p no:cacheprovider
```

## Phase 0 - Establish scenario bundle contract

**Goal:** Add an atomic, digest-bound simulator scenario API and equivalent
built-in baseline, TS1, and TS2 bundles without cutting over current callers.

**Status:** pending

**Depends on:** none

**Scope:**

- Add strict `ScenarioConfig`, `ScenarioReference`, bundle hashing,
  `load_scenario`, `ScenarioComponents`, and `load_scenario_components` APIs.
- Give a scenario exactly these semantic children: compiled network, actual
  demand process, actual lead-time process, actual objective, initial state,
  and supplier model.
- Move semantic validation currently spread across `ExperimentConfig` and the
  environment factory into scenario validation without changing transition
  behavior.
- Materialize `baseline`, `ts1`, and `ts2` scenario bundles from current values
  and prove their resolved semantic tensors and graph identities match the
  legacy compositions.
- Document physical graph cost precedence: compiled edge costs remain physical
  transport/setup costs, while scenario objective fields remain explicit
  business cost additions.

**Out of scope:**

- Runtime, training, evaluation, policy-provider, agent-service, and legacy
  deletion changes.

**Required reads:**

- `inventory-lab/src/config/experiment.py`
- `inventory-lab/src/config/demand.py`
- `inventory-lab/src/config/lead_time.py`
- `inventory-lab/src/config/cost.py`
- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/graph/compiler.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/sim/demand.py`
- `inventory-lab/src/sim/lead_time.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/tests/unit/test_config.py`

**Expected write surfaces:**

- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/config/{demand,lead_time,cost,simulator}.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/configs/scenarios/**`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_config.py`
- `docs/config_schema.md`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Define the strict scenario and reference models and bundle-hash utility.
2. Implement path containment, symlink rejection, digest verification, and
   existing graph/config consistency checks.
3. Add scenario-component assembly using the existing graph compiler and
   simulator modules.
4. Build the three scenario bundles from current semantic values.
5. Add equivalence, negative validation, digest, and public-export tests.
6. Document the scenario boundary and cost precedence.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check src/config/scenario.py src/config tests/unit/test_scenario_config.py tests/unit/test_config.py
uv run --directory inventory-lab python -m pytest tests/unit/test_scenario_config.py tests/unit/test_config.py -q -p no:cacheprovider
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Each built-in scenario loads through its public ID and validates its
      declared digest.
- [ ] Reordering directory enumeration does not change a bundle digest.
- [ ] File-byte, relative-path, symlink, traversal, and cross-scenario changes
      are rejected or change identity as specified.
- [ ] Graph, demand, lead-time, objective, initial inventory, and supplier
      semantics match the legacy baseline, TS1, and TS2 compositions.
- [ ] Scenario APIs contain no device, batch, horizon, seed, policy, training,
      evaluation, tracking, or artifact fields.

**Review focus:**

- Scenario path safety, digest determinism, cost-source precedence, and proof
  that no semantic behavior moved into orchestration code.

## Phase 1 - Decouple runtime and run protocols

**Goal:** Make simulator assembly, evaluation, and training consume explicit
runtime and mode-owned protocols without requiring `ExperimentConfig` or PPO
configuration for evaluation.

**Status:** pending

**Depends on:** Phase 0 - Establish scenario bundle contract

**Scope:**

- Add strict runtime, simulation, evaluation, and training protocol models that
  contain only effective fields identified in Global Constraints.
- Refactor environment factories to accept a scenario, runtime shape, horizon,
  seed, observation configuration, and policy-owned action decoder explicitly.
- Refactor Monte Carlo evaluation to accept scenario components, evaluation
  protocol, and runtime values directly.
- Make dynamic `(s, S)` evaluation independent of training configuration.
- Make MLP training and serialized MLP evaluation own neural action decoding.
- Preserve existing episode assignment, named random streams, warm-up,
  measurement, KPI, distributed sharding, bundle, and checkpoint behavior.

**Out of scope:**

- Decision-context cost separation, agent workspace persistence, treatment
  worker changes, and legacy API deletion.

**Required reads:**

- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/config/training.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/evaluation/runner.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/examples/ss/evaluate.py`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/evaluate.py`
- `inventory-lab/examples/mlp/policy/bundle.py`

**Expected write surfaces:**

- `inventory-lab/src/config/{runtime,evaluation,training}.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/envs/{factory,vec_env,torchrl_env}.py`
- `inventory-lab/src/evaluation/{runner,monte_carlo,manifest,reporting}.py`
- `inventory-lab/examples/{ss/evaluate.py,mlp/train.py,mlp/evaluate.py}`
- `inventory-lab/examples/mlp/policy/**`
- `inventory-lab/tests/unit/test_runtime_config.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Define strict runtime and mode-owned protocol models with cross-field
   validation for horizon windows and distributed batch divisibility.
2. Add explicit scenario-based environment assembly alongside current internal
   callers.
3. Refactor Monte Carlo evaluation and reporting to use the new protocol.
4. Remove evaluation's dependency on `training.action`.
5. Move neural action decoding into MLP construction and policy bundles.
6. Add CPU evaluation, policy-bundle, window, seed, and distributed-shape tests.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check src/config src/envs src/evaluation examples/ss examples/mlp tests/unit/test_runtime_config.py tests/unit/test_env_factory.py tests/regression/test_evaluation.py tests/unit/test_torchrl_native_mlp_model.py
uv run --directory inventory-lab python -m pytest tests/unit/test_runtime_config.py tests/unit/test_env_factory.py tests/regression/test_evaluation.py -q -p no:cacheprovider
uv run --directory inventory-lab --extra torchrl python -m pytest tests/unit/test_torchrl_native_mlp_model.py tests/unit/test_torchrl_env.py -q -p no:cacheprovider
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Dynamic `(s, S)` evaluation builds with no training protocol.
- [ ] A 20,000-episode evaluation protocol remains distinct from `num_envs`.
- [ ] CPU and CUDA run values can coexist without changing shared scenario
      files.
- [ ] Invalid horizon windows and non-divisible distributed batches fail before
      environment allocation.
- [ ] MLP bundles preserve and validate their own action decoder.
- [ ] Existing seed assignment, warm-up, measurement, KPI, and artifact shapes
      remain unchanged.

**Review focus:**

- Hidden fallbacks to legacy experiment or training config, action double
  decoding, distributed global/local batch confusion, and seed drift.

## Phase 2 - Add agent-owned run specifications

**Goal:** Persist strict run specifications in a dedicated agent-state
workspace and require a valid spec before new experiment dispatch.

**Status:** pending

**Depends on:** Phase 1 - Decouple runtime and run protocols

**Scope:**

- Add strict `RunSpec` schema version 1 and discriminated mode models that
  compose scenario references with Inventory Lab runtime and protocol models.
- Support bundled scenario references by ID and workspace scenario references
  by safe relative path; require and verify the scenario digest in both cases.
- Add `EXPERIMENT_WORKSPACE_ROOT` under repository-specific agent state without
  placing user artifacts inside `EXPERIMENT_STORE`.
- Add `workspace_dir_path` and `run_spec_path` to experiment records with
  backward-compatible defaults for existing registry records.
- Make experiment creation atomically claim its workspace directory while
  preserving current repository artifact paths.
- Add service and manager-tool operations to validate and atomically write a
  complete `run.yaml`; expose validation errors without partial writes.
- Block new development dispatch when the run specification is absent, invalid,
  or digest-mismatched.

**Out of scope:**

- Treatment-worker conversion, legacy YAML conversion, existing registry
  deletion, and Dashboard redesign.

**Required reads:**

- `agent/src/config.py`
- `agent/src/experiments/models.py`
- `agent/src/experiments/service.py`
- `agent/src/experiments/middleware.py`
- `agent/tests/test_config.py`
- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_middleware.py`
- `docs/assistant_configuration.md`
- `docs/agent_experiment_process.md`

**Expected write surfaces:**

- `agent/src/config.py`
- `agent/src/experiments/{run_spec,models,service,middleware}.py`
- `agent/src/experiments/__init__.py`
- `agent/tests/test_run_spec.py`
- `agent/tests/test_config.py`
- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_middleware.py`
- `docs/assistant_configuration.md`
- `docs/agent_experiment_process.md`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Define run-spec models and strict mode-dependent validation.
2. Add the repository-specific experiment workspace root.
3. Extend experiment records with optional workspace and run-spec paths.
4. Update creation preflight and rollback so no partial workspace or repository
   artifact tree remains after failure.
5. Add atomic service validation/write and manager-tool surfaces.
6. Enforce the dispatch gate and add old-record, collision, atomicity, path,
   digest, and mode tests.
7. Document state-root ownership and the manager workflow.

**Validation commands:**

```bash
uv run --directory agent python -m ruff check .
uv run --directory agent python -m pytest -q -p no:cacheprovider
uv run --directory agent python -m mypy src
git diff --check
```

**Acceptance checks:**

- [ ] New workspaces resolve under
      `$AGENT_ROOT/projects/<repo-key>/experiment-workspaces` and not under the
      registry directory.
- [ ] Existing registry records without new fields still deserialize and remain
      inspectable.
- [ ] Run-spec validation failure writes no `run.yaml` and changes no registry
      record.
- [ ] A valid write is atomic, updates `run_spec_path`, and returns the verified
      scenario identity.
- [ ] New development dispatch is blocked until the run specification is valid.
- [ ] Repository-local source, plan, run, and report paths retain their current
      locations.

**Review focus:**

- Registry/service ownership, rollback completeness, symlink and traversal
  safety, atomic replacement, and accidental persistence of secrets.

## Phase 3 - Separate decision context from transition truth

**Goal:** Ensure policy-visible treatments cannot mutate actual simulator
processes or charged costs, and upgrade the trusted-local worker to the new run
contract.

**Status:** pending

**Depends on:** Phase 2 - Add agent-owned run specifications

**Scope:**

- Replace `PolicyInputs` with `DecisionContext` containing demand forecast,
  lead-time forecast, and policy-visible cost forecast tensors.
- Replace `PolicyInputProvider` with `DecisionContextProvider` and retain atomic
  validation immediately before policy action.
- Make transition charging read actual parameters from `CostModule`, never from
  decision context.
- Update dynamic `(s, S)` to consume decision-context forecasts without access
  to future actual realizations.
- Upgrade the treatment worker and maintained schedule driver to contract
  version 3 using `run.yaml` and decision-context providers.
- Rename cost schedules as forecast schedules and reject actual-process or
  actual-cost overrides in driver results.
- Preserve pairing, random-stream, manifest, output-claim, retry, and strict
  JSON behavior.

**Out of scope:**

- Serialized remote providers, arbitrary plugins, production schedulers,
  automatic retries, or actual scenario mutation inside the worker.

**Required reads:**

- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/examples/ss/dynamic_policy_inputs_driver.py`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `agent/tests/test_experiment_treatment_worker.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/{decision_context,transition,rollout,costs,__init__}.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/src/evaluation/{runner,monte_carlo}.py`
- `inventory-lab/examples/ss/dynamic_policy_inputs_driver.py`
- `inventory-lab/tests/unit/test_decision_context.py`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`
- `inventory-lab/tests/unit/test_transition.py`
- `agent/src/skills/experiment-workflow/{SKILL.md,references/worker-contract.md,scripts/run_treatment.py}`
- `agent/tests/test_experiment_treatment_worker.py`
- `agent/tests/test_experiment_workflow_skill.py`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Add decision-context models, provider protocol, validation, and configured
   default construction.
2. Change transition cost input to actual `CostModule` parameters.
3. Update rollout and dynamic policy call sites and remove old public names.
4. Add tests proving forecast changes can change actions while actual process
   samples and charged cost tensors remain fixed.
5. Upgrade worker parsing, provenance, validation, and manifests to `RunSpec`
   and contract version 3.
6. Update the maintained driver, skill contract, and worker regression suite.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check src/sim src/policies src/evaluation examples/ss tests/unit/test_decision_context.py tests/unit/test_dynamic_ss_policy.py tests/unit/test_transition.py
uv run --directory inventory-lab python -m pytest tests/unit/test_decision_context.py tests/unit/test_dynamic_ss_policy.py tests/unit/test_transition.py tests/regression/test_evaluation.py -q -p no:cacheprovider
uv run --directory agent python -m ruff check .
uv run --directory agent python -m pytest -q -p no:cacheprovider
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory agent python -m mypy src
git diff --check
```

**Acceptance checks:**

- [ ] Transition code has no read from decision-context cost forecasts when
      calculating charged costs or reward.
- [ ] Demand and lead-time forecast treatments leave named actual random streams
      and realizations unchanged under matched seeds.
- [ ] Cost-forecast treatments may change dynamic-policy actions but cannot
      directly change charged cost tensors.
- [ ] Worker contract version 3 accepts only a valid `RunSpec`, provider,
      optional action-metric mask, and strict metadata.
- [ ] Actual cost or actual stochastic-process overrides are rejected by the
      worker contract.
- [ ] Pairing, absent-output ownership, manifest provenance, and failure output
      behavior remain covered.

**Review focus:**

- Information leakage, accidental reuse of forecast costs as truth, worker
  write-boundary regressions, and matched-randomness drift.

## Phase 4 - Migrate shipped workflows and legacy projects

**Goal:** Move supported examples to the new ownership model and provide one
deterministic, non-overwriting conversion path for legacy experiment YAMLs.

**Status:** pending

**Depends on:** Phase 3 - Separate decision context from transition truth

**Scope:**

- Move maintained training, evaluation, tracking, and policy examples under
  `inventory-lab/examples/configs/`; clearly label them templates rather than
  simulator scenario truth.
- Update the `(s, S)` and MLP command-line examples to load a scenario and take
  run-owned values explicitly.
- Add `agent/scripts/migrate_legacy_experiment.py` with exact
  `--experiment`, `--destination`, and optional `--base-dir` arguments.
- Convert each legacy experiment into `run.yaml`, a scenario reference or
  workspace scenario copy, and `migration.json` containing source paths,
  source SHA-256 values, the resolved legacy identity, the new scenario digest,
  and known dropped inert fields.
- Refuse unknown fields, ambiguous scenario matches, existing destinations,
  missing references, and post-write reload or digest failures.
- Golden-test all 14 committed legacy experiment YAMLs and the 20,000-episode
  dynamic `(s, S)` demonstration.

**Out of scope:**

- Automatic conversion of arbitrary historical schemas, overwriting external
  experiment projects, or claiming old and new digests are interchangeable.

**Required reads:**

- `inventory-lab/configs/experiments/baseline_experiment.yaml`
- `inventory-lab/configs/experiments/multinode_smoke_experiment.yaml`
- `inventory-lab/configs/experiments/ts1_experiment.yaml`
- `inventory-lab/configs/experiments/ts1_lead_time_evaluation_base.yaml`
- `inventory-lab/configs/experiments/ts1_multigpu_fast_experiment.yaml`
- `inventory-lab/configs/experiments/ts1_multigpu_my_run1_r90_4x_klguard_experiment.yaml`
- `inventory-lab/configs/experiments/ts1_multigpu_my_run1_repro_experiment.yaml`
- `inventory-lab/configs/experiments/ts1_multigpu_scaleout_experiment.yaml`
- `inventory-lab/configs/experiments/ts1_trainable_cpu_diagnostic_experiment.yaml`
- `inventory-lab/configs/experiments/ts2_baseline_scaleout_experiment.yaml`
- `inventory-lab/configs/experiments/ts2_experiment.yaml`
- `inventory-lab/configs/experiments/ts2_multigpu_fast_experiment.yaml`
- `inventory-lab/configs/experiments/ts2_multigpu_scaleout_experiment.yaml`
- `inventory-lab/configs/experiments/ts2_smoke_experiment.yaml`
- `inventory-lab/examples/README.md`
- `inventory-lab/examples/ss/README.md`
- `inventory-lab/examples/ss/evaluate.py`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/evaluate.py`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`

**Expected write surfaces:**

- `inventory-lab/examples/configs/**`
- `inventory-lab/examples/{README.md,ss/README.md,ss/evaluate.py,mlp/train.py,mlp/evaluate.py}`
- `inventory-lab/tests/unit/test_legacy_experiment_migration_fixtures.py`
- `inventory-lab/tests/smoke/test_dynamic_ss_run_spec.py`
- `agent/scripts/migrate_legacy_experiment.py`
- `agent/tests/test_migrate_legacy_experiment.py`
- `README.md`
- `docs/config_schema.md`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Add example-owned templates and update example loaders and commands.
2. Implement strict legacy parsing and deterministic field mapping without
   calling the legacy runtime loader.
3. Implement absent-destination claiming, scenario matching or copying,
   migration receipt generation, and final reload verification.
4. Add positive golden conversions for all committed experiments.
5. Add failure tests for unknown fields, collisions, ambiguity, missing files,
   digest mismatches, and partial-write cleanup.
6. Add the 20,000-episode dynamic `(s, S)` validation smoke and update user
   documentation.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check examples tests/unit/test_legacy_experiment_migration_fixtures.py tests/smoke/test_dynamic_ss_run_spec.py
uv run --directory inventory-lab python -m pytest tests/unit/test_legacy_experiment_migration_fixtures.py tests/smoke/test_dynamic_ss_run_spec.py -q -p no:cacheprovider
uv run --directory agent python -m ruff check .
uv run --directory agent python -m pytest -q -p no:cacheprovider
uv run --directory agent python scripts/migrate_legacy_experiment.py --help
uv run --directory inventory-lab python examples/ss/evaluate.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py --help
git diff --check
```

**Acceptance checks:**

- [ ] Training, evaluation, tracking, and policy templates are outside the
      simulator scenario tree and are identified as examples.
- [ ] All 14 committed legacy experiment files convert and reload with active
      values preserved and inert values explicitly recorded as dropped.
- [ ] The migration command never edits its source and never overwrites or
      merges a destination.
- [ ] Failed conversion leaves no apparently valid `run.yaml`.
- [ ] The dynamic `(s, S)` example validates exactly 20,000 episodes without
      setting `num_envs` to 20,000.
- [ ] User-facing commands no longer require a legacy experiment YAML.

**Review focus:**

- Silent data loss, false provenance equivalence, source overwrite risk,
  example/simulator ownership regression, and command documentation drift.

## Phase 5 - Complete clean cutover

**Goal:** Remove the legacy configuration surface and finish repository-wide
documentation, packaging, and validation on the new contracts only.

**Status:** pending

**Depends on:** Phase 4 - Migrate shipped workflows and legacy projects

**Scope:**

- Remove legacy config models, loaders, component assembly, device sentinel,
  execution flags, old policy-input names, and compatibility-only internal
  paths.
- Remove the old `configs/costs`, `configs/demand`, `configs/evaluation`,
  `configs/experiments`, `configs/lead_times`, `configs/networks`,
  `configs/policies`, `configs/runtime`, `configs/simulator`,
  `configs/tracking`, and `configs/training` trees after proving every retained
  semantic input exists in `configs/scenarios` and every retained workflow
  template exists under examples.
- Update exports, package data, tests, skills, root documentation, architecture
  documentation, and configuration documentation to expose only the new
  boundary.
- Add explicit rejection tests for legacy top-level YAML keys and removed inert
  fields.
- Confirm no runtime import or documentation command references a removed path
  or public API.

**Out of scope:**

- Legacy loader aliases, registry deletion, GPU performance tuning, policy
  algorithm changes, simulator semantic changes, and external project writes.

**Required reads:**

- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/__init__.py`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `README.md`
- `docs/config_schema.md`
- `docs/agent_experiment_process.md`
- `docs/inventory_lab_assistant_architecture.md`

**Expected write surfaces:**

- `inventory-lab/src/**`
- `inventory-lab/tests/**`
- `inventory-lab/configs/**`
- `inventory-lab/examples/**`
- `inventory-lab/pyproject.toml`
- `agent/src/**`
- `agent/tests/**`
- `agent/pyproject.toml`
- `README.md`
- `docs/**`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Inventory all legacy imports, paths, documentation references, and package
   data entries.
2. Remove legacy APIs and config trees only after their new owners are present.
3. Tighten schemas and negative tests so removed and inert fields fail clearly.
4. Update exports, packaging, skills, and documentation.
5. Run focused tests, full CPU suites, static checks, CLI help checks, and
   repository-wide searches for obsolete names.
6. Hand off for fresh repository-wide independent review and repair before
   final validation.

**Validation commands:**

```bash
uv run ruff check inventory-lab/src inventory-lab/tests inventory-lab/examples agent/src agent/tests agent/scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory agent python -m mypy src
uv run --directory inventory-lab python -m pytest -m "not gpu and not multi_gpu and not slow and not live" -q -p no:cacheprovider
uv run --directory agent python -m pytest -q -p no:cacheprovider
uv run --directory inventory-lab python examples/ss/evaluate.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py --help
rg -n "ExperimentConfig|load_experiment|ExperimentComponents|load_experiment_components|PolicyInputs|PolicyInputProvider" inventory-lab agent README.md docs
git diff --check
```

**Acceptance checks:**

- [ ] The obsolete-name search returns no runtime, test, skill, or command
      reference; historical migration documentation may name removed APIs only
      in an explicitly marked legacy section.
- [ ] Legacy config paths and public API imports fail with actionable migration
      guidance rather than fallback behavior.
- [ ] Only simulator scenario truth remains under `inventory-lab/configs`.
- [ ] Real run specs are agent-owned and example orchestration templates are
      clearly separated from scenarios.
- [ ] Full CPU tests, Ruff, Mypy, CLI checks, and package-data checks pass.
- [ ] Fresh repository-wide review reports no correctness findings.

**Review focus:**

- Missed legacy consumers, accidental semantic deletion, package-data drift,
  cross-project ownership violations, and any fallback that weakens the clean
  break.

## Final Validation Commands

Run from the repository root after every phase and the independent final review
are complete:

```bash
uv run ruff check inventory-lab/src inventory-lab/tests inventory-lab/examples agent/src agent/tests agent/scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory agent python -m mypy src
uv run --directory inventory-lab python -m pytest -m "not gpu and not multi_gpu and not slow and not live" -q -p no:cacheprovider
uv run --directory agent python -m pytest -q -p no:cacheprovider
uv run --directory inventory-lab python examples/ss/evaluate.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py --help
uv run --directory agent python scripts/migrate_legacy_experiment.py --help
rg -n "ExperimentConfig|load_experiment|ExperimentComponents|load_experiment_components|PolicyInputs|PolicyInputProvider" inventory-lab agent README.md docs
.venv/bin/python /Users/jcoupe/.agents/skills/implement-plan/scripts/lint_plan.py plans/config-ownership-migration.md --repository-root .
git diff --check
```
