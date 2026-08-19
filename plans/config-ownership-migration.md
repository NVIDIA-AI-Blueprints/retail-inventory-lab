# Config Ownership Clean-Cutover Plan

Replace the `min-sim-changes` configuration contract so Inventory Lab owns
immutable simulator scenarios while the caller owns each run's policy
selection, execution resources, training or evaluation protocol, tracking,
provenance, and artifact routing. Inventory Lab Assistant is the caller for
assistant-managed runs; a terminal user or Python program is the caller for
standalone runs. This is a strict clean cutover: the completed repository
exposes only the new contracts, retains semantic values from the selected
baseline and TS1 lead-time configurations, and ships no legacy configuration
loader, converter, alias, or compatibility path.

## Execution State

**Current Phase:** Phase 5 - Migrate selected workflows

**Status:** pending

**Next Phase:** Phase 6 - Complete clean cutover

**Final Review:** pending

**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `agent/AGENTS.md`
- `plans/config-ownership-migration.md`
- `docs/config_schema.md`
- `docs/agent_experiment_process.md`
- `docs/inventory_lab_assistant_architecture.md`

The repository guidance and documentation above describe the pre-cutover
baseline until their owning phases update them. For conflicts limited to the
target configuration ownership, lifecycle, or public API, this plan is the
authoritative target contract; all unrelated repository guidance remains
authoritative.

## Global Constraints

- Inventory Lab remains authoritative for topology, state, actual demand,
  actual lead times, constraints, feasibility, actual costs, rewards, and KPI
  definitions. Agent code must not duplicate those semantics.
- Run intent is caller-owned. For assistant-managed runs, Inventory Lab
  Assistant owns run identity, policy selection, resource shape, seeds,
  training and evaluation protocols, treatments, retries, tracking,
  provenance, comparisons, reports, and artifact routing. For standalone runs,
  a terminal user or Python program supplies the applicable policy, runtime,
  seed, protocol, tracking, and output values directly to Inventory Lab; no
  assistant process, package import, state root, service, RunSpec, or receipt is
  required.
- Inventory Lab owns the reusable strict `ScenarioReference`, `RuntimeConfig`,
  `EvaluationProtocol`, `TrainingProtocol`, policy-construction, and tracking
  models and the Python execution APIs that consume them. Agent `RunSpec`
  composes those public models for managed execution, but Inventory Lab never
  imports, parses, or accepts an assistant `RunSpec`. Standalone CLIs are thin
  adapters that construct the same Inventory Lab models and invoke the same
  Python APIs rather than a second execution stack.
- Minimum scope is a governing constraint. Implement only behavior needed to
  establish this ownership boundary, preserve selected baseline and TS1
  semantics, persist a validated managed run draft, freeze one immutable run
  snapshot, execute that snapshot, and remove the superseded configuration
  path. Naming-only migrations, speculative extension APIs, duplicate execution
  stacks, forensic provenance, and new distributed-runtime qualification are
  out of scope unless required by an existing retained caller.
- This intentional public-API break advances both workspace projects to version
  `0.2.0`. `inventory-lab-assistant` has one explicit
  `inventory-lab==0.2.0` runtime
  dependency and imports its scenario, runtime, and protocol models rather than
  copying them. Inventory Lab never imports the assistant. One isolated
  base-wheel installation must prove the dependency and RunSpec import path.
- A simulator scenario is an atomic bundle containing `scenario.yaml`, its
  referenced files, and its compiled graph. A run selects one scenario bundle;
  it cannot independently mix network, demand, lead-time, cost, initial-state,
  or supplier files from different scenarios.
- `ScenarioConfig` schema version 1 and the built-in catalog schema version 1
  are strict, independently versioned contracts. `scenario.yaml` includes
  `schema_version: 1`, has no digest field, and explicitly references every semantic
  input. Scenario identity is SHA-256 over the exact bytes of `scenario.yaml`
  and its transitive declared inputs only. Sort POSIX-relative paths
  lexicographically and hash, for each file, the UTF-8 relative path, one NUL
  byte, the raw file bytes, and one NUL byte. Reject duplicate references,
  symlinks, missing files, and paths outside the bundle root. For a declared
  compiled-graph directory, include exactly the CSV inputs recognized by the
  graph compiler, reject missing or unrecognized CSV inputs, and exclude
  Markdown documentation. Other documentation outside the declared input set
  does not affect scenario identity.
- The clean-cutover built-in scenario catalog ships exactly `baseline` and
  `ts1` as Inventory Lab package resources under
  `inventory-lab/src/scenarios`, so ID resolution works from both a checkout
  and an installed wheel. This is the initial catalog, not a closed-world enum:
  built-in IDs are safe slugs matching `^[a-z][a-z0-9_-]*$`, and the loader
  resolves them through a strict versioned package catalog rather than
  hard-coded ID branches or `Literal["baseline", "ts1"]`. A future built-in
  network is added by a reviewed scenario bundle, catalog entry, digest/parity
  tests, and package-resource test without changing RunSpec schema or loader
  code. TS2 is not migrated or packaged by this plan. Workspace-local scenarios
  use a path relative to `run.yaml` and the same bundle digest algorithm without
  joining the built-in catalog.
- `RunSpec` schema version 1 is strict and uses a discriminated `mode` of
  `evaluate` or `train`. Standalone simulator and environment smoke code calls
  Inventory Lab APIs directly and does not create a third public `simulate`
  mode without an action-source contract. A RunSpec contains metadata,
  `base_seed`, a scenario reference and digest, a discriminated policy
  selection, runtime shape, the mode-owned protocol, tracking, a digest-bound
  treatment specification, and safe relative worker-consumed run-output,
  checkpoint, and policy-bundle destinations. The experiment record owns the
  fixed final-report path. A RunSpec contains no simulator truth.
- Standalone examples accept separate scenario, runtime, policy or policy
  bundle, mode-owned protocol, and output inputs. They call Inventory Lab APIs,
  never import the assistant, and do not accept an agent RunSpec or recreate a
  composite standalone run document.
- Copyable standalone examples live under
  `inventory-lab/examples/configs/{policies,evaluation,training,tracking}`. They may
  retain selected workflow values for demonstration, but are caller-owned and
  cannot become package-level defaults, built-in scenario inputs, or a unified
  standalone `run.yaml`. The terminal adapters must not import agent modules,
  read `AGENT_ROOT`, call `ExperimentService`, consume agent reference RunSpecs,
  or emit assistant receipts. Successful standalone execution retains the
  existing Inventory Lab manifest contract under the caller's explicit output
  directory.
- Policy selection is explicit. Dynamic `(s, S)` carries no neural observation
  or action-decoder fields. Fresh MLP training carries architecture,
  observation construction and normalization, and neural action decoding in
  its training policy specification. Serialized MLP evaluation obtains the
  exact observation layout, normalization state, model architecture, and action
  decoder from the digest-bound policy bundle and rejects conflicting RunSpec
  values. Evaluation protocols use `episode_seeds`; `base_seed` is never reused
  as an implicit episode-seed list.
- A treatment specification records only the parameters and digest-bound input
  files consumed by the maintained worker. A no-treatment run uses an explicit
  `kind: none` variant. No provider, driver argument, or treatment parameter may
  affect execution without changing RunSpec identity.
- RunSpec identity is SHA-256 over the validated model's
  `model_dump(mode="json", exclude_none=False)` serialized as UTF-8 JSON with
  `sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=False`,
  `allow_nan=False`, and no trailing newline. An evaluate run selecting a
  serialized policy requires a safe workspace-relative policy-bundle path and
  its SHA-256 digest. A train run may declare a safe workspace-relative resume
  checkpoint and digest; fresh training forbids both. Dynamic `(s, S)` runs
  forbid policy-bundle and checkpoint references.
- `evaluate` requires an evaluation protocol and no training protocol.
  `train` requires a training protocol and may contain a post-training
  evaluation protocol.
- `runtime` exposes only `device`, positive global `num_envs`, and positive
  `world_size` defaulting to 1. `num_envs` is always the global batch and must be
  divisible by `world_size`; per-rank `local_num_envs` is derived and never
  serialized. With `world_size == 1`, `device` may be `cpu`, `cuda`, or
  `cuda:<ordinal>`. With `world_size > 1`, `device` must be `cuda`; the standard
  launcher environment (`RANK`, `LOCAL_RANK`, and `WORLD_SIZE`) must match the
  RunSpec, and each process binds `cuda:<LOCAL_RANK>`. Rank, local rank,
  hostnames, rendezvous endpoints, and per-rank device ordinals are runtime
  facts rather than scenario or RunSpec fields. Inventory Lab remains fixed to
  float32 and its implemented reset and on-device metric behavior.
- Existing generic distributed capability is not intentionally removed, but
  launcher resolution, rank evidence, cross-world-size invariance, and GPU or
  scale-out qualification are outside this ownership migration.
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
- Production run specification drafts live at
  `$AGENT_ROOT/projects/<repo-key>/experiment-workspaces/<slug>/run.yaml`.
  Implement this as a dedicated `EXPERIMENT_WORKSPACE_ROOT` beside, not inside,
  the private `EXPERIMENT_STORE` registry directory.
- The assistant workspace is trusted local state owned by the assistant.
  Operations reject invalid paths and symlinks at their validation boundaries
  and use atomic file replacement or exclusive creation, but do not defend
  against adversarial directory replacement during an active operation and do
  not promise a transaction spanning the filesystem and registry or multiple
  independent assistant processes.
- Repository-local `src/<slug>` and `plans/<slug>.md` remain version-controlled
  implementation and plan sources. Run outputs, receipts, checkpoints, and
  reports live under the same agent-owned experiment workspace as `run.yaml`;
  no new execution artifact is written under repository-local `runs/` or
  source directories. Finalization never deletes or clears the repository plan
  path from the experiment record.
- `run.yaml`, claimed snapshots, and run artifacts use strict relative paths
  resolving inside the experiment workspace; receipts and checkpoints are run
  outputs, not repository-source artifacts.
- `run.yaml` is a mutable draft only. Before execution, `ExperimentService`
  atomically claims a new absent `runs/<run-id>/` directory, validates every
  referenced input, captures the exact approved-plan digest, and writes the
  canonical RunSpec bytes once to `runs/<run-id>/run-spec.json`. That snapshot
  is exclusive, immutable, and the sole RunSpec authority for that execution.
  Later edits to `run.yaml` require a new run ID and cannot change, resume, or
  finalize a claimed run.
- The trusted managed-worker CLI transports only the experiment ID and claimed
  run ID. The worker loads the immutable `run-spec.json` through
  `ExperimentService`, verifies it, and passes its nested Inventory Lab model
  values to Python APIs in process. Agent-owned parameters are not expanded
  into worker CLI flags, and the simulator never reads agent state itself.
- New experiment records require workspace and run-spec paths in addition to
  the existing source, plan, run-output, and report paths. Historical assistant
  records remain loadable and inspectable through the same `Experiment` model;
  they are not rewritten, deleted, migrated, or given synthesized paths.
  Code-development dispatch remains available before a RunSpec is frozen, but
  every trusted execution worker and successful finalization requires an
  immutable claimed-run snapshot.
- Run-spec writes go through `ExperimentService`, validate before mutation,
  use an exclusive temporary file in the target directory, and atomically
  replace `run.yaml`. RunSpec fields are documented as non-secret; the service
  returns generic validation failures rather than implementing heuristic secret
  detection. No runtime component writes the private registry directly.
- A workspace-local scenario is accepted only as a complete caller-authored
  bundle referenced by the RunSpec. `ExperimentService` validates but does not
  install, patch, derive, or compose scenario semantics. Any actual-cost variant
  must exist, validate, and be digest-bound before the run is claimed.
- The legacy public APIs `ExperimentConfig`, `load_experiment`,
  `ExperimentComponents`, and `load_experiment_components` have no final
  compatibility aliases. Existing call
  sites may remain only until their owning phase cuts them over; no phase may
  add a dual-path loader, adapter, negotiation layer, or fallback.
- Remove and reject the currently inert configuration keys rather than
  silently preserving them: simulator dtype/reset/metric/profiling/determinism
  declarations; demand and lead-time device/sampling capability declarations;
  cost risk/accounting declarations; evaluation gamma/comparison/stress-test
  declarations; training mixed precision/evaluation cadence/early stopping;
  and redundant execution enable flags.
- Only `baseline_experiment.yaml` and
  `ts1_lead_time_evaluation_base.yaml`, plus the files and compiled graph data
  they directly reference, are translation sources. Their retained values are
  authored directly into the new scenarios, agent reference run
  specifications, and copyable standalone protocol examples; no migration
  command or legacy-schema parser is added.
- Every assistant-managed completed run exclusively creates
  `runs/<run-id>/receipt.json` as strict `RunReceipt` schema version 1. The
  receipt records experiment and run IDs, RunSpec digest, scenario digest,
  approved-plan digest copied from the claim, Inventory Lab version, and safe
  produced-artifact paths and SHA-256 digests. Missing or mismatched bound input
  identity blocks execution; receipt creation is atomic and never overwrites an
  existing receipt. Standalone examples retain their library manifest and do
  not write assistant receipts.
- The removed experiment YAMLs, legacy loader APIs, and worker contract versions
  are an intentional breaking change. User-facing documentation must state that
  only `baseline` and `ts1` are retained at cutover, no configuration migration
  tool is supplied, installed consumers must use scenario and protocol Python
  APIs, repository users may invoke the thin example CLIs without installing or
  running the assistant, and future networks join through the catalog or
  workspace-scenario contract rather than restoring compositional experiment
  YAML.
- No dependency additions other than the one-way
  `inventory-lab-assistant -> inventory-lab` dependency and an assistant
  `torchrl` extra that depends on `inventory-lab[torchrl]==0.2.0` are authorized.
  GPU execution, remote services, registry deletion, result deletion, Git push,
  pull request, rebase, stash, and destructive cleanup are also unauthorized.
- This plan is implemented and validated on CPU only. No baseline, phase, final,
  review, or deferred gate may require a GPU,
  `nvidia-smi`, `torchrun`, or a GPU-marked test. Actual single-GPU, multi-GPU,
  and multi-node qualification is a separate future plan and is not an
  eligibility or completion gate here; this plan preserves the generic runtime
  contract without claiming hardware validation.
- Preserve unrelated dirty work. Every phase may update only its listed write
  surfaces plus coordinator-owned plan and run-ledger bookkeeping.

## Baseline Validation Commands

Run from the repository root before Phase 0:

```bash
git status --short
uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_env_factory.py tests/unit/test_dynamic_ss_policy.py tests/regression/test_evaluation.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory agent python -m pytest -m "not gpu and not multi_gpu" -q -p no:cacheprovider
```

## Phase 0 - Establish scenario bundle contract

**Goal:** Add an atomic, digest-bound simulator scenario API and semantically
equivalent built-in baseline and TS1 bundles without cutting over callers yet.

**Status:** complete

**Depends on:** none

**Scope:**

- Add strict `ScenarioConfig`, `ScenarioReference`, bundle hashing,
  `load_scenario`, `ScenarioComponents`, and `load_scenario_components` APIs.
- Require `schema_version: 1` in every scenario and reject missing or unknown
  scenario schema versions before component construction.
- Add strict built-in scenario catalog schema version 1. Resolve safe-slug IDs
  from that catalog with `importlib.resources`; path-based loading is only for
  an explicitly referenced workspace-local scenario beside `run.yaml`.
- Keep built-in reference validation catalog-driven: safe unknown IDs parse as
  references and fail only during catalog resolution with the available IDs,
  while traversal, separators, absolute paths, and malformed slugs fail during
  model validation.
- Give a scenario exactly these semantic children: compiled network, actual
  demand process, actual lead-time process, actual objective, initial state,
  and supplier model.
- Move semantic validation currently spread across `ExperimentConfig` and the
  environment factory into scenario validation without changing transition
  behavior.
- Materialize only `baseline` and `ts1` scenario bundles from the selected
  source values and prove their resolved semantic tensors and graph identities
  match those source compositions.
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
- `inventory-lab/configs/networks/COMPILED_GRAPH_SPEC.md`
- `inventory-lab/configs/experiments/baseline_experiment.yaml`
- `inventory-lab/configs/networks/baseline_structure`
- `inventory-lab/configs/demand/normal_iid.yaml`
- `inventory-lab/configs/lead_times/stochastic.yaml`
- `inventory-lab/configs/costs/baseline_costs.yaml`
- `inventory-lab/configs/simulator/gpu_batched.yaml`
- `inventory-lab/configs/experiments/ts1_lead_time_evaluation_base.yaml`
- `inventory-lab/configs/networks/test_structure_1`
- `inventory-lab/configs/demand/normal_iid_ts1.yaml`
- `inventory-lab/configs/lead_times/actual_lead_time_distribution.yaml`
- `inventory-lab/configs/costs/ts1_costs.yaml`
- `inventory-lab/configs/simulator/ts1_lead_time_evaluation.yaml`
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
- `inventory-lab/src/scenarios/**`
- `inventory-lab/pyproject.toml`
- `inventory-lab/tests/unit/test_scenario_config.py`
- `inventory-lab/tests/unit/test_scenario_catalog.py`
- `inventory-lab/tests/unit/test_selected_scenario_parity.py`
- `inventory-lab/tests/regression/test_packaged_scenarios.py`
- `inventory-lab/tests/unit/test_config.py`
- `docs/config_schema.md`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Define the strict scenario, reference, and catalog models plus the
   bundle-hash utility; built-in IDs use the fixed safe-slug grammar rather than
   a closed enum.
2. Implement catalog uniqueness, package-path containment, path containment,
   symlink rejection, digest verification, and
   existing graph/config consistency checks.
3. Add package-resource and workspace-path resolution plus scenario-component
   assembly using the existing graph compiler and simulator modules.
4. Build the two scenario bundles from the selected semantic values, stripping
   execution and inert capability declarations.
5. Add exact graph/tensor parity, schema-version rejection, focused negative
   validation, digest, public-export, and installed-package resource
   tests. Translation parity remains limited to the baseline and TS1 sources.
6. Package the scenario resources and document the scenario boundary and cost
   precedence.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check src/config/scenario.py src/config tests/unit/test_scenario_config.py tests/unit/test_scenario_catalog.py tests/unit/test_selected_scenario_parity.py tests/regression/test_packaged_scenarios.py tests/unit/test_config.py
uv run --directory inventory-lab python -m pytest tests/unit/test_scenario_config.py tests/unit/test_scenario_catalog.py tests/unit/test_selected_scenario_parity.py tests/regression/test_packaged_scenarios.py tests/unit/test_config.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] The cutover catalog contains exactly `baseline` and `ts1`; each loads by
  ID and returns a stable computed digest without a self-declared digest
  field.
- [ ] Missing and unknown `ScenarioConfig.schema_version` values are rejected;
      schema version 1 is independent of catalog schema version 1.
- [ ] Built-in reference validation rejects unsafe IDs before lookup and uses
      the catalog rather than hard-coded baseline/TS1 branches.
- [ ] A wheel built from `inventory-lab/` contains both scenario bundles and a
      fresh process can load them by ID without a repository `configs/` tree.
- [ ] Reordering directory enumeration does not change a bundle digest.
- [ ] File-byte, relative-path, symlink, traversal, and cross-scenario changes
      are rejected or change identity as specified.
- [ ] Graph, demand, lead-time, objective, initial inventory, and supplier
      semantics match the selected baseline and TS1 source compositions.
- [ ] No TS2 or unselected experiment value is copied into a scenario bundle.
- [ ] Scenario APIs contain no device, batch, horizon, seed, policy, training,
      evaluation, tracking, or artifact fields.

**Review focus:**

- Scenario path safety, digest determinism, cost-source precedence, and proof
  that no semantic behavior moved into orchestration code.

## Phase 1 - Decouple runtime and run protocols

**Goal:** Make simulator assembly, evaluation, and training consume explicit
runtime and mode-owned protocols without requiring `ExperimentConfig` or PPO
configuration for evaluation, so both managed and standalone callers can use
the same Inventory Lab Python APIs.

**Status:** complete

**Depends on:** Phase 0 - Establish scenario bundle contract

**Scope:**

- Add strict runtime, evaluation, and training protocol models that
  contain only effective fields identified in Global Constraints.
- Refactor the effective dynamic `(s, S)`, fresh-MLP construction, and tracking
  fields into strict Inventory Lab models usable both inside agent RunSpec and
  as direct Python or standalone-CLI inputs; ownership of the values remains
  with the caller.
- Refactor environment factories to accept a scenario, runtime shape, horizon,
  seed, observation configuration, and policy-owned action decoder explicitly.
- Refactor Monte Carlo evaluation to accept scenario components, evaluation
  protocol, and runtime values directly.
- Keep the Python boundary model-oriented rather than adding an Inventory Lab
  copy of agent `RunSpec`: evaluation and training callers pass the scenario,
  policy or policy bundle, runtime, seed, protocol, tracking, and output
  arguments explicitly to the existing library subsystems.
- Make dynamic `(s, S)` evaluation independent of training configuration.
- Make MLP training own explicit observation construction/normalization and
  neural action decoding; make serialized MLP evaluation obtain and validate
  those values only from its policy bundle.
- Preserve existing episode assignment, named random streams, warm-up,
  measurement, KPI, bundle, checkpoint, and existing distributed behavior
  without adding launcher qualification to this migration.

**Out of scope:**

- Decision-context cost separation, agent workspace persistence, treatment
  worker changes, legacy API deletion, and final standalone CLI syntax or
  copyable protocol examples, which Phase 5 owns.

**Required reads:**

- `inventory-lab/src/config/simulator.py`
- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/config/evaluation.py`
- `inventory-lab/src/config/training.py`
- `inventory-lab/src/config/tracking.py`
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

- `inventory-lab/src/config/{runtime,policy,evaluation,training,tracking}.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/envs/{factory,vec_env,torchrl_env}.py`
- `inventory-lab/src/evaluation/{runner,monte_carlo,manifest,reporting}.py`
- `inventory-lab/examples/{ss/evaluate.py,mlp/train.py,mlp/evaluate.py}`
- `inventory-lab/examples/mlp/policy/**`
- `inventory-lab/tests/unit/test_runtime_config.py`
- `inventory-lab/tests/unit/test_config.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Define strict runtime and mode-owned protocol models with validation for
   horizon windows and effective batch/protocol values.
2. Define strict policy-construction and tracking models with no scenario truth,
   agent identity, treatment, retry, comparison, or provenance fields; tracking
   destinations remain explicit caller-owned values in the tracking model.
3. Add explicit scenario-based environment assembly alongside current internal
   callers.
4. Refactor Monte Carlo evaluation and reporting to use the new protocol through
   one shared execution core rather than parallel implementations.
5. Remove evaluation's dependency on `training.action`.
6. Move observation and neural action contracts into MLP construction and
   policy bundles; reject bundle/scenario graph and conflicting caller-supplied
   values before environment allocation.
7. Prove direct Python construction and CPU evaluation work without importing
   an agent model or reading agent state.
8. Add focused CPU evaluation, policy-bundle, window, and seed tests. Do not add
   distributed launcher or rank-ownership qualification.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check src/config src/envs src/evaluation examples/ss examples/mlp tests/unit/test_config.py tests/unit/test_runtime_config.py tests/unit/test_env_factory.py tests/regression/test_evaluation.py tests/unit/test_torchrl_native_mlp_model.py
uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_runtime_config.py tests/unit/test_env_factory.py tests/regression/test_evaluation.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab --extra torchrl python -m pytest tests/unit/test_torchrl_native_mlp_model.py tests/unit/test_torchrl_env.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Dynamic `(s, S)` evaluation builds with no training protocol.
- [ ] A Python caller can construct Inventory Lab scenario, runtime, policy,
      and evaluation-protocol objects and complete a CPU evaluation without an
      assistant import, `AGENT_ROOT`, `ExperimentService`, or agent `RunSpec`.
- [ ] Inventory Lab exposes no composite standalone execution schema that
      duplicates agent `RunSpec` or restores `ExperimentConfig` under a new
      name.
- [ ] CPU and CUDA run values can coexist without changing shared scenario
      files.
- [ ] Invalid horizon windows and invalid effective batch/protocol values fail
      before environment allocation.
- [ ] MLP bundles preserve and validate their observation layout,
      normalization state, model architecture, and action decoder; dynamic
      `(s, S)` protocols contain none of those neural fields.
- [ ] Every Phase 1 validation command completes with CUDA unavailable and does
      not execute tests marked `gpu` or `multi_gpu`.
- [ ] Existing seed assignment, warm-up, measurement, KPI, and artifact shapes
      remain unchanged.

**Review focus:**

- Hidden fallbacks to legacy experiment or training config, duplicate execution
  stacks, action double decoding, and seed drift.

## Phase 2 - Add agent-owned run specifications

**Goal:** Persist validated agent-owned run drafts and one immutable claimed
snapshot in a trusted local workspace, while removing migration work from
Phases 0-1 that is not required for the ownership cutover.

**Status:** complete

**Depends on:** Phase 1 - Decouple runtime and run protocols

**Scope:**

- Keep strict schema-version-1 `evaluate` and `train` RunSpecs that compose
  Inventory Lab public models, canonical JSON identity, safe workspace-relative
  paths, scenario and consumed-input digests, and mode-specific validation.
- Add the one-way `inventory-lab-assistant -> inventory-lab==0.2.0` dependency,
  retain the TorchRL extra declaration, and prove the base installed-wheel
  RunSpec path once. Do not build a second isolated TorchRL environment here.
- Give new experiment records a repository-specific workspace with fixed
  `run.yaml`, `runs/`, and `reports/` paths. Historical records with absent
  fields remain readable but receive no attachment or migration API.
- Validate a complete draft and its referenced scenario/inputs, reject invalid
  or initially symlinked paths, and atomically replace `run.yaml` with a sibling
  temporary file. The fixed draft path does not require a registry update.
- Claim a safe new run ID by exclusively creating `runs/<run-id>`, validating
  the current draft, referenced inputs, and direct non-symlink approved plan,
  then writing canonical `run-spec.json` once and persisting a small `RunClaim`.
- Load and verify claimed snapshots by their canonical digest. SUCCESS remains
  claim-gated; final reports remain inside the workspace and repository plans
  remain unchanged.
- Use ordinary `pathlib` containment and entry-time symlink checks. Remove
  descriptor/inode pinning, cross-process registry locks, file/registry
  transaction claims, concurrency rollback ownership, and adversarial swap
  tests.
- Remove heuristic credential/URI scanners. RunSpec fields are non-secret by
  contract and service/tool failures expose generic validation messages.
- Remove the historical workspace-attachment and scenario-installation service
  and manager tools. Callers author complete local bundles; draft/claim
  validation verifies them without copying or patching semantics.
- Unwind earlier over-scope introduced by this plan: remove the migrated TS2
  scenario fixture and its cutover-only rewiring, speculative catalog-extension
  tests, migration-specific distributed launcher/rank-ownership additions, and
  parallel scenario/legacy execution implementations where one shared core or
  thin temporary adapter suffices.

**Out of scope:**

- Receipt schema or registration, treatment-worker cutover, selected reference
  workflows, historical-record migration, scenario installation, distributed
  launcher qualification, registry deletion, and Dashboard redesign.

**Required reads:**

- `agent/src/config.py`
- `agent/pyproject.toml`
- `inventory-lab/pyproject.toml`
- `inventory-lab/pyproject.toml`
- `uv.lock`
- `agent/src/experiments/models.py`
- `agent/src/experiments/service.py`
- `agent/src/experiments/middleware.py`
- `inventory-lab/src/evaluation/manifest.py`
- `agent/tests/test_config.py`
- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_middleware.py`
- `agent/tests/test_registry.py`
- `docs/assistant_configuration.md`
- `docs/agent_experiment_process.md`

**Expected write surfaces:**

- `agent/src/config.py`
- `agent/pyproject.toml`
- `uv.lock`
- `agent/src/experiments/{run_spec,run_claim,models,service,middleware}.py`
- `agent/src/experiments/__init__.py`
- `agent/tests/test_run_spec.py`
- `agent/tests/test_run_claim.py`
- `agent/tests/test_inventory_lab_dependency.py`
- `agent/tests/test_config.py`
- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_middleware.py`
- `agent/tests/test_registry.py`
- `docs/assistant_configuration.md`
- `docs/agent_experiment_process.md`
- `docs/config_schema.md`
- `inventory-lab/src/config/{runtime,scenario}.py`
- `inventory-lab/src/envs/**`
- `inventory-lab/src/evaluation/**`
- `inventory-lab/examples/mlp/**`
- `inventory-lab/tests/{unit,regression,performance,fixtures}/**`
- `inventory-lab/tests/{README.md,conftest.py}`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Remove Phase 0-1 additions identified by the minimum-scope audit and
   consolidate any retained duplicate execution paths.
2. Retain the strict RunSpec model, canonical identity, consumed-input digests,
   and mode-dependent validation; remove heuristic secret detection.
3. Retain the workspace root, optional historical model fields, atomic draft
   replacement, exclusive immutable claim, claimed-snapshot loading, and
   plan-preserving finalization using simple local filesystem operations.
4. Remove registry locks/transaction helpers, descriptor/inode utilities,
   attachment/installer tools, and their specialized tests and documentation.
5. Keep focused tests for validation, atomic replacement, claim exclusivity,
   later-draft independence, digest mismatch, initial path/symlink rejection,
   approved-plan capture, snapshot reload, and claim-gated finalization.
6. Document the trusted-workspace boundary and the absence of cross-process or
   adversarial filesystem guarantees.

**Validation commands:**

```bash
uv run --directory agent python -m ruff check .
uv run --directory agent python -m pytest -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory agent python -m mypy src
uv run --directory inventory-lab python -m ruff check src tests examples
uv run --directory inventory-lab python -m pytest tests/unit/test_scenario_config.py tests/unit/test_scenario_catalog.py tests/unit/test_selected_scenario_parity.py tests/regression/test_packaged_scenarios.py tests/unit/test_config.py tests/unit/test_runtime_config.py tests/unit/test_env_factory.py tests/regression/test_evaluation.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab --extra torchrl python -m pytest tests/unit/test_torchrl_native_mlp_model.py tests/unit/test_torchrl_env.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab python scripts/run_mypy.py
uv lock --check
git diff --check
```

**Acceptance checks:**

- [ ] New workspaces resolve under
      `$AGENT_ROOT/projects/<repo-key>/experiment-workspaces` and not under the
      registry directory.
- [ ] Drafts, claims, outputs, and reports resolve inside the experiment
      workspace; repository source and plan paths remain unchanged.
- [ ] Both packages report version `0.2.0`; assistant dependency metadata is
      one-way and one isolated base-wheel install validates a synthetic RunSpec
      outside the checkout.
- [ ] Canonically equivalent RunSpecs have the same digest; a field change,
      treatment parameter, driver/schedule/mask byte change, policy-bundle byte
      change, resume-checkpoint byte change, traversal, or symlink changes or
      invalidates the bound identity before a run claim.
- [ ] Historical registry records without workspace fields deserialize and
      remain inspectable without startup mutation; no migration API is added.
- [ ] Run-spec validation failure writes no `run.yaml` and changes no registry
      record.
- [ ] Experiment creation establishes the fixed `run_spec_path`; a valid draft
      write atomically replaces that file, returns the verified scenario
      identity, and leaves the registry record unchanged.
- [ ] A run claim atomically creates one absent run directory and immutable
      canonical `run-spec.json`, captures the approved-plan digest once, and
      cannot be overwritten or changed by later edits to `run.yaml`.
- [ ] Ordinary code-development dispatch remains available before claim;
      no Phase 2 path executes simulator work.
- [ ] Repository source and plan paths remain in Git, while `run.yaml`, run
      outputs, receipts, checkpoints, and reports resolve inside the same
      agent-owned experiment workspace.
- [ ] Success and failure finalization preserve the plan file and `plan_md_path`;
      no new report or run artifact is written beneath repository source.
- [ ] Complete workspace-local scenarios validate by reference; the assistant
      does not install, copy, patch, or derive scenario semantics.
- [ ] No descriptor/inode transaction layer, cross-process registry lock,
      attachment tool, scenario installer, or heuristic secret scanner remains.
- [ ] TS2 cutover relocation and migration-specific distributed qualification
      introduced by completed phases are removed without altering retained
      baseline/TS1 semantics or existing runtime behavior.
- [ ] Every Phase 2 command passes on CPU without CUDA, `torchrun`, NCCL, or a
      GPU-marked test.

**Review focus:**

- Dependency direction, ownership boundaries, canonical identity, ordinary
  path containment, atomic replacement, immutable claim exclusivity, absence of
  duplicate execution stacks, and proof that removed hardening is not required
  by retained callers.

## Phase 3 - Enforce simulator-truth isolation

**Goal:** Ensure policy-visible forecasts cannot override actual simulator
processes or charged costs.

**Status:** complete

**Depends on:** Phase 2 - Add agent-owned run specifications

**Scope:**

- Keep the existing `PolicyInputs` and `PolicyInputProvider` public names; a
  naming-only repository migration is not required for ownership correctness.
- Make transition charging read actual parameters from `CostModule`, never from
  policy inputs.
- Ensure dynamic `(s, S)` consumes forecasts without access
  to future actual realizations.
- Remove only concrete API paths that allow a policy-input provider to override
  actual demand, lead time, or charged costs.

**Out of scope:**

- Public-name migration, broad call-site churn, worker migration, receipts,
  remote providers, schedulers, retries, or scenario mutation.

**Required reads:**

- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/transition.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/costs.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/envs/observations.py`
- `inventory-lab/src/training/policy_adapters.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/examples/ss/dynamic_policy_inputs_driver.py`

**Expected write surfaces:**

- `inventory-lab/src/sim/{policy_inputs,transition,costs}.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/tests/unit/test_policy_inputs.py`
- `inventory-lab/tests/unit/{test_costs,test_dynamic_ss_policy,test_transition}.py`
- `inventory-lab/tests/regression/test_forecast_monte_carlo_pairing.py`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Trace policy-input data into transition charging and remove only truth
   override paths.
2. Make transition cost input use actual `CostModule` parameters.
3. Add tests proving forecast changes can change actions while actual process
   samples and charged cost tensors remain fixed.
4. Add one matched-seed regression proving forecast changes do not alter actual
   demand or lead-time realizations.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check src/sim/policy_inputs.py src/sim/transition.py src/sim/costs.py src/policies/dynamic_ss.py tests/unit/test_policy_inputs.py tests/unit/test_costs.py tests/unit/test_dynamic_ss_policy.py tests/unit/test_transition.py tests/regression/test_forecast_monte_carlo_pairing.py
uv run --directory inventory-lab python -m pytest tests/unit/test_policy_inputs.py tests/unit/test_costs.py tests/unit/test_dynamic_ss_policy.py tests/unit/test_transition.py tests/regression/test_forecast_monte_carlo_pairing.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] Transition code has no read from decision-context cost forecasts when
      calculating charged costs or reward.
- [ ] Demand and lead-time forecast treatments leave named actual random streams
      and realizations unchanged under matched seeds.
- [ ] Cost-forecast treatments may change dynamic-policy actions but cannot
      directly change charged cost tensors.
- [ ] Every Phase 3 command passes on CPU without CUDA, `torchrun`, NCCL, or a
      GPU-marked test.

**Review focus:**

- Accidental reuse of forecast costs as truth, hidden actual-process override
  paths, matched-randomness drift, and naming-only scope expansion.

## Phase 4 - Execute immutable claims

**Goal:** Execute only immutable claimed runs and create one minimal immutable
receipt before successful assistant finalization.

**Status:** complete

**Depends on:** Phase 3 - Enforce simulator-truth isolation

**Scope:**

- Add the minimal strict `RunReceipt` schema from Global Constraints,
  executor-side exclusive creation, service registration, and SUCCESS gate.
- Update the trusted-local worker to accept an experiment ID and claimed run ID,
  loads only `runs/<run-id>/run-spec.json` through `ExperimentService`, and
  rejects direct drafts, legacy experiment YAML, and out-of-band treatment
  parameters.
- Construct policy inputs only from treatment files and parameters already
  digest-bound by the frozen RunSpec.
- Revalidate the scenario and bound external inputs before allocation.
- Atomically create `receipt.json` once inside the claimed run and register it;
  SUCCESS requires that matching registered receipt.

**Out of scope:**

- Build attestation, wheel `RECORD` hashing, source-tree or dirty-diff hashing,
  per-rank evidence, GPU/distributed qualification, remote providers, plugins,
  schedulers, retries, scenario mutation, deletion, and reference workflows.

**Required reads:**

- `agent/src/experiments/run_spec.py`
- `agent/src/experiments/run_claim.py`
- `agent/src/experiments/service.py`
- `agent/src/experiments/middleware.py`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/examples/ss/dynamic_policy_inputs_driver.py`
- `inventory-lab/tests/regression/test_agent_treatment_worker.py`
- `agent/tests/test_experiment_treatment_worker.py`

**Expected write surfaces:**

- `agent/src/experiments/{run_spec,run_receipt,models,service,middleware,__init__}.py`
- `agent/src/skills/experiment-workflow/{SKILL.md,references/worker-contract.md,scripts/run_treatment.py}`
- `agent/tests/test_run_receipt.py`
- `agent/tests/{test_run_spec,test_run_claim,test_api_service}.py`
- `agent/tests/test_experiment_treatment_worker.py`
- `agent/tests/test_experiment_workflow_skill.py`
- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_middleware.py`
- `inventory-lab/examples/ss/{README.md,dynamic_policy_inputs_driver.py}`
- `inventory-lab/tests/regression/{test_agent_treatment_worker,test_installed_agent_orchestration}.py`
- `docs/agent_experiment_process.md`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Define the minimal receipt and service registration model.
2. Add exclusive receipt creation and SUCCESS gating rooted at the immutable
   claim.
3. Update the worker to load claimed snapshots only and construct policy inputs
   only from frozen treatment data.
4. Revalidate bound inputs before allocation and artifact paths before receipt
   creation.
5. Add focused tests for immutable snapshot loading, altered-input rejection,
   receipt no-overwrite/path containment, and finalization gating.
6. Update the workflow skill and process documentation to the claimed-run and
   receipt contract.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check examples/ss/dynamic_policy_inputs_driver.py tests/regression/test_agent_treatment_worker.py tests/regression/test_installed_agent_orchestration.py
uv run --directory inventory-lab python -m pytest tests/regression/test_agent_treatment_worker.py tests/regression/test_installed_agent_orchestration.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory agent python -m ruff check .
uv run --directory agent python -m pytest -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory agent python -m mypy src
uv run --directory inventory-lab python scripts/run_mypy.py
! rg -n "worker_contract_version.:.2|--experiment-config|--run-spec" agent/"src"/skills/experiment-workflow agent/"tests" inventory-lab/examples/ss inventory-lab/tests/regression/test_agent_treatment_worker.py
git diff --check
```

**Acceptance checks:**

- [ ] The worker accepts only an immutable claimed run snapshot and rejects a
      mutable draft, legacy experiment YAML, legacy arguments, unbound provider,
      or treatment data not represented in the snapshot digest.
- [ ] Input mismatches fail before simulator allocation; output mismatches fail
      before receipt creation and successful finalization.
- [ ] The receipt contains only the minimal identities in Global Constraints and
      uses the approved-plan digest captured at claim time.
- [ ] Receipt creation is exclusive and atomic, cannot overwrite an existing
      receipt, and cannot escape the claimed run directory.
- [ ] `SUCCESS` requires a registered matching receipt; pre-execution `FAIL`
      remains possible without one.
- [ ] Every Phase 4 command passes on CPU without CUDA, `torchrun`, NCCL, or a
      GPU-marked test.

**Review focus:**

- Run-claim bypasses, out-of-band treatment state, altered bound inputs, receipt
  overwrite/path escape, and false successful finalization.

## Phase 5 - Migrate selected workflows

**Goal:** Express the two selected source workflows on the new ownership model
and keep existing terminal workflows independent of the assistant.

**Status:** pending

**Depends on:** Phase 4 - Execute immutable claims

**Scope:**

- Add exactly two source-faithful agent-owned references: baseline MLP training
  with its configured post-training evaluation, and TS1 dynamic `(s, S)`
  evaluation with 1,000 episodes.
- Keep both cutover references on CPU. Document only the schema fact that
  changing agent-owned runtime values never changes scenario truth; do not add
  a CUDA launch command or claim GPU qualification in this plan.
- Omit the TS1 training configuration because evaluation mode cannot carry a
  training protocol.
- Give both references an explicit `kind: none` treatment. Move device,
  environment count, horizon, `base_seed`, `episode_seeds`,
  evaluation/training protocol, policy selection, tracking, and artifact
  routing into the reference run specs. Retain only initial inventory and
  supplier behavior from simulator files inside the scenario bundles.
- Update the `(s, S)` and MLP command-line examples to consume scenarios and
  explicit mode-owned protocols without reading a legacy experiment YAML.
- Update the maintained standalone examples to accept separate Inventory Lab
  inputs and call the same Python execution core as managed workers, without a
  standalone RunSpec or duplicate implementation.
- Add strict copyable policy, evaluation, training, and tracking examples under
  `inventory-lab/examples/configs`. The baseline and TS1 examples retain values
  only from the two selected source closures; the tiny CPU examples exist only
  to make terminal smoke validation bounded and are clearly labeled as
  validation inputs rather than reference scientific protocols.
- Keep run identity, treatment orchestration, retries, comparisons, claimed-run
  snapshots, and receipts out of the standalone CLI. A custom decision-context
  provider or treatment remains available through the Inventory Lab Python API;
  the CLI must not load arbitrary driver code or duplicate the assistant's
  digest-bound treatment contract.
- Add focused source-to-target tests for the two selected workflows.
- Fix the selected reference values as follows: baseline uses `base_seed: 42`, CPU,
  `num_envs: 256`, horizon 90, and evaluation defaults of zero warm-up plus 90
  measured steps; TS1 uses `base_seed: 42`, CPU, `num_envs: 16384`, horizon
  1095, 365 warm-up steps, and 730 measured steps. Each selected source's five
  legacy master seeds `[0, 1, 2, 3, 4]` are deterministically expanded once by
  the retained legacy seed algorithm into the exact 1,000 unique per-episode
  seeds required by `EvaluationProtocol`; those explicit lists are stored in
  the references and remain distinct from `base_seed`. No second seed mode or
  runtime expansion path is added.

**Out of scope:**

- A migration CLI, legacy-schema parser, migration receipt, old-record upgrade,
  TS2 workflow, unselected experiment manifest, or compatibility fixture.
- Additional demo/reference workflows, a unified standalone run document, a
  second execution service, arbitrary terminal driver loading, GPU commands, or
  GPU qualification.

**Required reads:**

- `inventory-lab/configs/experiments/baseline_experiment.yaml`
- `inventory-lab/configs/experiments/ts1_lead_time_evaluation_base.yaml`
- `inventory-lab/configs/runtime/compute.yaml`
- `inventory-lab/configs/policies/ss_policy.yaml`
- `inventory-lab/configs/policies/ss_policy_ts1.yaml`
- `inventory-lab/configs/simulator/gpu_batched.yaml`
- `inventory-lab/configs/simulator/ts1_lead_time_evaluation.yaml`
- `inventory-lab/configs/training/ppo_small.yaml`
- `inventory-lab/configs/training/ppo_small_ts1_multigpu_my_run1_repro.yaml`
- `inventory-lab/configs/evaluation/monte_carlo.yaml`
- `inventory-lab/configs/evaluation/monte_carlo_lead_time.yaml`
- `inventory-lab/configs/tracking/mlflow.yaml`
- `inventory-lab/examples/README.md`
- `inventory-lab/examples/ss/README.md`
- `inventory-lab/examples/ss/evaluate.py`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/evaluate.py`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`

**Expected write surfaces:**

- `inventory-lab/examples/{README.md,ss/README.md,ss/evaluate.py,mlp/train.py,mlp/evaluate.py}`
- `inventory-lab/examples/configs/{policies,evaluation,training,tracking}/**`
- `inventory-lab/tests/smoke/test_dynamic_ss_run_spec.py`
- `inventory-lab/tests/smoke/test_standalone_cli.py`
- `agent/src/reference_run_specs/**`
- `agent/pyproject.toml`
- `agent/tests/test_reference_run_specs.py`
- `README.md`
- `docs/config_schema.md`
- `docs/agent_experiment_process.md`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Author the baseline PPO train spec against the `baseline` scenario digest,
   retaining its explicit policy and post-training evaluation values.
2. Author the TS1 lead-time evaluation spec against the `ts1` scenario digest,
   excluding every training field.
3. Move tracking and artifact destinations into each agent-owned spec, keep all
   paths safe and relative to the experiment workspace, and package the two
   reference specs as agent resources.
4. Keep only the smallest caller-owned policy/protocol/tracking examples needed
   by one bounded evaluation smoke and one train-then-evaluate smoke.
5. Cut existing examples from `--experiment` to separate Inventory Lab inputs
   without introducing another execution stack.
6. Document standalone independence and library manifest versus assistant
   receipt ownership.
7. Materialize and pin the deterministic 1,000-seed expansion for both selected
   sources, then add focused source parity, strict parsing, no-agent-import, and
   bounded CPU smoke tests.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check examples tests/smoke/test_dynamic_ss_run_spec.py tests/smoke/test_standalone_cli.py
uv run --directory inventory-lab --extra torchrl python -m pytest tests/smoke/test_dynamic_ss_run_spec.py tests/smoke/test_standalone_cli.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory agent python -m ruff check .
uv run --directory agent python -m pytest -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab python examples/ss/evaluate.py --scenario baseline --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml --output-dir /tmp/inventory-lab-ss-validate --validate-only
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --scenario baseline --policy-config examples/configs/policies/mlp_cpu_smoke.yaml --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 --training-protocol examples/configs/training/cpu_smoke.yaml --post-training-evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml --output-dir /tmp/inventory-lab-mlp-train-validate --validate-only
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py --help
git diff --check
```

**Acceptance checks:**

- [ ] At cutover exactly two reference specs exist: baseline PPO train and TS1
      dynamic `(s, S)` evaluate.
- [ ] A wheel built from `agent/` contains both reference run specs and they
      reload through the same strict `RunSpec` parser used for production.
- [ ] Baseline training selects the MLP/action decoder and retains its configured
      post-training evaluation.
- [ ] Baseline MLP training owns explicit observation, normalization, model, and
      action-decoder values; serialized-policy evaluation rejects any conflicting
      copy outside the policy bundle.
- [ ] Cross-policy comparison composes separate run identities in orchestration;
      no reference spec carries the removed `compare_against` declaration.
- [ ] TS1 evaluation and demo specs contain no training or neural action-decoder
      fields.
- [ ] The retained run values match only the two selected manifests and their
      direct references; no TS2 or other experiment config is translated.
- [ ] Policy, runtime, protocols, tracking, and artifact routes never appear in
      simulator scenarios. Their values are agent-owned in managed RunSpecs and
      caller-owned in standalone CLI arguments or copyable example YAMLs.
- [ ] Every reference has `treatment.kind: none`; `base_seed` and
      `episode_seeds` remain distinct; each reference contains 1,000 unique
      explicit episode seeds matching the selected source's deterministic
      five-master-seed expansion.
- [ ] All three user-facing CLIs run from the terminal with `AGENT_ROOT` unset
      and no assistant process or import; none accepts `--experiment`, an agent
      `run.yaml`, or an agent reference RunSpec.
- [ ] A bounded CPU smoke trains an MLP through the terminal, reloads its policy
      bundle in the terminal evaluation command, and executes dynamic `(s, S)`
      evaluation; each run writes only the documented Inventory Lab manifest
      and outputs below its explicit temporary output directory.
- [ ] The CLI adapters and managed workers share Inventory Lab model and
      execution APIs; there is no aggregate standalone run schema or duplicate
      train/evaluate implementation.
- [ ] Standalone policy/protocol/tracking files parse through strict Inventory
      Lab models, are documented as caller-owned examples, and cannot be loaded
      as scenario inputs or treated as package defaults.
- [ ] No migration CLI, legacy-schema parser, or migration receipt is present.
- [ ] Documentation shows that scaling a future run changes only agent-owned
      runtime values and launcher inputs for managed runs, or caller-supplied
      runtime arguments for standalone runs; it does not fork scenario truth or
      add rank-local fields to RunSpec.
- [ ] Every Phase 5 command passes on CPU without CUDA, `torchrun`, NCCL, or a
      GPU-marked test.

**Review focus:**

- Accidental carryover of TS1 training fields, recreation of composite
  experiment configuration, duplicate execution stacks, assistant imports from
  standalone code, and command documentation drift.

## Phase 6 - Complete clean cutover

**Goal:** Remove the legacy configuration surface and finish repository-wide
documentation, packaging, and validation on the new contracts only.

**Status:** pending

**Depends on:** Phase 5 - Migrate selected workflows

**Scope:**

- Remove legacy experiment config models, loaders, component assembly, device
  sentinel, execution flags, and compatibility-only internal paths.
- Remove the entire old `inventory-lab/configs` tree after proving every
  retained selected semantic input exists under
  `inventory-lab/src/scenarios` and every selected workflow exists under
  `agent/src/reference_run_specs` for managed execution and as separate
  caller-owned protocol examples under `inventory-lab/examples/configs` for
  standalone execution. Existing unrelated TS2 assets are not migrated by this
  plan.
- Update exports, package data, tests, skills, root documentation, architecture
  documentation, configuration documentation, and repository `AGENTS.md`
  governance to expose only the new boundary and document the intentional
  breaking change.
- Add one representative strict-schema rejection test for legacy top-level
  experiment keys.
- Replace source-dependent parity fixtures with stable scenario digests plus
  focused graph identity and key semantic assertions before deleting sources.
- Confirm no runtime import or documentation command references a removed path
  or public API.

**Out of scope:**

- Legacy loader aliases, record conversion, generic config migration, automatic
  registry deletion, any GPU execution or qualification, policy algorithm
  changes, simulator semantic changes, and external project writes.
- Historical experiment-record deletion, mutation, or inferred-path upgrade.

**Required reads:**

- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/__init__.py`
- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `agent/AGENTS.md`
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
- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `agent/AGENTS.md`
- `README.md`
- `docs/**`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Inventory all old imports, paths, documentation references, and package data
   entries without expanding the selected translation scope.
2. Remove old APIs and config trees only after the two cutover scenarios and
   two cutover reference run specs are present, and after standalone example configs reload
   through their owning Inventory Lab models.
3. Replace source-dependent parity tests with stable scenario identity and
   focused semantic assertions, then remove the old configuration tree.
4. Add one representative strict-schema rejection for the removed experiment
   shape.
5. Update exports, packaging, skills, `AGENTS.md` governance, and breaking-change
   documentation.
6. Run focused tests, full CPU suites, static checks, CLI help checks, and
   repository-wide searches for obsolete names.
7. Hand off for fresh repository-wide independent review and repair before
   final validation.

**Validation commands:**

```bash
uv run ruff check inventory-lab/src inventory-lab/tests inventory-lab/examples agent/src agent/tests agent/scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory agent python -m mypy src
uv run --directory inventory-lab python -m pytest -m "not gpu and not multi_gpu and not slow and not live" -q -p no:cacheprovider
uv run --directory agent python -m pytest -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab --extra torchrl python -m pytest tests/smoke/test_standalone_cli.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab python examples/ss/evaluate.py --scenario baseline --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml --output-dir /tmp/inventory-lab-ss-validate --validate-only
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --scenario baseline --policy-config examples/configs/policies/mlp_cpu_smoke.yaml --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 --training-protocol examples/configs/training/cpu_smoke.yaml --post-training-evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml --output-dir /tmp/inventory-lab-mlp-train-validate --validate-only
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py --help
uv lock --check
! rg -n "ExperimentConfig|load_experiment|ExperimentComponents|load_experiment_components|configs[/]experiments|--experiment[ =]" AGENTS.md inventory-lab/AGENTS.md agent/AGENTS.md inventory-lab/src inventory-lab/examples agent/"src" README.md docs
git diff --check
```

**Acceptance checks:**

- [ ] The obsolete-name search returns no source, skill, example, documentation,
      governance, or command reference.
- [ ] Old config paths and public API exports are absent; strict new schemas
      reject old top-level keys without aliases, translation, or fallback.
- [ ] The old `inventory-lab/configs` tree is absent; the only packaged
      simulator scenarios in the cutover catalog are `baseline` and `ts1`.
- [ ] Permanent tests pin scenario digests, graph identities, and focused key
      semantics without importing the old loader or source tree.
- [ ] Reference and production RunSpecs are agent-owned and contain all managed
      orchestration configuration. Standalone policy/protocol/tracking examples
      remain Inventory Lab inputs owned by their terminal or Python caller and
      are never loaded by the simulator scenario loader.
- [ ] Inventory Lab can be used from Python and through all three example CLIs
      without the assistant package, process, state root, RunSpec, or receipt;
      the standalone path emits only its library manifest and requested outputs.
- [ ] Retired configuration assets are not packaged as scenarios or reference
      RunSpecs; unrelated existing distributed capability is not intentionally
      changed.
- [ ] Historical experiment-registry records remain inspectable and are not
      rewritten during startup; trusted execution requires a claimed v1
      RunSpec snapshot.
- [ ] User-facing documentation identifies the retained scenarios, removed
      APIs, absence of migration tooling, new installed-consumer entry points,
      deliberate compatibility break, standalone independence, and CPU-only
      validation boundary.
- [ ] Full CPU tests, Ruff, Mypy, CLI checks, and package-data checks pass.
- [ ] No baseline, phase, final, or review command invokes `nvidia-smi`,
      `torchrun`, CUDA, NCCL, or tests marked `gpu` or `multi_gpu`.
- [ ] Fresh repository-wide review reports no correctness findings.

**Review focus:**

- Missed legacy consumers, accidental retained-scenario semantic deletion,
  package-data drift, cross-project ownership violations, hidden standalone
  dependency on agent state, duplicate execution stacks, and config fallback.

## Final Validation Commands

Run from the repository root after every phase and the independent final review
are complete:

```bash
uv run ruff check inventory-lab/src inventory-lab/tests inventory-lab/examples agent/src agent/tests agent/scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory agent python -m mypy src
uv run --directory inventory-lab python -m pytest -m "not gpu and not multi_gpu and not slow and not live" -q -p no:cacheprovider
uv run --directory agent python -m pytest -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab --extra torchrl python -m pytest tests/smoke/test_standalone_cli.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab python examples/ss/evaluate.py --scenario baseline --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml --output-dir /tmp/inventory-lab-ss-validate --validate-only
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --scenario baseline --policy-config examples/configs/policies/mlp_cpu_smoke.yaml --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 --training-protocol examples/configs/training/cpu_smoke.yaml --post-training-evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml --output-dir /tmp/inventory-lab-mlp-train-validate --validate-only
uv run --directory inventory-lab --extra torchrl python examples/mlp/train.py --help
uv run --directory inventory-lab --extra torchrl python examples/mlp/evaluate.py --help
uv lock --check
! rg -n "ExperimentConfig|load_experiment|ExperimentComponents|load_experiment_components|configs[/]experiments|--experiment[ =]" AGENTS.md inventory-lab/AGENTS.md agent/AGENTS.md inventory-lab/src inventory-lab/examples agent/"src" README.md docs
.venv/bin/python /Users/jcoupe/.agents/skills/implement-plan/scripts/lint_plan.py plans/config-ownership-migration.md --repository-root .
git diff --check
```
