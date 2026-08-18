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

**Current Phase:** Phase 2 - Add agent-owned run specifications

**Status:** pending

**Next Phase:** Phase 3 - Separate decision context from transition truth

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
- This intentional public-API break advances both workspace projects to version
  `0.2.0`. `inventory-lab-assistant` has one explicit
  `inventory-lab==0.2.0` runtime
  dependency and imports its scenario, runtime, and protocol models rather than
  copying them. Inventory Lab never imports the assistant. The dependency must
  work in the workspace and when both projects are installed from wheels.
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
  code. The existing TS2 topology is retained only as an unpackaged test fixture
  under `inventory-lab/tests/fixtures/scenarios/ts2`; it proves the loader and
  simulator remain topology-generic but is not a catalog entry or reference
  workflow. Workspace-local scenarios use a path relative to `run.yaml` and the
  same bundle digest algorithm without joining the built-in catalog.
- `RunSpec` schema version 1 is strict and uses a discriminated `mode` of
  `evaluate` or `train`. Standalone simulator and environment smoke code calls
  Inventory Lab APIs directly and does not create a third public `simulate`
  mode without an action-source contract. A RunSpec contains metadata,
  `base_seed`, a scenario reference and digest, a discriminated policy
  selection, runtime shape, the mode-owned protocol, tracking, a digest-bound
  treatment specification, and safe relative artifact metadata. It contains no
  simulator truth.
- Standalone terminal commands use separate inputs instead of a composite run
  document. Every example CLI accepts exactly one of `--scenario <built-in-id>`
  or `--scenario-path <bundle-root>`, plus explicit `--device`, `--num-envs`,
  `--world-size`, `--horizon`, `--base-seed`, and `--output-dir` values. Dynamic
  `(s, S)` evaluation and fresh MLP training require
  `--policy-config <yaml>`. Evaluation accepts
  `--evaluation-protocol <yaml>`; serialized MLP evaluation additionally
  requires `--policy-bundle <path>`. Training accepts
  `--training-protocol <yaml>`, optional
  `--post-training-evaluation-protocol <yaml>`, and optional
  `--resume-checkpoint <path>`. Tracking is opt-in through
  `--tracking-config <yaml>`. The `--validate-only` flag switches any of the
  three CLIs into full input resolution and validation without simulator
  allocation, training, tracking, or filesystem writes. Protocol and tracking
  YAMLs are strict, user-owned serializations of Inventory Lab's public models,
  not simulator scenarios or legacy experiment configurations.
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
- A treatment specification records a stable treatment ID, strict canonical
  JSON parameters, a safe workspace-relative decision-context driver path and
  SHA-256 digest, optional decision-context schedule paths and digests, optional
  action-metric-mask data and digest, and resolved metadata. A no-treatment run
  uses an explicit `kind: none` variant. No provider, driver argument, or
  treatment parameter may affect execution without changing RunSpec identity.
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
- Retiring the old multi-GPU and scale-out YAML files does not remove
  distributed capability. Environment construction, training, evaluation,
  episode sharding, named random streams, checkpointing, tracking, and artifact
  ownership must remain world-size aware. Rank 0 alone writes user-facing
  outputs, trackers, checkpoints, policy bundles, and the authoritative receipt;
  every rank validates the same RunSpec and scenario digest before allocation.
  Future single-node multi-GPU or launcher-managed multi-node runs use the same
  RunSpec schema by changing runtime values, not simulator scenarios.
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
- Repository-local `src/<slug>` and `plans/<slug>.md` remain version-controlled
  implementation and plan sources. Run outputs, receipts, checkpoints, and
  reports live under the same agent-owned experiment workspace as `run.yaml`;
  no new execution artifact is written under repository-local `runs/` or
  source directories. Finalization never deletes or clears the repository plan
  path from the experiment record.
- Each workspace contains exactly `run.yaml`, optional workspace-local
  `scenarios/`, `runs/`, and `reports/` at its root. Run-spec artifact paths are
  strict relative paths resolving inside `runs/` or `reports/`; receipts and
  checkpoints are run outputs, not sibling roots.
- `run.yaml` is a mutable draft only. Before execution, `ExperimentService`
  atomically claims a new absent `runs/<run-id>/` directory, validates every
  referenced input, captures the exact approved-plan digest, and writes the
  canonical RunSpec bytes once to `runs/<run-id>/run-spec.json`. That snapshot
  is exclusive, immutable, and the sole RunSpec authority for that execution.
  Later edits to `run.yaml` require a new run ID and cannot change, resume, or
  finalize a claimed run. A receipt embeds the canonical RunSpec data as well as
  its digest so historical runs remain reconstructible.
- The trusted managed-worker CLI transports only the experiment ID and claimed
  run ID. The worker loads the immutable `run-spec.json` through
  `ExperimentService`, verifies it, and passes its nested Inventory Lab model
  values to Python APIs in process. Agent-owned parameters are not expanded
  into worker CLI flags, and the simulator never reads agent state itself.
- New experiment records require workspace and run-spec paths in addition to
  the existing source, plan, run-output, and report paths. Historical assistant
  records remain loadable and inspectable through the same `Experiment` model;
  they are not rewritten, deleted, or given synthesized paths. An explicit
  `attach_experiment_workspace` service operation may add caller-supplied,
  validated workspace and run-spec paths to a nonterminal historical record; it
  never infers paths or runs during startup. Code-development dispatch remains
  available before a RunSpec is frozen, but every trusted execution worker and
  successful finalization requires an immutable claimed-run snapshot.
- Run-spec writes go through `ExperimentService`, validate before mutation,
  use an exclusive temporary file in the target directory, atomically replace
  `run.yaml`, and never expose secret values. No runtime component writes the
  private registry directly.
- A workspace-local scenario is accepted only as a complete caller-authored
  bundle. `ExperimentService` may atomically install and validate that complete
  bundle but cannot patch semantic fields, derive an actual-cost variant, or
  compose simulator truth. Any actual-cost variant must exist, validate, and be
  digest-bound before the run is claimed.
- The legacy public APIs `ExperimentConfig`, `load_experiment`,
  `ExperimentComponents`, `load_experiment_components`, `PolicyInputs`, and
  `PolicyInputProvider` have no final compatibility aliases. Existing call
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
  receipt records the embedded canonical RunSpec and digest, scenario digest,
  Inventory Lab distribution version and installed-distribution identity,
  repository Git SHA plus a canonical dirty-diff digest when applicable,
  compiled graph ID and `compiler_version`, source-tree and frozen
  approved-plan digests, treatment/driver/schedule/mask digests, every input
  policy-bundle or resume-checkpoint digest, and produced artifact paths and
  SHA-256 digests plus resolved `world_size` and ordered per-rank execution
  evidence. For an installed wheel, distribution identity is SHA-256 over its
  sorted `RECORD` entries and referenced installed-file bytes; editable/source
  installs instead record resolved source root, Git SHA, and canonical dirty
  diff digest without reading secrets or untracked files outside approved source
  surfaces.
  Missing or mismatched input identity blocks execution before simulator
  allocation; missing or mismatched output identity blocks successful
  finalization. Receipt creation is atomic and never overwrites an existing run
  receipt. Standalone Inventory Lab examples retain their library-owned manifest
  contract and do not write assistant receipts.
- The receipt's approved-plan digest is copied from the immutable run claim; it
  is SHA-256 over the plan's exact bytes at claim time and is never recomputed
  from later phase-status or plan-bookkeeping edits.
  Source-tree identity uses the scenario digest framing over every regular file
  below the experiment `src/<slug>` directory, sorted by POSIX-relative path;
  it excludes only `__pycache__` directories, `*.pyc`, and `.DS_Store`, and
  rejects symlinks. Produced artifacts are recorded individually by safe
  run-relative path and exact-file SHA-256 rather than by directory timestamp or
  size.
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
- This plan is implemented and validated on CPU only. CPU tests and pure/static
  launcher-environment, device-string, distributed-shape, global/local
  environment batch, global/local PPO minibatch, episode-sharding, per-rank
  evidence aggregation, rank-failure, and rank-0 ownership tests define
  completion. Tests may validate `cuda` strings and synthetic launcher mappings
  but must not initialize CUDA, NCCL, `torch.distributed`, or allocate a CUDA
  tensor. No baseline, phase, final, review, or deferred gate may require a GPU,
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
- Copy the existing TS2 topology and the minimum semantic companions needed by
  its maintained structural tests to
  `inventory-lab/tests/fixtures/scenarios/ts2`; load it only by explicit test
  path and never add it to package data or the built-in catalog.
- Make the maintained TS2 structural and rollout fixtures explicitly CPU-only;
  do not dynamically add CUDA to an unmarked fixture when CUDA happens to be
  visible. Existing GPU-marked tests may remain but are never selected by this
  plan.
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
- `inventory-lab/configs/networks/test_structure_2`
- `inventory-lab/configs/demand/normal_iid_ts2.yaml`
- `inventory-lab/configs/lead_times/fixed_ts2.yaml`
- `inventory-lab/configs/costs/ts2_costs.yaml`
- `inventory-lab/configs/policies/ss_policy_ts2.yaml`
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
- `inventory-lab/tests/fixtures/scenarios/ts2/**`
- `inventory-lab/tests/performance/test_ts2_structure.py`
- `inventory-lab/tests/conftest.py`
- `inventory-lab/tests/unit/test_observations.py`
- `inventory-lab/tests/README.md`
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
5. Relocate TS2 to the unpackaged test-fixture tree and update its existing
   structural tests to exercise generic path-based loading without treating it
   as a cutover translation source.
6. Add exact graph/tensor parity, schema-version rejection, negative validation,
   digest, public-export, catalog-extension, and installed-package resource
   tests. Translation parity remains limited to the baseline and TS1 sources.
7. Package the scenario resources and document the scenario boundary and cost
   precedence.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check src/config/scenario.py src/config tests/unit/test_scenario_config.py tests/unit/test_scenario_catalog.py tests/unit/test_selected_scenario_parity.py tests/regression/test_packaged_scenarios.py tests/performance/test_ts2_structure.py tests/unit/test_observations.py tests/unit/test_config.py
uv run --directory inventory-lab python -m pytest tests/unit/test_scenario_config.py tests/unit/test_scenario_catalog.py tests/unit/test_selected_scenario_parity.py tests/regression/test_packaged_scenarios.py tests/performance/test_ts2_structure.py tests/unit/test_observations.py tests/unit/test_config.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] The cutover catalog contains exactly `baseline` and `ts1`; each loads by
  ID and returns a stable computed digest without a self-declared digest
  field.
- [ ] Missing and unknown `ScenarioConfig.schema_version` values are rejected;
      schema version 1 is independent of catalog schema version 1.
- [ ] Built-in reference validation accepts a safe synthetic future ID without
      a code or schema edit, rejects unsafe IDs before lookup, and a catalog
      fixture containing a third valid bundle resolves through the same generic
      catalog path used by `baseline` and `ts1`.
- [ ] A wheel built from `inventory-lab/` contains both scenario bundles and a
      fresh process can load them by ID without a repository `configs/` tree.
- [ ] Reordering directory enumeration does not change a bundle digest.
- [ ] File-byte, relative-path, symlink, traversal, and cross-scenario changes
      are rejected or change identity as specified.
- [ ] Graph, demand, lead-time, objective, initial inventory, and supplier
      semantics match the selected baseline and TS1 source compositions.
- [ ] No TS2 or unselected experiment value is copied into a scenario bundle.
- [ ] TS2 remains runnable through the generic path loader from
      `tests/fixtures/scenarios/ts2`, is absent from built wheel package data,
      and preserves its maintained dimension and structural assertions. Its
      unmarked fixture is fixed to CPU and cannot allocate CUDA even when CUDA
      is visible.
- [ ] Scenario APIs contain no device, batch, horizon, seed, policy, training,
      evaluation, tracking, or artifact fields.
- [ ] Adding a future built-in requires only a valid scenario bundle, one
      catalog entry, parity/semantic tests, and package-data coverage; it does
      not require a RunSpec schema change, loader branch, or legacy experiment
      YAML.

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
- Separate pure launcher resolution from hardware initialization. The pure
  resolver validates standard launcher variables against `world_size`, derives
  `local_num_envs` and local PPO minibatch size, selects the intended
  `cuda:<LOCAL_RANK>` string for distributed CUDA runs, and exposes rank-0
  ownership without importing or initializing `torch.distributed`. The existing
  hardware initializer consumes that resolved contract at runtime but is not
  invoked by this plan's tests.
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
  measurement, KPI, distributed sharding, bundle, and checkpoint behavior.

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
- `inventory-lab/tests/unit/test_distributed_runtime.py`
- `inventory-lab/tests/unit/test_env_factory.py`
- `inventory-lab/tests/regression/test_evaluation.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Define strict runtime and mode-owned protocol models with cross-field
   validation for horizon windows, device/world-size combinations, global
   environment-batch divisibility, global PPO-minibatch divisibility, and
   nonempty per-rank evaluation episode assignment.
2. Define strict policy-construction and tracking models with no scenario truth,
   agent identity, treatment, retry, comparison, or provenance fields; tracking
   destinations remain explicit caller-owned values in the tracking model.
3. Implement pure launcher-environment resolution, local environment and
   minibatch derivation, intended local CUDA device-string selection, rank-0
   ownership, and mismatch failures. Keep hardware initialization behind the
   existing runtime boundary and do not invoke it in validation.
4. Add explicit scenario-based environment assembly alongside current internal
   callers.
5. Refactor Monte Carlo evaluation and reporting to use the new protocol.
6. Remove evaluation's dependency on `training.action`.
7. Move observation and neural action contracts into MLP construction and
   policy bundles; reject bundle/scenario graph and conflicting caller-supplied
   values before environment allocation.
8. Prove direct Python construction and CPU evaluation work without importing
   an agent model or reading agent state.
9. Add CPU evaluation, policy-bundle, window, seed, launcher-mismatch,
   distributed-shape, sharding, and rank-0 write-ownership tests.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check src/config src/envs src/evaluation examples/ss examples/mlp tests/unit/test_config.py tests/unit/test_runtime_config.py tests/unit/test_distributed_runtime.py tests/unit/test_env_factory.py tests/regression/test_evaluation.py tests/unit/test_torchrl_native_mlp_model.py
uv run --directory inventory-lab python -m pytest tests/unit/test_config.py tests/unit/test_runtime_config.py tests/unit/test_distributed_runtime.py tests/unit/test_env_factory.py tests/regression/test_evaluation.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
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
- [ ] A 20,000-episode evaluation protocol remains distinct from `num_envs`.
- [ ] CPU and CUDA run values can coexist without changing shared scenario
      files.
- [ ] Invalid horizon windows, non-divisible environment batches, non-divisible
      PPO minibatches, and empty per-rank evaluation assignments fail before
      environment allocation.
- [ ] `world_size > 1` rejects `cpu` and explicit `cuda:<ordinal>`, requires
      matching `RANK`/`LOCAL_RANK`/`WORLD_SIZE`, derives the expected local
      batches, and purely resolves each process's intended launcher-assigned
      CUDA ordinal without CUDA or process-group initialization.
- [ ] CPU-only tests prove global episode assignment and named random streams
      are invariant to world size, each episode is assigned exactly once, and
      only rank 0 claims filesystem, tracker, checkpoint, bundle, and receipt
      writes.
- [ ] MLP bundles preserve and validate their observation layout,
      normalization state, model architecture, and action decoder; dynamic
      `(s, S)` protocols contain none of those neural fields.
- [ ] Every Phase 1 validation command completes with CUDA unavailable and does
      not execute tests marked `gpu` or `multi_gpu`.
- [ ] Existing seed assignment, warm-up, measurement, KPI, and artifact shapes
      remain unchanged.

**Review focus:**

- Hidden fallbacks to legacy experiment or training config, action double
  decoding, launcher mismatch, rank-local values leaking into RunSpec,
  distributed global/local batch confusion, duplicate episode assignment,
  non-rank-0 writes, and seed drift.

## Phase 2 - Add agent-owned run specifications

**Goal:** Persist strict run-specification drafts in a dedicated agent-state
workspace and freeze one immutable canonical snapshot for each claimed run.

**Status:** pending

**Depends on:** Phase 1 - Decouple runtime and run protocols

**Scope:**

- Add strict `RunSpec` schema version 1 and discriminated mode models that
  compose Inventory Lab scenario-reference, runtime, protocol,
  policy-construction, and tracking models with agent-owned identity,
  treatment, provenance, and artifact-routing fields.
- Support only `evaluate` and `train` modes with the exact policy,
  observation/action, `base_seed`, `episode_seeds`, and mode constraints in
  Global Constraints; reject the legacy and speculative `simulate` shapes.
- Declare the one-way `inventory-lab-assistant` runtime dependency on
  `inventory-lab==0.2.0`, advance both packages to `0.2.0`, and add an assistant
  `torchrl` extra using `inventory-lab[torchrl]==0.2.0`. Add isolated-wheel tests
  that install the base wheels and the training extra, construct and validate a
  synthetic RunSpec through installed APIs, and import Inventory Lab's TorchRL
  adapter without the workspace checkout on `sys.path`.
- Support bundled scenario references by ID and workspace scenario references
  by safe relative path; require and verify the scenario digest in both cases.
- Compute the canonical RunSpec digest and bind the treatment, decision-context
  driver/schedules/mask, input policy bundles, and resume checkpoints exactly
  where the selected mode permits them.
- Add `EXPERIMENT_WORKSPACE_ROOT` under repository-specific agent state without
  placing user artifacts inside `EXPERIMENT_STORE`.
- Extend new experiment records with required workspace and run-spec paths while
  retaining load-only inspectability for historical records that lack them.
- Make new experiment creation atomically claim its workspace directory while
  creating repository source and plan locations and workspace-owned `runs/`
  and `reports/` locations as one rollback-safe operation. Do not relocate,
  rewrite, or infer paths for historical records.
- Preserve repository plan files and their record paths through success and
  failure finalization; reports move to the workspace without deleting the
  approved plan or writing a report under repository source.
- Add service and manager-tool operations to validate and atomically write a
  complete `run.yaml`; expose validation errors without partial writes.
- Add `claim_run` to atomically create `runs/<run-id>/run-spec.json`, capture the
  approved-plan digest, verify every declared input, and persist a run claim.
  The snapshot cannot be replaced, and resume/finalization addresses the claim
  rather than the current draft.
- Add explicit `attach_experiment_workspace` and complete-bundle installation
  operations with the non-inference and semantic-ownership limits in Global
  Constraints. Do not gate ordinary code-development dispatch; trusted worker
  execution is gated by `claim_run` in Phase 4.

**Out of scope:**

- Receipt schema or registration, treatment-worker cutover, selected
  reference-workflow authoring, automatic historical-record conversion,
  registry deletion, and Dashboard redesign.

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
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Advance both packages to `0.2.0`, add the explicit assistant base and
   TorchRL-extra dependencies, and add isolated-wheel validation.
2. Define strict evaluate/train run-spec models, policy and treatment
   discriminants, canonical identity, input digests, and mode-dependent
   validation.
3. Add the repository-specific experiment workspace root.
4. Extend new experiment records with required workspace paths while preserving
   read-only inspection of historical records without synthesizing fields.
5. Update creation preflight and rollback so no partial workspace, source, or
   plan tree remains after failure.
6. Update finalization to preserve the repository plan and write new reports
   only under the experiment workspace.
7. Add atomic draft validation/write, complete local-scenario installation,
   explicit historical attachment, and immutable run-claim service/tool
   surfaces.
8. Add tests for draft replacement, claim exclusivity, post-claim draft edits,
   immutable canonical reconstruction, approved-plan capture, historical
   attachment, collisions, rollback, path containment, treatment and input
   digests, modes, and artifact locations.
9. Document dependency direction, state-root ownership, the intentional public
   break, and the manager workflow.

**Validation commands:**

```bash
uv run --directory agent python -m ruff check .
uv run --directory agent python -m pytest -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory agent python -m mypy src
uv lock --check
git diff --check
```

**Acceptance checks:**

- [ ] New workspaces resolve under
      `$AGENT_ROOT/projects/<repo-key>/experiment-workspaces` and not under the
      registry directory.
- [ ] Each workspace resolves `run.yaml`, optional `scenarios/`, `runs/`, and
      `reports/` as its only root-level contract paths.
- [ ] Both wheels report version `0.2.0`; the assistant base wheel declares
      `inventory-lab==0.2.0`, its TorchRL extra declares
      `inventory-lab[torchrl]==0.2.0`, and isolated base/training-extra installs
      validate a synthetic RunSpec and import the Inventory Lab TorchRL adapter
      outside the checkout.
- [ ] Canonically equivalent RunSpecs have the same digest; a field change,
      treatment parameter, driver/schedule/mask byte change, policy-bundle byte
      change, resume-checkpoint byte change, traversal, or symlink changes or
      invalidates the bound identity before a run claim.
- [ ] Historical registry records without workspace fields still deserialize
      and remain inspectable without mutation; only an explicit attachment can
      add supplied paths to a nonterminal record, and startup performs no write.
- [ ] Run-spec validation failure writes no `run.yaml` and changes no registry
      record.
- [ ] A valid write is atomic, updates `run_spec_path`, and returns the verified
      scenario identity.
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
- [ ] A complete local scenario bundle can be installed only through the
      service after Inventory Lab validation; the service cannot patch or
      derive scenario semantics.
- [ ] Every Phase 2 command passes on CPU without CUDA, `torchrun`, NCCL, or a
      GPU-marked test.

**Review focus:**

- Dependency direction and versioning, registry/service ownership,
  historical-record immutability, run-snapshot reconstructibility, approved-plan
  capture timing, rollback completeness, identity canonicalization, symlink and
  traversal safety, atomic replacement, and accidental persistence of secrets.

## Phase 3 - Separate decision context from transition truth

**Goal:** Ensure policy-visible decision context cannot mutate actual simulator
processes or charged costs across simulator, policy, environment, and evaluation
APIs.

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
- Rename simulator-facing cost context as cost forecasts and reject any API
  path that attempts to pass actual-process or charged-cost overrides through a
  decision-context provider.

**Out of scope:**

- Worker-contract migration, receipt creation, serialized remote providers,
  arbitrary plugins, production schedulers, automatic retries, or actual
  scenario mutation.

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

- `inventory-lab/src/sim/{decision_context,state,transition,rollout,costs,__init__}.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/policies/dynamic_ss.py`
- `inventory-lab/src/envs/{factory,vec_env,torchrl_env,observations}.py`
- `inventory-lab/src/training/policy_adapters.py`
- `inventory-lab/src/evaluation/{runner,monte_carlo,manifest}.py`
- `inventory-lab/examples/ss/dynamic_policy_inputs_driver.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/tests/unit/test_decision_context.py`
- `inventory-lab/tests/unit/test_policy_inputs.py`
- `inventory-lab/tests/unit/{test_buffers,test_costs,test_dynamic_ss_policy,test_env_factory,test_forecast_monte_carlo_api,test_kpi,test_observations,test_rollout_forecast,test_rollout_randomness,test_sim_state,test_torchrl_env,test_transition,test_vec_env}.py`
- `inventory-lab/tests/property/{test_invariants,test_property}.py`
- `inventory-lab/tests/regression/{test_agent_treatment_worker,test_evaluation,test_forecast_monte_carlo_pairing,test_installed_agent_orchestration}.py`
- `inventory-lab/tests/performance/test_ts1_structure.py`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Add decision-context models, provider protocol, validation, and configured
   default construction.
2. Change transition cost input to actual `CostModule` parameters.
3. Update state, rollout, environment, observation, training-adapter,
   evaluation, policy-bundle, and dynamic-policy call sites and remove old
   public names atomically.
4. Add tests proving forecast changes can change actions while actual process
   samples and charged cost tensors remain fixed.
5. Update every Inventory Lab source, example, and test consumer of the removed
   public names; Phase 4 owns the assistant worker and skill consumers.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m ruff check src tests examples/ss examples/mlp/policy
uv run --directory inventory-lab python -m pytest tests/unit/test_decision_context.py tests/unit/test_buffers.py tests/unit/test_costs.py tests/unit/test_dynamic_ss_policy.py tests/unit/test_env_factory.py tests/unit/test_forecast_monte_carlo_api.py tests/unit/test_kpi.py tests/unit/test_observations.py tests/unit/test_rollout_forecast.py tests/unit/test_rollout_randomness.py tests/unit/test_sim_state.py tests/unit/test_transition.py tests/unit/test_vec_env.py tests/property/test_invariants.py tests/property/test_property.py tests/regression/test_evaluation.py tests/regression/test_forecast_monte_carlo_pairing.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab --extra torchrl python -m pytest tests/unit/test_torchrl_env.py -m "not gpu and not multi_gpu" -q -p no:cacheprovider
uv run --directory inventory-lab python scripts/run_mypy.py
! rg -n "PolicyInputs|PolicyInputProvider|policy_inputs|policy_input_provider" inventory-lab/src inventory-lab/tests inventory-lab/examples
git diff --check
```

**Acceptance checks:**

- [ ] Transition code has no read from decision-context cost forecasts when
      calculating charged costs or reward.
- [ ] Demand and lead-time forecast treatments leave named actual random streams
      and realizations unchanged under matched seeds.
- [ ] Cost-forecast treatments may change dynamic-policy actions but cannot
      directly change charged cost tensors.
- [ ] The obsolete decision-context-name search returns no source, test, skill,
      example, or command reference inside Inventory Lab after the atomic
      cutover.
- [ ] Every Phase 3 command passes on CPU without CUDA, `torchrun`, NCCL, or a
      GPU-marked test.

**Review focus:**

- Information leakage, accidental reuse of forecast costs as truth, hidden
  actual-process override paths, and matched-randomness drift.

## Phase 4 - Bind workers and immutable receipts

**Goal:** Execute only immutable claimed runs and produce a reconstructible,
digest-complete receipt before successful assistant finalization.

**Status:** pending

**Depends on:** Phase 3 - Separate decision context from transition truth

**Scope:**

- Add strict `RunReceipt` schema version 1, executor-side exclusive atomic
  creation, service-side registration, and the success-finalization gate.
- Upgrade the trusted-local treatment worker and maintained schedule driver to
  contract version 3. The worker accepts an experiment ID and claimed run ID,
  loads only `runs/<run-id>/run-spec.json` through `ExperimentService`, and
  rejects direct `run.yaml`, legacy experiment YAML, version-2 arguments, and
  out-of-band treatment/provider parameters.
- Construct the decision-context driver/provider only from the digest-bound
  treatment specification. Rename cost schedules as forecast schedules and
  reject actual-process or actual-cost overrides.
- Verify the frozen approved-plan digest and every scenario, source, treatment,
  driver, schedule, mask, policy-bundle, and checkpoint input before simulator
  allocation. Verify every declared output before successful completion.
- Implement the installed-distribution and editable/source provenance rules in
  Global Constraints. Canonical dirty-diff identity hashes `git diff --binary
  --no-ext-diff HEAD -- <approved-paths>` bytes plus sorted untracked approved
  source-file path/content framing; it never hashes `.env`, credentials, agent
  state, or paths outside the approved source surface.
- Embed the canonical RunSpec data and ordered per-rank evidence in the receipt.
  CPU execution emits exactly rank 0/world size 1 evidence. Pure CPU tests cover
  deterministic synthetic multi-rank ordering, complete-rank requirements,
  duplicate/missing rank rejection, rank-failure rejection, and rank-0-only
  receipt ownership without initializing a process group.
- Preserve pairing, named random streams, manifest provenance, absent-output
  ownership, retry-as-new-run-ID behavior, strict JSON, and validate-only
  no-write behavior.

**Out of scope:**

- GPU or distributed process launch, remote providers, arbitrary plugins,
  production schedulers, automatic retries, actual scenario mutation, registry
  deletion, and selected reference workflows.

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

- `agent/src/experiments/{run_receipt,models,service,middleware,__init__}.py`
- `agent/src/skills/experiment-workflow/{SKILL.md,references/worker-contract.md,scripts/run_treatment.py}`
- `agent/tests/test_run_receipt.py`
- `agent/tests/test_experiment_treatment_worker.py`
- `agent/tests/test_experiment_workflow_skill.py`
- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_middleware.py`
- `inventory-lab/examples/ss/dynamic_policy_inputs_driver.py`
- `inventory-lab/tests/regression/{test_agent_treatment_worker,test_installed_agent_orchestration}.py`
- `docs/agent_experiment_process.md`
- `plans/config-ownership-migration.md`

**Implementation order:**

1. Define the strict receipt, installed/editable software provenance, canonical
   dirty-diff, per-rank evidence, artifact, and service-registration models.
2. Add exclusive executor receipt creation and service registration/finalization
   gates rooted at the immutable run claim.
3. Upgrade the worker CLI and driver contract to claimed-run-only version 3 and
   build decision context exclusively from the bound treatment specification.
4. Verify all inputs before allocation and all outputs before receipt creation;
   keep validate-only write-free and retry output roots absent.
5. Add focused CPU tests for identity changes, plan-capture stability after plan
   bookkeeping edits, installed/editable provenance, secret-path exclusion,
   synthetic rank evidence, failed-rank behavior, path containment, symlinks,
   atomicity, pairing, manifests, and worker compatibility rejection.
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
! rg -n "PolicyInputs|PolicyInputProvider|policy_inputs|policy_input_provider|worker_contract_version.:.2" agent/"src"/skills/experiment-workflow agent/"tests" inventory-lab/examples/ss inventory-lab/tests/regression/test_agent_treatment_worker.py
git diff --check
```

**Acceptance checks:**

- [ ] The worker accepts only an immutable claimed run snapshot and rejects a
      mutable draft, legacy experiment YAML, legacy arguments, unbound provider,
      or treatment data not represented in the snapshot digest.
- [ ] Input mismatches fail before simulator allocation; output mismatches fail
      before receipt creation and successful finalization.
- [ ] The receipt embeds the canonical RunSpec, uses the plan digest captured at
      claim time despite later plan bookkeeping, and binds every identity listed
      in Global Constraints.
- [ ] Installed-wheel and editable/source provenance are deterministic, reject
      missing approved files and symlinks, and never inspect excluded secret or
      external paths.
- [ ] CPU single-rank execution emits one rank-evidence entry. Pure CPU tests
      reject synthetic missing, duplicate, failed, or unordered rank evidence
      and prove only synthetic rank 0 can own receipt/output writes.
- [ ] Receipt creation is exclusive and atomic, cannot overwrite an existing
      receipt, and cannot escape the claimed run directory.
- [ ] `SUCCESS` requires a registered matching receipt and promoted KPI output;
      pre-execution `FAIL` remains possible without a receipt.
- [ ] Pairing, random streams, strict JSON, manifests, absent-output ownership,
      retry-as-new-run-ID, and validate-only no-write behavior remain covered.
- [ ] Every Phase 4 command passes on CPU without CUDA, `torchrun`, NCCL, or a
      GPU-marked test.

**Review focus:**

- Run-claim bypasses, out-of-band treatment state, mutable-plan identity,
  incomplete software provenance, secret traversal, receipt overwrite or path
  escape, false rank consensus, non-rank-0 ownership, and pairing drift.

## Phase 5 - Author selected reference workflows

**Goal:** Express the selected baseline and TS1 lead-time cutover workflows on
the new ownership model, including an unambiguous 20,000-episode dynamic
`(s, S)` demo and agent-independent terminal workflows, without closing either
extension surface.

**Status:** pending

**Depends on:** Phase 4 - Bind workers and immutable receipts

**Scope:**

- Add agent-owned reference run specifications for baseline PPO training,
  baseline dynamic `(s, S)` evaluation, TS1 lead-time dynamic `(s, S)`
  evaluation, and the 20,000-episode TS1 demo.
- Treat those four files as the cutover reference set, not a permanent maximum;
  future scenario-specific reference specs use the same strict RunSpec parser,
  scenario digest binding, package-data path, and tests without changing the
  RunSpec schema.
- Keep all four cutover references on CPU. Document only the schema fact that
  changing agent-owned runtime values never changes scenario truth; do not add
  a CUDA launch command or claim GPU qualification in this plan.
- Split the mixed baseline source into separate train and evaluate specs. The
  training spec selects the MLP and owns its action decoder; the dynamic
  `(s, S)` policy appears only in the separate evaluation spec. The training
  spec may run its own post-training evaluation, but cross-policy comparison is
  orchestration across separate runs rather than a `compare_against` field.
- Omit the TS1 training configuration entirely from the TS1 evaluation and demo
  specs because evaluation mode cannot carry a training protocol.
- Give all four references an explicit `kind: none` treatment. Move device,
  environment count, horizon, `base_seed`, `episode_seeds`,
  evaluation/training protocol, policy selection, tracking, and artifact
  routing into the reference run specs. Retain only initial inventory and
  supplier behavior from simulator files inside the scenario bundles.
- Update the `(s, S)` and MLP command-line examples to consume scenarios and
  explicit mode-owned protocols without reading a legacy experiment YAML.
- Implement the standalone CLI contract from Global Constraints as argument
  parsing and YAML-to-model loading only. The CLIs must call the same Inventory
  Lab Python APIs available to managed workers, and must not introduce a
  standalone RunSpec, aggregate run YAML, agent adapter, or separate execution
  implementation.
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
- Add focused source-to-target tests for the two selected dependency closures;
  the tests must fail if an unselected experiment or TS2 asset is incorporated.
- Fix the selected reference values as follows: baseline uses `base_seed: 42`, CPU,
  `num_envs: 256`, horizon 90, and evaluation defaults of zero warm-up plus 90
  measured steps; TS1 uses `base_seed: 42`, CPU, `num_envs: 16384`, horizon
  1095, five explicit `episode_seeds: [0, 1, 2, 3, 4]`, 365 warm-up steps, and
  730 measured steps. Baseline evaluation retains the selected source's same
  explicit episode-seed list independently of `base_seed`.
  The ordinary evaluation specs use 1,000 episodes; only the demo uses 20,000.

**Out of scope:**

- A migration CLI, legacy-schema parser, migration receipt, old-record upgrade,
  TS2 workflow, unselected experiment manifest, or compatibility fixture.
- A unified standalone run document, a second experiment service, arbitrary
  treatment-driver loading from the terminal, GPU launch commands, or GPU
  qualification.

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

1. Author the baseline PPO train spec and separate baseline dynamic `(s, S)`
   evaluation spec against the `baseline` scenario digest; retain the active
   PPO, explicit observation/normalization and action-decoder contract, and
   post-training evaluation values while dropping the globally listed inert
   fields.
2. Author the TS1 lead-time evaluation spec against the `ts1` scenario digest,
   excluding every training field.
3. Author the 20,000-episode TS1 demo as a distinct run spec whose
   `num_episodes` is 20,000 and whose `num_envs` remains the selected runtime
   batch size.
4. Move tracking and artifact destinations into each agent-owned spec, keep all
   paths safe and relative to the experiment workspace, and package the four
   reference specs as agent resources.
5. Author copyable caller-owned policy, protocol, and tracking YAMLs, including
   bounded CPU-smoke inputs and selected baseline and TS1 examples, using the
   same strict Inventory Lab models composed by agent RunSpec.
6. Replace `--experiment` in all three Inventory Lab example CLIs with the exact
   standalone arguments in Global Constraints. Centralize only shared argument
   parsing and model loading; keep policy-specific execution in its existing
   example and call the same lower-level Python APIs as managed execution.
7. Add terminal documentation for dynamic `(s, S)` evaluation, fresh MLP
   training, and serialized MLP evaluation, plus equivalent direct-Python
   construction examples. State which artifacts are library manifests versus
   assistant receipts.
8. Add exact selected-source parity, strict mode, digest, ownership, demo, CLI
   no-agent-import, validate-only no-write, and bounded end-to-end CPU smoke
   tests.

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

- [ ] At cutover exactly four reference specs exist: baseline PPO train,
      baseline dynamic `(s, S)` evaluate, TS1 lead-time dynamic `(s, S)`
      evaluate, and the TS1 20,000-episode demo.
- [ ] A wheel built from `agent/` contains all four reference run specs and they
      reload through the same strict `RunSpec` parser used for production.
- [ ] Baseline training selects the MLP/action decoder; baseline dynamic
      `(s, S)` evaluation is a separate run and has no training protocol.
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
      `episode_seeds` remain distinct and match the selected sources.
- [ ] The dynamic `(s, S)` example validates exactly 20,000 episodes without
      setting `num_envs` to 20,000.
- [ ] All three user-facing CLIs run from the terminal with `AGENT_ROOT` unset
      and no assistant process or import; none accepts `--experiment`, an agent
      `run.yaml`, or an agent reference RunSpec.
- [ ] A bounded CPU smoke trains an MLP through the terminal, reloads its policy
      bundle in the terminal evaluation command, and executes dynamic `(s, S)`
      evaluation; each run writes only the documented Inventory Lab manifest
      and outputs below its explicit temporary output directory.
- [ ] `--validate-only` resolves and validates scenario, policy or policy bundle,
      runtime, protocol, tracking, and output inputs without allocating a
      simulator, initializing tracking, or writing the output directory.
- [ ] The CLI adapters and managed workers share Inventory Lab model and
      execution APIs; there is no aggregate standalone run schema or duplicate
      train/evaluate implementation.
- [ ] Standalone policy/protocol/tracking files parse through strict Inventory
      Lab models, are documented as caller-owned examples, and cannot be loaded
      as scenario inputs or treated as package defaults.
- [ ] No migration CLI, legacy-schema parser, or migration receipt is present.
- [ ] Documentation defines how a future scenario may add optional reference
      specs through the same parser, digest, packaging, and validation contract
      without restoring legacy experiment YAML.
- [ ] Documentation shows that scaling a future run changes only agent-owned
      runtime values and launcher inputs for managed runs, or caller-supplied
      runtime arguments for standalone runs; it does not fork scenario truth or
      add rank-local fields to RunSpec.
- [ ] Every Phase 5 command passes on CPU without CUDA, `torchrun`, NCCL, or a
      GPU-marked test.

**Review focus:**

- Accidental carryover of the TS1 training config, baseline policy ambiguity,
  unselected-config leakage, recreation of composite experiment configuration,
  agent imports from standalone code, example/simulator ownership regression,
  and command documentation drift.

## Phase 6 - Complete clean cutover

**Goal:** Remove the legacy configuration surface and finish repository-wide
documentation, packaging, and validation on the new contracts only.

**Status:** pending

**Depends on:** Phase 5 - Author selected reference workflows

**Scope:**

- Remove legacy config models, loaders, component assembly, device sentinel,
  execution flags, old policy-input names, and compatibility-only internal
  paths.
- Remove the entire old `inventory-lab/configs` tree after proving every
  retained selected semantic input exists under
  `inventory-lab/src/scenarios` and every selected workflow exists under
  `agent/src/reference_run_specs` for managed execution and as separate
  caller-owned protocol examples under `inventory-lab/examples/configs` for
  standalone execution, while the unpackaged TS2 test fixture remains under
  `inventory-lab/tests/fixtures/scenarios/ts2`.
- Update exports, package data, tests, skills, root documentation, architecture
  documentation, configuration documentation, and repository `AGENTS.md`
  governance to expose only the new boundary and document the intentional
  breaking change.
- Add explicit rejection tests for legacy top-level YAML keys and removed inert
  fields.
- Replace temporary source-parity fixtures with permanent assertions for the
  reviewed baseline and TS1 graph identities and resolved semantic tensor
  hashes before deleting the selected source files.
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
   four cutover reference run specs are present and their catalog-driven
   extension contracts are tested, and after standalone example configs reload
   through their owning Inventory Lab models.
3. Replace source-dependent parity tests with canonical graph/tensor identity
   assertions, then remove every old configuration tree.
4. Tighten schemas and negative tests so removed and inert fields fail clearly.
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
! rg -n "ExperimentConfig|load_experiment|ExperimentComponents|load_experiment_components|PolicyInputs|PolicyInputProvider|configs[/]experiments|--experiment[ =]" AGENTS.md inventory-lab/AGENTS.md agent/AGENTS.md inventory-lab/src inventory-lab/examples agent/"src" README.md docs
! rg -n "ts2|multinode_smoke|multigpu|scaleout" inventory-lab/src/scenarios agent/"src"/reference_run_specs
git diff --check
```

**Acceptance checks:**

- [ ] The obsolete-name search returns no source, skill, example, documentation,
      governance, or command reference.
- [ ] Old config paths and public API exports are absent; strict new schemas
      reject old top-level keys without aliases, translation, or fallback.
- [ ] The old `inventory-lab/configs` tree is absent; the only packaged
      simulator scenarios in the cutover catalog are `baseline` and `ts1`, with
      no TS2 or unselected workflow copied forward. The TS2 fixture remains
      unpackaged and its CPU structural tests pass through the generic loader.
- [ ] Permanent tests pin the reviewed baseline and TS1 graph identities and
      resolved semantic tensor hashes without importing an old loader or source
      configuration tree.
- [ ] Reference and production RunSpecs are agent-owned and contain all managed
      orchestration configuration. Standalone policy/protocol/tracking examples
      remain Inventory Lab inputs owned by their terminal or Python caller and
      are never loaded by the simulator scenario loader.
- [ ] Inventory Lab can be used from Python and through all three example CLIs
      without the assistant package, process, state root, RunSpec, or receipt;
      the standalone path emits only its library manifest and requested outputs.
- [ ] At cutover no retired TS2, multi-node, multi-GPU, scale-out, smoke, or
      diagnostic asset is packaged as a scenario or reference RunSpec.
- [ ] Removing retired multi-GPU configuration assets does not remove the
      catalog-agnostic `world_size`, launcher-resolution, distributed sharding,
      or rank-0 ownership APIs and tests.
- [ ] Historical experiment-registry records remain inspectable byte-for-byte,
      are not rewritten during startup, and change only through explicit
      caller-supplied workspace attachment; trusted execution still requires a
      claimed v1 RunSpec snapshot.
- [ ] User-facing documentation identifies the retained scenarios, removed
      APIs, absence of migration tooling, new installed-consumer entry points,
      deliberate compatibility break, future catalog/workspace scenario
      extension procedure, CPU-only validation boundary, and the fact that GPU
      qualification requires a separate future plan.
- [ ] Full CPU tests, Ruff, Mypy, CLI checks, and package-data checks pass.
- [ ] No baseline, phase, final, or review command invokes `nvidia-smi`,
      `torchrun`, CUDA, NCCL, or tests marked `gpu` or `multi_gpu`.
- [ ] Fresh repository-wide review reports no correctness findings.

**Review focus:**

- Missed legacy consumers, stale governance, accidental retained-scenario
  semantic deletion, retired-asset leakage, package-data drift, cross-project
  ownership violations, a closed-world built-in ID implementation, a hidden
  standalone dependency on agent state, recreation of composite experiment
  configuration, accidental removal of generic distributed capability, and any
  config fallback that weakens the clean break.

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
! rg -n "ExperimentConfig|load_experiment|ExperimentComponents|load_experiment_components|PolicyInputs|PolicyInputProvider|configs[/]experiments|--experiment[ =]" AGENTS.md inventory-lab/AGENTS.md agent/AGENTS.md inventory-lab/src inventory-lab/examples agent/"src" README.md docs
! rg -n "ts2|multinode_smoke|multigpu|scaleout" inventory-lab/src/scenarios agent/"src"/reference_run_specs
.venv/bin/python /Users/jcoupe/.agents/skills/implement-plan/scripts/lint_plan.py plans/config-ownership-migration.md --repository-root .
git diff --check
```
