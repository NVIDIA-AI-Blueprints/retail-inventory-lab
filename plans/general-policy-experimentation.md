# General Policy Experimentation

## Execution State

**Current Phase:** Phase 0 - Add the local policy construction contract
**Status:** pending
**Next Phase:** Phase 1 - Add standalone local policy evaluation
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with this plan path

## Goal

Allow agents to evaluate arbitrary trusted local Python policies through one
implementation-neutral construction and action contract in both standalone
Inventory Lab workflows and assistant-managed immutable runs. Preserve
scenario ownership, simulator feasibility, digest-bound managed inputs, and
strict action validation without introducing policy taxonomies, a plugin
registry, a universal training system, or algorithm-specific simulator APIs.

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `agent/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/config_schema.md`
- `plans/general-policy-experimentation.md`

## Global Constraints

- `inventory-lab/src/sim/` remains the sole owner of physical state, actual
  demand and lead times, transition order, feasibility, charged costs, rewards,
  and KPIs. A policy returns requested actions; it never replaces simulator
  transition or cost semantics.
- The common execution interface remains the existing
  `inventory_lab.sim.rollout.Policy`: one callable from `SimState` to a
  `torch.float32` action tensor with exact shape
  `(state.inventory.shape[0], graph.num_actions)` on the simulator device.
- Policy construction and configuration must not classify, enumerate, or
  dispatch on algorithm families. Rules, learned models, optimization models,
  search procedures, and combinations use the same local Python contract.
- Existing first-party dynamic `(s, S)` and MLP contracts remain supported.
  This plan adds one general evaluation path and does not convert first-party
  policies to local modules.
- Trusted local policy code is one regular non-symlink `.py` source file with
  the required top-level entrypoint `build_policy`. The loader uses
  `importlib.util.spec_from_file_location`, does not modify `sys.path`, does not
  install dependencies, and does not discover entrypoints, modules, or assets.
- Local policy paths are non-empty safe POSIX-relative paths resolved beneath
  one explicit policy root. Absolute paths, backslashes, `.` paths, `..`
  traversal, symlinks, directories, missing files, duplicate asset paths, and
  paths outside the root fail before policy construction.
- The loaded `build_policy` attribute must be callable and must return a
  callable policy. No configurable entrypoint or entrypoint discovery is added.
- Local policy parameters contain only finite canonical JSON values. Assets are
  an explicitly named mapping from safe identifiers to regular files. Asset
  names and paths are unique.
- The public factory signature is exactly
  `build_policy(context, parameters, assets)`, where `context` is a frozen
  `PolicyBuildContext` containing the policy-side `CompiledGraph`, selected
  scenario digest, and resolved `torch.device`; `parameters` is a detached
  canonical-JSON round-trip copy that shares no mutable container with the
  validated config or RunSpec; and `assets` is an immutable mapping of names to
  resolved `Path` values.
- The factory receives policy-side scenario components loaded independently
  from the components used for simulator execution. Mutable policy code must
  not receive execution-owned graph, cost, demand, lead-time, or initial-state
  objects.
- A `ValidatedPolicy` wrapper checks every returned action before transition:
  exact tensor type, `torch.float32` dtype, exact batch/action shape, simulator
  device, finite values through device-resident assertion, and nonnegative
  requested quantities. It performs no implicit dtype conversion, device
  transfer, action decoding, clipping, rounding, or feasibility projection.
- A local policy returns final canonical requested quantities directly. The
  neural-policy-owned `ActionConfig` and `decode_actions()` are not part of the
  local policy contract.
- A policy may cache derived data or reusable solver/model state, but its
  decisions must be determined by the current `SimState`, published
  `state.policy_inputs`, detached construction parameters, bound assets, and
  construction context. This plan adds no hidden episode-state lifecycle or
  reset callback.
- Existing `PolicyInputs` remains the decision-time information contract. This
  plan does not add arbitrary tensor dictionaries, multi-period forecasts,
  belief-state models, scenario trees, or future-realization access.
- Standalone execution resolves policy source and assets relative to the parent
  directory of the policy config file. Assistant-managed execution resolves
  them relative to the experiment workspace and requires SHA-256 binding for
  the source and every asset. The shared builder receives the already selected
  root from its caller and never infers one.
- Managed local policies are evaluation-only. Training, parameter tuning,
  value estimation, model fitting, solver-model generation, and artifact
  production remain policy-owned development workflows outside RunSpec
  execution.
- Managed RunSpecs retain schema version 1. Add no legacy loader, migration,
  alias, fallback, arbitrary import string, package installer, remote policy
  provider, scheduler, registry, or untrusted-code sandbox.
- Add no dependency. Preserve unrelated dirty work and do not edit generated
  outputs, caches, experiment results, or local workspace artifacts.
- CPU correctness, validation, and fresh independent review define completion.
  Arbitrary local policy code may perform CPU work during a CUDA rollout, so
  this plan makes no GPU-residency, CUDA-graph, distributed-performance, or
  throughput claim and defines no deferred GPU gate.

## Baseline Validation Commands

Run from the repository root before Phase 0:

```bash
uv lock --check
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
uv run --package inventory-lab-assistant python -m ruff check agent
uv run --directory agent python -m mypy --config-file pyproject.toml
uv run --package inventory-lab-assistant python -m pytest agent -q -p no:cacheprovider
git diff --check
```

## Phase 0 - Add the local policy construction contract

**Goal:** Inventory Lab can validate, load, construct, and action-check one
trusted local Python policy without knowing its internal algorithm.

**Status:** pending

**Depends on:** none

**Scope:**

- Add frozen `LocalPythonPolicyConfig` with exact fields `kind`, `source_path`,
  `parameters`, and `asset_paths`.
- Use `kind: local_python_policy`; resolve `source_path` and all asset paths
  relative to an explicit caller-supplied policy root.
- Add frozen `PolicyBuildContext`, a strict local module loader, and an
  immutable resolved-assets mapping. Reuse the existing
  `inventory_lab.sim.rollout.Policy` protocol instead of defining a second
  callable contract.
- Add `build_evaluation_policy()` as the shared dispatch point for the existing
  `DynamicSSPolicyConfig` and the new `LocalPythonPolicyConfig`. Preserve the
  current `build_policy()` public behavior for the first-party dynamic policy.
- Add `ValidatedPolicy` around local policy results with the exact output
  checks in the global constraints.
- Load local policy construction components independently from execution
  components at each caller; the core builder accepts only the explicitly
  supplied policy-side components and never loads a scenario implicitly.
- Export the new public config, context, wrapper, and builder plus the existing
  `Policy` protocol from their owning packages.
- Document the construction boundary, trust model, path resolution, factory
  signature, action contract, and simulator-ownership invariant.

**Out of scope:**

- Standalone CLI integration, assistant RunSpecs, managed workers, training,
  dependency installation, multi-file source packages, configurable
  entrypoints, entrypoint discovery,
  policy registries, solver adapters, model-format standards, and new
  decision-information fields.

**Required reads:**

- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/policies/factory.py`
- `inventory-lab/src/policies/__init__.py`
- `inventory-lab/src/sim/rollout.py`
- `inventory-lab/src/sim/state.py`
- `inventory-lab/src/sim/policy_inputs.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/envs/actions.py`
- `inventory-lab/tests/unit/test_dynamic_ss_policy.py`

**Expected write surfaces:**

- `inventory-lab/src/config/policy.py`
- `inventory-lab/src/config/__init__.py`
- `inventory-lab/src/policies/factory.py`
- `inventory-lab/src/policies/local_python.py`
- `inventory-lab/src/policies/__init__.py`
- `inventory-lab/tests/unit/test_local_python_policy.py`
- `docs/config_schema.md`
- `plans/general-policy-experimentation.md` phase bookkeeping

**Implementation order:**

1. Add path, parameter, and asset validation to
   `LocalPythonPolicyConfig` with focused direct-model tests.
2. Define `PolicyBuildContext`, root-contained path resolution, exact module
   loading of the fixed `build_policy` entrypoint, factory invocation, detached
   parameter copying, and immutable asset mapping.
3. Implement `ValidatedPolicy` and cover valid actions plus every rejected
   type, dtype, shape, device, finite-value, and sign case.
4. Add `build_evaluation_policy()` without changing existing dynamic policy
   behavior or its public factory call.
5. Export and document the public contract.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/unit/test_local_python_policy.py tests/unit/test_dynamic_ss_policy.py -q -p no:cacheprovider
uv run --directory inventory-lab python -m ruff check src/config/policy.py src/policies/factory.py src/policies/local_python.py tests/unit/test_local_python_policy.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] A one-file policy using canonical parameters and one named asset is
      constructed through the exact factory signature and returns validated
      actions.
- [ ] Invalid source paths, asset names, asset paths, duplicate asset paths,
      non-finite/non-JSON parameters, missing files, directories, symlinks,
      missing or non-callable `build_policy`, and non-callable factory results
      fail before rollout.
- [ ] Wrong action type, dtype, shape, device, non-finite content, and negative
      requests fail before `transition.step()`.
- [ ] Local policy loading neither changes `sys.path` nor installs or discovers
      dependencies.
- [ ] Existing dynamic policy construction and focused tests pass without
      RunSpec or example changes.
- [ ] Public documentation contains no algorithm-family classification field
      and does not describe neural observation/action config as universal.

**Review focus:**

- Minimal public surface, deterministic path semantics, import isolation,
  isolated construction inputs, device-safe action validation, and preservation
  of simulator ownership.

## Phase 1 - Add standalone local policy evaluation

**Goal:** A standalone caller can validate and evaluate one local policy using
the same scenario, runtime, protocol, and evaluation APIs as maintained
policies.

**Status:** pending

**Depends on:** Phase 0 - Add the local policy construction contract

**Scope:**

- Add a readable generic evaluation example at
  `inventory-lab/examples/policy/evaluate.py`.
- Require separate CLI inputs for scenario, local policy config, runtime,
  horizon, base seed, evaluation protocol, output directory, trajectory
  storage, and validate-only behavior. Resolve the policy root as the policy
  config file's parent directory; do not add `--policy-root`.
- Load execution components and policy components independently from the same
  scenario reference and resolved device.
- Construct the policy only through `build_evaluation_policy()` and pass the
  execution components only to `run_scenario_evaluation()`.
- Add one small state-aware example policy and config. The policy must consume
  current `SimState`, graph/action mappings, parameters, and one text or JSON
  asset; it must not duplicate transition feasibility or simulator costs.
- Make `--validate-only` validate all config, paths, assets, scenario
  components, factory construction, runtime shape, and evaluation protocol
  without running rollout or writing output.
- On rank zero, construct the manifest with the exact execution components and
  `result.metadata["execution_identity"]`, then pass it to `save_results()`.
  Require identical execution identity in the result object, result metadata,
  `summary.json`, `manifest.json`, and `execution_identity.json` before
  persistence. Add no new artifact schema in this phase.
- Record the validated local policy config, SHA-256 of the source bytes, and a
  name-sorted mapping of every asset SHA-256 under
  `manifest.extra.local_policy` without recording the absolute policy-config
  directory. Policy identity remains separate from resolved simulator
  execution identity.
- Document the exact command and explain that local policy internals are
  unrestricted while their construction and action boundaries are strict.

**Out of scope:**

- Assistant state, RunSpecs, receipts, training, tracking changes, remote
  modules, package installation, performance thresholds, GPU qualification,
  and a generalized installed console command.

**Required reads:**

- `inventory-lab/examples/ss/evaluate.py`
- `inventory-lab/examples/mlp/evaluate.py`
- `inventory-lab/examples/configs/evaluation/cpu_smoke.yaml`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/src/distributed.py`
- `inventory-lab/tests/smoke/test_dynamic_ss_run_spec.py`

**Expected write surfaces:**

- `inventory-lab/examples/policy/evaluate.py`
- `inventory-lab/examples/policy/example_policy.py`
- `inventory-lab/examples/policy/policy.yaml`
- `inventory-lab/tests/smoke/test_local_python_policy_run.py`
- `inventory-lab/AGENTS.md`
- `docs/config_schema.md`
- `plans/general-policy-experimentation.md` phase bookkeeping

**Implementation order:**

1. Add the state-aware single-file example and its local policy config.
2. Implement the standalone evaluator by composing existing public scenario,
   runtime, protocol, distributed, evaluation, manifest, and reporting APIs,
   including the completed evaluation's execution identity.
3. Add validate-only coverage proving no rollout and no output writes.
4. Add a two-episode CPU smoke that reloads saved results and verifies action
   shape, finite KPIs, episode seed identity, source scenario digest, identical
   persisted execution-identity copies, exact policy config, source/asset
   digests, and the expected example-policy effect.
5. Add the copyable command and boundary explanation to scoped guidance and
   configuration documentation.

**Validation commands:**

```bash
uv run --directory inventory-lab python -m pytest tests/smoke/test_local_python_policy_run.py -q -p no:cacheprovider
uv run --directory inventory-lab python examples/policy/evaluate.py --scenario baseline --policy-config examples/policy/policy.yaml --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml --output-dir /tmp/inventory-lab-local-policy-smoke --validate-only
uv run --directory inventory-lab python -m ruff check examples/policy/evaluate.py examples/policy/example_policy.py tests/smoke/test_local_python_policy_run.py
uv run --directory inventory-lab python scripts/run_mypy.py
git diff --check
```

**Acceptance checks:**

- [ ] The exact validate-only command exits zero without creating
      `/tmp/inventory-lab-local-policy-smoke`.
- [ ] The standalone evaluator has no import from
      `inventory_lab_assistant`, does not read `AGENT_ROOT`, and does not parse
      an assistant RunSpec.
- [ ] Execution and policy construction use distinct component objects loaded
      from the same scenario identity and resolved device.
- [ ] A saved two-episode result reloads with seeds `[101, 102]`, finite selected
      KPIs, the source scenario digest, identical execution identity in the
      result metadata, summary, manifest, and `execution_identity.json`, exact
      relative policy config, source and asset SHA-256 values, no absolute
      policy-config directory, and the expected action behavior.
- [ ] Existing dynamic and MLP example interfaces remain unchanged.

**Review focus:**

- Standalone/managed boundary, validate-only side effects, independent component
  ownership, manifest truth, rank-zero writes, and example code that does not
  recreate simulator feasibility.

## Phase 2 - Add managed local policy evaluation

**Goal:** The assistant can validate, claim, execute, and receipt one
digest-bound local policy through the same construction contract as standalone
evaluation.

**Status:** pending

**Depends on:** Phase 1 - Add standalone local policy evaluation

**Scope:**

- Add frozen `LocalPythonRunPolicy` to the evaluation policy branch of the
  schema-version-1 assistant RunSpec. Do not add it to `TrainRunSpec`.
- Give `LocalPythonRunPolicy` exact fields `kind`, `source`, `parameters`, and
  `assets`; `source` and each named asset use existing workspace-relative
  SHA-256 `FileReference` values. The source must expose the fixed
  `build_policy` entrypoint.
- Require the source and assets to resolve under `runs/`, require unique safe
  asset names and paths, and include all fields in existing canonical RunSpec
  identity.
- Extend `ExperimentService` input verification to hash-check the source and
  every asset during draft write, claim, claimed-snapshot load, and worker load.
- Convert the claimed run policy to `LocalPythonPolicyConfig` only after
  service verification; resolve its paths relative to the experiment workspace.
- Generalize the trusted worker's policy branch to support existing dynamic
  evaluation and local Python evaluation. Preserve its explicit rejection of
  unsupported run modes and policy selections.
- Load a separate policy-side component set only for local policy construction.
  Preserve the existing separate treatment component load when a decision
  context treatment is selected; execution, policy, and treatment component
  objects must be distinct.
- Register only files under the claimed RunSpec artifact route and retain
  receipt schema 1.
- Preserve the worker's fail-closed order exactly: execute evaluation, validate
  the completed execution identity, return from nonzero ranks, then activate
  rank-zero tracking, persist outputs, enumerate artifacts, and register the
  receipt. Local-policy integration must not create trackers or output paths
  before completed identity validation.
- Update the experiment workflow skill and worker contract with the local
  policy trust, digest, construction, isolation, and evaluation-only rules.
- Add one end-to-end managed test using the same example policy contract as the
  standalone path, plus focused fail-closed service and worker tests.

**Out of scope:**

- Managed training, automatic policy development, source copying, dependency
  installation, remote execution, untrusted sandboxing, receipt schema changes,
  generalized serialized-model formats, retries, policy registries, and
  automatic promotion of local policies to first-party configs.

**Required reads:**

- `agent/src/experiments/run_spec.py`
- `agent/src/experiments/service.py`
- `agent/src/experiments/middleware.py`
- `agent/src/experiments/run_receipt.py`
- `agent/src/experiments/__init__.py`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `agent/tests/test_run_spec.py`
- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_treatment_worker.py`
- `agent/tests/test_reference_run_specs.py`

**Expected write surfaces:**

- `agent/src/experiments/run_spec.py`
- `agent/src/experiments/service.py`
- `agent/src/experiments/__init__.py`
- `agent/src/skills/experiment-workflow/SKILL.md`
- `agent/src/skills/experiment-workflow/references/worker-contract.md`
- `agent/src/skills/experiment-workflow/scripts/run_treatment.py`
- `agent/tests/test_run_spec.py`
- `agent/tests/test_experiment_service.py`
- `agent/tests/test_experiment_treatment_worker.py`
- `docs/config_schema.md`
- `plans/general-policy-experimentation.md` phase bookkeeping

**Implementation order:**

1. Add and export `LocalPythonRunPolicy` with exact discriminated-union,
   canonical-JSON, safe-name, safe-path, and digest validation.
2. Bind the source and all assets at every `ExperimentService` validation
   boundary and add mutation-after-write and mutation-after-claim regressions.
3. Replace the worker's concrete dynamic-only construction branch with dynamic
   and local-Python dispatch through the shared builder while preserving all
   unsupported-mode failures and the current identity-validation-before-output
   order.
4. Prove execution, local-policy, and optional treatment components are
   separate and that mutations to policy-side objects do not affect execution
   objects.
5. Add a managed two-episode evaluation that reloads the immutable RunSpec,
   result artifacts, and receipt and checks every recorded digest and seed.
6. Update workflow documentation and prove both reference RunSpecs remain
   byte-identical to the Phase 0 baseline/current implementation HEAD and still
   validate.

**Validation commands:**

```bash
uv run --package inventory-lab-assistant python -m pytest agent -q -k "run_spec or experiment_service or experiment_treatment_worker or reference_run_specs" -p no:cacheprovider
uv run --package inventory-lab-assistant python -m ruff check agent
uv run --directory agent python -m mypy --config-file pyproject.toml
git diff --check
```

**Acceptance checks:**

- [ ] `EvaluateRunSpec` accepts a fully bound local Python policy and rejects it
      from `TrainRunSpec`.
- [ ] Missing, extra, unsafe, duplicate, symlinked, non-file, out-of-workspace,
      or digest-mismatched source/assets fail before simulator allocation.
- [ ] Editing a bound source or asset after draft write prevents claim; editing
      one after claim prevents claimed-snapshot execution.
- [ ] The worker passes a detached canonical-JSON parameter snapshot that
      shares no mutable container with the RunSpec and the exact declared
      asset-name mapping to the policy factory.
- [ ] Execution, policy, and treatment component sets are pairwise distinct
      when all are present, and policy-side mutation does not change execution
      graph or scenario-owned modules.
- [ ] A successful managed local-policy run preserves episode seed order,
      writes only inside its claimed output route, and registers a schema-1
      receipt binding the unchanged RunSpec, scenario, approved plan, and every
      produced artifact.
- [ ] Baseline and TS1 reference RunSpec bytes do not change from the Phase 0
      baseline/current implementation HEAD and their tests remain green.
- [ ] Production config, RunSpec, worker, docs, and tests contain no
      algorithm-family classification field or dispatch.

**Review focus:**

- Digest revalidation timing, RunSpec canonical identity, workspace
  containment, component isolation, worker fail-closed behavior, artifact
  enumeration, unchanged reference intent, and absence of policy taxonomy in
  execution contracts.

## Final Validation Commands

Run from the repository root after all phases pass review and repair:

```bash
uv lock --check
uv run --directory inventory-lab python -m ruff check src tests examples scripts
uv run --directory inventory-lab python scripts/run_mypy.py
uv run --directory inventory-lab python -m pytest -m "not gpu and not slow" -q -p no:cacheprovider
uv run --package inventory-lab-assistant python -m ruff check agent
uv run --directory agent python -m mypy --config-file pyproject.toml
uv run --package inventory-lab-assistant python -m pytest agent -q -p no:cacheprovider
! rg -n "policy_classes|policy_class" inventory-lab/src inventory-lab/examples docs/config_schema.md
! rg -n "policy_classes|policy_class" agent -g 'run_spec.py' -g 'run_treatment.py'
git diff --check
```
