# Repair simulator-consumer code review findings

Implement the four findings from the September 11, 2026 simulator-contract
audit of `min-sim-changes` at `f825605073ecf17723506454594c19499092e84e`.
This document contains the evidence and execution decisions needed to proceed
without the review's temporary files or earlier conversation.

## Execution State

**Current Phase:** Phase 2 - Remove normalization synchronization from hot paths
**Status:** pending
**Next Phase:** Phase 3 - Persist evaluated MLP policy provenance
**Final Review:** pending
**Approval Gate:** Explicit invocation of $implement-plan with plans/code-review-fixes.md
**Integration Target:** min-sim-changes

## Findings and intended outcomes

| Finding | Evidence at reviewed revision | Owning phase and required outcome |
| --- | --- | --- |
| ILCR-001, HIGH, reproducibility | `InventoryTorchRLEnv._reset` passes `_last_seed` to every vector reset. A real TorchRL Collector with baseline, two environments, horizon four, seed seven and zero requested actions produces three identical demand paths per row: costs `[62200, 62200, 62200]` and `[58050, 58050, 58050]`. | Phase 0: ordinary resets advance the existing stochastic stream; explicitly reseeding and fresh runs reproduce the complete sequence. |
| ILCR-002, HIGH, mathematical | `RunningMeanStd.batch_stats` evaluates float32 `E[x²] - E[x]²`. For `[10000,10001,10002]`, scalar and per-feature population variance is zero on CPU/CUDA instead of `2/3`; normalized output becomes `[-1e8,0,1e8]`. | Phase 1: stable centered batch moments and count-weighted cumulative updates preserve the population variance. |
| ILCR-003, MEDIUM, GPU | A warmed `RunningMeanStdTransform` call on a CUDA batch of shape `(32,2)` produces four scalar extractions and five stream synchronizations. Initialization checks recur through transform/update/normalize and `update` extracts the batch count. | Phase 2: warmed training and frozen inference normalization perform no host scalar extraction, D2H transfer or stream synchronization. |
| ILCR-004, MEDIUM, reproducibility | `examples/mlp/evaluate.py: evaluate_serialized_policy` passes no policy metadata to `build_scenario_manifest`; persisted manifests omit evaluated bundle identity and exploration mode. The scenario execution digest deliberately excludes policy. This finding came from tracing the persistence code. | Phase 3: manifests bind the evaluated bundle's content and deterministic/stochastic configuration through caller-owned metadata. |

The original review's existing-test selections passed 327 CPU and 49 CUDA
cases. Those passes did not cover the reproduced defects. Reproduce each
finding in its owning phase and add independent regression assertions before
repairing it; do not substitute the old pass counts for current validation.

## Required Reads For Every Phase

- `AGENTS.md`
- `inventory-lab/AGENTS.md`
- `inventory-lab/tests/README.md`
- `docs/math_appendix.md`
- `docs/config_schema.md`
- `plans/code-review-fixes.md`

## Global Constraints

- Execute phases sequentially using the `implement-plan` coordinator workflow,
  fresh implementation/review/repair agents, independent CLEAR review gates and
  local checkpoint commits. Preparing this document does not execute it.
- Preserve concurrent agents' work. Reserve a dedicated implementation branch
  and worktree from the selected integration source. Never switch, stage or
  commit in the launching checkout. Do not take over another run or share its
  mutable environment. The separate `plans/example-updates.md` also concerns
  MLP examples; do not execute or edit that plan as part of these repairs.
- Carry forward the user's five-repair-attempt limit: allow up to five repair
  attempts per phase before declaring a repairable implementation, validation
  or review failure blocked. This supersedes the skill's default three-cycle
  limit and immediate stop for a repairable failure. Each attempt needs exact
  revalidation and fresh independent review. Apply the same five-attempt bound
  to final integration findings. Missing authorization, unresolved product
  decisions, lost ownership and unavailable required capabilities cannot be
  repaired by repetition; preserve evidence and follow blocker bookkeeping.
  A busy shared GPU is waiting, not a failed attempt or a skipped gate.
- Only the coordinator edits this plan's status and creates its run ledger and
  blocker sibling. Do not pre-create a ledger during plan preparation. Keep
  full review/repair and command evidence in the coordinator's run records.
- Simulator transitions, physical constraints, actual demand/lead-time
  sampling, charged costs, reward, KPI formulas and scenario digests remain
  owned by `src/sim` and scenario components. Do not move them into adapters,
  examples or assistant RunSpecs. Do not restore composite experiment loaders.
- Keep Monte Carlo randomness version 4 and its fixed-execution-topology
  guarantee unchanged. Phase 0 corrects TorchRL stream lifecycle, not the
  named Monte Carlo streams. Do not promise replay across batch sizes, ranks,
  devices, runtime versions or unspecified local-policy RNG configurations.
- Preserve existing public call signatures, action decoding, horizon/done
  behavior, raw reward and KPI fields, checkpoint loading, schema-4 policy
  bundles and existing normalization state keys/dtypes. Fixes may change
  training samples and newly computed normalization values; document those
  intentional changes. Do not rewrite saved artifacts or historical statistics.
- Retain GPU-local batched execution. Stable variance must not introduce
  per-environment Python loops, CPU reductions or a new dependency. Preserve
  count-weighted distributed statistics for unequal local sample counts.
- CUDA qualification is required within this plan; it is not deferred. New
  GPU tests must collect explicitly with the `gpu` marker and execute without
  skips on the selected device. All-skipped runs cannot complete a phase.
- Do not broaden into PPO architecture cleanup, unrelated example splitting,
  unsafe-checkpoint loading changes, new policy families, arbitrary provider
  GPU qualification, long training, live services or new distributed APIs.
- Keep pushing, PR creation, merging, rebasing and branch/worktree deletion
  outside execution of this plan. The integration target records a destination.

## Validation runtime and resource ownership

All commands below run from the assigned implementation worktree's root. Paths
in commands and write surfaces are relative to that root. The coordinator must
set these environment bindings on **every** command, including agent commands:

- `PLAN_RUN_DIR`: the absolute runtime directory returned by this run's reservation.
- `UV_PROJECT_ENVIRONMENT`: `$PLAN_RUN_DIR/venv`.
- `UV_CACHE_DIR`: `$PLAN_RUN_DIR/uv-cache`.
- `PYTHONDONTWRITEBYTECODE`: `1`.
- `HYPOTHESIS_STORAGE_DIRECTORY`: `$PLAN_RUN_DIR/hypothesis`.

Use Python 3.11 in the private environment; baseline synchronization below
creates it. Never reuse the review's temporary virtual environments. Verify
that editable imports resolve inside the assigned worktree. Keep logs and
release-checker child environments under this run's runtime directory.

This host's qualified accelerator is NVIDIA GB300 UUID
`GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d`. Commands select it as `cuda:0` and
hold its host-wide `flock` for their full lifetime, including children. Inspect
competing compute processes before running GPU gates; wait for uncoordinated
work to finish. A coordinator may substitute an available CUDA device UUID
and matching lock as an execution-only preparation change, recording its name,
versions and allocation check before baseline. Test selections and acceptance
criteria may not change. No multi-GPU job is required: mathematical tests of
distributed moment combination must disclose that they are reduction-oracle
tests, not NCCL runtime qualification.

No existing failing baseline is waived. The library's documented release
selection excludes `tests/regression/test_agent_treatment_worker.py`, whose
standalone fixture requires assistant configuration, plus slow/multi-GPU/live
checks; none of those contracts is modified here. Newly added reproductions
are expected to fail on old product code and must pass before their phase gate.

## Baseline Validation Commands

```bash
uv sync --frozen --directory inventory-lab --python 3.11 --extra dev --extra torchrl
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -c 'from pathlib import Path; import sys, torch, torchrl, inventory_lab; assert Path(inventory_lab.__file__).resolve() == Path("src/__init__.py").resolve(); print(sys.version, torch.__version__, torchrl.__version__, inventory_lab.__file__)'
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py tests/unit/test_torchrl_native_mlp_ppo.py tests/regression/test_evaluation.py -m "not gpu and not slow and not multi_gpu and not live" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -c 'import torch; assert torch.cuda.is_available(); x = torch.ones(1, device="cuda:0"); torch.cuda.synchronize(); print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)'
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/performance/test_rollout.py tests/performance/test_ts1_structure.py::test_warmed_configured_resolver_dynamic_ss_has_no_cuda_sync_or_d2h -m "gpu and not slow" -q
git diff --check
```

## Final Validation Commands

Run after all four phases have checkpoint commits. The final independent review
must trace the complete diff through training, inference, scenario evaluation,
serialization and assistant callers; verify all four finding IDs are resolved.
Required checks cannot be replaced with narrower selections. No skip in a
required TorchRL/CUDA/endpoint selection is acceptable.

```bash
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "not gpu and not slow and not performance and not multi_gpu and not live" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_normalization.py tests/regression/test_torchrl_sampling.py tests/performance/test_normalization.py tests/performance/test_rollout.py tests/performance/test_ts1_structure.py::test_warmed_configured_resolver_dynamic_ss_has_no_cuda_sync_or_d2h -m "gpu and not slow" -q
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir "$PLAN_RUN_DIR/final-torchrl-bounds"
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python examples/mlp/train.py --help
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python examples/mlp/evaluate.py --help
git diff --check
```

## Phase 0 - Preserve stochastic streams across TorchRL episodes

**Goal:** Resolve ILCR-001 with continuing episode draws and reproducible explicit reseeding.

**Status:** complete

**Depends on:** none

**Scope:**

- Seed the simulator generator at construction and explicit reseed requests.
  Ordinary TorchRL resets must reset physical/KPI state while preserving the
  generator's current position. Keep the existing vector autoreset behavior.
- Preserve supported `set_seed` and reset TensorDict seed requests, initial
  observations, done cadence and wrapper behavior on TorchRL 0.8 and 0.12.
- Add direct adapter and real collector regressions, with CPU and explicitly
  marked CUDA collector coverage.

**Out of scope:**

- Monte Carlo seed derivation, asynchronous vector clocks, new per-row seed
  APIs, bitwise resumed-training replay and normalization repairs.

**Required reads:**

- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/examples/mlp/ppo.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `inventory-lab/tests/unit/test_vec_env.py`
- `inventory-lab/tests/conftest.py`
- `inventory-lab/scripts/check_release_dependencies.py`

**Expected write surfaces:**

- `inventory-lab/src/envs/torchrl_env.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `inventory-lab/tests/regression/test_torchrl_sampling.py` (new)
- `docs/config_schema.md`
- `plans/code-review-fixes.md` (coordinator bookkeeping only)

**Implementation order:**

1. Add the baseline two-row, horizon-four, three-episode zero-action
   reproduction using the real TorchRL Collector and read terminal cumulative
   demand plus cost tensors. Keep at least one direct reset/rollout regression
   in the endpoint-copied adapter test file, self-contained without new local
   helper imports. Capture failure against the old reset implementation.
2. Correct `_reset` so absent explicit reseeding does not forward `_last_seed`
   as a new seed. Reconcile `_set_seed`, constructor and explicit TensorDict
   seed paths without duplicate reseeding on later ordinary resets.
3. Assert demand paths advance within a run, complete sequences replay across
   fresh environments with the same seed/topology, different seeds change the
   sequence, and explicit reseeding reproduces the initial sequence. Exercise
   both direct rollout and collector-driven episode boundaries. CPU/CUDA
   samples need not match across devices; replay comparisons stay on one device.
4. Document the corrected lifecycle and its intentional effect on training
   trajectories, keeping the Monte Carlo version-4 contract separate.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_torchrl_env.py tests/unit/test_vec_env.py tests/regression/test_torchrl_sampling.py -m "not gpu" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/regression/test_torchrl_sampling.py -m gpu -q
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m ruff check src/envs/torchrl_env.py tests/unit/test_torchrl_env.py tests/regression/test_torchrl_sampling.py
git diff --check
```

**Acceptance checks:**

- [x] Three collector episodes per row no longer replay identical demand paths on CPU or CUDA.
- [x] Fresh same-seed runs reproduce complete multi-episode sequences on each device; explicit reseeding restarts that sequence.
- [x] Horizon/done cadence, terminal KPIs, autoreset observations and direct vector environment semantics remain covered and passing.
- [x] An adapter lifecycle regression is included in the existing TorchRL endpoint test file; required CPU/CUDA cases execute without skips.
- [x] No changes touch Monte Carlo generators, scenario models or physical transition semantics.

**Review focus:**

- Collector-triggered reset versus explicit reseed, redundant autoresets,
  terminal diagnostics, reproducible tests and endpoint test portability.

## Phase 1 - Compute stable normalization moments

**Goal:** Resolve ILCR-002 without losing population-variance or distributed-count semantics.

**Status:** complete

**Depends on:** Phase 0 - Preserve stochastic streams across TorchRL episodes

**Scope:**

- Replace the uncentered second-moment subtraction with a centered two-pass
  population variance: determine the count-weighted global mean, then reduce
  squared deviations around that mean and divide by the actual global count.
  Retain the existing count-weighted cumulative Welford merge.
- Use device tensors and existing distributed reduction helpers; maintain
  float32 public means/variances and float64 counts. Do not switch the entire
  simulator or observation pipeline to float64.
- Empty local contributions have zero sum/count; a globally empty update is
  a statistics no-op. Unequal rank counts must not become equal rank weights.
- Preserve normalization checkpoint keys and frozen-transform reconstruction.

**Out of scope:**

- Eliminating existing host initialization/count checks (Phase 2), new
  normalization strategies, changing epsilon, or rewriting saved statistics.

**Required reads:**

- `inventory-lab/src/training/normalization.py`
- `inventory-lab/src/distributed.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`

**Expected write surfaces:**

- `inventory-lab/src/training/normalization.py`
- `inventory-lab/tests/unit/test_normalization.py` (new)
- `inventory-lab/tests/unit/test_torchrl_env.py`
- `docs/config_schema.md`
- `plans/code-review-fixes.md` (coordinator bookkeeping only)

**Implementation order:**

1. Add scalar and per-feature offset-data regressions using a separately
   centered float64 population-variance oracle, and demonstrate the old zero
   variance for `[10000,10001,10002]` on CPU/CUDA.
2. Implement centered batch moments with zero-count handling and the existing
   cumulative update. Do not compute a difference of two large squared moments.
3. Cover unequal batch sizes, multiple updates, constant data, empty input,
   scalar rewards and per-feature observations. Compare unequal-rank and
   empty-rank reduction contributions to a concatenated independent oracle
   using deterministic reduction test doubles only at the collective boundary;
   exercise production `batch_stats`, not a duplicate test implementation.
4. Exercise state-dict and transform extra-state round trips, loaded frozen
   transforms and normalization values after another update. Document the
   numerical correction and preservation of historical loaded state.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_normalization.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py -m "not gpu" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_normalization.py -m gpu -q
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m ruff check src/training/normalization.py tests/unit/test_normalization.py tests/unit/test_torchrl_env.py
git diff --check
```

**Acceptance checks:**

- [x] Scalar/per-feature variance for the offset reproduction is `2/3` within `rtol=1e-5, atol=1e-6`; normalized values agree with the centered oracle on CPU/CUDA.
- [x] Multiple updates and unequal-rank test contributions match concatenated population moments and exact sample counts; globally empty updates preserve accumulated statistics.
- [x] Means/variances remain float32 and counts float64; constant-data output is finite and zero after centering.
- [x] Checkpoint/extra-state round trips retain values, and loaded frozen transforms do not update statistics.
- [x] No required CPU/CUDA tests skip; reductions remain on the selected device.

**Review focus:**

- Cancellation, reduction weighting/order, zero-count behavior, state mutation,
  normalization dtype and preserving loaded checkpoint contracts.

## Phase 2 - Remove normalization synchronization from hot paths

**Goal:** Resolve ILCR-003 while preserving Phase 1 arithmetic and checkpoint/device lifecycle.

**Status:** pending

**Depends on:** Phase 1 - Compute stable normalization moments

**Scope:**

- Remove repeated device reads for initialization and count-dependent control
  flow in warmed normalization. Track readiness through host metadata with
  explicit reconstruction/invalidation at load, shape change and device moves.
- Preserve serialized tensor fields including `initialized`; setup/load may
  read scalars, but per-call training and frozen inference may not.
- Keep zero-count cumulative updates correct using device-side selection and
  safe denominators. Do not replace `.item()` with another implicit Boolean
  conversion, dynamic tensor indexing or hidden transfer.
- Add meaningful CUDA profiler gates using the existing attribution helper.

**Out of scope:**

- TorchRL collector internals, new compilation/capture features, throughput
  claims, network architecture changes and unrelated simulator optimization.

**Required reads:**

- `inventory-lab/src/training/normalization.py`
- `inventory-lab/src/training/policy_adapters.py`
- `inventory-lab/src/envs/factory.py`
- `inventory-lab/examples/mlp/policy/policy.py`
- `inventory-lab/tests/unit/test_normalization.py`
- `inventory-lab/tests/profiler_helpers.py`
- `inventory-lab/tests/performance/test_rollout.py`
- `docs/gpu_simulator_performance.md`

**Expected write surfaces:**

- `inventory-lab/src/training/normalization.py`
- `inventory-lab/tests/unit/test_normalization.py`
- `inventory-lab/tests/performance/test_normalization.py` (new)
- `inventory-lab/tests/README.md`
- `docs/gpu_simulator_performance.md`
- `plans/code-review-fixes.md` (coordinator bookkeeping only)

**Implementation order:**

1. Add warmed CUDA profiler reproductions for observation and reward training
   transforms and a restored frozen observation transform. Warm and allocate
   inputs before entering named ranges; assert linked CUDA activity exists.
   Demonstrate the old scalar extraction/synchronization failure.
2. Replace hot-path readiness reads with metadata bookkeeping and eliminate
   count extraction without changing distributed or empty-input semantics.
   Keep serialized state compatible and propagate metadata at every supported
   load/restore/device-move path. Avoid introducing a second source of truth
   that can disagree with loaded tensors.
3. Test fresh initialization, shape changes, device moves, state-dict and
   extra-state loading, frozen inference, unfreezing, empty updates and repeated
   calls. Re-run independent Phase 1 arithmetic cases after lifecycle changes.
4. Extend profiler coverage through a tiny normalized environment step and
   the restored inference transform used by simulator policies. Attribute only
   protected product work; profiler shutdown and setup synchronization stay
   outside the ranges. Document test selections and their evidence limits.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_normalization.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_model.py tests/unit/test_torchrl_native_mlp_ppo.py -m "not gpu" -q
flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock env CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_normalization.py tests/performance/test_normalization.py tests/performance/test_rollout.py -m "gpu and not slow" -q
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m ruff check src/training/normalization.py tests/unit/test_normalization.py tests/performance/test_normalization.py
git diff --check
```

**Acceptance checks:**

- [ ] Every warmed training/frozen-inference normalization range has captured CUDA work and zero host scalar extractions, D2H copies, synchronization or dynamic `aten::nonzero` operations.
- [ ] The normalized environment-step gate executes observation/reward normalization through the real wrapper, not an isolated no-op path.
- [ ] Fresh/restored/frozen/unfrozen/shape-changed/device-moved instances use valid initialized statistics; no stale host metadata bypasses initialization or overwrites loaded values.
- [ ] Phase 1 numerical and count oracles still pass on CPU/CUDA, with no required skips.
- [ ] Existing simulator-cycle profiler tests pass; no new dependency or unsupported throughput claim is introduced.

**Review focus:**

- Cache lifecycle, serializer compatibility, hidden tensor truth tests,
  empty-batch weighting and non-vacuous profiler event attribution.

## Phase 3 - Persist evaluated MLP policy provenance

**Goal:** Resolve ILCR-004 with durable identity for the evaluated bundle and its exploration configuration.

**Status:** pending

**Depends on:** Phase 2 - Remove normalization synchronization from hot paths

**Scope:**

- Persist `manifest.extra.policy_evaluation` for standalone MLP evaluation,
  including the post-training evaluation caller. The metadata object has
  `schema_version: 1`, `policy_family: "torchrl_native_mlp"`,
  `bundle_schema_version: 4`, `bundle_digest_algorithm: "sha256"`,
  `bundle_digest_schema_version: 1`, `bundle_digest` (lowercase SHA-256),
  `stochastic` (Boolean), `base_seed` (integer) and `rank_seed_stride`
  (the existing `SEED_STRIDE`). The latter two describe the existing stochastic
  seed rule; they are recorded but unused when `stochastic` is false.
- Hash the validated loaded bundle's content, independent of pathname, mapping
  insertion order and device, so file and in-memory inputs with equal content
  have the same digest. Do not hash a later reread of a mutable file or raw
  `torch.save` bytes as the content identity.
- Keep the digest helper example-owned in `examples/mlp/policy/bundle.py` and
  bind metadata to the same validated bundle passed into policy construction.
  Persist through existing manifest `extra` support and rank-zero saving.
- Preserve the source/resolved scenario digests, schema-4 bundle format,
  manifest loader compatibility and current CLI/API signatures.

**Out of scope:**

- Adding policy to scenario identity, changing assistant receipt schemas,
  storing credentials or arbitrary source paths, copying entire bundles into
  result directories, and changing exploration or RNG behavior.

**Required reads:**

- `inventory-lab/examples/mlp/evaluate.py`
- `inventory-lab/examples/mlp/train.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/examples/mlp/policy/policy.py`
- `inventory-lab/examples/policy/evaluate.py`
- `inventory-lab/src/evaluation/manifest.py`
- `inventory-lab/src/evaluation/reporting.py`
- `inventory-lab/src/config/scenario.py`
- `inventory-lab/src/distributed.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `inventory-lab/tests/regression/test_evaluation.py`

**Expected write surfaces:**

- `inventory-lab/examples/mlp/evaluate.py`
- `inventory-lab/examples/mlp/policy/bundle.py`
- `inventory-lab/tests/unit/test_torchrl_native_mlp_model.py`
- `inventory-lab/tests/regression/test_mlp_evaluation_provenance.py` (new)
- `inventory-lab/examples/README.md`
- `docs/config_schema.md`
- `plans/code-review-fixes.md` (coordinator bookkeeping only)

**Implementation order:**

1. Add a tiny real evaluated-bundle artifact regression demonstrating missing
   metadata in the old caller. Reuse maintained valid bundle builders/fixtures;
   run a short scenario evaluation and inspect the actual saved manifest.
2. Implement a versioned, unambiguous SHA-256 content encoding for the validated
   schema-4 bundle. Encode nested mappings in sorted typed-key order; preserve
   sequence order and normalize list/tuple containers consistently. Distinguish
   scalar types, use finite canonical JSON scalar payloads, and frame values
   with type tags and byte lengths. Tensor payloads include canonical dtype,
   shape and detached contiguous CPU bytes; scalar/empty tensors must work.
   Include every accepted semantic bundle field (weights, model, observation,
   normalization/clip state, actions, feature layout and graph contract).
   Reject unsupported values before persistence rather than using `repr`,
   pickle identity or Python object addresses. Document the exact encoding.
3. Compute metadata from that loaded bundle and the actual evaluation arguments
   before rollout. Pass it through `build_scenario_manifest(extra=...)` on rank
   zero, without rereading the bundle or altering policy RNG consumption.
4. Verify equal file/in-memory content, reordered mappings, tensor clones and
   contiguous/noncontiguous equal-value tensors have equal identities; changing
   weights, normalization, action settings or other semantic content changes
   identity. Use expected framing bytes for at least one tiny independent hash
   oracle. Test metadata for both exploration settings and large integer seeds.
5. Save/load manifests from real tiny evaluations of distinct valid bundles;
   check exploration settings are distinguishable even for an identical bundle.
   Preserve older manifest loading, invalid-bundle-before-allocation rejection,
   rank-zero artifact ownership and existing stochastic base-seed/rank tests.
   Document new additive metadata and that old artifacts lack this information.

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_torchrl_native_mlp_model.py tests/regression/test_mlp_evaluation_provenance.py tests/regression/test_evaluation.py -m "not gpu" -q
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python -m ruff check examples/mlp/evaluate.py examples/mlp/policy/bundle.py tests/unit/test_torchrl_native_mlp_model.py tests/regression/test_mlp_evaluation_provenance.py
CUDA_VISIBLE_DEVICES="" uv run --frozen --directory inventory-lab --extra dev --extra torchrl python examples/mlp/evaluate.py --help
git diff --check
```

**Acceptance checks:**

- [ ] Real saved MLP manifests contain the exact versioned policy metadata with bundle digest, exploration Boolean and integer seed-rule inputs.
- [ ] Distinct semantic bundle content has distinct identity; equivalent file/mapping content and mapping reorderings have identical identity.
- [ ] Digest framing has an independent known-byte oracle; no object/path/serialization-container identity substitutes for semantic content.
- [ ] Deterministic/stochastic evaluations of the same bundle retain the same bundle digest but different exploration metadata; existing seed behavior is unchanged.
- [ ] Metadata binds the validated bundle actually evaluated; invalid bundles fail before allocation/persistence, and nonzero ranks do not write artifacts.
- [ ] Old manifest loading and schema-4 bundle round trips pass; scenario execution identity remains policy-independent.
- [ ] All exact phase commands pass, followed by the required final validation and fresh repository-wide CLEAR review.

**Review focus:**

- Hash coverage and canonical encoding, snapshot/TOCTOU consistency, actual
  exploration/seed settings, rank ownership and additive persistence compatibility.

## Assigned execution context

Run ID: `c2be7da3c86d46bd965ceb7d62ec74cc`. Runtime directory:
`/tmp/implement-plan-c2be7da3c86d46bd965ceb7d62ec74cc-a9h8u5pr`.
Bind the runtime environment variables above to this directory for every command.
