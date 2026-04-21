# ml-flow-integration.md

## Purpose

Phased plan to take MLflow from "built but unused" to the experiment system
of record for `inventory-lab`. Plumbing exists; missing is end-to-end
adoption, artifact propagation, server topology, registry, and sweeps.

## Delivery rule

**One PR per phase**, branched from latest `main` (e.g.
`mlflow-phase-2-artifacts`). PR title prefix: `ml-flow Phase N: <goal>`.
PR description must state: (a) phase, (b) §3 exit criteria with evidence,
(c) the standing TensorBoard non-regression check, (d) §4 test-coverage
delta. Update the Status table and per-phase "what shipped" subsection in
the same PR. Per `CLAUDE.md` Phase Boundary Rule: stop after merge and
wait for explicit approval before starting the next phase.

(Phase 1 was merged directly to `main` as `5aae393` before this rule.)

## Guiding principle (non-negotiable)

**TensorBoard remains the live monitoring backend. MLflow becomes the
system of record. Both run side-by-side via `CompositeTracker`. No phase
removes, weakens, or gates TensorBoard.**

- `CompositeTracker` fan-out (`src/inventory_lab/tracking/tracker.py`
  L56-116) is the contract: every metric/param/artifact goes to all
  enabled backends. No MLflow-only or TensorBoard-only code paths.
- `configs/tracking/mlflow.yaml` enables both backends. Disabling
  TensorBoard in any shipping experiment is forbidden.
- TensorBoard `log_dir: runs` stays intact.
- The per-backend try/except in `CompositeTracker` (L75-76) is
  load-bearing — a failing/hung MLflow backend must not break or slow
  TensorBoard logging. Worst case: lose system-of-record write, keep
  live monitoring.

## Status

| Phase | Status | Notes |
| --- | --- | --- |
| Phase 1 — Turn it on | **Complete** | Both shipped experiments wire `tracking: configs/tracking/mlflow.yaml`; README has "Experiment tracking" section; `mlruns/` gitignored; integration test asserts both backends present. |
| Phase 2 — Artifact propagation | **Complete** | PPO `save_checkpoint` calls `tracker.log_artifact`; `save_results` propagates `summary.json` + `manifest.json`; `_snapshot_resolved_config` logs a `resolved_config.json` once per run (train + evaluate). |
| Phase 3 — Tracking server topology | **Complete** | `MLFLOW_TRACKING_URI` and `MLFLOW_ARTIFACT_URI` env vars override `MLflowConfig` at tracker construction; README documents dev/persistent/team-shared tiers, team-server browsing, and the soft-fallback contract. |
| Phase 4 — Model Registry | **Complete** | `MLflowTracker.log_model` invoked from `PPOTrainer.save_checkpoint`; `inventory-lab register-policy <run_id>` promotes a run's `policy/` artifact into the registry; `inventory-lab evaluate --model-uri models:/<name>/<stage>` loads from the registry. |
| Phase 5 — Sweeps and nested runs | **Next** | Requires Phases 3 + 4. |

### Phase 1 — what shipped

- `configs/experiments/baseline_experiment.yaml` and
  `configs/experiments/ts1_experiment.yaml` reference
  `tracking: configs/tracking/mlflow.yaml` (keeps `tensorboard.enabled:
  true`; purely additive).
- `.gitignore` ignores `mlruns/` and `mlflow.db`.
- `README.md` has "Experiment tracking" section: local artifact location,
  `mlflow ui` launch command/URL, dep note, experiment/tag filters,
  TensorBoard equivalent.
- New test
  `TestExperimentConfigTracking.test_shipped_experiments_enable_both_backends`
  asserts every `configs/experiments/*.yaml` resolves to a
  `CompositeTracker` containing both backends.
- No source code changes; sub-config resolver at
  `src/inventory_lab/config/experiment.py` L192-196 already accepted a
  path string for `tracking:`.

### Phase 2 — what shipped

- `PPOTrainer.save_checkpoint` (`src/inventory_lab/training/ppo.py`)
  calls `self._tracker.log_artifact(path)` after the local `torch.save`
  succeeds. The local `runs/<name>/checkpoint_*.pt` write path is
  unchanged; tracker call is guarded by `self._tracker is not None`.
- `save_results` (`src/inventory_lab/evaluation/reporting.py`) accepts an
  optional `tracker` parameter and propagates `summary.json` and (when a
  manifest is supplied) `manifest.json` via `tracker.log_artifact` after
  the local writes complete. Default `tracker=None` preserves backward
  compatibility for direct callers / tests.
- New helper `_snapshot_resolved_config` in `src/inventory_lab/run.py`
  serializes the validated `ExperimentConfig` (Pydantic
  `model_dump(mode="json")`) to `resolved_config.json` inside the run's
  `output_dir` and logs it as an artifact. When no `output_dir` is set,
  a temp file is used and cleaned up after the call. Wired in once per
  run for both `run_train` and `run_evaluate`, immediately after
  `tracker.start_run(...)`.
- `run_evaluate` now passes `tracker` into `save_results`; the previous
  redundant `tracker.log_artifact(summary.json / manifest.json)` calls
  in `run.py` were removed (logic moved to the writer).
- Per-backend failures continue to be isolated by `CompositeTracker`
  L75-76 try/except, so a slow/unreachable MLflow backend cannot affect
  the local-disk writes upstream of these new calls.

**Tests added** (`tests/test_tracking.py::TestPhase2ArtifactPropagation`):

- `test_ppo_checkpoint_calls_log_artifact` — spy tracker observes
  exactly one `log_artifact(<ckpt_path>)` after `save_checkpoint`.
- `test_ppo_checkpoint_without_tracker_still_saves` — `tracker=None`
  path still writes to disk (backward compat).
- `test_save_results_logs_summary_artifact` — spy tracker sees
  `summary.json` after `save_results`.
- `test_save_results_logs_manifest_artifact` — spy tracker also sees
  `manifest.json` when a manifest is passed.
- `test_save_results_without_tracker_still_writes` — default behavior
  unchanged.
- `test_resolved_config_snapshot_writes_and_logs` — snapshot file lands
  in `output_dir` and is logged.
- `test_resolved_config_snapshot_uses_temp_when_no_output_dir` — temp
  file is logged then cleaned up.

**Standing TensorBoard non-regression.** None of the changes touch
`tensorboard_tracker.py`, `TensorBoardConfig`, the `runs/` layout, the
metric set logged to TensorBoard in `PPOTrainer.train`, or the
`CompositeTracker` ordering / try/except. All new artifact-side calls
go through `CompositeTracker.log_artifact`, which already isolates
per-backend failures.

### Phase 2 — implementer checklist *(complete)*

1. **PPO checkpoint artifacts.** In `src/inventory_lab/training/ppo.py`,
   at the existing `Checkpoint saved: runs/<run>/checkpoint_NNNNNN.pt`
   write site, call `tracker.log_artifact(<path>)` after the local write
   succeeds. Do not move/remove the local write.
2. **Eval summary JSON artifact.** In
   `src/inventory_lab/evaluation/reporting.py`, after the JSON is
   written, call `tracker.log_artifact(<path>)`.
3. **Resolved-config snapshot.** Once per run (after
   `tracker.start_run(...)`), serialize the resolved `ExperimentConfig`
   to a temp file and `log_artifact` it.
4. **Tests.** Spy/fake tracker; assert `log_artifact` is called for each
   checkpoint save and each eval summary write.
5. **Standing invariants.** TensorBoard event content unchanged; local
   `runs/<name>/checkpoint_*.pt` contents unchanged; MLflow failures
   still caught by the L75-76 try/except.

Carry forward the §3 Phase 2 risks (large checkpoint upload latency, ~2x
local disk usage under file store) into the PR description.

### Phase 3 — what shipped

- `MLflowConfig` (`src/inventory_lab/config/tracking.py`) gained an
  optional `artifact_location: str | None` field (default `None`).
  Existing YAMLs are unaffected; `extra="forbid"` is unchanged.
- `MLflowTracker.__init__`
  (`src/inventory_lab/tracking/mlflow_tracker.py`) resolves
  `MLFLOW_TRACKING_URI` and `MLFLOW_ARTIFACT_URI` env vars (constants
  `ENV_TRACKING_URI` / `ENV_ARTIFACT_URI` exported from the module) and
  uses them to override `MLflowConfig.tracking_uri` /
  `MLflowConfig.artifact_location`. Resolved values are exposed on the
  tracker as `tracking_uri` and `artifact_location` properties for
  observability.
- The env-var values are **snapshotted once at module import** into
  `_INITIAL_TRACKING_URI` / `_INITIAL_ARTIFACT_URI`. This is load-bearing:
  `mlflow.set_tracking_uri(...)` mutates `os.environ[MLFLOW_TRACKING_URI]`
  as a side effect, so a naive per-construction `os.environ.get` would
  cause the first tracker built in a process to clobber the YAML default
  of every subsequent tracker. The snapshot captures the user's actual
  shell-set override and is immune to MLflow's own writes. Tests
  simulating an override patch the module attribute directly.
- When `experiment_name` is set, an `artifact_location` (from env or
  YAML) is passed to `mlflow.create_experiment` only when the experiment
  doesn't already exist — MLflow pins `artifact_location` at creation,
  so existing experiments retain their original artifact root. The
  README calls this out explicitly.
- `create_tracker` (`src/inventory_lab/tracking/tracker.py`) now logs
  the resolved `uri` / `artifact_location` from the constructed
  `MLflowTracker` so the startup log surfaces what the env var actually
  pointed at.
- README "Experiment tracking" section gained three new subsections:
  "Tracking server topology" (dev / persistent / team-shared table +
  invocation examples), "Viewing experiments on the team server", and
  "Fallback when the tracking server is unreachable" (documents the
  L75-76 try/except soft-fallback and the `MLFLOW_TRACKING_URI=mlruns`
  re-run pattern).
- No source changes touch `tensorboard_tracker.py`, `TensorBoardConfig`,
  the `runs/` layout, or `CompositeTracker` ordering / try/except. The
  TensorBoard `log_dir` remains local under `runs/` regardless of which
  MLflow tier is selected.

**Tests added** (`tests/test_tracking.py::TestMLflowTracker`):

- `test_tracking_uri_env_var_overrides_yaml` — `MLFLOW_TRACKING_URI`
  overrides `MLflowConfig.tracking_uri` at construction; the resolved
  value is what `mlflow.set_tracking_uri` receives.
- `test_tracking_uri_yaml_used_when_env_unset` — YAML default is
  preserved when no env override is present.
- `test_artifact_uri_env_var_creates_experiment_with_location` —
  `MLFLOW_ARTIFACT_URI` is forwarded to `create_experiment` when the
  experiment doesn't exist yet.
- `test_artifact_uri_skips_create_when_experiment_exists` — existing
  experiments are never re-created (MLflow contract).
- `test_artifact_location_yaml_default` — YAML
  `artifact_location` is honored when no env override is present.

**Standing TensorBoard non-regression.** No code path touched here can
affect TensorBoard scalar writes; per-backend isolation in
`CompositeTracker` is unchanged.

### Phase 4 — what shipped

- `Tracker` protocol gained `log_model(model, artifact_path="policy",
  extra_state=None)` (`src/inventory_lab/tracking/tracker.py`).
  `CompositeTracker.log_model` fans out to every backend that defines
  the method (skipped via `getattr` for backends that don't, so old
  third-party trackers are not broken). Per-backend failures stay
  isolated by the same try/except contract as L75-76.
- `MLflowTracker.log_model`
  (`src/inventory_lab/tracking/mlflow_tracker.py`) calls
  `mlflow.pytorch.log_model(pytorch_model=..., artifact_path="policy")`.
  When `extra_state` is supplied (obs/reward normalizer state, log_std,
  shape metadata), it is serialized via `torch.save` to a temp file and
  passed as `extra_files=[...]` so registry consumers can recover the
  full inference pipeline, not just the bare `state_dict`.
- `TensorBoardTracker.log_model` is a deliberate no-op that records the
  invocation as a text tag for traceability — there is no model concept
  in TensorBoard and the registry is exclusively MLflow.
- `PPOTrainer.save_checkpoint` (`src/inventory_lab/training/ppo.py`)
  now calls `self._tracker.log_model(self._raw_policy,
  artifact_path="policy", extra_state=...)` *after* the existing
  `log_artifact(<ckpt_path>)`. The raw checkpoint is preserved (Phase 4
  exit criterion: "Loading by local path still works"). Subsequent
  saves overwrite the run-relative `policy/` path so the registered
  model always reflects the latest weights; per-step history is
  retained on disk via the `checkpoint_*.pt` files.
- New `run_register_policy(run_id, name=None, stage="Staging",
  artifact_path="policy")` in `src/inventory_lab/run.py` calls
  `mlflow.register_model("runs:/<run_id>/policy", name)` and
  `MlflowClient.transition_model_version_stage(...)`. When `name` is
  omitted it is derived from the run's `experiment_name`,
  `algorithm`, and `policy_family` params (e.g.
  `ts1_train-ppo-mlp`); the helper raises if none are present.
- New CLI: `inventory-lab register-policy <run_id> [--name NAME]
  [--stage Staging|Production|Archived|None]
  [--artifact-path policy]`.
- `run_evaluate` (`src/inventory_lab/run.py`) gained an optional
  `model_uri` argument; CLI surfaces it as `inventory-lab evaluate
  --model-uri <models:/<name>/Production | runs:/<run_id>/policy>`.
  `--checkpoint` and `--model-uri` are mutually exclusive (an explicit
  `ValueError` is raised). Loader (`_load_policy_from_registry`) calls
  `mlflow.pytorch.load_model(model_uri, map_location=device)`,
  downloads the artifact dir via `mlflow.artifacts.download_artifacts`
  to recover `policy_state.pt`, rebuilds the `RunningMeanStd`
  observation normalizer, and assembles a `MLPRolloutPolicy` adapter
  that is bit-equivalent to the local-checkpoint code path. When the
  extras are missing (e.g. an externally registered model), eval still
  runs but logs a warning and falls back to no normalization.
- Manifest extras now record `model_uri` when registry-loaded so the
  `summary.json` provenance points at the registry version, not a
  local path.

**Tests added** (`tests/test_tracking.py::TestPhase4ModelRegistry`):

- `test_ppo_checkpoint_calls_log_model` — `save_checkpoint` invokes
  `log_model` exactly once with `artifact_path="policy"` and shape
  metadata, in addition to the existing `log_artifact`.
- `test_ppo_checkpoint_log_model_includes_obs_normalizer` — when
  `obs_normalizer` is active, its `mean`/`var`/`count` ride along in
  `extra_state`.
- `test_mlflow_log_model_invokes_pytorch_log_model` — `MLflowTracker`
  forwards to `mlflow.pytorch.log_model` (no `extra_files` when no
  extras supplied).
- `test_mlflow_log_model_attaches_extra_state` — `extra_state` is
  serialized to `policy_state.pt` and forwarded via `extra_files`;
  the file is deserializable by `torch.load`.
- `test_run_register_policy_promotes_to_stage` — happy path: registers
  and transitions to `Staging` with the params-derived default name.
- `test_run_register_policy_explicit_name_overrides_default` —
  `--name` and non-default `--stage` honored.
- `test_default_registry_name_*` — three tests covering the
  `<exp>-<algo>-<policy>` template and its degraded fallbacks.
- `test_run_evaluate_rejects_both_checkpoint_and_model_uri` — guards
  the mutual-exclusion contract with a clear `ValueError`.

**Standing TensorBoard non-regression.** No code path touched here
writes to TensorBoard scalars, hparams, or events. The TensorBoard
backend's `log_model` is a text-only no-op; per-backend failure
isolation in `CompositeTracker` is unchanged.

---

## 1. Current state

| Aspect | Status | Citation |
| --- | --- | --- |
| `Tracker` protocol + `CompositeTracker` fan-out | Built | `src/inventory_lab/tracking/tracker.py` L19-116 |
| MLflow backend | Built | `src/inventory_lab/tracking/mlflow_tracker.py` |
| TensorBoard backend (live, in production) | Built | `src/inventory_lab/tracking/tensorboard_tracker.py` |
| Tracking config schema | Built | `src/inventory_lab/config/tracking.py` |
| `tracking:` key on `ExperimentConfig` | Built, with sub-config path resolution | `src/inventory_lab/config/experiment.py` L86, L192-196 |
| Reference tracking config (both backends) | Exists | `configs/tracking/mlflow.yaml` |
| `mlflow` dep | Required | `pyproject.toml` L27 (`mlflow>=2.10`) |
| Tracker tests | Exist | `tests/test_tracking.py` |
| Adoption by shipped experiments | **Done in Phase 1** | — |
| Artifact propagation from PPO | **Missing (Phase 2)** | `tracker.log_artifact(...)` never called from `src/inventory_lab/training/ppo.py` |
| MLflow `enabled` default | `False` in `MLflowConfig`; only ref config flips on | — |
| Model Registry usage | None | — |
| Sweep integration | Trainable exists at `src/inventory_lab/tuning/trainable.py`; no nested-run wiring | — |
| Tracking-server topology guidance | None — default `tracking_uri: mlruns` is local file store | — |

---

## 2. Target end state

- TensorBoard preserved as live monitoring backend (invariant).
- Every shipping experiment logs to both TensorBoard (live) and MLflow
  (system of record) by default.
- All checkpoints, eval JSONs, and resolved config snapshots are MLflow
  artifacts; TensorBoard event files remain on local disk.
- Trained policies registered into Model Registry with stage transitions.
- Ray Tune sweeps emit nested MLflow runs; each child trial still emits
  its own TensorBoard event file.
- Documented tracking-server topology covers local-dev and team-shared
  with a single env-var override.

---

## 3. Phased rollout plan

Standing exit criterion for every phase:

> **TensorBoard event files under `runs/<run>/` are still produced, still
> scrubbable in `tensorboard --logdir runs`, and contain the same scalar
> series as a pre-phase baseline run of the same training command.**

### Phase 1 — Turn it on  *(Complete)*

**Goal.** MLflow active alongside TensorBoard for every shipping
experiment; a developer can find runs in the MLflow UI from README alone.

**Scope.** Add `tracking: configs/tracking/mlflow.yaml` to each shipped
experiment. Add an "Experiment tracking" README section covering both
backends: local `mlruns/` location, `mlflow ui --backend-store-uri
./mlruns` (URL `http://127.0.0.1:5000`), dep note, experiment/run
filters (e.g. `experiment_name: inventory-lab`, `project: inventory-lab`
tag), and the TensorBoard equivalent (`tensorboard --logdir runs`)
side-by-side. No source code changes — `experiment.py` L192-196 already
accepts a path string.

**Exit criteria.** (1) Run shows up under `mlruns/` with params/metrics.
(2) Startup log shows both `TensorBoard tracker enabled` and `MLflow
tracker enabled`. (3) TensorBoard event scalar content matches baseline.
(4) New contributor can find a run in MLflow UI from README alone.

**Risks.** `mlruns/` clutter — mitigated via `.gitignore`.

### Phase 2 — Artifact propagation

**Goal.** Checkpoints, eval summaries, and resolved configs become
MLflow artifacts. Local-disk persistence unchanged (TensorBoard,
dashboard, and existing tooling depend on it).

**Scope.** Wire `tracker.log_artifact(...)` into:
- PPO checkpoint save in `src/inventory_lab/training/ppo.py`.
- Eval summary JSON in `src/inventory_lab/evaluation/reporting.py`.
- Resolved/merged experiment config at run start (so each MLflow run is
  reproducible from the artifact alone).

MLflow gets a **copy** via `log_artifact`; it does not replace local
disk persistence.

**Exit criteria.** (1) MLflow UI Artifacts tab shows checkpoints, eval
JSON, frozen config. (2) Local `runs/<name>/checkpoint_*.pt` files
identical. (3) TensorBoard scalars unchanged.

**Risks.** Large checkpoint upload latency stalling the loop — mitigate
with background-thread upload or async logging. ~2x disk usage under
local file store — mitigate via Phase 3 SQLite + artifact-dir, symlinks,
or remote artifact store.

**Sizing.** 1-2 PRs.

### Phase 3 — Tracking server topology

**Goal.** One config pattern across local dev, persistent
single-machine, and team-shared deployments.

| Tier | Tracking URI | Artifact store | Use case |
| --- | --- | --- | --- |
| Dev (default) | `mlruns` (local file store) | colocated | Single-user, ephemeral |
| Persistent single-machine | `sqlite:///mlflow.db` | local artifact dir | Single-user, durable |
| Team-shared | `http://mlflow.<org>.internal:5000` (Postgres) | `s3://`/`gs://`/`azure://` | Multi-user, system-of-record |

**Scope.** Add env-var override pattern (`MLFLOW_TRACKING_URI`,
`MLFLOW_ARTIFACT_URI`) so the same shipped config works across machines.
MLflow's client honors `MLFLOW_TRACKING_URI` natively; YAML is default,
env var overrides. TensorBoard `log_dir` stays local under `runs/`
regardless. Extend the README "Experiment tracking" section with the
env-var override pattern, a "Viewing experiments on the team server"
subsection, and a fallback bullet ("if MLflow logging fails, training
still completes; re-run with `MLFLOW_TRACKING_URI=mlruns` to fall back
to local file store").

**Exit criteria.** (1) Documented invocation that hits a remote server
while TensorBoard writes locally. (2) Documented soft-fallback when the
remote server is unreachable (via existing L75-76 try/except). (3)
README explains how to point at each tier.

**Risks.** Remote outage — already handled by `CompositeTracker`
try/except; doc just makes it explicit.

**Sizing.** 1 PR (env-var hook if not present) + README/ops updates.

### Phase 4 — Model Registry

**Goal.** Trained policies versioned, named, stage-promoted via MLflow
Model Registry. Eval can load by registry URI rather than filesystem.

**Scope.**
- Replace raw `log_artifact(checkpoint.pt)` with
  `mlflow.pytorch.log_model(...)` for the policy network. Keep the raw
  checkpoint artifact during transition.
- Add CLI helper (`inventory-lab register-policy <run_id>`) to promote
  a run's model into the registry under e.g. `ts1-ppo-mlp` with stage
  `Staging`.
- Wire `inventory-lab eval` to optionally load
  `models:/ts1-ppo-mlp/Production` instead of a local checkpoint path.

Local checkpoint format and path unchanged.

**Exit criteria.** (1) Eval reproducibly loads by registry URI. (2)
Loading by local path still works. (3) Registry shows versioned/named/
stage-tagged entry per run.

**Risks.** Registry name collisions — mitigate with experiment-scoped
naming (`<experiment_name>-<algorithm>`, e.g. `ts1-ppo-mlp`).
`mlflow.pytorch.log_model` pickling — keep policy classes importable
from a stable module path.

**Sizing.** 1-2 PRs.

### Phase 5 — Sweeps and nested runs

**Goal.** Ray Tune sweeps produce one parent MLflow run with N child
trial runs, navigable as one experiment. Live sweep monitoring works in
TensorBoard.

**Scope.** Wire each Ray Tune trial in
`src/inventory_lab/tuning/trainable.py` to start a nested MLflow run
under a parent sweep run. Parent params: search space, budget, name.
Child params: sampled config. Child metrics: per-update training metrics.
Each trial keeps writing its own TensorBoard event file under
`runs/<sweep>/<trial>/`.

**Exit criteria.** (1) One parent + N child MLflow runs viewable as one
experiment. (2) `tensorboard --logdir runs/<sweep>/` shows all N trials'
curves in real time.

**Risks.** Run-tagging contention against a remote server — mitigate
with exponential backoff on `mlflow.start_run` (MLflow client retry env).

**Sizing.** 1-2 PRs.

---

## 4. Cross-cutting concerns

### TensorBoard non-regression

Every phase verifiable against a TensorBoard-only baseline. Recommended:
keep a "golden" baseline event file checked in (or a regen script) so
exit criteria are mechanically checkable. A failing/unreachable MLflow
server must not slow or block TensorBoard writes (guaranteed by L75-76
try/except in `CompositeTracker`).

### Backward compatibility

- Never remove the per-backend try/except in `CompositeTracker`.
- Never make MLflow a hard dependency of training success — the
  `ImportError` fallback at `tracker.py` L153-158 must remain.
- Never reorder backends to put MLflow first in a way that could block
  TensorBoard on slow MLflow operations.

### Test coverage delta per phase

Starting point: `tests/test_tracking.py`.

- **Phase 1** *(shipped):* integration test loads an experiment with the
  MLflow tracking config and asserts both backends present in the
  resulting `CompositeTracker`.
- **Phase 2:** `log_artifact` called for each checkpoint save and each
  eval summary write.
- **Phase 3:** `MLFLOW_TRACKING_URI` env var overrides YAML at tracker
  construction.
- **Phase 4:** `mlflow.pytorch.log_model` called; model loadable from
  resulting URI.
- **Phase 5:** Tune sweep produces nested MLflow runs with expected
  parent/child relationship.
- **Standing across all phases:** with MLflow misconfigured / server
  down, TensorBoard writes still succeed.

### Failure modes

| Failure | Mitigation | TensorBoard impact |
| --- | --- | --- |
| MLflow server unreachable | L75-76 try/except per call | None |
| `start_run` raises | Same try/except | None |
| Object-store creds missing | Per-`log_artifact` failure caught | None — local checkpoints intact |
| Registry name collision | Experiment-scoped naming; CLI validates | None |
| Large checkpoint upload stalls training | Background-thread / async upload | None |
| `mlflow` package missing | `ImportError` fallback (`tracker.py` L153-158) | None |

Pattern: every MLflow failure degrades to "no system-of-record write"
while preserving the live TensorBoard write.

---

## 5. Phase dependencies

```mermaid
flowchart TD
    P1[Phase 1: Turn it on] --> P2[Phase 2: Artifact propagation]
    P2 --> P3[Phase 3: Tracking server topology]
    P2 --> P4[Phase 4: Model Registry]
    P3 --> P5[Phase 5: Sweeps and nested runs]
    P4 --> P5
    TB[TensorBoard live monitoring] -.preserved across all phases.-> P1
    TB -.preserved across all phases.-> P5
```

Unlocks per phase: P1 → per-run params/metrics in MLflow UI; P2 →
reproducible runs from artifacts alone; P3 → team-shared experiment
history; P4 → versioned policy lifecycle; P5 → single-pane sweep
navigation.

If you only have time for one phase: **Phase 1** (purely additive,
unblocks the chain).

---

## 6. Out of scope

- Removing/deprecating/weakening TensorBoard, or touching
  `tensorboard_tracker.py` / `TensorBoardConfig`.
- Routing TensorBoard event files into MLflow as artifacts (defeats
  live-monitoring use case).
- Adopting MLflow Projects / `mlflow run` execution; `inventory-lab
  train` is the canonical runner.
- Multi-tenancy / auth on the tracking server (deployment concern).
- Replacing the `runs/` directory layout (contract with TensorBoard and
  the dashboard).
