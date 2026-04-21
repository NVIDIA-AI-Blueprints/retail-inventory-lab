# ml-flow-integration.md

## Purpose

A phased plan to take MLflow from "built but unused" to fully integrated as
the experiment system of record for `inventory-lab`. The plumbing already
exists in this repo; what is missing is end-to-end adoption, artifact
propagation, a real tracking-server topology, model registry usage, and
sweep integration. This document sequences that work into five phases that
each ship a complete end-to-end working state.

## Delivery rule (process)

**Each phase ships as its own pull request.** No phase may piggy-back on
another phase's PR, even when scoped as a one-line YAML change. This
keeps the TensorBoard non-regression check, the per-phase exit criteria,
and the test-coverage delta in §4 mechanically reviewable in isolation.

Concretely, per phase:

1. Branch from the latest `main` (e.g. `mlflow-phase-2-artifacts`).
2. Implement only the scope of that phase (see §3). Do not bundle
   speculative work from later phases.
3. Update this document's **Status** table and the per-phase "what
   shipped" subsection in the same PR.
4. Open one PR per phase. Title prefix: `ml-flow Phase N: <goal>`.
5. PR description must explicitly state: (a) which phase, (b) the exit
   criteria from §3 with evidence each is met, (c) the standing
   TensorBoard non-regression check from §3, (d) the test-coverage
   delta from §4 added in this PR.
6. Per the **Phase Boundary Rule** in `CLAUDE.md`: stop after the PR
   merges and wait for explicit approval before branching for the next
   phase. Do not auto-start.

Note: Phase 1 was merged directly to `main` (commit `5aae393`) before
this rule was added; Phases 2-5 follow the per-phase PR rule.

## Status

| Phase | Status | Notes |
| --- | --- | --- |
| Phase 1 — Turn it on | **Complete** | Both shipped experiments wire `tracking: configs/tracking/mlflow.yaml`; README has an "Experiment tracking" section; `mlruns/` is gitignored; integration test asserts both backends are present per shipped experiment. |
| Phase 2 — Artifact propagation | **Next** | Wire `tracker.log_artifact(...)` into the PPO checkpoint save path, the eval JSON write path, and a one-shot resolved-config snapshot at run start. |
| Phase 3 — Tracking server topology | Pending | Requires Phase 2. |
| Phase 4 — Model Registry | Pending | Requires Phase 2. |
| Phase 5 — Sweeps and nested runs | Pending | Requires Phases 3 + 4. |

### Phase 1 — what shipped

- `configs/experiments/baseline_experiment.yaml` and
  `configs/experiments/ts1_experiment.yaml` now reference
  `tracking: configs/tracking/mlflow.yaml`. The reference config keeps
  `tensorboard.enabled: true`, so this is purely additive (TensorBoard
  invariant preserved).
- `.gitignore` now ignores `mlruns/` and `mlflow.db`.
- `README.md` has a new "Experiment tracking" section covering: the
  default local artifact location, the exact `mlflow ui` launch command
  and URL, that `mlflow` is already a dep, how to filter to the
  `inventory-lab` experiment in the UI, the `project: inventory-lab`
  tag, and the side-by-side TensorBoard equivalent.
- New integration test
  `TestExperimentConfigTracking.test_shipped_experiments_enable_both_backends`
  loads every `configs/experiments/*.yaml` and asserts the resulting
  `CompositeTracker` contains **both** a `TensorBoardTracker` and an
  `MLflowTracker`. This is the Phase 1 test prescribed in §4 of this
  doc.
- No source code changes — the sub-config resolver at
  `src/inventory_lab/config/experiment.py` L192-196 already accepted a
  path string for `tracking:`.

### Phase 1 exit criteria — verification

1. **MLflow run appears under `mlruns/` with params and per-update
   metrics.** Verified mechanically by
   `TestRunBaselineTracking::test_baseline_produces_mlflow_run`
   (existing test, still passing). A user-facing check: run
   `inventory-lab train configs/experiments/baseline_experiment.yaml`
   and inspect `mlruns/`.
2. **Startup log shows both `TensorBoard tracker enabled` and
   `MLflow tracker enabled` lines.** Guaranteed by the factory at
   `src/inventory_lab/tracking/tracker.py` L141 and L148-152 once both
   backends are enabled in config — which is now the shipped default.
3. **TensorBoard scalar content unchanged vs. baseline.** No code path
   touched; only YAML/README/gitignore/test additions. The standing
   non-regression criterion is satisfied by construction.
4. **A new contributor can find a run in the MLflow UI from the README
   alone.** The README "Experiment tracking" section now contains the
   exact launch command, URL, experiment name, and tag filter.

### Next: Phase 2 — Artifact propagation

The next phase to implement is **Phase 2** as specified in §3 below.
Concrete checklist for the implementer:

1. **PPO checkpoint artifacts.** In
   `src/inventory_lab/training/ppo.py`, locate the existing
   `Checkpoint saved: runs/<run>/checkpoint_NNNNNN.pt` write site and
   call `tracker.log_artifact(<path>)` immediately after the local
   write succeeds. Do **not** remove or move the local-disk write —
   `runs/<run>/` remains the canonical on-disk path.
2. **Eval summary JSON artifact.** In
   `src/inventory_lab/evaluation/reporting.py`, after the eval summary
   JSON is written to local disk, call `tracker.log_artifact(<path>)`.
3. **Resolved-config snapshot at run start.** Once per run (in the
   trainer / runner entrypoint, immediately after
   `tracker.start_run(...)`), serialize the fully resolved
   `ExperimentConfig` to a temp file and `log_artifact` it. This makes
   every MLflow run reproducible from the artifact alone.
4. **Tests (per §4 test plan).** Add a test that asserts
   `tracker.log_artifact` is called for each checkpoint save and each
   eval summary write. Use a fake/spy tracker rather than driving real
   MLflow.
5. **Invariant checks (standing).** TensorBoard event content
   unchanged; local `runs/<name>/checkpoint_*.pt` files unchanged in
   contents; MLflow failures still caught by the L75-76 try/except in
   `CompositeTracker`.

Risks called out in §3 Phase 2 (large checkpoint upload latency, ~2x
local disk usage under file store) apply unchanged — note them in the
Phase 2 PR description.

---

## Guiding principle (non-negotiable)

**TensorBoard remains the live monitoring backend. MLflow becomes the
system of record. Both run side-by-side via `CompositeTracker`. No phase
removes, weakens, or gates TensorBoard.**

Concretely:

- The `CompositeTracker` fan-out at
  [src/inventory_lab/tracking/tracker.py](src/inventory_lab/tracking/tracker.py)
  (L56-116) is the contract. Every metric, param, and artifact written by
  the trainer goes to **all** enabled backends. No phase introduces an
  MLflow-only or TensorBoard-only code path.
- The reference [configs/tracking/mlflow.yaml](configs/tracking/mlflow.yaml)
  enables both backends (`tensorboard.enabled: true` and
  `mlflow.enabled: true`). Every experiment that adopts MLflow does so via
  this config (or an equivalent that keeps `tensorboard.enabled: true`).
  Disabling TensorBoard in any shipping experiment is forbidden.
- The TensorBoard `log_dir: runs` path stays intact so existing
  `tensorboard --logdir runs` workflows keep working unchanged.
- The try/except isolation in `CompositeTracker` (L75-76) already
  guarantees that a failing or hung MLflow backend cannot break or slow
  TensorBoard logging. This isolation is **load-bearing** and must not be
  removed.
- Worst case under any failure (MLflow server down, object storage
  unavailable, registry collision, slow upload): we lose the
  system-of-record write but keep the live monitoring write. TensorBoard
  is the always-on fallback.

---

## 1. Current state

Audit performed against `main` at the time of writing.

| Aspect | Status | Citation |
| --- | --- | --- |
| `Tracker` protocol and `CompositeTracker` fan-out | Built | [src/inventory_lab/tracking/tracker.py](src/inventory_lab/tracking/tracker.py) L19-116 |
| MLflow backend (full Tracker protocol implementation) | Built | [src/inventory_lab/tracking/mlflow_tracker.py](src/inventory_lab/tracking/mlflow_tracker.py) |
| TensorBoard backend (live monitoring, in production use today) | Built and live | [src/inventory_lab/tracking/tensorboard_tracker.py](src/inventory_lab/tracking/tensorboard_tracker.py) |
| Schema for tracking config | Built | [src/inventory_lab/config/tracking.py](src/inventory_lab/config/tracking.py) |
| Experiment-level wiring (`tracking:` key on `ExperimentConfig`) | Built, with sub-config path resolution | [src/inventory_lab/config/experiment.py](src/inventory_lab/config/experiment.py) L86, L192-196 |
| Reference tracking config with both backends enabled | Exists | [configs/tracking/mlflow.yaml](configs/tracking/mlflow.yaml) |
| `mlflow` package dependency | Required (not optional) | [pyproject.toml](pyproject.toml) L27 (`mlflow>=2.10`) |
| Tests for tracker behavior | Exist | [tests/test_tracking.py](tests/test_tracking.py) |
| **Adoption by shipped experiments** | **Missing** - no file under `configs/experiments/` references `tracking:` |
| **Artifact propagation from PPO trainer** | **Missing** - `tracker.log_artifact(...)` is never called from [src/inventory_lab/training/ppo.py](src/inventory_lab/training/ppo.py); checkpoints land only in local `runs/<name>/` |
| **MLflow `enabled` default** | `False` (in `MLflowConfig`); only the reference config flips it on |
| **Model Registry usage** | None |
| **Sweep integration** | Tune trainable exists at [src/inventory_lab/tuning/trainable.py](src/inventory_lab/tuning/trainable.py); no nested-run wiring |
| **Tracking-server topology guidance** | None - default `tracking_uri: mlruns` is a local file store |

The code path that demonstrates the gap most clearly: a current ts1
training run produces this startup line and only this:

```
INFO     TensorBoard tracker enabled (log_dir=runs)
```

If MLflow were active, the factory at
[src/inventory_lab/tracking/tracker.py](src/inventory_lab/tracking/tracker.py)
L148-152 would emit a second line beginning `MLflow tracker enabled`.

---

## 2. Target end state

"Fully integrated" means all of the following are true:

- **TensorBoard is preserved as the live monitoring backend**, unchanged
  in scope and behavior. This is an invariant, not a goal.
- Every shipping experiment under `configs/experiments/` logs to **both**
  TensorBoard (live) and MLflow (system of record) by default.
- All training checkpoints, eval JSONs, and resolved config snapshots are
  MLflow artifacts. TensorBoard event files remain on local disk for fast
  scrubbing.
- Trained policies register into the MLflow Model Registry with stage
  transitions (`None -> Staging -> Production`).
- Hyperparameter sweeps via Ray Tune (already a dep, see
  [pyproject.toml](pyproject.toml) L28) emit nested MLflow runs; each
  child trial still emits its own TensorBoard event file for live
  inspection.
- A documented, opinionated tracking-server topology covers the local-dev
  case and the team-shared case with a single env-var override pattern.

---

## 3. Phased rollout plan

Five phases. Each phase ships an end-to-end working state. Each phase
carries a standing exit criterion in addition to the phase-specific ones:

> **TensorBoard event files under `runs/<run>/` are still produced, still
> scrubbable in `tensorboard --logdir runs`, and contain the same scalar
> series as a pre-phase baseline run of the same training command.**

### Phase 1 - Turn it on

**Goal.** MLflow logging is active alongside TensorBoard for every
shipping experiment, and a developer can find and view those runs in the
MLflow UI without external help.

**Scope.**

- Add `tracking: configs/tracking/mlflow.yaml` to each shipped
  experiment YAML, starting with
  [configs/experiments/ts1_experiment.yaml](configs/experiments/ts1_experiment.yaml)
  and rolling forward to the others. The reference config keeps
  `tensorboard.enabled: true`, so this is purely additive.
- Add an "Experiment tracking" section to [README.md](README.md) covering
  both backends. The MLflow side must include, at minimum:
  - The default local artifact location (`mlruns/` relative to repo root,
    matching `tracking_uri: mlruns` in
    [configs/tracking/mlflow.yaml](configs/tracking/mlflow.yaml)).
  - The exact command to launch the local UI:
    `mlflow ui --backend-store-uri ./mlruns` (and the default browser URL
    `http://127.0.0.1:5000`).
  - A note that `mlflow` is already a dep
    ([pyproject.toml](pyproject.toml) L27), so no extra install step.
  - How to filter to a specific experiment (e.g.
    `experiment_name: inventory-lab` from the reference tracking config)
    and a specific run (by `run_name` or by tags like `project:
    inventory-lab`).
  - The TensorBoard equivalent (`tensorboard --logdir runs`) presented
    side-by-side, so readers see both as first-class options:
    TensorBoard for live scalars during training, MLflow for browsing
    historical runs, params, and (later, after Phase 2) artifacts.

No source code changes. The sub-config resolver at
[src/inventory_lab/config/experiment.py](src/inventory_lab/config/experiment.py)
L192-196 already accepts a path string for `tracking:`.

**Exit criteria.**

1. A ts1 training run shows up under `mlruns/` with params and per-update
   metrics.
2. Startup log shows both `TensorBoard tracker enabled` and
   `MLflow tracker enabled` lines.
3. The same run's `runs/<name>/` TensorBoard event file is byte-comparable
   in scalar content to a pre-Phase-1 baseline run of the same command.
4. A new contributor following only the README can train a ts1 run, open
   the MLflow UI locally, find their run, and view its params and
   metrics without asking for help.

**Risks.** Local `mlruns/` directory pollution if forgotten on cleanup.
Mitigation: add to `.gitignore` if not already present.

**Sizing.** 1 PR, 1-line YAML change per experiment, plus a README
section.

### Phase 2 - Artifact propagation

**Goal.** Checkpoints, eval summaries, and resolved configs become MLflow
artifacts. Local-disk persistence is unchanged.

**Scope.**

- Wire `tracker.log_artifact(...)` into the PPO checkpoint save path in
  [src/inventory_lab/training/ppo.py](src/inventory_lab/training/ppo.py)
  (the existing path that emits
  `Checkpoint saved: runs/<run>/checkpoint_NNNNNN.pt`).
- Same for the eval summary JSON path in
  [src/inventory_lab/evaluation/reporting.py](src/inventory_lab/evaluation/reporting.py).
- Log the resolved/merged experiment config as an artifact at run start
  so every MLflow run is reproducible from the artifact alone.

The local checkpoint path under `runs/<name>/` is preserved unchanged.
MLflow gets a **copy** via `log_artifact`, it does not replace local disk
persistence (which TensorBoard, the dashboard, and existing tooling
depend on).

**Exit criteria.**

1. Opening a run in the MLflow UI shows checkpoints, eval JSON, and a
   frozen config under the run's Artifacts tab.
2. Local `runs/<name>/checkpoint_*.pt` files still exist with identical
   contents.
3. TensorBoard scalar output unchanged vs. baseline (standing criterion).

**Risks.**

- Large checkpoint upload latency could stall the training loop. Mitigate
  by running `log_artifact` in a background thread or by using async
  MLflow logging if the artifact store is remote.
- Disk pressure under a local file store grows ~2x (local + `mlruns/`
  copy). Mitigate by symlinking on Phase 3 with the SQLite + artifact-dir
  config, or by relying on the remote artifact store from Phase 3 onward.

**Sizing.** 1-2 PRs.

### Phase 3 - Tracking server topology

**Goal.** A single config pattern that works for local dev, persistent
single-machine, and team-shared deployments.

**Scope.** No code change in this phase if env-var precedence is added
generically. Documented progression:

| Tier | Tracking URI | Artifact store | Use case |
| --- | --- | --- | --- |
| Dev (default) | `mlruns` (local file store) | colocated with tracking | Single-user, ephemeral |
| Persistent single-machine | `sqlite:///mlflow.db` | local artifact dir | Single-user, durable, queryable |
| Team-shared | `http://mlflow.<org>.internal:5000` (Postgres backend) | `s3://...` or `gs://...` or `azure://...` | Multi-user, system-of-record |

Add an env-var override pattern (e.g. `MLFLOW_TRACKING_URI`,
`MLFLOW_ARTIFACT_URI`) so the same shipped config works across
environments without YAML edits per machine. MLflow's own client honors
`MLFLOW_TRACKING_URI` natively; document that the YAML value is the
default and the env var is the override.

TensorBoard's `log_dir` stays local under `runs/` regardless of where
MLflow points. The two backends are decoupled by design.

Extend the README "Experiment tracking" section added in Phase 1 with:

- The env-var override pattern (`MLFLOW_TRACKING_URI=http://...
  inventory-lab train ...`).
- A "Viewing experiments on the team server" subsection: the team server
  URL, how to set `MLFLOW_TRACKING_URI` in a developer's shell once so
  they can open the UI in their browser at the same URL and see all
  team runs (no per-run UI command needed when the server is remote).
- A short troubleshooting bullet: "If MLflow logging fails (server down,
  creds missing), training still completes and TensorBoard logs are
  unaffected. Re-run with `MLFLOW_TRACKING_URI=mlruns` to fall back to
  the local file store."

**Exit criteria.**

1. A documented `inventory-lab train` invocation that hits a remote
   tracking server while TensorBoard continues to write to local `runs/`.
2. A documented fallback when the remote server is unreachable: MLflow
   logging fails softly via the existing `CompositeTracker` try/except;
   TensorBoard logging is unaffected.
3. The README explains how to point at each tier (local file store,
   local SQLite, remote server) and how to view runs in each.

**Risks.** Remote-server outage during training. Already handled by the
L75-76 try/except in `CompositeTracker`; the doc only needs to make this
behavior explicit to operators.

**Sizing.** 1 PR for an env-var override hook (if not already present),
plus README and ops doc updates.

### Phase 4 - Model Registry

**Goal.** Trained policies are versioned, named, and stage-promoted via
MLflow Model Registry. Eval and downstream consumers can load policies by
registry URI rather than filesystem path.

**Scope.**

- Replace raw `log_artifact(checkpoint.pt)` with
  `mlflow.pytorch.log_model(...)` for the policy network so it registers
  as a versioned model. Keep the raw checkpoint artifact too for
  backward compatibility during the transition.
- Add a small CLI helper (e.g. `inventory-lab register-policy <run_id>`)
  that promotes a run's model into the registry under a name like
  `ts1-ppo-mlp` with stage `Staging`.
- Wire `inventory-lab eval` to optionally load
  `models:/ts1-ppo-mlp/Production` instead of a local checkpoint path.

The local checkpoint format and path are unchanged. Existing
TensorBoard-based debugging workflows that load checkpoints by filesystem
path keep working.

**Exit criteria.**

1. An eval run reproducibly loads a policy by registry URI.
2. Loading by local path still works.
3. The registry shows a versioned, named, stage-tagged entry per run.

**Risks.**

- Registry name collisions across experiments. Mitigate with an
  experiment-scoped naming convention (`<experiment_name>-<algorithm>`,
  e.g. `ts1-ppo-mlp`).
- `mlflow.pytorch.log_model` serializes the model class - guard against
  pickling issues by keeping policy classes importable from a stable
  module path.

**Sizing.** 1-2 PRs.

### Phase 5 - Sweeps and nested runs

**Goal.** Hyperparameter sweeps via Ray Tune produce a single parent
MLflow run with N child trial runs, navigable as a single experiment.
Live sweep monitoring still works in TensorBoard.

**Scope.** Wire each Ray Tune trial in
[src/inventory_lab/tuning/trainable.py](src/inventory_lab/tuning/trainable.py)
to start a nested MLflow run under a parent sweep run.

- Parent run params: search space definition, sweep budget, sweep name.
- Child run params: sampled config for that trial.
- Child run metrics: per-update training metrics (same as today's
  per-trial logging).

Each trial continues to write its own TensorBoard event file under
`runs/<sweep>/<trial>/` so live monitoring of an in-flight sweep stays
trivial in the TensorBoard UI.

**Exit criteria.**

1. A Tune sweep produces one parent + N child MLflow runs viewable as a
   single experiment.
2. `tensorboard --logdir runs/<sweep>/` shows all N trials' scalar curves
   in real time.

**Risks.** MLflow run-tagging contention if many trials start
simultaneously against a remote server. Mitigate by exponential backoff
on `mlflow.start_run` (MLflow client supports retry envs).

**Sizing.** 1-2 PRs.

---

## 4. Cross-cutting concerns

### TensorBoard non-regression

Every phase must be verifiable against a TensorBoard-only baseline run.
Recommended workflow: keep a "golden" baseline event file checked in (or
a script that regenerates one on demand) so the per-phase exit criterion
is mechanically checkable rather than visually inspected.

A failing or unreachable MLflow tracking server must not slow down or
block TensorBoard writes. This is what the L75-76 try/except in
`CompositeTracker` guarantees today and the doc reinforces it as
load-bearing.

### Backward compatibility

The `Tracker` protocol and `CompositeTracker` fan-out at
[src/inventory_lab/tracking/tracker.py](src/inventory_lab/tracking/tracker.py)
already isolate MLflow failures from TensorBoard writes. Preserve that
shape:

- Never remove the per-backend try/except in `CompositeTracker`.
- Never make MLflow a hard dependency of training success. The
  `ImportError` fallback at L153-158 must remain.
- Never reorder backends to put MLflow first in a way that could block
  TensorBoard on slow MLflow operations.

### Test coverage delta per phase

Existing [tests/test_tracking.py](tests/test_tracking.py) is the starting
point. New tests must cover the dual-backend invariant explicitly:

- Phase 1: integration test that loads an experiment with
  `tracking: configs/tracking/mlflow.yaml` and asserts both backends are
  present in the resulting `CompositeTracker`.
- Phase 2: test that `log_artifact` is called for each checkpoint save
  and each eval summary write.
- Phase 3: test that `MLFLOW_TRACKING_URI` env var overrides the YAML
  value at tracker construction time.
- Phase 4: test that `mlflow.pytorch.log_model` is called and that the
  model is loadable from the resulting URI.
- Phase 5: test that a Tune sweep produces nested MLflow runs with the
  expected parent/child relationship.
- **Standing across all phases:** test that with MLflow misconfigured or
  the server down, TensorBoard writes still succeed.

### Failure modes and mitigations

| Failure | Mitigation | TensorBoard impact |
| --- | --- | --- |
| MLflow server unreachable | L75-76 try/except catches per-call | None - TensorBoard writes succeed |
| MLflow client raises on `start_run` | Same try/except path | None |
| S3/GCS/Azure credentials missing | Per-`log_artifact` failure caught | None - local checkpoints still exist |
| Registry name collision | Experiment-scoped naming convention; CLI helper validates name before promote | None |
| Large checkpoint upload stalls training | Background-thread upload (Phase 2 risk) or async MLflow logging | None |
| `mlflow` package missing | `ImportError` fallback at `tracker.py` L153-158 | None |

The pattern is consistent: every MLflow failure mode degrades to "no
system-of-record write for this event" while preserving the live
TensorBoard write.

---

## 5. Phased dependency diagram

```mermaid
flowchart TD
    P1[Phase 1: Turn it on] --> P2[Phase 2: Artifact propagation]
    P2 --> P3[Phase 3: Tracking server topology]
    P2 --> P4[Phase 4: Model Registry]
    P3 --> P5[Phase 5: Sweeps and nested runs]
    P4 --> P5

    P1 -. unblocks .-> live[Per-run params and metrics in MLflow UI]
    P2 -. unblocks .-> repro[Reproducible runs from artifacts alone]
    P3 -. unblocks .-> shared[Team-shared experiment history]
    P4 -. unblocks .-> versioned[Versioned policy lifecycle]
    P5 -. unblocks .-> sweepView[Single-pane sweep navigation]

    TB[TensorBoard live monitoring] -.preserved across all phases.-> P1
    TB -.preserved across all phases.-> P5
```

If you only have time for one phase: **Phase 1.** It is purely additive,
ships an immediately useful state (per-run params and metrics in the
MLflow UI), and unblocks the dependency chain for everything after.

---

## 6. Out of scope

Explicit non-goals to keep this plan bounded:

- **Removing, deprecating, or weakening TensorBoard.** TensorBoard is the
  live monitoring backend and stays first-class. No phase touches
  [src/inventory_lab/tracking/tensorboard_tracker.py](src/inventory_lab/tracking/tensorboard_tracker.py)
  or the `TensorBoardConfig` schema.
- **Routing TensorBoard event files into MLflow as artifacts.** They live
  on local disk by design - duplicating them into MLflow object storage
  is wasteful and would defeat the live-monitoring use case.
- **Adopting MLflow Projects / `mlflow run`-based execution.** The
  repo's CLI entrypoint `inventory-lab train` is the canonical runner;
  we log to MLflow, we do not launch via it.
- **Multi-tenancy / auth on the tracking server.** Deployment concern,
  not integration concern. Out of scope here even though Phase 3 assumes
  a server exists.
- **Replacing the existing `runs/` directory layout.** It is the contract
  with TensorBoard and the dashboard. MLflow paths sit alongside, not in
  place of, this layout.
