---
name: experiment-status-logging
description: "Use when maintaining file-backed Inventory Lab experiment dashboards, logging supply-chain experiment status, creating or updating experiments/registry.json, installing the static leaderboard, lineage, and Kanban HTML templates, syncing TensorBoard logs to shared dashboard-accessible locations, or coordinating multiple agents/processes that update experiment run state, metrics, artifacts, README links, parent_id lineage, ranks, and statuses safely."
---

# Experiment Status Logging

## Purpose

Keep `experiments/registry.json` as the source of truth for a static experiment
dashboard while supply-chain experiments run. The leaderboard, lineage, and
Kanban pages are views; the running agent should update JSON and run artifacts,
not hand-edit HTML.

## Quick Start

Install the dashboard templates into the repo-local `experiments/` folder:

```bash
python3 .agents/skills/experiment-status-logging/scripts/install_dashboard.py --dashboard-dir experiments
```

Start a local preview server:

```bash
cd experiments
python3 -m http.server 8080
```

Open `http://localhost:8080/leaderboard.html`,
`http://localhost:8080/lineage.html`, or `http://localhost:8080/kanban.html`.
If port `8080` is busy, choose another port. The HTML templates fetch
`registry.json` every few seconds and fall back to embedded sample data only
when the registry is missing or invalid.

## Registry Contract

Use `experiments/registry.json` as a compact current-state index. Keep verbose
logs in per-run `events.jsonl` files and full details in each experiment README.

Minimum shape:

```json
{
  "updated_at": "2026-07-07T18:30:00Z",
  "experiments": [
    {
      "id": "exp-004",
      "name": "VFA CuOpt Candidate Planner",
      "status": "tuning",
      "parent_id": "exp-002",
      "rank": 1,
      "metrics": {
        "cost": 42.1,
        "service_level": 0.964,
        "reward": 1512.8
      },
      "readme_path": "runs/exp-004/README.html",
      "artifacts": [
        "runs/exp-004/config.yaml",
        "runs/exp-004/metrics.json"
      ],
      "updated_at": "2026-07-07T18:25:00Z",
      "latest_note": "Best live branch after VFA terminal-value tuning."
    }
  ]
}
```

Use only these statuses unless the dashboard is updated to understand more:
`queued`, `coding`, `training`, `tuning`, `complete`, `failed`.

Store paths relative to the dashboard folder. Use UTC ISO timestamps with a
trailing `Z`. Preserve unknown fields when updating existing experiments.

## When To Update

Update the registry at meaningful workflow boundaries, not for every log line:

- Create or fork a run: add the experiment with `queued`, `parent_id`,
  `readme_path`, initial artifacts, and a short `latest_note`.
- Start implementation: set `coding`.
- Launch training/evaluation: set `training`, record the config artifact, and
  update the README path if it exists.
- Tune a promising branch: set `tuning`; include the parent run and current best
  metrics.
- Reach a checkpoint worth showing: merge new metrics and refresh rank.
- Create or refresh important artifacts: append artifact paths after the files
  exist.
- When TensorBoard logs exist: copy or sync them down to a shared
  dashboard-accessible path such as `experiments/runs/<id>/tensorboard/`, then
  register that directory as an artifact.
- Finish successfully: set `complete`, final metrics, final rank, final note.
- Fail or abort: set `failed`, keep prior metrics/artifacts, and write a concise
  failure note.

For long active jobs, a heartbeat update every 1-5 minutes is enough for
liveness. Do not hold a registry lock while training, evaluating, downloading,
copying TensorBoard logs, or rendering README files.

## TensorBoard Log Copies

When a run writes TensorBoard events on a worker, Slurm node, scratch disk, or
remote cluster, make a best-effort copy into the shared experiment folder so the
logs survive the job and are easy to inspect from the dashboard host.

Recommended target:

```text
experiments/runs/<experiment-id>/tensorboard/
```

Use `rsync` for remote or incremental copies. Keep this outside the registry
lock and register the copied directory after the sync succeeds:

```bash
mkdir -p experiments/runs/exp-008/tensorboard
rsync -a \
  "$REMOTE_HOST:$REMOTE_TENSORBOARD_DIR/" \
  experiments/runs/exp-008/tensorboard/

python3 .agents/skills/experiment-status-logging/scripts/update_registry.py \
  --registry experiments/registry.json \
  --id exp-008 \
  --artifact runs/exp-008/tensorboard/ \
  --field tensorboard_path=runs/exp-008/tensorboard/ \
  --note "Synced TensorBoard logs to the shared experiment folder."
```

For very large log directories, copy only TensorBoard event files and metadata
needed for inspection. Keep generated TensorBoard logs out of git unless the
user explicitly promotes them.

## Safe Update Command

Prefer the bundled updater for every registry change. It acquires an exclusive
lock on `registry.json.lock`, reads the latest registry under that lock, merges
one experiment update, writes a temp file in the same directory, fsyncs it, and
atomically replaces `registry.json`.

Create a queued fork:

```bash
python3 .agents/skills/experiment-status-logging/scripts/update_registry.py \
  --registry experiments/registry.json \
  --id exp-008 \
  --name "Reward Shaping Ablation" \
  --status queued \
  --parent-id exp-004 \
  --readme-path runs/exp-008/README.html \
  --artifact runs/exp-008/config.yaml \
  --note "Queued to test service penalty slope."
```

Record live metrics:

```bash
python3 .agents/skills/experiment-status-logging/scripts/update_registry.py \
  --registry experiments/registry.json \
  --id exp-008 \
  --status training \
  --rank 2 \
  --metric cost=45.7 \
  --metric service_level=0.959 \
  --metric reward=1459.2 \
  --note "Checkpoint 12 improved service without cost regression."
```

Mark a failure without discarding context:

```bash
python3 .agents/skills/experiment-status-logging/scripts/update_registry.py \
  --registry experiments/registry.json \
  --id exp-008 \
  --status failed \
  --note "Stopped after rollout 37: GPU memory exceeded."
```

For fields not covered by flags, pass a JSON object:

```bash
python3 .agents/skills/experiment-status-logging/scripts/update_registry.py \
  --registry experiments/registry.json \
  --experiment-json @runs/exp-008/registry_patch.json
```

## Manual Thread-Safe Fallback

If another language or process must update the registry directly, use the same
cooperative protocol:

1. Acquire an exclusive lock on `experiments/registry.json.lock`.
2. Read and parse the current `registry.json` while holding the lock.
3. Merge only the intended experiment fields; preserve unknown fields.
4. Write complete JSON to a temp file in the same directory.
5. Flush and fsync the temp file.
6. Atomically rename the temp file over `registry.json`.
7. Fsync the containing directory when the platform supports it.
8. Release the lock.

This is thread-safe only among writers that honor the same lock. On filesystems
where advisory locks are unreliable, route updates through a single writer or
use an atomic directory-lock convention.

Never truncate and rewrite `registry.json` in place. Never ignore a malformed
registry by overwriting it; stop, report the parse error, and repair from the
latest trustworthy state.

## Ranking And Lineage Rules

- Treat `parent_id` as lineage. Set it when a run is created or forked; mutate it
  only to correct a known mistake.
- Use `rank: null` for queued or unscored runs.
- Recompute rank whenever visible comparison metrics change. Lower `cost` is
  better; higher `service_level` and `reward` are better. If the project uses a
  composite score, keep rank consistent with that score and explain it in the
  README.
- Keep one `id` for a restarted same experiment. Create a new `id` only when the
  hypothesis, code path, config, or parent changes enough to count as a fork.

## Bundled Resources

- `scripts/update_registry.py`: locked atomic registry updater.
- `scripts/install_dashboard.py`: copies bundled templates and creates an empty
  registry only when one does not exist.
- `assets/dashboard/leaderboard.html`: sortable live leaderboard template.
- `assets/dashboard/lineage.html`: Mermaid-based lineage template.
- `assets/dashboard/kanban.html`: status-column board template for queued,
  coding, training, tuning, complete, and failed runs.

After any direct registry edit, validate the JSON:

```bash
python3 -m json.tool experiments/registry.json >/dev/null
```
