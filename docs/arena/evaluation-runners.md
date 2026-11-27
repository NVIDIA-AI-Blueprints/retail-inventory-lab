# Project Evaluation Runners

Project initialization creates an `evaluation/` folder at the project root.
Its settings apply to every experiment. `project update` adds missing files
and preserves existing scripts and settings.

## Evaluation Files

| File | Purpose |
| --- | --- |
| `evaluation/run.sh` | Launches evaluation and holds shared settings such as scenario, horizon, device, environment count, policy seed, and protocol path. |
| `evaluation/protocol.yaml` | Defines the Inventory Lab evaluation protocol, including warmup, measurement, episodes, seeds, and metrics. |
| `evaluation/evaluate_inventory_lab.py` | Runs Inventory Lab, validates its results, and records metrics and effective settings. |
| `evaluation/evaluation_contract.py` | Provides helpers to locate the candidate, verify inputs, and save and print the result JSON. |

## Customize Evaluation

- Edit constants in `evaluation/run.sh` to change shared evaluation settings.
  Edit `evaluation/protocol.yaml` to change the protocol. Keep the horizon
  consistent with the warmup and measurement periods.
- Edit `evaluation/run.sh` to use SSH, file transfers, or Slurm. The launcher
  must wait for completion, collect results locally, and handle remote
  cancellation. The contract helper verifies files and writes receipts.
  Developer cluster settings do not change this launcher.
- To use another evaluation tool, replace `evaluate_inventory_lab.py` with your
  adapter and update `run.sh` to invoke it. Use `evaluation_contract.py` to
  verify inputs and publish results. Update project guidance to describe the
  new candidate format.
- If metric names or units change, update `experiments.metric_catalog` in
  Arena's active configuration and restart Arena.

The launcher receives the absolute experiment run and source directories, in
that order, also exposed as `ARENA_RUN_DIR` and `ARENA_SRC_DIR`. It owns input
validation, hashing, and output layout. Print the final result JSON to stdout
and send progress to stderr; see the
[runner contract](reference.md#evaluation-runner) for details.

## Candidate and Results

Developers publish the final candidate in `runs/<slug>/policy-bundle/`.
For Inventory Lab, it contains `policy.py` and its inference assets; see the
[policy interface](../lab/evaluation.md#bundle-contract). Export or copy real
files into the handoff; symlinks in its path or contents are rejected.
Arena runs official evaluation when development completes, when the experiment
is moved to Evaluate, or again when an Arena restart interrupted the previous
attempt, separately from the developer's own checks, through the
`subagents.evaluator` process backend.
The script receives the run and source directories and uses the project
settings; it never sees the experiment conversation.

Each Inventory Lab attempt writes to
`runs/<slug>/policy-bundle/eval/<request-id>/`:

- `evaluation.json`: metrics, input hashes, and artifact references.
- `settings.json`: the effective evaluation settings.
- `native/`: Inventory Lab's detailed results.

Earlier attempts remain available. See [recovery](operations.md#permissions-and-recovery)
for interrupted evaluations.
