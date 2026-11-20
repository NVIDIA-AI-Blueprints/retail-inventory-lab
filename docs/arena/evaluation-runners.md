# Project Evaluation Runners

Arena runs the project's `evaluation/run.sh` as code. The runner receives one
absolute experiment run directory and reads the final candidate from its
`policy-bundle/` folder. It writes each attempt under
`policy-bundle/eval/<request-id>/`. No agent or plugin registration is involved.
See the [contract reference](reference.md#evaluation-runner) for the process
environment and result receipt.

`project update` adds missing evaluation files and preserves existing scripts
and settings. Existing projects must migrate their launcher and adapter to the
single run-directory argument explicitly; refreshing guidance does not rewrite
an edited runner. Previously persisted evaluations retain their old contract
for recovery.

## Inventory Lab Adapter

`inventory-arena project init codex /path/to/project` installs `evaluation/run.sh`,
`evaluate_inventory_lab.py`, the standard-library `evaluation_contract.py` helper,
and `protocol.yaml`. Keep shared settings as constants in the launcher:

```bash
#!/usr/bin/env bash
set -euo pipefail

SCENARIO="constrained_economic_sku_classes"
HORIZON=455
DEVICE="cpu"
NUM_ENVS=1
POLICY_SEED=0
PROTOCOL="evaluation/protocol.yaml"

exec uv run python evaluation/evaluate_inventory_lab.py \
  --scenario "$SCENARIO" \
  --horizon "$HORIZON" \
  --device "$DEVICE" \
  --num-envs "$NUM_ENVS" \
  --policy-seed "$POLICY_SEED" \
  --protocol "$PROTOCOL" \
  "$@"
```

The installed protocol has 90 warmup days and 365 measurement days, totaling
455 days. The repository's examples retain their historical settings: a
545-day horizon, 180 warmup days, 365 measurement days, 1,000 reserved episodes,
CUDA, 32 environments, and policy seed 42. Each project uses its shared settings
for all experiments; there is no per-experiment evaluator configuration.

The developer publishes the selected policy at `runs/<slug>/policy-bundle`,
including `policy.py` with `load_policy(bundle_dir)` and its required assets.
An authored `bundle.json` is optional. Use real directories throughout the
handoff's project-relative path and contents, with regular files for all
inference assets. Symlinks are rejected, including project-contained links.
Export or copy the selected files into the handoff, materializing nested
assets before dispatch, so Git and Git LFS can track their contents. The judge
and manager do not choose a checkpoint path. Their evaluation tool input is simply:

```json
{
  "experiment_id": "<existing-experiment-id>",
  "subagent": "evaluator"
}
```

Arena hashes the evaluation program and policy files. It excludes the bundle's
top-level `eval/`, cache directories, and Python bytecode. Candidate links and
aliases into generated output fail validation. Each attempt has a fresh ID and
a stored canonical receipt path. Receipts from historical linked handoffs
remain accessible at those persisted paths; new exports must be real folders.

The default adapter verifies actual input hashes, runs the native evaluator,
and writes these files inside the attempt directory:

- `evaluation.json`: verified metrics, input hashes, artifacts, and metadata.
- `settings.json`: effective scenario, horizon, device, environment count, policy
  seed, protocol path, and protocol SHA-256, also included in receipt metadata.
- `evaluator/`: the exact verified evaluator files, including `run.sh` and the
  protocol. This retains additional hardcoded launcher values such as site
  settings for Slurm.
- `native/`: Inventory Lab's detailed receipt, summaries, and episode artifacts.

Developers run development checks with separate seeds and output paths. Arena's
official evaluator executes outside the developer. Manual runner invocation is
also possible with `bash evaluation/run.sh /absolute/project/runs/<slug>`; it
creates its own attempt ID and does not change Arena experiment state.

## Another Tool: CSV Prediction Accuracy

The same handoff can carry another tool's inputs. Replace the installed adapter
and update project guidance to describe that tool. This example uses only the
Python standard library and puts `predictions.csv` in
`runs/<slug>/policy-bundle/`:

```csv
expected,predicted
cat,cat
dog,cat
bird,bird
```

Save this as `evaluation/evaluate_custom.py`:

```python
"""Measure CSV prediction accuracy and retain its settings and launcher."""

import argparse
import csv
import json
import shutil
from pathlib import Path

from evaluation_contract import load_run, publish_result


def main() -> None:
    """Evaluate the fixed candidate folder and publish auditable counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--expected-column", required=True)
    parser.add_argument("--predicted-column", required=True)
    args = parser.parse_args()
    request = load_run(args.run_directory)
    correct = 0
    total = 0

    with (request.policy_bundle / "predictions.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        for row in csv.DictReader(stream):
            correct += row[args.expected_column] == row[args.predicted_column]
            total += 1

    if total == 0:
        raise ValueError("The prediction file must contain at least one row")

    settings = {
        "expected_column": args.expected_column,
        "predicted_column": args.predicted_column,
    }
    output = request.output_directory
    output.mkdir(parents=True, exist_ok=False)
    (output / "counts.json").write_text(
        json.dumps({"correct": correct, "total": total}) + "\n",
        encoding="utf-8",
    )
    (output / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(request.evaluation_path / "run.sh", output / "run.sh")
    # Publishing rehashes evaluation code and policy inputs; changed files fail.
    publish_result(
        request,
        metrics={"accuracy": correct / total},
        artifacts={
            "counts": "counts.json",
            "settings": "settings.json",
            "launcher": "run.sh",
        },
        metadata={"tool": "csv-accuracy-v1", "settings": settings},
    )


if __name__ == "__main__":
    main()
```

Replace `evaluation/run.sh` with this entry point. Its column names are shared
project constants:

```bash
#!/usr/bin/env bash
set -euo pipefail

EXPECTED_COLUMN="expected"
PREDICTED_COLUMN="predicted"

exec uv run python evaluation/evaluate_custom.py \
  --expected-column "$EXPECTED_COLUMN" \
  --predicted-column "$PREDICTED_COLUMN" \
  "$@"
```

Configure the metric in Arena's active YAML alongside existing judge and
developer settings:

```yaml
experiments:
  metric_catalog:
    metrics:
      - key: accuracy
        label: Accuracy
        format: number
        minimum: 0
        maximum: 1
        direction: maximize
        display_order: 0
        leaderboard_priority: 1
```

After restarting Arena, dispatch with the same experiment ID and evaluator role
shown above. The example produces accuracy `2 / 3`, records counts and effective
settings, and hashes the actual evaluator and CSV bytes. Arena accepts metrics
only after validating the unchanged inputs, receipt, artifacts, and successful
managed process. Custom runners should retain their effective settings and
launcher alongside results as this example does.

For SSH or Slurm execution, stage inputs with the same project-relative layout
and verify the staged bytes. Export a real policy directory with regular files
before dispatch; transfer-time dereferencing does not make a linked local
handoff valid. Forward attempt identity and digest, translate the output
environment path for the remote
project root, and collect the complete result tree into Arena's assigned local
output before returning zero. The launcher owns remote cancellation on
`SIGTERM`; Arena allows two seconds before killing its local process group and
does not reconnect to interrupted remote jobs.
