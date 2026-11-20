# Project Evaluation Runners

Arena's evaluation boundary is a JSON request, a project script, and a generic
result receipt. The project's root `evaluation/` directory owns its tool,
scripts, and shared settings. Arena snapshots that directory and declared
candidate inputs, manages the local process, and validates the result.
No agent or plugin registration is involved. See the
[contract reference](reference.md#evaluation-runner) for every request and result
field.

`project update` adds missing evaluation files and preserves project-owned
scripts and settings, including files from the older layout. Migrate custom
commands and any `evaluation.runner` override explicitly. Updating guidance does
not delete old files or convert an existing adapter. When changing request/result
protocol versions, migrate scripts and settings together; unsupported or missing
schema versions fail validation.

## Inventory Lab Adapter

`inventory-arena project init codex /path/to/project` installs
`evaluation/run.sh`, `evaluation/evaluate_inventory_lab.py`, the
standalone `evaluation/evaluation_contract.py` helper, and
`evaluation/protocol.yaml`. Keep settings as constants in `evaluation/run.sh`;
the entry point passes them to the adapter as CLI flags:

```bash
#!/usr/bin/env bash
set -euo pipefail

SCENARIO="constrained_economic_sku_classes"
HORIZON=455
DEVICE="cpu"
NUM_ENVS=1
POLICY_SEED=0
PROTOCOL="evaluation/protocol.yaml"

exec uv run python evaluation/evaluate_inventory_lab.py "$@" \
  --scenario "$SCENARIO" \
  --horizon "$HORIZON" \
  --device "$DEVICE" \
  --num-envs "$NUM_ENVS" \
  --policy-seed "$POLICY_SEED" \
  --protocol "$PROTOCOL"
```

The installed protocol has 90 warmup days and 365 measurement days, so the
horizon is 455 days. All experiments in the project use the same scenario,
protocol, and runtime settings. There is no separate evaluator config file and
no per-experiment override for those settings. Edit the shell entry point for
SSH, transfers, or Slurm execution. Dispatch through Arena with this tool input:

```json
{
  "experiment_id": "<existing-experiment-id>",
  "subagent": "evaluator",
  "inputs": {
    "policy_bundle": "runs/candidate/bundle"
  }
}
```

Add an input named `catalog` for a custom scenario catalog directory. These
input names belong to the Lab adapter. Arena itself does not load Lab schemas
or build its CLI command. Arena hashes every file in `evaluation/` plus the
named inputs for each attempt, excluding `__pycache__` directories. The adapter
verifies the actual hashes, runs the native evaluator into the attempt's
`native/` subdirectory, and
publishes `evaluation.json` with native metrics and artifact references.
The native receipt remains available under `native/` for detailed provenance.

## Another Tool: CSV Prediction Accuracy

Initialize a project with the standard Inventory Lab scripts:

```bash
inventory-arena project init codex /path/to/project
```

Then edit `evaluation/` to use your tool. The following example adds a small CSV
evaluator and changes `run.sh` to call it, keeping the installed contract helper.
The CSV evaluator uses only Python's standard library. A real project can call a
benchmark executable or another library at the same point.

Create `data/predictions.csv`:

```csv
expected,predicted
cat,cat
dog,cat
bird,bird
```

Save this as `evaluation/evaluate_custom.py`:

```python
"""Measure CSV prediction accuracy and publish an Arena result receipt."""

import argparse
import csv
import json
from pathlib import Path

from evaluation_contract import load_request, publish_result, verify_inputs


def main() -> None:
    """Evaluate the declared files and retain auditable counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-column", required=True)
    parser.add_argument("--predicted-column", required=True)
    args = parser.parse_args()
    request = load_request(args.request, args.output)
    verify_inputs(request)
    correct = 0
    total = 0

    with request.inputs["predictions"].open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            correct += row[args.expected_column] == row[args.predicted_column]
            total += 1

    if total == 0:
        raise ValueError("The prediction file must contain at least one row")

    request.output_directory.mkdir(parents=True, exist_ok=False)
    counts_path = request.output_directory / "counts.json"
    counts_path.write_text(
        json.dumps({"correct": correct, "total": total}) + "\n",
        encoding="utf-8",
    )
    # Publishing rehashes evaluation code and inputs; changed files fail.
    publish_result(
        request,
        metrics={"accuracy": correct / total},
        artifacts={"counts": "counts.json"},
        metadata={"tool": "csv-accuracy-v1"},
    )


if __name__ == "__main__":
    main()
```

Replace `evaluation/run.sh` with this entry point. The column names are shared
project constants passed as CLI flags, so no evaluator config file is needed:

```bash
#!/usr/bin/env bash
set -euo pipefail

EXPECTED_COLUMN="expected"
PREDICTED_COLUMN="predicted"

exec uv run python evaluation/evaluate_custom.py "$@" \
  --expected-column "$EXPECTED_COLUMN" \
  --predicted-column "$PREDICTED_COLUMN"
```

Configure the matching metric in the active Arena YAML, alongside your existing
judge and developer settings:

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

After restarting Arena, the evaluation tool input is:

```json
{
  "experiment_id": "<existing-experiment-id>",
  "subagent": "evaluator",
  "inputs": {"predictions": "data/predictions.csv"}
}
```

The example produces accuracy `2 / 3`, records the underlying counts, and
computes SHA-256 hashes from the actual evaluation directory and CSV. It never
copies the request's expected hash mapping into a successful result. Arena requires those
actual hashes to match the frozen snapshot, unchanged local inputs, valid local
artifact references, and a matching successful runner job before finalization.

For remote execution, transfer all declared inputs and collect the complete
output tree before returning zero. The script owns remote cancellation on
`SIGTERM`; Arena allows two seconds before killing its local process group and
does not reconnect to interrupted remote jobs.
