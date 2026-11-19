# Project Evaluation Runners

Arena's evaluation boundary is a JSON request, a project script, and a generic
result receipt. The project owns its evaluation tool and config schema. Arena
snapshots the declared inputs, manages the local process, and validates the
result. No agent or plugin registration is involved. See the
[contract reference](reference.md#evaluation-runner) for every request and result
field.

`project update` preserves project-owned scripts and evaluator configuration,
including the contract helper. When changing request/result protocol versions,
explicitly migrate those scripts and settings together. Unsupported or missing
schema versions fail validation; refreshing bundled guidance alone does not
convert an existing adapter.

## Inventory Lab Adapter

`inventory-arena project init codex /path/to/project` installs
`scripts/run-evaluation.sh`, `scripts/evaluate_inventory_lab.py`, and the
standalone `scripts/evaluation_contract.py` helper. The shell entry point calls
the Lab adapter; edit it to add SSH, transfers, or Slurm execution.

The adapter reads a project-owned YAML or JSON config, such as
`configs/evaluation/candidate.yaml`:

```yaml
scenario: constrained_economic_sku_classes
horizon: 365
device: cpu
num_envs: 1
policy_seed: 0
```

The horizon includes warmup and measurement. Use the approved experiment budget
and a separately defined native evaluation protocol. Dispatch through Arena
with this tool input:

```json
{
  "experiment_id": "<existing-experiment-id>",
  "config_path": "configs/evaluation/candidate.yaml",
  "inputs": {
    "policy_bundle": "runs/candidate/bundle",
    "protocol": "configs/evaluation/final.yaml"
  }
}
```

Add an input named `catalog` for a custom scenario catalog directory. These
names and settings belong to the Lab adapter. Arena itself does not load Lab
schemas or build its CLI command. The adapter verifies actual input hashes,
runs the native evaluator into the attempt's `native/` subdirectory, and
publishes `evaluation.json` with native metrics and artifact references.
The native receipt remains available under `native/` for detailed provenance.

## Another Tool: CSV Prediction Accuracy

Initialize a project without Inventory Lab or cuOpt dependencies:

```bash
inventory-arena project init --evaluator custom codex /path/to/project
```

This installs neutral guidance, the same contract helper, and an evaluator stub.
The following example replaces that stub with a small CSV evaluator using only
Python's standard library. A real project can call a benchmark executable or
another library at the same point.

Create `configs/accuracy.json`:

```json
{"expected_column": "expected", "predicted_column": "predicted"}
```

Create `data/predictions.csv`:

```csv
expected,predicted
cat,cat
dog,cat
bird,bird
```

Save this as `scripts/evaluate_custom.py`:

```python
"""Measure CSV prediction accuracy and publish an Arena result receipt."""

import csv
import json
import sys
from pathlib import Path

from evaluation_contract import load_request, publish_result, verify_inputs


def main() -> None:
    """Evaluate the declared files and retain auditable counts."""
    request = load_request(Path(sys.argv[1]), Path(sys.argv[2]))
    verify_inputs(request)
    settings = json.loads(request.config_path.read_text(encoding="utf-8"))
    correct = 0
    total = 0

    with request.inputs["predictions"].open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            correct += row[settings["expected_column"]] == row[settings["predicted_column"]]
            total += 1

    if total == 0:
        raise ValueError("The prediction file must contain at least one row")

    request.output_directory.mkdir(parents=True, exist_ok=False)
    counts_path = request.output_directory / "counts.json"
    counts_path.write_text(
        json.dumps({"correct": correct, "total": total}) + "\n",
        encoding="utf-8",
    )
    # Publishing rehashes the actual config and inputs; changed files fail.
    publish_result(
        request,
        metrics={"accuracy": correct / total},
        artifacts={"counts": "counts.json"},
        metadata={"tool": "csv-accuracy-v1"},
    )


if __name__ == "__main__":
    main()
```

The installed `scripts/run-evaluation.sh` already invokes this stub. Configure
the matching metric in the active Arena YAML, alongside your judge and developer
settings:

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
  "config_path": "configs/accuracy.json",
  "inputs": {"predictions": "data/predictions.csv"}
}
```

The example produces accuracy `2 / 3`, records the underlying counts, and
computes SHA-256 hashes from the actual config and CSV. It never copies the
request's expected hash mapping into a successful result. Arena requires those
actual hashes to match the frozen snapshot, unchanged local inputs, valid local
artifact references, and a matching successful runner job before finalization.

For remote execution, transfer all declared inputs and collect the complete
output tree before returning zero. The script owns remote cancellation on
`SIGTERM`; Arena allows two seconds before killing its local process group and
does not reconnect to interrupted remote jobs.
