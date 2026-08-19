# Dynamic (s, S) Policy Example

`evaluate.py` loads the experiment, constructs the configured
`DynamicSSPolicy` through `build_policy`, and runs Monte Carlo evaluation. The
policy recomputes `(s, S)` from the current atomic demand, lead-time, and cost
snapshot before every action.

```bash
uv run python examples/ss/evaluate.py \
  --experiment configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/ss_eval
```

## Scheduled policy-input treatment

`dynamic_policy_inputs_driver.py` is a copyable immutable-claim worker driver. It
returns exactly one `policy_input_provider`, one optional action-metric mask,
and JSON metadata; the worker builds the configured policy. Bind the driver and
treatment parameters in the assistant-owned RunSpec, then claim a new run ID to
freeze that RunSpec before invoking the worker.

Each optional `*_scale_by_step` array is zero-based and holds its final value
after the array ends. Omitted arrays reuse configured defaults. For example,
this treatment changes only fixed-order costs from step 1 onward:

From the repository root, run:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python \
  src/skills/experiment-workflow/scripts/run_treatment.py \
  --experiment-id <experiment-id> \
  --run-id <claimed-run-id>
```

The available schedules independently scale demand mean and standard deviation,
lead-time mean and standard deviation, holding, lost-sales penalty, fixed
order, variable order, and shipping. This is a trusted-local POC extension
point, not a serialized production schedule schema.

## Distributed evaluation

The standard config-only evaluation can be sharded with `torchrun`. The
repository-local treatment worker remains one local process per treatment.
