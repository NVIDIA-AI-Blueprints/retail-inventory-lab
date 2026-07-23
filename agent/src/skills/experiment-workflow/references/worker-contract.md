# Generic Treatment Worker Contract

## Purpose

The POC worker is an agent-owned, experiment-neutral command that executes one
Inventory Lab treatment per process. It does not enumerate a sweep or know what
a treatment means. The agent supplies a trusted local driver and opaque JSON
parameters.

Worker contract version 1 is experiment-neutral within matched runtime policy
and lead-time-information treatments. Its extension points are a policy, the
existing lead-time forecast protocol, and an action-metric mask. It does not
support arbitrary configuration-backed factor changes, replacement simulator
components, or a general plugin interface.

The workflow uses the bundled worker entry point:

```text
agent/src/skills/experiment-workflow/scripts/run_treatment.py
```

This POC contract is repository-local. Run it from a checkout containing both
the `agent/` and `inventory-lab/` workspace projects. If that entry point is
unavailable, stop and report that the repository-local worker capability is not
present; do not substitute an experiment-specific runner. Installed-skill path
discovery and standalone consumer packaging are deferred.

## Command

Run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --package inventory-lab python \
  agent/src/skills/experiment-workflow/scripts/run_treatment.py \
  --experiment inventory-lab/configs/experiments/example.yaml \
  --driver /absolute/path/to/driver.py:build_treatment \
  --treatment-id candidate-a \
  --parameters-json '{"factor": 0.25}' \
  --output-dir runs/example/candidate-a
```

Supported arguments:

- `--experiment PATH`: required base experiment YAML.
- `--base-dir PATH`: optional config root passed to `load_experiment`.
- `--driver FILE:CALLABLE`: required trusted local Python file and factory.
- `--treatment-id ID`: required nonempty stable identifier.
- `--parameters-json JSON`: required JSON object passed unchanged to the driver.
- `--output-dir PATH`: required for execution, forbidden with
  `--validate-only`, and forbidden for reuse.
- `--validate-only`: build and validate the treatment without simulation or
  worker-owned filesystem writes. The worker suppresses automatic Python
  bytecode-cache writes before repository or driver imports. The trusted driver
  remains responsible for avoiding explicit import-time or factory side
  effects.

The worker intentionally has no treatment matrix, sweep syntax, device override,
seed override, episode override, or report generator. The base experiment owns
runtime context, and the agent owns orchestration. Invoke this command once per
treatment. A retry is another process with a new absent output root, not a
resume or overwrite of the earlier worker directory.

## Driver Factory

The referenced callable receives:

```python
build_treatment(components, parameters)
```

- `components` is one authoritative
  `inventory_lab.envs.ExperimentComponents` assembly.
- `parameters` is the decoded JSON object.

Before invoking the factory, the worker validates the complete decoded object
as strict finite JSON and captures an independent canonical provenance copy.
The factory receives the initially unchanged decoded object. Driver mutation of
that object cannot change the parameters printed by validation or persisted in
the manifest.

Return a mapping with exactly these keys:

```python
{
    "policy": policy_callable,
    "lead_time_forecaster": optional_forecaster_or_none,
    "action_metric_mask": optional_boolean_tensor_or_none,
    "metadata": json_serializable_mapping,
}
```

`policy` is required and callable. The remaining keys are required but may
contain `None` where stated. Reject extra or missing keys. When supplied,
`lead_time_forecaster.forecast` must be callable and `action_metric_mask` must be
a Boolean tensor on the simulator device with shape `(graph.num_actions,)`.
Require `metadata` to be a mapping that serializes as strict JSON with non-finite
numbers rejected. The evaluator revalidates the action mask during execution; do
not alter simulator actions with it.

The driver may construct policies and providers from resolved components. It
must not:

- mutate simulator source or component configs;
- sample a current or future actual before the policy acts;
- change seeds, episode assignment, horizon, costs, or KPIs in memory;
- write result artifacts; or
- enumerate other treatments.

## Worker Behavior

The worker:

1. parses and validates arguments;
2. loads the experiment, using `--base-dir` when supplied;
3. resolves `ExperimentComponents`;
4. loads the driver file and calls the named factory once;
5. validates the returned mapping and JSON metadata;
6. prints the version-1 validation object and exits in `--validate-only` mode;
7. otherwise atomically claims the absent output root, preserving that
   directory if later execution fails;
8. builds an `ExperimentManifest` with `run_type="evaluate"` immediately before
   evaluation;
9. calls `run_monte_carlo_evaluation` with the resolved graph, device, policy,
   optional provider, and optional action metric mask;
10. finalizes the manifest after evaluation and saves simulator-native results;
   and
11. prints the version-1 completion object containing the final run directory.

The manifest `extra` mapping contains:

```json
{
  "worker_contract_version": 1,
  "treatment": {
    "id": "candidate-a",
    "driver": "/absolute/path/to/driver.py:build_treatment",
    "parameters": {"factor": 0.25},
    "metadata": {},
    "runtime": {
      "lead_time_forecaster_active": true,
      "action_metric_mask_active": true
    }
  }
}
```

## Process Output Contract

On success, stdout contains exactly one compact, key-sorted,
newline-terminated JSON object. The worker redirects both Python stdout and the
process-level stdout file descriptor to stderr across treatment runtime so
native writes and inherited child-process diagnostics cannot corrupt the
success object. A failure returns a nonzero exit code and does not print either
success object.

Validate-only prints:

```json
{
  "experiment": {
    "base_dir": null,
    "device": "cpu",
    "episode_horizon": 1095,
    "measurement_steps": 730,
    "name": "ts1_lead_time_evaluation",
    "num_episodes": 1000,
    "path": "/absolute/path/to/experiment.yaml",
    "seeds": [0, 1, 2, 3, 4],
    "warmup_steps": 365
  },
  "mode": "validate-only",
  "status": "validated",
  "treatment": {
    "driver": "/absolute/path/to/driver.py:build_treatment",
    "id": "candidate-a",
    "metadata": {},
    "parameters": {"factor": 0.25},
    "runtime": {
      "action_metric_mask_active": true,
      "lead_time_forecaster_active": true
    }
  },
  "worker_contract_version": 1
}
```

`experiment.base_dir` is the absolute caller-supplied `--base-dir`, or `null`
when repository-root discovery is used. `experiment.path` and
`treatment.driver` are absolute. The object describes resolved identity and
fixed evaluation context; it does not claim that the policy or forecaster has
completed a rollout.

Execution prints:

```json
{
  "run_dir": "/absolute/path/to/output/experiment-name/20260723_120000",
  "status": "completed",
  "treatment_id": "candidate-a",
  "worker_contract_version": 1
}
```

## Artifact Contract

The caller supplies an output root that does not exist. Inventory Lab creates:

```text
<output-root>/
└── <experiment-name>/
    └── <UTC timestamp>/
        ├── summary.json
        ├── episodes.parquet
        ├── node_sku_kpis.parquet
        ├── manifest.json
        └── trajectories/          # only when enabled by a future contract
```

After treatment validation and before manifest construction or evaluation, the
worker atomically claims the final output-root path component. It does not
resume a partial directory or overwrite an existing output root. The claimed
directory remains after later failure so callers can preserve failures for
inspection and choose a new treatment-run directory for a retry.

The experiment service creates its standard run root eagerly. When using that
service, pass an absent child such as
`<run-root>/<treatment-id>/<attempt-id>` to the worker, not the existing service
run root itself.

## Pairing and Integrity

For matched treatments, keep constant:

- resolved experiment config snapshot;
- evaluation seeds and episode count;
- topology and action identity;
- demand and actual-process configuration;
- horizon, warmup, and measurement window; and
- compute-device class and worker contract version.

Every row in `episodes.parquet` contains `episode_id`, `master_seed`, and the
evaluator-owned `rollout_seed`. These fields are generic episode-assignment
provenance. The worker does not derive or replace them.

When `lead_time_forecaster` is active, require identical episode IDs and named
demand and actual-lead-time stream provenance before computing paired
differences. For policy-only treatments without a forecaster, require identical
config snapshots, episode IDs, master and rollout seeds, device class, horizon,
and measured window; do not claim named-stream evidence that the evaluator does
not emit. The manifest's
`extra.treatment.runtime.lead_time_forecaster_active` field selects which
evidence rule applies. Record any deliberate fixed-context exception as a
separate experiment, not as another matched treatment.

## POC Limitations

The driver is trusted local code. The worker provides no sandbox, signature
verification, authentication, scheduler, remote artifact store, automatic
retry, distributed control plane, or backwards-compatible plugin API.
Oracle treatments that expose a current or future simulator realization are
outside worker contract version 1.
