# Generic Treatment Worker Contract

## Purpose

The repository-local POC worker executes one Inventory Lab treatment per
process. The agent supplies a reviewed, trusted local driver and opaque JSON
parameters. Worker contract version 2 is limited to matched atomic
policy-input treatments: the experiment config selects the policy, the worker
builds it, and the driver may supply one complete policy-input provider, an
ordering-metric mask, and metadata.

The bundled entry point is:

```text
agent/src/skills/experiment-workflow/scripts/run_treatment.py
```

Run it only from a checkout containing both the `agent/` and `inventory-lab/`
workspace projects. Installed-skill discovery and standalone worker packaging
are deferred.

## Command

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --package inventory-lab python \
  agent/src/skills/experiment-workflow/scripts/run_treatment.py \
  --experiment inventory-lab/configs/experiments/example.yaml \
  --driver /absolute/path/to/driver.py:build_treatment \
  --treatment-id candidate-a \
  --parameters-json '{"fixed_order_scale_by_step":[2.0]}' \
  --output-dir runs/example/candidate-a
```

Arguments:

- `--experiment PATH`: required base experiment YAML.
- `--base-dir PATH`: optional config root passed to `load_experiment`.
- `--driver FILE:CALLABLE`: required trusted local Python file and factory.
- `--treatment-id ID`: required nonempty stable identifier.
- `--parameters-json JSON`: required strict JSON object passed unchanged to
  the driver.
- `--output-dir PATH`: required for execution, forbidden with
  `--validate-only`, and required to name an absent path.
- `--validate-only`: load, build, and structurally validate without simulation
  or worker-owned filesystem writes.

The worker has no treatment matrix, sweep syntax, device override, seed
override, episode override, or report generator. Invoke it once per treatment.
A retry uses a new absent output root.

## Driver Factory

The callable receives:

```python
build_treatment(components, parameters)
```

`components` is the authoritative `inventory_lab.envs.ExperimentComponents`
assembly. `parameters` is the decoded JSON object. Before calling the driver,
the worker validates the complete object as strict finite JSON and captures an
independent canonical provenance copy. Driver mutation cannot change validation
or manifest provenance.

The driver must return a mapping with exactly these keys:

```python
{
    "policy_input_provider": optional_provider_or_none,
    "action_metric_mask": optional_boolean_tensor_or_none,
    "metadata": json_serializable_mapping,
}
```

The worker rejects missing keys, extra keys, and any driver-supplied policy.
When non-`None`, `policy_input_provider.resolve` must be callable.
`action_metric_mask` must be a Boolean tensor on the simulator device with
shape `(graph.num_actions,)`. `metadata` must serialize to a strict JSON object
with duplicate keys and nonfinite numbers rejected.

The provider returns one `PolicyInputs` snapshot containing demand moments,
lead-time moments, and all five shared cost tensors. It may inspect current
state and immutable constructor inputs. It must not mutate state, sample
current or future actuals, or receive a simulator random generator. Snapshot
validation and atomic assignment remain simulator-owned.

The driver must not:

- construct or return a policy;
- mutate simulator source or component configs;
- sample a current or future actual before the policy acts;
- change seeds, episode assignment, horizon, or KPI definitions;
- write result artifacts; or
- enumerate other treatments.

## Worker Behavior

The worker:

1. parses and validates arguments and strict JSON parameters;
2. loads the experiment and resolves `ExperimentComponents`;
3. loads the trusted driver and calls the factory once;
4. validates the exact three-field driver result;
5. builds the policy with
   `build_policy(components.experiment.policy, components.graph)`;
6. prints the version-2 validation object and exits for `--validate-only`;
7. otherwise atomically claims the absent output root;
8. builds an `ExperimentManifest` with `run_type="evaluate"`;
9. calls `run_monte_carlo_evaluation` with the configured policy, optional
   provider, and optional action-metric mask;
10. finalizes the manifest and saves simulator-native results; and
11. prints the version-2 completion object.

The policy receives the snapshot resolved immediately before its action.
Transition charging uses that same snapshot's costs. Every rollout uses the
named `demand` and `actual_lead_time` random streams unconditionally.

The manifest `extra` mapping contains:

```json
{
  "worker_contract_version": 2,
  "treatment": {
    "id": "candidate-a",
    "driver": "/absolute/path/to/driver.py:build_treatment",
    "parameters": {"fixed_order_scale_by_step": [2.0]},
    "metadata": {},
    "runtime": {
      "policy_input_provider_active": true,
      "action_metric_mask_active": false
    }
  }
}
```

## Process Output Contract

Success writes exactly one compact, key-sorted, newline-terminated JSON object
to stdout. Runtime Python, native, and child-process stdout is redirected to
stderr. Failure returns nonzero and prints no success object.

Validate-only output:

```json
{
  "experiment": {
    "base_dir": null,
    "device": "cpu",
    "episode_horizon": 1095,
    "measurement_steps": 730,
    "name": "example",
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
    "parameters": {"fixed_order_scale_by_step": [2.0]},
    "runtime": {
      "action_metric_mask_active": false,
      "policy_input_provider_active": true
    }
  },
  "worker_contract_version": 2
}
```

Execution output:

```json
{
  "run_dir": "/absolute/path/to/output/example/20260723_120000",
  "status": "completed",
  "treatment_id": "candidate-a",
  "worker_contract_version": 2
}
```

`experiment.base_dir` is the absolute caller-supplied base directory or `null`.
`experiment.path` and `treatment.driver` are canonical absolute references.
Validate-only describes resolved identity and wiring; it does not claim a
completed rollout.

## Artifact Contract

The caller supplies an absent output root. Inventory Lab creates:

```text
<output-root>/
└── <experiment-name>/
    └── <UTC timestamp>/
        ├── summary.json
        ├── episodes.parquet
        ├── node_sku_kpis.parquet
        └── manifest.json
```

The worker does not persist forecast or cost-parameter trajectories. The
claimed output root remains after later failure so the caller can inspect it
and retry into a new directory.

## Pairing and Integrity

Matched treatments keep constant the resolved experiment snapshot, evaluation
seeds and episode count, topology and action identity, actual-process
configuration, horizon, warmup, measurement window, device class, and worker
contract version.

Every episode record contains `episode_id`, `master_seed`, `rollout_seed`, and
the named `demand` and `actual_lead_time` stream provenance. Require those
fields to match before paired comparisons, regardless of whether
`policy_input_provider_active` is true or false. The provider has no random
stream and may not sample actuals.

Validate-only and the completed manifest must agree on the canonical driver
reference, exact strict-JSON parameters, provider activation Boolean, action
mask activation Boolean, and driver metadata.

## Maintained Schedule Driver

`inventory-lab/examples/ss/dynamic_policy_inputs_driver.py` is the copyable POC
driver. Its optional `*_scale_by_step` arrays independently scale demand mean,
demand standard deviation, lead-time mean, lead-time standard deviation, and
each of the five shared cost tensors. Omitted arrays use `[1.0]`; after the last
entry, the final value remains active. Thus a treatment can vary one snapshot
field while every other field reuses configured defaults.

## POC Limitations

The driver is trusted local code. Version 2 adds no sandbox, content hashing,
signature verification, authentication, provider registry, schedule schema,
provider serialization, remote serving, scheduler, automatic retry,
distributed control plane, or GPU claim. Oracle providers that expose current
or future simulator realizations are outside this contract.
