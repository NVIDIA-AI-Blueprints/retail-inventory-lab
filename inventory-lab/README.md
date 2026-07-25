# inventory-lab

Python package for multi-echelon, multi-SKU inventory simulation, environment
adapters, and Monte Carlo evaluation.

See the repository-level `../README.md` for full documentation.

## Dynamic policy inputs

Maintained heuristic experiments select the strict policy config:

```yaml
kind: dynamic_ss_policy
```

Build it with `inventory_lab.policies.build_policy(config, graph)`. Before each
action, the simulator publishes an atomic `PolicyInputs` snapshot containing
demand forecast moments `(B, N_ret, K)`, lead-time forecast moments `(B, E)`,
and the five shared cost tensors. The same snapshot drives
`DynamicSSPolicy` and supplies the costs charged for its action.

VecEnv and TorchRL observations always append the flattened snapshot in this
order: demand mean, demand standard deviation, lead-time mean, lead-time
standard deviation, holding, lost-sales penalty, fixed order, variable order,
and shipping. Shared costs are expanded across batch rows only for observation
construction.

`run_monte_carlo_evaluation(..., policy_input_provider=provider)` accepts one
trusted-local provider implementing `resolve(state) -> PolicyInputs`. With
`None`, configured Normal moments and configured costs are used. Providers may
inspect current state but may not mutate it, sample actuals, or access simulator
random generators. Named `demand` and `actual_lead_time` random streams are
unconditional, enabling matched-treatment provenance checks.

Use `action_metric_mask=` when ordering KPIs should cover a selected action
subset. The mask changes only request, acceptance, and constraint-binding
metrics; it does not alter actions, feasibility, transitions, costs, rewards,
or service metrics.

## Agent-owned matched treatments

From a checkout containing both workspace projects, an agent can run the
repository-local version-2 worker:

```text
agent/src/skills/experiment-workflow/scripts/run_treatment.py
```

A reviewed `FILE:CALLABLE` driver receives resolved `ExperimentComponents` and
strict JSON parameters, then returns exactly `policy_input_provider`,
`action_metric_mask`, and `metadata`. The worker constructs the configured
policy itself and records the canonical driver reference, exact parameters,
provider/mask activation, and metadata in validate-only output and
`manifest.json`.

The maintained copyable driver is
`examples/ss/dynamic_policy_inputs_driver.py`. Its time-indexed scale schedules
can vary demand moments, lead-time moments, or any shared cost tensor while
omitted fields reuse configured defaults.

This trusted-local workflow is a CPU-valid POC. It does not provide sandboxing,
driver hashing, provider serialization, a provider registry, remote serving,
scheduling, automatic retries, or GPU guarantees. See
[`worker-contract.md`](../agent/src/skills/experiment-workflow/references/worker-contract.md)
for exact schemas and pairing requirements.
