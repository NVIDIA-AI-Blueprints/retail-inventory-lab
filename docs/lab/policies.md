# Implement a Policy

Heuristic policies run directly; learned policies can train with PyTorch or TorchRL.
Optimization policies can use NVIDIA cuOpt or another solver. All policies
request shipments while the simulator enforces feasibility and computes costs,
rewards, and KPIs.

## Choose an Interface

Use the [Gymnasium-compatible environment](environment.md) when your policy
consumes flat observations or connects to a training framework. Use the direct
`Policy(SimState) -> Tensor` interface for simulator evaluation with heuristics,
solvers, or trusted local policy implementations. These interfaces expose
different inputs; a state-based policy is not automatically equivalent to a
partially observable learned policy.

Start with the [native `(s, S)` evaluator](../../examples/src/s-s/evaluate.py)
or the [cuOpt policy example](../../examples/src/cuopt-lp/README.md). For a
learned policy, follow [training](training.md). The trusted local Python policy
contract below remains available to custom callers.

## Evaluate an Example Policy

Run the native reference from the `examples/` directory:

```bash
uv run --frozen python src/s-s/evaluate.py \
  --evaluation configs/evaluation/baseline_smoke.yaml \
  --output /tmp/inventory-lab-ss
```

The [examples guide](../../examples/README.md) covers imitation, PPO, and
other policy families. Choose a new output directory for each run.

## Trusted Local Python Policy Contract

`LocalPythonPolicyConfig` selects one trusted local `.py` source file through
the fixed `kind: local_python_policy` contract. It contains only
`source_path`, canonical finite-JSON `parameters`, and an `asset_paths` mapping
from safe unique names to unique files. Source and asset paths must be safe,
non-empty POSIX-relative paths. The caller supplies the policy root; the shared
builder never infers one.

Resolution rejects absolute paths, backslashes, `.` paths, `..` traversal,
symlinks, directories, missing files, duplicate asset paths, and anything that
resolves outside the supplied root. The source is loaded directly with
`importlib.util.spec_from_file_location`; Inventory Lab neither changes
`sys.path`, installs dependencies, nor discovers entrypoints, packages, or
assets. The builder reads the source once, hashes and compiles that same byte
snapshot with the resolved filename, and registers the module before executing
it so postponed annotations and dataclasses retain normal behavior. Local
policy code is trusted and otherwise unrestricted.

The source must define a callable top-level factory with the exact signature
`build_policy(context, parameters, assets)` and return a callable policy.
`context` is a frozen `PolicyBuildContext` containing an independently loaded
policy-side `CompiledGraph`, the selected scenario digest, and resolved
`torch.device`. `parameters` is a detached canonical-JSON round-trip copy, and
`assets` is an immutable mapping of declared names to resolved `Path` values.

At decision time the returned callable receives the current `SimState`,
including its atomic `state.policy_inputs`, and returns final canonical
requested quantities as an exact `torch.Tensor`. `ValidatedPolicy` requires
`torch.float32`, shape `(state.inventory.shape[0], graph.num_actions)`, the
simulator device, finite values, and nonnegative quantities before every
transition. It performs no conversion, transfer, decoding, clipping, rounding,
or feasibility projection. Neural-policy `ObservationConstructionConfig`,
`ActionConfig`, and `decode_actions()` are not part of this local contract.

The simulator remains the sole owner of physical state, actual demand and lead
times, transition order, feasibility, charged costs, rewards, and KPIs. A
local policy only requests actions; mutable policy code receives policy-side
scenario components loaded independently from execution-owned components.

The builder hashes every resolved asset before invoking the factory and verifies
source and asset bytes immediately after construction. Callers own any later
verification and manifest metadata. Policy identity remains separate from the
resolved simulator execution identity.

Local policy internals may use rules, models, solvers, search, or any other
trusted implementation. Only the implementation-neutral construction and
action boundaries are prescribed; policies still cannot replace transition,
feasibility, cost, reward, or KPI semantics owned by the simulator.

## Dynamic Decision Inputs

The baseline SS policy is the built-in `(s, S)` heuristic. Callers select its strict policy config:

```yaml
kind: baseline_ss_policy
```

Build it with `inventory_lab.policies.build_policy(config, graph)`. Before each
action, the simulator publishes an atomic `PolicyInputs` snapshot containing
demand forecast moments `(B, N_ret, K)`, lead-time forecast moments `(B, E)`,
and the five shared cost tensors. The snapshot drives `BaselineSSPolicy`, while
the scenario cost module's actual parameters remain authoritative for every
charged cost, reward, and KPI.

VecEnv and TorchRL observations always append the flattened snapshot in this
order: demand mean, demand standard deviation, lead-time mean, lead-time
standard deviation, holding, lost-sales penalty, fixed order, variable order,
and shipping. Shared costs are expanded across batch rows only for observation
construction.

`run_scenario_evaluation(..., policy_input_provider=provider)` accepts one
trusted-local provider implementing `resolve(state) -> PolicyInputs`. With
`None`, the resolver publishes legacy Normal pre-projection parameters or actual
distribution moments for negative-binomial demand and categorical lead times,
along with configured costs, without repeating per-decision numeric validation
or device-scalar extraction.
External provider candidates are completely validated before publication.
Resolver-owned trust origin is internal: it is absent from observations,
serialization, and scientific metadata, and provider-supplied markers are
ignored. A contract-compliant provider failure preserves the prior snapshot;
trusted-local provider code that mutates state directly has no rollback
guarantee. Providers may inspect current state but may not mutate it, sample
actuals, or access simulator random generators. Named `demand` and
`actual_lead_time` random streams are unconditional, enabling matched-treatment
provenance checks.

Use `action_metric_mask=` when ordering KPIs should cover a selected action
subset. The mask changes only request, acceptance, and constraint-binding
metrics; it does not alter actions, feasibility, transitions, costs, rewards,
or service metrics.

### Custom decision contexts

Python callers can implement a trusted-local decision-context treatment through
`policy_input_provider`, `action_metric_mask`, and evaluation metadata. The
provider may vary demand moments, lead-time moments, or shared cost tensors;
omitted fields can reuse configured defaults. Inventory Lab does not load
arbitrary drivers through a CLI.

The [mathematical contract](mathematics.md#a12-dynamic-policy-input-snapshot-and-baseline-ss-policy)
defines snapshot timing and the built-in SS calculation. Use [evaluation](evaluation.md)
to compare treatments with the same physical scenario and execution conditions.
