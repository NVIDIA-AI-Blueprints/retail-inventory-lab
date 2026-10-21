# Implement a Policy

Heuristic policies run directly; learned policies train through TorchRL.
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

Start from the maintained
[local policy source](../../inventory-lab/examples/policy/example_policy.py)
and [policy configuration](../../inventory-lab/examples/policy/policy.yaml).
Keep the factory and requested-action contract below, and replace the decision
logic with your own algorithm. For a learned policy, follow [training](training.md).

## Evaluate Local Code

Run the maintained local-policy example from the repository root:

```bash
uv run --directory inventory-lab python examples/policy/evaluate.py \
  --scenario baseline --policy-config examples/policy/policy.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir /tmp/inventory-lab-local-policy --trajectories
```

Copy the policy source, YAML, and declared assets together when starting your
own implementation. Source and asset paths resolve from the policy YAML's
parent directory. Add `--validate-only` to check construction before rollout.

## Trusted Local Python Policy Contract

`LocalPythonPolicyConfig` selects one trusted local `.py` source file through
the fixed `kind: local_python_policy` contract. It contains only
`source_path`, canonical finite-JSON `parameters`, and an `asset_paths` mapping
from safe unique names to unique files. Source and asset paths must be safe,
non-empty POSIX-relative paths. The standalone caller supplies the policy
config file's parent directory as the policy root; assistant-managed callers
supply the experiment workspace and separately bind every input by SHA-256.
The shared builder never infers a root.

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

`--validate-only` performs config, path, asset, scenario-component, factory,
runtime, and evaluation-protocol validation without initializing rollout or
writing output. Standalone source and asset paths resolve only relative to the
policy config file's parent; there is no policy-root CLI override. Rank-zero
results use the completed execution identity and the existing result artifact
schemas. `manifest.extra.local_policy` contains the exact validated policy
config, the SHA-256 of the source bytes that were compiled and executed, and a
name-sorted mapping of asset SHA-256 values, but never the absolute policy root.
The builder hashes every resolved asset before invoking the factory, verifies
source and asset bytes immediately after construction, and the standalone
evaluator verifies them again on every rank after evaluation before any rank
returns or rank zero prints or persists output. A mutation observed at either
boundary fails closed. Trusted code that changes and restores identical bytes
entirely between verification boundaries is excluded from this guarantee. This
policy identity is separate from the resolved simulator execution identity.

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

The maintained copyable driver at
`examples/ss/dynamic_policy_inputs_driver.py` demonstrates a trusted-local
decision-context treatment. Its time-indexed scale schedules can vary demand
moments, lead-time moments, or any shared cost tensor while omitted fields reuse
configured defaults. Python callers can use the returned
`policy_input_provider`, `action_metric_mask`, and metadata with the public
evaluation APIs; Inventory Lab does not load arbitrary drivers through its CLI.

The [mathematical contract](mathematics.md#a12-dynamic-policy-input-snapshot-and-baseline-ss-policy)
defines snapshot timing and the built-in SS calculation. Use [evaluation](evaluation.md)
to compare treatments with the same physical scenario and execution conditions.
