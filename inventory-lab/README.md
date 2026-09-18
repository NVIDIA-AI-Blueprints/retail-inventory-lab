# inventory-lab

Python package for multi-echelon, multi-SKU inventory simulation, environment
adapters, and Monte Carlo evaluation.

See the repository-level `../README.md` for full documentation.

## Optional MLflow tracking

Base installations include TensorBoard and omit MLflow. For MLflow tracking,
package consumers install the named extra:

```bash
python -m pip install "inventory-lab[mlflow] @ git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git#subdirectory=inventory-lab"
```

From the repository root, run `uv sync --directory inventory-lab --extra mlflow`;
combine `--extra torchrl` or `--extra dev` as needed. The assistant explicitly
selects `inventory-lab[mlflow]==0.2.0`. Enabling MLflow without installing its
extra preserves the factory's warning and skipped backend behavior.

## Scenario topology

Scenario bundles are the sole public simulator-configuration source. Each
bundle references one compiled graph directory containing the exact six CSV
tables accepted by `inventory_lab.graph.compile_graph`; those CSVs are the sole
topology source. Use `inventory_lab.config.load_scenario()` to validate a
bundle or `load_scenario_components()` to resolve its compiled graph and other
simulator-owned components. Inventory Lab provides no separate network model or
YAML topology-authoring API.

## Policy-facing POMDP

The simulator keeps the physical Markov state, including the full
edge/SKU/realized-lead-time pipeline. The flat policy observation is partial:
it sums pipeline inventory over inbound edges and all remaining-time buckets to
one destination/SKU total. Consequently, equal observations can correspond to
different next-period arrivals. Visible lead-time forecast moments describe a
distribution; they never disclose sampled actual lead times or realized future
arrival buckets.

Recent lost sales and time are observed, while KPI accumulators remain
reporting state rather than physical transition state. This policy interface is
therefore a POMDP with no future-arrival leak. See
[`docs/math_appendix.md`](../docs/math_appendix.md) for the observation function
and timing contract.

## Dynamic policy inputs

Maintained heuristic callers select the strict policy config:

```yaml
kind: dynamic_ss_policy
```

Build it with `inventory_lab.policies.build_policy(config, graph)`. Before each
action, the simulator publishes an atomic `PolicyInputs` snapshot containing
demand forecast moments `(B, N_ret, K)`, lead-time forecast moments `(B, E)`,
and the five shared cost tensors. The snapshot drives `DynamicSSPolicy`, while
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

## Agent-owned matched treatments

From a checkout containing both workspace projects, an agent can run one
already-claimed immutable RunSpec with the repository-local worker:

```text
agent/src/skills/experiment-workflow/scripts/run_treatment.py
```

A decision-context treatment binds one workspace-relative driver file by digest.
That file exposes the fixed `build_treatment` entry point, which receives
resolved scenario components and strict JSON parameters and returns exactly
`policy_input_provider`, `action_metric_mask`, and `metadata`. The worker builds
the frozen RunSpec-selected policy, writes evaluation and local tracking outputs
only below the claimed output route, and registers those files in the
digest-validated receipt.

The maintained copyable driver is
`examples/ss/dynamic_policy_inputs_driver.py`. Its time-indexed scale schedules
can vary demand moments, lead-time moments, or any shared cost tensor while
omitted fields reuse configured defaults.

This trusted-local workflow is a CPU-valid POC. It does not provide sandboxing,
driver hashing, provider serialization, a provider registry, remote serving,
scheduling, automatic retries, or GPU guarantees. See
[`worker-contract.md`](../agent/src/skills/experiment-workflow/references/worker-contract.md)
for exact schemas and pairing requirements.

GPU execution and memory benchmarks are documented in
[GPU simulator performance](../docs/gpu_simulator_performance.md). The maintained
`scripts/benchmark_gpu_simulator.py` CLI provides `execution`, `pipeline`, and
`trajectories` suites with cold/warmed timings, allocator peaks and separate
profiler traces. Store benchmark output outside the repository.

### Optional bounded trajectory recording

`run_rollout`, `run_scenario_evaluation`, and `run_monte_carlo_evaluation` accept
keyword-only `trajectory_fields: tuple[str, ...] | None = None` and
`trajectory_chunk_size: int | None = None` with `store_trajectories=True`. For
example, `trajectory_fields=("inventory", "actions"), trajectory_chunk_size=8`
returns those fields in canonical order as complete CPU float32 tensors. A
chunk uses one device buffer and one bounded pinned staging buffer; explicit
completion at each boundary adds transfer/backpressure cost. Complete CPU
results still grow with episodes and horizon. Defaults retain all nine fields
and the legacy full-horizon device path. See [performance measurements](../docs/gpu_simulator_performance.md).

## Shared retail network benchmark

Use `--scenario retail_18n_100sku_v1` for 18 locations, 100 SKUs and
primary/alternate sourcing across suppliers, DCs, warehouses and stores.
Actual demand is negative binomial; actual lead time is categorical and shared
by SKUs on each lane/day. Default forecasts equal their actual mean and standard
deviation. The [packaged assumptions](src/scenarios/retail_18n_100sku_v1/README.md) describe all parameters,
initial inventory and per-SKU shipment cost semantics.

Run from the repository root with the suggested year-long measurement protocol:

```bash
uv run --directory inventory-lab python examples/ss/evaluate.py \
  --scenario retail_18n_100sku_v1 \
  --policy-config examples/configs/policies/dynamic_ss_cpu_smoke.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 425 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/retail_18n_100sku.yaml \
  --output-dir artifacts/retail_ss
```

The protocol uses fixed episode seeds, 60 warm-up days and 365 measured days.
For a bounded smoke run use `--horizon 2` and the existing
`examples/configs/evaluation/cpu_smoke.yaml`. Keep runtime and batching fixed
across policy comparisons. The built-in dynamic `(s, S)` benchmark uses only
primary routes and its existing safety-stock approximation; alternate routes
require a policy that requests them. RL improvement is an experiment outcome,
not a property guaranteed by this uncapacitated synthetic network.

## Three-tier retail network with 2,000 SKUs

Use `--scenario retail_10n_2000sku_v1` for 4 suppliers, 2 DCs and 4 stores,
16 lanes and 24,000 eligible ordering actions. It retains negative-binomial
demand and categorical lead times with forecasts equal to their moments.
See the [bundle assumptions and evaluation command](src/scenarios/retail_10n_2000sku_v1/README.md); the separate
protocol is `examples/configs/evaluation/retail_10n_2000sku.yaml`.
