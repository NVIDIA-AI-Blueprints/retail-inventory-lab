# Evaluate and Compare Policies

Monte Carlo evaluation runs fixed-horizon episodes and aggregates total cost,
fill rate, lost sales, inventory, and node/SKU results. Shared scenarios,
deterministic seeds, and consistent KPI definitions support reproducible policy
comparisons before real-world deployment.

## Run an Evaluation

Start with the [baseline evaluation](getting-started.md#run-a-baseline-from-a-checkout).
The examples provide evaluators for the native `(s, S)` reference,
[imitation bundles](../../examples/src/imitation/evaluate.py), and
[PPO bundles](../../examples/src/ppo/evaluate.py). Run them from `examples/`
with the checked-in protocols. The [examples guide](../../examples/README.md)
owns runnable commands.

Python callers load `ScenarioComponents`, construct a callable policy, and pass
it with `RuntimeConfig`, `EvaluationProtocol`, and an explicit horizon to
`run_scenario_evaluation`. `save_results` persists the returned result and an
optional manifest built with `build_scenario_manifest`.

## Define a Comparison

Keep the scenario, ordered episode seeds, warm-up and measurement windows,
horizon, runtime topology, and KPI definitions fixed across candidates. Record
policy parameters, assets, checkpoint identity, and exploration mode separately.

`EvaluationProtocol` owns explicit per-episode seeds, measurement windows, and
metric selectors. The packaged scenario README links year-long protocols;
`smoke.yaml` is a small workflow check. Seeds must be unique Python
integers in `0 <= seed <= 2**63 - 1`. Booleans, floats, strings, duplicates,
and out-of-range values fail validation before rollout allocation.

`lost_sales_units` measures physical quantity; `lost_sales_cost` measures the
currency-valued penalty. VaR at 95% is the nearest-rank 95th percentile of
episode total costs. CVaR averages exactly the upper 5% probability mass,
including fractional weight at the boundary. See [tail-risk mathematics](mathematics.md#empirical-tail-risk).

Arena's metric catalog selects which results the Dashboard displays and ranks;
it does not redefine simulator KPIs. See the [Arena reference](../arena/reference.md#configuration-fields).

## Result Artifacts

Each saved run has its own timestamped directory under the chosen output root:

| Artifact | Contents |
| --- | --- |
| `summary.json` | Aggregated metrics and execution identity |
| `episodes.parquet` | Per-episode metrics and integer seed identities |
| `node_sku_kpis.parquet` | Per-node/SKU results when enabled |
| `manifest.json` | Scenario, runtime, protocol, and caller provenance when supplied |
| `execution_identity.json` | Source scenario and materialized execution digests |
| `trajectories/` | Optional tensors with a machine-readable schema |

Scenario source identity and resolved execution identity are separate. Evaluation
checks materialized components before and after rollout; persistence validates
available identity copies before creating the run directory. See the
[identity contracts](reference.md#scenario-identity) and the examples'
[evaluation provenance](../../examples/src/common/evaluation.py).

## Reproducibility

Randomness contract version 4 has scope `fixed_execution_topology`. Each rank
round-robin shards the authoritative ordered episode plan, then partitions its
local episodes into consecutive groups bounded by `local_num_envs`. Monte Carlo
calls `run_rollout()` with allocated `num_envs`, active `num_episodes`, and group
size all equal, so a non-divisible final group is allocated at its smaller
active size.

Flat evaluation records preserve `episode_id`, `seed`, `master_seed`, and
`rollout_seed` as Python integers, stored as signed int64 columns in
`episodes.parquet`. Metric columns remain floating point. Manifest JSON retains
integer protocol seeds and base seeds; readers must preserve integer precision
rather than cast identifiers through floating point. This corrects the previous
loss of adjacent seed identities above `2**53`, through the existing supported
signed-int64 seed range. Historical artifacts are not rewritten; rounded seed
values cannot be recovered from their floating-point records alone. The
randomness contract version and trajectory schema version are unchanged.

Each group retains the ordered explicit episode seeds as immutable identities.
Its 63-bit seed is derived by SHA-256 over UTF-8 compact canonical JSON with
exactly these fields:

```json
{"contract_version":4,"episode_seeds":[11,22],"rollout_batch_size":2}
```

Keys are sorted, separators are `,` and `:`, and the first eight digest bytes
are interpreted as little-endian unsigned data before masking to 63 bits. Empty
seed lists, batch sizes below one, and batch sizes greater than the seed count
are rejected. The group seed derives one device-local generator for each named
`demand` and `actual_lead_time` stream; sampling remains batched on the selected
device.

Exact replay requires identical ordered episode seeds, local batch size,
world-size/rank assignment, device class, policy RNG configuration, and pinned
PyTorch/CUDA runtime. Version 4 does not promise invariance across batch sizes,
rank counts, device classes, runtimes, or stochastic-policy configurations.
Direct multi-cycle rollouts keep their originally allocated batch size. In a
partial final cycle, surplus rows may consume random draws but do not create
episode records; this consumption is part of fixed-topology replay.

New `episodes.parquet` artifacts intentionally store `episode_id`, `seed`,
`master_seed`, `rollout_seed`, `rollout_group_seed`, `demand_seed`, and
`actual_lead_time_seed` as signed integer columns. This is a public physical
dtype correction from earlier float identity columns, not a schema-preserving
change. Maintained readers can normalize legacy float identity columns when
their values were exactly representable, but historical float artifacts cannot
recover distinctions already rounded above `2**53`; they are not migrated or
rewritten. This storage correction does not change version-4 derivation or
replay scope.

## Trajectories

Optional saved trajectories use schema version 2. The `actions` tensor is the
pre-feasibility request over eligible edge/SKU action identities with shape
`(episode, period, action)`. The
`realized_inbound_shipments_by_node_sku` tensor is the post-feasibility
destination aggregation with shape `(episode, period, node, sku)`, so a
capacity or inventory constraint can make its quantity smaller than the
request. `trajectories/schema.json` records each persisted tensor's name,
storage dtype, concrete shape, dimension names, units, and transition stage.
The complete tensor contract is:

| Tensor | Dimensions | Units | Transition stage |
| --- | --- | --- | --- |
| `inventory` | episode, period, node, sku | inventory units | end of period |
| `inventory_after_arrivals` | episode, period, node, sku | inventory units | post arrivals, pre feasibility |
| `demand` | episode, period, retailer node, sku | inventory units | demand realization |
| `lost_sales` | episode, period, retailer node, sku | inventory units | post fulfillment |
| `costs` | episode, period, cost component | currency units | post cost accounting |
| `actions` | episode, period, action | inventory units | pre-feasibility request |
| `costs_by_node_sku` | episode, period, node, sku, cost component | currency units | post cost accounting |
| `realized_inbound_shipments_by_node_sku` | episode, period, node, sku | inventory units | post-feasibility destination aggregation |
| `lead_times` | episode, period, edge, sku | periods | pre-pipeline-insertion realization |

### Select fields and bound recording

The Python rollout and both evaluation entry points accept keyword-only
`trajectory_fields: tuple[str, ...] | None = None` and
`trajectory_chunk_size: int | None = None`. These are runtime API options, not
scenario configuration or CLI flags. Options require `store_trajectories=True`.
Selections must be nonempty tuples of unique names from the nine-field table
above; output follows that table's logical order. Chunk lengths must be positive
integers (Boolean values are rejected). None preserves the current defaults.

Full selections, including explicit all-field selections, retain schema 2.
Selective artifacts use schema 3 with `selected_fields` in canonical order and
only selected `.pt` tensors and tensor descriptors. All groups must contain the
same selection with consistent CPU float32 shapes. Validation precedes any
persistence writes. Saving within the same second chooses an unused suffixed
run directory (`timestamp_1`, etc.) so previous artifacts remain isolated.
Distributed trajectory restrictions remain in force.

Chunking bounds trajectory device storage and pinned staging; the complete
returned CPU tensors still scale with horizon and episode count. It does not
bound retained KPI results or the complete evaluation's host memory.

Use the [performance guide](../development/performance.md) to measure recording
memory and transfer costs for your workload.

## Explicit Portable Bundle Evaluation

A portable policy bundle can be evaluated independently of the worker that
trained or authored it. Run this command from the repository root:

```bash
uv run --directory inventory-lab python -m inventory_lab.evaluation \
  --bundle runs/my-experiment/policy-bundle \
  --scenario constrained_economic_sku_classes \
  --protocol /absolute/path/to/evaluation.yaml \
  --horizon 455 \
  --output runs/my-experiment/policy-bundle/eval \
  --device cpu --num-envs 1 --policy-seed 0
```

The protocol must fill the explicit horizon: for example, 90 warm-up steps and
365 measurement steps require `--horizon 455`. `--catalog PATH` optionally
selects an alternate scenario catalog root. `--request-id ID` binds the receipt
to a caller's evaluation job; Arena supplies it automatically. The CLI currently
runs in one process. Its current directory bounds linked policy code and assets;
`--project-root PATH` selects a different containment root when needed. Python
callers can use `evaluate_policy_bundle` with the same separate inputs and an
optional `project_root` (default: the policy folder's parent).

The output directory must not exist. The official Arena destination is
`runs/<experiment>/policy-bundle/eval/`; this reserved subtree is excluded from
policy content hashes and snapshots. Other destinations must stay outside the
policy source tree, and all destinations must stay outside scenario and package
source directories. Successful execution writes
`evaluation.json` at that root and places the ordinary native result artifacts
under `results/<scenario>/<timestamp>/`. Failures after claiming the output
root write a receipt with `status: failed` and an error type and message, then
return a nonzero CLI exit status. An existing output is never overwritten.

### Bundle Contract

Developers leave the final model and its inference code at
`runs/<experiment>/policy-bundle/`. This directory contains `policy.py` and every
local source, configuration, or checkpoint asset needed for inference. Arena
requires real directories throughout this handoff's project-relative path and
contents, with regular files for all assets; symlinks are rejected even within
the project. Export or copy the final inference files before handing off to
Arena. The standalone Inventory Lab CLI retains the contained-link behavior
described below. An authored `bundle.json` is not required.

`policy.py` implements `load_policy(bundle_directory)` and returns an object
with `reset(context)` and `act(observation)` methods. `close()` is optional. A
minimal policy is:

```python
class ZeroPolicy:
    """Return zero replenishment requests for an infrastructure check."""

    def reset(self, context):
        """Record the public action count for this rollout group."""
        self.num_actions = context["num_actions"]

    def act(self, observation):
        """Return one action row per active environment."""
        batch_size = observation.inventory.shape[0]
        return observation.inventory.new_zeros((batch_size, self.num_actions))


def load_policy(bundle_directory):
    """Construct a fresh policy, loading local assets when needed."""
    return ZeroPolicy()
```

The evaluator inventories and hashes every source and asset automatically.
It excludes top-level `eval/`, `__pycache__`, `.pytest_cache`, `.mypy_cache`,
`.ruff_cache`, `.cache`, and `.pyc`/`.pyo` bytecode files. Outside Arena, the
standalone CLI follows file and directory symlinks only when their resolved
targets stay inside the project root. Broken links, directory recursion, and
symlink cycles are rejected.
The top-level `eval` path must not be a symlink, and source aliases into that
generated output subtree are rejected. Changes to a linked asset change the
policy hash; new official results do not.

Before importing, the evaluator copies verified file bytes into a private
temporary directory. This snapshot contains regular files and excludes evaluation
outputs; loading never follows live source links. Modules are registered before
execution, supporting dataclasses and relative imports. The public observation
contract remains `inventory-lab-public-v1` and is recorded in the receipt.

Existing `staged-policy-v1` bundles with `bundle.json` remain supported. Their
manifest entrypoint and declared file hashes are checked, with `eval/` and caches
excluded as above. The existing canonical-manifest hash is preserved. New
manifest-free folders use an internal manifest with `entrypoint: policy.py`,
`contract: inventory-lab-public-v1`, and the automatically inventoried file hashes;
no manifest is written into the developer's folder.

The evaluator loads a fresh policy for every native rollout group, calls
`reset` once before its first action, and calls `close` after the group,
including after a rollout error. It does not copy policy instances, allowing
solver handles and other resources that cannot be deep-copied. It keeps policy
history and physical progression across the warm-up measurement boundary.

`context` is a read-only mapping containing an isolated cloned `graph`,
`num_actions`, `num_envs`, `device`, and `observation_contract`. Observations
have a frozen envelope containing isolated cloned `inventory`, `pipeline`, and
`policy_inputs`, a 15-day public operational `capacity_window`, and
`weekday_phase` with sine/cosine weekday features. Policies can modify their
private tensor copies without changing the simulator. Absolute episode age,
horizon, seeds, accumulated metrics, and reset controls are excluded. Public
calendar features follow physical progression; they do not restart when
measurement begins.

Actions must be finite, nonnegative `torch.float32` tensors on the simulation
device, with shape `(active_batch_size, graph.num_actions)`. Broadcasting is
rejected. The native simulator retains ownership of feasibility, shipments,
costs, rewards, and KPI accumulation.

Python's global `random` generator, NumPy's legacy global generator, and Torch's
default CPU and selected CUDA generators have private policy RNG streams
covering module import, construction, reset, action calls, and cleanup.
Caller RNG states are restored after every lifecycle call. Ordered rollout-group
seeds derive from `policy_seed` and are recorded in the receipt. Exogenous demand
and lead times continue using the simulator's independent named generators.
Policies that construct their own generators must seed them explicitly through
their bundled configuration. Reproducibility requires the same execution
topology and runtime versions.

Bundles execute trusted local Python code; content hashing is provenance, not
an operating-system security sandbox or a protected promotion attestation. The
historical adapter name `child` identifies the portable bundle format. The CLI
runs separately when launched by Arena, while the Python API executes in the
calling process.

### Evaluation Receipt

`evaluation.json` contains `schema_version: 1`, `status: complete`, the optional
`request_id`, `bundle_hash`, `protocol_sha256`, the input scenario ID in
`scenario_reference`, the resolved reference in `scenario_source_reference`,
`scenario_digest`, native `execution_identity`, package `source_identity`,
`execution` (`horizon`, `device`, `num_envs`, `policy_seed`), and relative
`artifacts` paths. Artifact paths resolve against the directory containing the
receipt and point to the native summary, episodes, node/SKU file, manifest, and
execution identity. Node/SKU rows and trajectories are disabled for this
summary-oriented entrypoint. It verifies bundle, protocol, scenario source,
package source, and native execution identities before publishing success.

`metrics` contains each selected native metric's mean, or its scalar `value`
for `var_95` and `cvar_95`. When selected by the protocol, it also exposes Arena
metric aliases:

| Receipt metric | Native source |
| --- | --- |
| `mean_total_cost` | `total_cost.mean` |
| `total_cost_std` | `total_cost.std` |
| `mean_fill_rate_percentage` | `fill_rate.mean * 100` |
| `mean_service_level_percentage` | `service_level.mean * 100` |
| `cvar_95_total_cost` | `cvar_95.value` |

Nonfinite aggregate metrics fail evaluation before native result persistence.
Aliases change presentation units only. Tail risk and all accounting continue
using the native evaluator's definitions.
