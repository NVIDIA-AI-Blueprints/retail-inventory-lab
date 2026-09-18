# Configuration Schema

## Ownership boundary

Inventory Lab owns immutable simulator scenarios; callers separately own
runtime scale, policy selection, training or evaluation protocols, tracking,
and output routing. There is no legacy composite run document, loader, alias,
converter, or migration tool.

Scenario bundles are the sole simulator-configuration source, and the exact six
compiled-graph CSV tables declared by a bundle are the sole topology source.
There is no separate network model, YAML topology workflow, compatibility
alias, or fallback loader.

The executable schemas live in `inventory-lab/src/config/`. Standalone example
inputs live under `inventory-lab/examples/configs/`; they are caller-owned
policy, evaluation, training, and tracking documents, not simulator defaults or
scenario children.

## Scenario bundles

`ScenarioConfig` schema version 1 references exactly one compiled graph,
actual-demand model, actual-lead-time model, objective, initial state, and
supplier model. It contains no device, environment batch, horizon, seed,
policy, training, evaluation, tracking, or artifact fields.

Built-in IDs are safe slugs resolved through the versioned package catalog. The
catalog contains `baseline`, `retail_18n_100sku_v1`, and
`retail_10n_2000sku_v1`; TS2 is not a packaged scenario.
Workspace scenarios use a relative bundle path and the same strict schema and
digest rules.

Scenario identity is SHA-256 over the exact bytes of `scenario.yaml` and its
declared semantic inputs. Paths are sorted and framed as UTF-8 relative path,
NUL, raw bytes, NUL. Symlinks, missing files, duplicate references, paths
outside the bundle, and incomplete or unrecognized compiled-graph CSV sets are
rejected. Undeclared documentation does not affect identity.

Component loading hashes the declared bundle before reading semantic models and
rechecks that identity after constructing all YAML and graph components. A
changed bundle fails before components are returned for policy construction or
evaluation. This boundary check does not defend against a process that changes
and restores identical bytes entirely between verification boundaries. Source
identity continues to describe declared file bytes, independently of the
materialized execution identity below.

Resolved execution identity is a separate SHA-256 schema-1 digest over the
materialized `ScenarioComponents`. Each named field is framed by an unsigned
eight-byte big-endian name length, its UTF-8 name, an unsigned eight-byte
big-endian payload length, and its payload. Scalars use compact canonical JSON;
integer-keyed maps use sorted `[key,value]` entries. Tensors encode canonical
dtype name, rank, signed eight-byte big-endian dimensions, byte length, and
contiguous CPU C-order bytes. The ordered fields cover source scenario identity,
compiled graph metadata and all runtime tensors, charged cost tensors, resolved
demand and lead-time processes, and the float32 initial-inventory template.
Device and Python object identity, policy, treatment, runtime, protocol,
tracking, and output routing are excluded. Negative-binomial demand additionally
hashes its resolved Gamma shape and scale; categorical lead times hash their
integer days, resolved probabilities, and cumulative sampling thresholds. These
family-specific fields leave Normal/deterministic digest encoding unchanged.

Successful evaluation hashes the resolved components immediately before the
first rollout group and again after the final group. A mismatch fails the run
before result persistence. The completed schema-1 identity contains exactly
`schema_version`, `algorithm`, `source_scenario_digest`, and
`execution_digest`; it is persisted identically in result metadata,
`summary.json`, `manifest.json`, and the standalone
`execution_identity.json`. Persistence validates all available copies before
creating the output run directory.

### Compiled graph CSVs

A compiled graph directory contains exactly six semantic CSV inputs. Their
headers are exact and ordered; missing, extra, reordered, or duplicate columns
are invalid:

- `compiled_graphs.csv`: `compiled_graph_id,graph_name`
- `compiled_nodes.csv`: `compiled_graph_id,node_id,node_type`
- `compiled_edges.csv`: `compiled_graph_id,edge_id,lane_id,from_node_id,to_node_id,lane_type,cost_per_unit,cost_per_shipment,min_ship_qty,max_ship_qty,priority_rank`
- `compiled_edge_skus.csv`: `compiled_graph_id,edge_id,sku_id,cost_per_unit`
- `compiled_capacity_constraints.csv`: `compiled_graph_id,capacity_constraint_id,capacity_pool_id,bucket_start_ts,bucket_end_ts,capacity_value`
- `compiled_capacity_constraint_members.csv`: `compiled_graph_id,capacity_constraint_id,member_type,member_id,coefficient`

The metadata table contains one row, and one nonblank `compiled_graph_id`
appears in every row of every table. Edge/SKU row presence is the complete
eligibility declaration. An edge must have at least one such row. Per-SKU lead
times, status flags, and shipment bounds are unsupported; edge bounds apply to
all eligible SKUs. A blank edge `max_ship_qty` alone means positive infinity.
All other executable numbers are finite in float32. Costs and bounds are
nonnegative, priority ranks are positive integers, and minimum shipment
quantity cannot exceed maximum shipment quantity.

Capacity constraints use positive capacity values and a common, gap-free
bucket calendar across pools. Every bucket in a pool repeats the same nonempty
set of `LANE` members with identical positive coefficients. `NODE` and other
member types, time-varying membership, and assigning one lane to multiple pools
are invalid. The compiler validates the complete schema and all identities,
relations, numeric bounds, calendars, and memberships before allocating graph
tensors.

### Supplier model

The supplier model represents an external production source, not a finite
on-hand inventory balance. The required `infinite_stock` field accepts only the
strict Boolean value `true`; finite supplier inventory is not supported.
Supplier-sourced shipments are neither rationed by nor deducted from the
supplier inventory sentinel.

`mode: uncapacitated` requires `capacity_per_period: null` and imposes no
outbound production limit. `mode: capacitated` requires a
`capacity_per_period` that remains finite and strictly positive in the
simulator's float32 execution dtype; the configured quantity limits total
realized outbound production from each supplier in a period without
introducing supplier stock depletion.

### Actual demand families

`family: normal` retains projected/clipped Normal demand and its existing
pre-projection forecast parameters. `family: negative_binomial` uses the same
scalar or per-SKU `mean`/`std` shape, with `std**2 > mean > 0`. It requires
`nonnegative_projection: clamp_zero` and `integer_projection: round`; its
samples are already nonnegative integers, so neither projection is applied.
Scalar demand applies to every compiled SKU, so the target retailer must have
inbound eligibility for the complete compiled SKU set. A disconnected retailer
or a partial assortment cannot use scalar demand. Explicit `per_sku` demand may
select any subset of that retailer's eligible SKUs; each authored SKU must occur
on at least one inbound edge. This checks inbound eligibility, not end-to-end
supplier reachability. Omitted retailer/SKU pairs continue to have exactly zero
demand and moments.

For negative binomial demand, the simulator resolves Gamma shape
`r = mean**2 / (std**2 - mean)` and scale `(std**2 - mean) / mean`, then samples
a Gamma rate followed by a Poisson count using the explicit demand generator.
Resolved shape, scale and variance must remain finite and positive in float32
for active pairs; invalid combinations fail at construction. Policy-visible
mean and standard deviation are the actual distribution moments, to float32
precision. There is no separate forecast document.

### Actual lead-time support

Stochastic actual-lead-time models must author a non-null `clamp_max`.
Together with the effective `clamp_min` (1 when omitted), it defines the
inclusive realizable support and the pipeline depth. A normal draw is first
transformed by the configured `integer_projection`, then clipped to that
authored support. The baseline scenario deliberately authors `[1, 11]`, where
11 is `ceil(5 + 4 * 1.5)` from the largest configured mean and standard
deviation. This changes baseline trajectories and expands its pipeline depth
from 5 to 11; it is a modeling and storage consequence, not a performance
claim. Both retail scenarios use categorical delays supported within `[1, 14]`.

Fixed actual-lead-time models may leave `clamp_max` null. In that case pipeline
depth is the larger of the effective lower clamp and the maximum projected
float32 mean over actual graph edges, after applying per-edge overrides.
Superseded defaults and known lane groups unused by the graph do not enlarge
support. Fixed lead times use that same float32 floor/round/ceil projection,
then clip to support; round uses ties to even. An authored mean of `1.49999999`
therefore becomes float32 `1.5` and yields delay and implicit depth 2.
Defaults of 1,000 overridden to 1 on every edge produce depth 1, reducing both
pipeline state and pipeline scratch storage by 1,000 times. Explicit
`clamp_max` remains authoritative. These corrections can change implicit fixed
state shapes, delays and resolved execution digests; digest algorithms,
packaged stochastic scenarios and persisted artifacts are unchanged.

### Categorical lead times

`family: categorical` requires `mode: stochastic`, `sampling_scope: edge_day`,
`integer_projection: round`, and explicit upper support. Each edge group
supplies a `probabilities` mapping instead of `mean`/`std`, for example:

```yaml
family: categorical
mode: stochastic
bucket_semantics: discrete_arrival_buckets
sampling_scope: edge_day
integer_projection: round
clamp_min: 1
clamp_max: 14
edge_groups:
  INBOUND:
    probabilities: {5: 0.10, 7: 0.60, 10: 0.25, 14: 0.05}
  DELIVERY:
    probabilities: {1: 0.85, 2: 0.12, 4: 0.03}
edge_overrides:
  E-2:
    probabilities: {3: 0.20, 5: 0.65, 8: 0.15}
```

Group names must cover the graph's lane types. Overrides replace the complete
mapping. Days are positive integers within declared bounds; probabilities
must be finite, nonnegative, nonempty and sum to one within absolute tolerance
`1e-6`. Accepted sum error is normalized at setup. Float32 cumulative
thresholds determine the resolved sampling probabilities and their forecast
mean and standard deviation. Zero-probability days never occur.

The actual-lead-time generator samples once per edge/day, independently across
lanes and days, and the result is shared across SKUs. Authored integer days are
sampled directly, with all-false clipping flags; no projection is performed.
Forecast means remain fractional when appropriate. Normal and deterministic
families retain their existing mean/std fields, forecasts and random streams.

## Caller-owned models

- `RuntimeConfig` owns device, global environment batch, and world size.
  Authored `device="cuda"` intent is retained by the pure launcher resolver.
  Execution setup binds it to the current CUDA ordinal (or the explicit ordinal
  selected by a distributed launcher); `cuda:<ordinal>` remains authoritative.
  Graphs, scenario components, environments and policies retain that concrete
  device even if the global current device later changes. Preloaded components
  must match the requested physical device; validation never transfers tensors
  to hide a mismatch. Equivalent aliases on one physical device preserve seeded
  results and execution digests within the existing fixed-topology contract.
- `DynamicSSPolicyConfig`, `LocalPythonPolicyConfig`, `FreshMLPPolicyConfig`,
  and `SerializedMLPPolicyConfig` select policy construction without
  redefining simulator truth.
- `EvaluationProtocol` owns explicit per-episode seeds, measurement windows,
  and metrics.
- `TrainingProtocol` owns PPO optimization and update settings.
- `TrackingProtocol` owns optional TensorBoard and MLflow destinations.
  Standalone MLflow use requires `inventory-lab[mlflow]`; repository users run
  `uv sync --directory inventory-lab --extra mlflow`. The assistant selects that
  extra automatically. Tracking models and defaults are unchanged; the tracker
  factory warns and skips MLflow if its package is absent.

Standalone scripts accept these concerns as separate inputs. Assistant-managed
runs compose the same public models inside an agent-owned schema-version-1
RunSpec. Inventory Lab does not import or parse RunSpecs.

Evaluation metric selectors are unit explicit. `lost_sales_units` aggregates
the physical quantity KPI `total_lost_units`; `lost_sales_cost` aggregates the
currency-valued penalty KPI of the same name. There is no ambiguous selector
that chooses between quantity and cost.

Tail metric selectors `var_95` and `cvar_95` use the equally weighted
`total_cost` distribution across episode records. VaR retains the nearest-rank
95th percentile. CVaR averages exactly the upper 5% probability mass, including
fractional weight at the boundary; it is not the mean of all costs at or above
VaR. See the empirical tail-risk formula in [the mathematical appendix](math_appendix.md).
Historical `cvar_95` results may change under the corrected weighting; existing
saved artifacts remain untouched. Ordinary configured summary quantiles retain
their existing interpolation convention.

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

Neural policy construction uses the frozen `ObservationConstructionConfig`
and `ActionConfig` value objects directly across environment construction,
training, inference, and serialization. `ObservationConstructionConfig`
requires a positive `time_scale_steps`; only the observation time feature uses
that scale, so it is independent of the runtime evaluation horizon. Action
decoding rejects non-finite raw neural outputs on device before applying its
configured non-negativity transform, scale, and optional integer projection.
The action scale must remain finite and strictly positive in float32; the
configuration retains its authored precision. Decoded quantities must also be
finite after transformation, scaling, and rounding, since finite raw outputs
and a representable scale can still overflow when multiplied. Invalid decoded
quantities raise before any CPU environment state, time, or KPI mutation.
CUDA checks use device-local asynchronous assertions: failure surfaces at a
subsequent synchronization and the failed CUDA context is not recoverable.
Valid decoding arithmetic is unchanged; quantities are not silently saturated.

### Trusted local Python policies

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

The standalone example composes the public models without a composite run
document:

```bash
uv run --directory inventory-lab python examples/policy/evaluate.py \
  --scenario baseline --policy-config examples/policy/policy.yaml \
  --device cpu --num-envs 2 --world-size 1 --horizon 2 --base-seed 42 \
  --evaluation-protocol examples/configs/evaluation/cpu_smoke.yaml \
  --output-dir artifacts/local_policy_eval --trajectories
```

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

Assistant-managed schema-version-1 evaluation RunSpecs select the same
construction contract with `policy.kind: local_python_policy`. The managed
policy has exactly `source`, `parameters`, and `assets`: `source` and each
named asset are existing `FileReference` objects whose safe workspace-relative
paths remain below `runs/` and whose SHA-256 digests participate in canonical
RunSpec identity. Asset names and all source/asset paths are unique. Local
Python policies are rejected from training RunSpecs.

`ExperimentService` verifies the source and every asset at draft write, claim,
claimed-snapshot load, and worker load. Only after verification does the worker
convert those references to `LocalPythonPolicyConfig`, using the experiment
workspace as the explicit policy root. It loads separate scenario component
sets for execution, local-policy construction, and optional decision-context
treatment. Completed execution identity is validated before nonzero ranks
return and before rank-zero tracking or output activation. Produced files stay
inside the claimed RunSpec artifact route and are registered with the existing
schema-version-1 receipt; managed execution adds no source copying, training,
dependency installation, taxonomy, registry, or sandbox.

Native MLP policy bundles use schema version 4 only. They persist the exact
observation and action model dumps, actor and graph construction contracts, and
the learned observation-transform state. Schema version 3 and observation
contracts that export an episode length are rejected rather than migrated.

### MLP evaluation provenance

Standalone MLP evaluation, including the post-training evaluation caller, saves
exactly these fields under `manifest.extra.policy_evaluation` on rank zero:

```json
{
  "schema_version": 1,
  "policy_family": "torchrl_native_mlp",
  "bundle_schema_version": 4,
  "bundle_digest_algorithm": "sha256",
  "bundle_digest_schema_version": 1,
  "bundle_digest": "<64 lowercase hexadecimal characters>",
  "stochastic": true,
  "base_seed": 42,
  "rank_seed_stride": 10000
}
```

`stochastic` records the actual evaluation argument. Stochastic actions retain
`torch.manual_seed(base_seed + rank * SEED_STRIDE)` after actor construction;
deterministic evaluation records the integer seed inputs without using them.
JSON preserves the exact integer base seed, including values above `2**53`.
Neither exploration mode nor seed inputs enter the bundle content digest.
This metadata does not change source/resolved scenario digests, schema-4 policy
bundles, Monte Carlo randomness version 4, or existing manifest loading. Old
artifacts lack this information and are not rewritten.

Digest schema 1 is owned by `examples/mlp/policy/bundle.py`. SHA-256 consumes
ASCII `inventory-lab/mlp-bundle` followed by a NUL byte, the encoded integer `1`,
and the encoded complete validated loaded bundle. Validation and hashing precede
actor/rollout allocation; that same loaded mapping goes to policy construction.
Files are not reread to compute identity, and raw `torch.save` bytes and paths
are excluded. Every accepted bundle field participates, including weights,
model/observation/action configurations, normalization and clip state, feature
layout and graph metadata.

The recursive byte encoding is defined as follows:

- Every value is framed as one ASCII type-tag byte, unsigned eight-byte
  big-endian payload byte length, then the payload.
- Scalar tags are `n` (null), `b` (Boolean), `i` (integer), `f` (float), and
  `s` (string). Payloads are Python canonical JSON scalar spellings from
  `json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))`,
  encoded as UTF-8. Integers remain integers; `1`, `1.0`, `true` and `"1"`
  are distinct. Nonfinite JSON scalars are rejected.
- A mapping uses tag `m`. Its payload concatenates each encoded scalar key
  followed by its encoded value, sorting entries lexicographically by the
  complete encoded key bytes (therefore including the key type and length).
  Container keys are rejected. Mapping insertion order is irrelevant.
- Lists and tuples share tag `q`; the payload concatenates encoded elements
  in sequence order. Empty containers have zero-length payloads.
- A tensor uses tag `t`. Its payload concatenates the encoded dtype string
  (canonical PyTorch name with `torch.` removed), encoded shape as a `q`
  sequence of integer dimensions, and a raw-byte frame with tag `r`.
  Raw storage is detached, conjugate/negative view bits resolved, contiguous
  CPU C-order little-endian bytes, flattened before reinterpretation as uint8.
  Scalar shapes are empty sequences; empty tensors have empty raw bytes.
  Shape and dtype remain part of identity, while device, strides, storage
  offsets, gradient state and clone identity do not. Sparse, quantized and meta
  tensors are unsupported; big-endian tensor hosts are rejected explicitly.

Unsupported value types are rejected before persistence; no `repr`, pickle,
object address, or serialization-container identity is used. The encoding is
content identity, not a promise of replay across execution topologies, devices,
runtime versions or arbitrary policy RNG configurations.

## Validation rules

All schemas forbid extra fields and validate before simulation allocation.
Executable demand moments, lead-time moments, objective coefficients, initial
inventory quantities (both scalar and per-SKU), and capacitated-supplier
quantities must be finite when narrowed to the simulator's float32 dtype.
Strictly positive fields must remain positive after narrowing; nonnegative
fields may narrow to zero. Authored precision is retained in the
validated model, while allocated execution tensors use float32. Cost sums that
combine validated graph and objective values are checked again at component
construction because two individually representable values can overflow when
added.
Scenario values own topology, actual stochastic processes, constraints,
feasibility, charged costs, rewards, and KPIs. Policy forecasts may influence
decisions but cannot replace actual demand, actual lead times, or charged costs.
Evaluation uses one explicit seed per episode; runtime rank facts are derived
from launcher state rather than persisted in scenario or run intent.

Episode seed labels are strict, unique Python integers in the nonnegative
signed-64-bit domain `0 <= seed <= 2**63 - 1`. Boolean values, floats (including
integral floats), strings, negative values, duplicates, and values at or above
`2**63` fail `EvaluationProtocol` validation before rollout tensor
construction.

## TorchRL episode randomness

TorchRL environments apply their constructor seed on the first reset.
Ordinary `reset()` calls and Collector episode boundaries reset physical and
KPI state while continuing the simulator generator from its current position.
An explicit `set_seed(seed)` or reset TensorDict containing `"seed"` restarts
the stream; later ordinary resets do not reapply that seed. A TensorDict seed
uses its first scalar value for the shared batched generator, as before.
Wrapping an existing vector environment without a seed preserves its current
stream. `set_seed(None)` also preserves that stream and cancels any unapplied
constructor seed.

The vector batch has synchronized, fixed-horizon episodes. Reset TensorDicts
may supply a Boolean `"_reset"` tensor of shape `(num_envs, 1)` on the environment
device. An absent mask or an all-true mask performs the full reset described
above. An all-false mask preserves the current observation, diagnostics,
physical state, episode progress and RNG, including any pending constructor
seed; a supplied `"seed"` is ignored for that no-op. It requires an initialized
environment. Mixed masks are unsupported and raise `ValueError` before any
state or seed change, as do malformed masks. The adapter leaves caller reset
TensorDicts unchanged; TorchRL merges unselected rows from a copy, using current
output fields when omitted from the input.

Fresh runs with the same seed, actions, batch/rank topology, device and pinned
runtime reproduce the complete multi-episode sequence. This corrects the former
replay of the first episode's demand on every TorchRL reset and intentionally
changes subsequent training trajectories. It does not guarantee replay across
devices, batch sizes, ranks, runtime versions or arbitrary policy RNG setups.
The Monte Carlo version-4 named-stream contract below is separate and unchanged.

## Evaluation randomness and batching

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

Version 0.2.0 deliberately rejects the removed top-level experiment shape.
Consumers must select a scenario and pass the relevant caller-owned models
directly; backward compatibility is not provided.

### Optional trajectory selection and bounded recording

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

## Assistant experiment metric definitions

The assistant separately owns `experiments.metric_catalog.metrics` in its
configuration. It is an ordered list of strict numeric definitions, with one
priority-1 primary metric for nonempty catalogs. Omission uses the five
Inventory Lab defaults; an explicit empty list stays empty. This catalog is
independent of simulator KPI semantics and evaluation protocol metric selectors.
See [Assistant configuration](assistant_configuration.md#experiment-metric-catalog)
for the full fields, validation rules, defaults, and percentage-point units.

### Running normalization statistics

Observation and reward running normalization compute population variance from
centered squared deviations around the count-weighted global batch mean, then
merge batches with the cumulative Welford update. This corrects cancellation
for large-offset inputs such as `[10000, 10001, 10002]`, whose variance is
`2/3`. Unequal distributed batch sizes use actual sample counts; empty local
batches contribute zero and globally empty updates preserve accumulated state.
Means and variances remain float32 device tensors and counts remain float64.

Newly computed statistics and resulting training values can change. Existing
checkpoint keys, transform extra state and frozen policy reconstruction are
unchanged: loaded historical statistics are retained as saved, without
recomputation; later training updates merge new centered moments into them.

## Shared 18-node retail scenario

`retail_18n_100sku_v1` packages 4 suppliers, 2 DCs, 4 warehouses and 8 stores,
100 SKUs, 32 lanes and 2,800 eligible actions. All 14 replenishment locations
have primary and alternate inbound sources for every SKU. Its 800 independent,
stationary store/SKU negative binomial demand laws and categorical lane/day
delays expose actual means and standard deviations as configured forecasts.
No forecast file or provider is required.

The [bundle README](../inventory-lab/src/scenarios/retail_18n_100sku_v1/README.md)
documents exact regions, numeric IDs, class means, PMFs, initial inventory and
synthetic cost assumptions. It ships in the wheel with the semantic inputs.
This first version has no capacity pools, infinite supplier stock, and positive
per-SKU ordering overheads. Alternate transport costs are higher. The existing
dynamic `(s, S)` policy remains primary-only with its existing safety-stock
approximation; the scenario makes no RL improvement claim.

A separate [evaluation protocol](../inventory-lab/examples/configs/evaluation/retail_18n_100sku.yaml)
suggests 60 warm-up days and 365 measurement days with explicit seeds. Pass
`--horizon 425`; keep policy, runtime, seed provenance and output choices
caller-owned. Repeat comparisons with the same batching and execution topology.

### Three-tier, 2,000-SKU retail bundle

`retail_10n_2000sku_v1` uses the same schema and actual-process families, with
4 suppliers, 2 DCs, 4 stores, 16 lanes and 24,000 eligible actions. Two supplier
pairs each cover 1,000 SKUs; stores can order from either DC. The
[bundle README](../inventory-lab/src/scenarios/retail_10n_2000sku_v1/README.md)
specifies assortment, direct-delivery laws, costs and the 41,720-unit daily
network mean. No warehouse tier or runtime generator is required.
