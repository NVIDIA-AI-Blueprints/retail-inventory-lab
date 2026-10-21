# Inventory Lab Reference

Scenario bundles own simulator truth. Callers supply runtime, policy, training
or evaluation protocol, tracking, and output inputs separately. There is no
composite experiment configuration or separate YAML topology loader.

## Public API Entry Points

| Import | Purpose |
| --- | --- |
| `inventory_lab.config.load_scenario` | Validate a scenario bundle and source identity |
| `inventory_lab.config.load_scenario_components` | Resolve graph and simulator components on a device |
| `inventory_lab.envs.make_scenario_vec_env` | Construct a batched Gymnasium-compatible environment |
| `inventory_lab.envs.make_scenario_torchrl_env` | Construct the TorchRL adapter |
| `inventory_lab.envs.transform_torchrl_training_env` | Apply configured training transforms |
| `inventory_lab.policies.build_policy` | Construct a built-in SS policy |
| `inventory_lab.policies.build_evaluation_policy` | Construct a validated trusted local policy |
| `inventory_lab.evaluation.run_scenario_evaluation` | Run fixed-protocol Monte Carlo evaluation |
| `inventory_lab.evaluation.build_scenario_manifest` | Record scenario and caller execution inputs |
| `inventory_lab.evaluation.save_results` | Persist result artifacts |

Full signatures live in the
[environment constructors](../../inventory-lab/inventory_lab/envs/factory.py),
[policy exports](../../inventory-lab/inventory_lab/policies/__init__.py), and
[evaluation exports](../../inventory-lab/inventory_lab/evaluation/__init__.py).

## Configuration Models

Executable schemas live in [`inventory-lab/inventory_lab/config/`](../../inventory-lab/inventory_lab/config/).
They reject unknown fields and validate before simulation allocation. Copyable
caller inputs live in [`examples/configs/`](../../examples/configs/).

- `RuntimeConfig` owns device, global environment batch, and world size.
  Authored `device="cuda"` intent is retained by the pure launcher resolver.
  Execution setup binds it to the current CUDA ordinal (or the explicit ordinal
  selected by a distributed launcher); `cuda:<ordinal>` remains authoritative.
  Graphs, scenario components, environments and policies retain that concrete
  device even if the global current device later changes. Preloaded components
  must match the requested physical device; validation never transfers tensors
  to hide a mismatch. Equivalent aliases on one physical device preserve seeded
  results and execution digests within the existing fixed-topology contract.
- `BaselineSSPolicyConfig`, `LocalPythonPolicyConfig`, `FreshMLPPolicyConfig`,
  and `SerializedMLPPolicyConfig` select policy construction without
  redefining simulator truth.
- `EvaluationProtocol` owns explicit per-episode seeds, measurement windows,
  and metrics.
- `TrainingProtocol` owns PPO optimization and update settings.
- `TrackingProtocol` owns optional TensorBoard and MLflow destinations.
  Standalone MLflow use requires `inventory-lab[mlflow]`; repository users run
  `uv sync --directory inventory-lab --extra mlflow`. Tracking models and
  defaults are unchanged; the tracker factory warns and skips MLflow if its
  package is absent.

For authoring, see [scenarios](scenarios.md), [policies](policies.md),
[training](training.md), and [evaluation](evaluation.md).

### Numeric validation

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

### Neural observation and action construction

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

## Scenario Identity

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

## MLP Evaluation Provenance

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

The encoding is owned by the
[MLP bundle implementation](../../examples/mlp/policy/bundle.py).
