# Configuration Schema

## Ownership boundary

Inventory Lab owns immutable simulator scenarios; callers separately own
runtime scale, policy selection, training or evaluation protocols, tracking,
and output routing. There is no legacy composite run document, loader, alias,
converter, or migration tool.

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
catalog contains exactly `baseline` and `ts1`; TS2 is not a packaged scenario.
Workspace scenarios use a relative bundle path and the same strict schema and
digest rules.

Scenario identity is SHA-256 over the exact bytes of `scenario.yaml` and its
declared semantic inputs. Paths are sorted and framed as UTF-8 relative path,
NUL, raw bytes, NUL. Symlinks, missing files, duplicate references, paths
outside the bundle, and incomplete or unrecognized compiled-graph CSV sets are
rejected. Undeclared documentation does not affect identity.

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

## Caller-owned models

- `RuntimeConfig` owns device, global environment batch, and world size.
- `DynamicSSPolicyConfig`, `FreshMLPPolicyConfig`, and
  `SerializedMLPPolicyConfig` select policy construction without redefining
  simulator truth.
- `EvaluationProtocol` owns explicit per-episode seeds, measurement windows,
  and metrics.
- `TrainingProtocol` owns PPO optimization and update settings.
- `TrackingProtocol` owns optional TensorBoard and MLflow destinations.

Standalone scripts accept these concerns as separate inputs. Assistant-managed
runs compose the same public models inside an agent-owned schema-version-1
RunSpec. Inventory Lab does not import or parse RunSpecs.

## Validation rules

All schemas forbid extra fields and validate before simulation allocation.
Scenario values own topology, actual stochastic processes, constraints,
feasibility, charged costs, rewards, and KPIs. Policy forecasts may influence
decisions but cannot replace actual demand, actual lead times, or charged costs.
Evaluation uses one explicit seed per episode; runtime rank facts are derived
from launcher state rather than persisted in scenario or run intent.

## Evaluation randomness and batching

Randomness contract version 4 has scope `fixed_execution_topology`. Each rank
round-robin shards the authoritative ordered episode plan, then partitions its
local episodes into consecutive groups bounded by `local_num_envs`. Monte Carlo
calls `run_rollout()` with allocated `num_envs`, active `num_episodes`, and group
size all equal, so a non-divisible final group is allocated at its smaller
active size.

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

Version 0.2.0 deliberately rejects the removed top-level experiment shape.
Consumers must select a scenario and pass the relevant caller-owned models
directly; backward compatibility is not provided.
