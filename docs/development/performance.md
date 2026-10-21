# Measure Simulator Performance

Run from the repository root on an otherwise idle CUDA device, holding the
host's shared GPU lock when coordinating with other jobs:

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite execution --repeats 5 --output-dir /tmp/inventory-execution
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite pipeline --repeats 5 --output-dir /tmp/inventory-pipeline
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite trajectories --repeats 5 --output-dir /tmp/inventory-trajectories
```

Each suite writes `results.json` and separate warmed baseline/retail Chrome traces.
Results include resolved lead-time configuration, GPU UUID, runtime, source HEAD,
construction time, first-call time, at least five warmed samples, median wall and
CUDA-event times, throughput, full relative spread `(max-min)/median`, and peak
allocated/reserved CUDA memory. The source HEAD does not identify uncommitted
edits; pair results with the implementation run's frozen diff fingerprint.
Allocator caches are cleared between workloads, not between repetitions; the
allocated and reserved amounts before each sample make retained storage explicit.
OOM rows are reported as unavailable, never successful measurements.

Execution covers baseline and `retail_18n_100sku_v1`, fixed and stochastic lead times, and horizons
8/64. Fixed horizon-8 scaling compares batches 1/8/32 at 32 total episodes and
128/512 at 512 total episodes. Horizon-64 and stochastic comparisons use batch
32 and 32 episodes. Do not claim speedups between the two episode-count groups.
These are benchmark fixture variants of scenario-owned lead-time parameters:
fixed mode sets standard deviations to zero; stochastic mode sets them to one,
including overrides. The original support is preserved. The retail bundle itself uses categorical lead times; benchmark variants
use resolved lane means with fresh deterministic/Normal parameter maps.

Three execution modes answer different questions:

- `simulator_only` runs production transitions, demand/lead-time sampling and
  costs with constant unit requests. It excludes policy/observations/KPI export.
- `complete` runs configured input resolution, baseline SS, transition,
  observation construction and cycle-end KPI computation plus explicit CPU KPI
  transfer. It is a synthetic integration workload, not an environment adapter.
- `rollout` calls the actual public rollout, including construction, policy,
  sampling, resets, KPI collection and result construction. That API does not
  construct observations. The trajectories suite uses this path.

Synthetic cycles initialize state and seed a shared generator outside each timed
sample; within-run resets remain timed. Production rollout uses its unchanged
named random streams and episode identities. Modes and different batch shapes do
not represent matched stochastic trajectories. Before/after comparisons must use
identical mode, scenario, batch, seeds and runtime. Device event spans include CPU
submission gaps; they are not kernel busy time. The separate profiler records CPU
and device event types and stage kernel attribution. CUDA annotation spans and
CPU-linked kernel totals must not be summed together. Profiling is deliberately
excluded from throughput samples. No per-step cloning or synchronizing timers
are inserted; `complete` includes intentional result-boundary CPU transfers.

Pipeline measurements cover retail batches 32/128/512 and depths 1/8/32, including the
complete cycle and public rollout. Trajectory measurements compare disabled, legacy, bounded,
and selective recording at batch 32, horizons 8/64 and episode counts 32/128.
They separately report total allocator peaks, logical trajectory tensor storage,
pinned staging, and complete CPU result bytes. GPU result retention, CPU result
memory, and CUDA allocator reservation are different quantities.

## Bounded Trajectory Recording

The optional `trajectory_chunk_size` path owns one device chunk, one same-sized
pinned CPU staging chunk on CUDA, and complete pageable CPU result tensors.
It submits D2H copies on the producer's current stream and explicitly waits at
the recording boundary before reading staging or reusing either buffer. CPU
recording copies directly into the result. This intentionally favors simple
lifetimes over overlap; there is at most one in-flight chunk. The
`inventory_lab.rollout.trajectory_record` and `.trajectory_export` profiler
ranges identify recording and its intentional transfer/backpressure costs.
Trajectories-off synchronized-cycle residency assertions are unchanged.

Field selection avoids unselected storage, copies, realized-inbound aggregation,
and lead-time recording. Detailed cost computation is retained even when its
field is unselected because the aggregate-only cost path uses a different
float32 reduction order; recording selections therefore preserve legacy costs
and diagnostics. No random draws or stream contracts change.

The trajectories benchmark compares storage off, legacy full storage, chunk 4
with all fields, and chunk 4 with inventory/actions at batch 32, horizons 8/64,
and episodes 32/128. Each measures cold plus five complete calls through CPU
export. Total allocated/reserved peaks are measured independently of logical
trajectory bytes. `trajectory_device_buffer_bytes` and pinned staging bytes
are exact tensor capacities; `trajectory_logical_peak_bytes` additionally
accounts for legacy retained device clones plus the largest single-field
concatenation, also reported separately. Default rollout metadata remains unchanged;
the benchmark derives legacy buffer capacity from the allocated batch size and
returned field dimensions, including unused rows in a partial batch. Recorder
metadata is emitted only when a new recording option is explicitly selected. These logical bytes exclude allocator rounding and transient
simulator tensors, and are not a measured device peak. `host_result_bytes`
reports complete returned trajectories. With fixed batch/chunk and fields,
chunk capacity is independent of horizon/episode count; total peaks can still
grow with retained KPI results. No end-to-end speedup is assumed.

## Record and Compare Evidence

Retain the exact command, scenario and execution identity, source commit and
working-tree diff, device UUID, PyTorch/CUDA versions, seeds, batching, warm-ups,
repeat count, and peak memory with each result. Compare identical workloads on
an otherwise idle device. Missing CUDA or profiler evidence is unavailable
measurement, rather than a successful performance check.

Historical development measurements are available in Git history. Store new
benchmark outputs outside the repository. See the
[testing guide](../../inventory-lab/tests/README.md#gpu-benchmark-and-bounded-trajectory-contracts)
for CPU/GPU benchmark and regression acceptance contracts, and
[evaluation](../lab/evaluation.md#trajectories) for persisted trajectory schemas.
