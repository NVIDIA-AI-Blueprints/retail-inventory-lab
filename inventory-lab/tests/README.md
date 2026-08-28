# Simulator testing guide

Tests establish simulator arithmetic, configuration boundaries, reproducibility,
and GPU execution behavior. A learning curve or execution coverage percentage
alone does not establish correctness. Simulator semantics belong to `src/sim`;
adapters and examples should delegate to it.

## Layout and ownership

- `unit/`: state/buffer contracts, graph compilation, demand and lead-time
  samplers, rationing, costs, KPIs, actions, observations, environment adapters,
  configuration, and serialized policy validation.
- `property/`: explicit seeded invariant rollouts and Hypothesis examples.
  `rollout_helpers.py` shares construction and iteration; conservation oracles
  remain in test bodies. Process and action generators have separate replayable
  seeds. Every rollout creates a fresh state.
- `regression/`: rollout/trajectory/replay contracts, TS1 topology and configured
  rollout correctness, evaluation, artifacts, installed packaging, tracking,
  and distributed runtime helpers. The agent treatment worker integration is
  excluded from the library-only release selections below.
- `smoke/`: standalone CLI and local-policy workflows. This directory exists;
  smoke markers can additionally identify short checks in other directories.
- `performance/`: actual CUDA profiling, TS1 batch scaling, and explicitly slow
  large-scale stress. Ordinary rollout and TS1 correctness moved to
  `regression/test_rollout.py` and `regression/test_ts1_structure.py`.
- `profiler_helpers.py`: one CPU-parent/correlation-aware event attribution
  helper. Its synthetic unit regression lives in `unit/test_profiler_helpers.py`.
- `rollout_fixtures.py` and `ts1_fixtures.py`: fresh component factories shared
  by regression and performance tests; no shared mutable session state.
- `scenario_cases.py`: immutable packaged identity/dimension expectations.

`unit/test_torchrl_env.py` is also copied into the disposable TorchRL endpoint
checks; preserve this path or update the release checker in the same change.

## Fixtures versus packaged scenarios

Graph CSV fixtures use the packaged baseline and TS1 topology. Their small
`fixtures/configs` demand, costs, and lead times are deliberately separate
from complete packaged scenario bundles. Do not substitute one for the other.

| Source | Nodes / edges / SKUs / actions | Pipeline depth |
| --- | --- | --- |
| Baseline graph with fixed test lead times | 5 / 7 / 10 / 37 | 5 |
| Baseline graph with stochastic test lead times | 5 / 7 / 10 / 37 | 11 |
| TS1 graph with fixed or stochastic test lead times | 18 / 25 / 40 / 378 | 5 |
| Packaged `baseline` scenario | 5 / 7 / 10 / 37 | 11 |
| Packaged `ts1` scenario | 18 / 25 / 40 / 378 | 95 |

Explicit edge-day support and projection cases author other depths to verify
configuration changes propagate. The obsolete composite simulator/training YAML
fixtures are removed. Baseline and TS1 are the maintained packaged scenarios.

## Commands and device selection

Run from the repository root with supported Python 3.11–3.13 and `uv`. Install
both development and TorchRL dependencies for release validation:

```bash
uv sync --directory inventory-lab --extra dev --extra torchrl
```

For an isolated plan run, set `UV_PROJECT_ENVIRONMENT` to its private environment
before every `uv` command. The shared `device` fixture always collects CPU and
explicitly `gpu`-marked CUDA parameters. CPU selection never silently switches to
CUDA. Missing CUDA skips GPU-marked cases; an all-skipped GPU run is not release
evidence. Hypothesis is part of `dev`; TorchRL is optional for package consumers
but required for this release gate.

Focused diagnostics should cover changed contracts first. The bounded
library-only release selections are:

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "not gpu and not slow and not performance and not multi_gpu and not live" --durations=15
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
```

For final coverage, append `--cov=src/sim --cov=src/config --cov=src/graph
--cov=src/envs --cov-branch --cov-report=json:OUTPUT` to the CPU command and set
`COVERAGE_FILE` to an external run directory. Report branch coverage separately
from independent assertion coverage. Do not add tests only to execute defensive
or unreachable code.

The agent worker, slow stress, multi-GPU, and live-service checks are intentionally
excluded above. Run their matching markers only with the required resources;
do not describe these selections as an unrestricted full-suite pass.

## Packaging and compatibility

Use separate disposable output directories (for example under `PLAN_RUN_DIR`):

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode minimal --output-dir "$PLAN_RUN_DIR/minimal"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir "$PLAN_RUN_DIR/torchrl-bounds"
```

The minimal gate builds/installs the wheel without TorchRL, verifies consumer
imports/vector behavior, and verifies the actionable optional-extra error.
The endpoint gate exercises the supported TorchRL 0.8 and 0.12 series in fresh
environments and requires adapter tests to execute without skips. Installed-wheel
scenario loading also has a regression independent of editable source loading.

## Assertions and GPU evidence

Keep independent arithmetic for allocation proportions, shipment minima/maxima,
weighted capacity pools and calendar boundaries, arrival/fulfillment balance,
nonzero charged cost components, inventory turns, and empirical tail risk.
CVaR consumes exactly the upper 5% empirical probability mass, including a
fractional boundary atom. Episode seeds and IDs remain integers through artifact
round trips, including adjacent values beyond floating-point integer precision.

Protected CUDA ranges exclude initialization and intentional result materialization.
The configured-resolver and warmed rollout gates reject synchronization, D2H
copies, and dynamic `aten::nonzero` within linked events. Ranges containing actual
kernels require captured linked CUDA activity; the default resolver's view-only
range can legitimately contain no kernel. Test both trajectory settings.
Invalid CUDA actions run in bounded fresh subprocesses so device assertions cannot
poison later tests. Partial KPI extraction tests accumulator-only access and exact
output; it no longer asserts incidental CPU profiler operations.

The TS1 scaling gate preserves 32 episodes, horizon 64, batch sizes 1/8/32,
one warmup and five CUDA-event measurements per size. It requires monotonic median
throughput and at least 1.25x throughput at batch 32 versus batch 1, recording peak
allocated memory. These are batch-scaling measurements, not before/after speedups.
GPU workloads and children must hold the shared UUID-specific lock for the entire
command. Check competing GPU processes before timing and wait for occupied or
uncoordinated resources. Record actual device, versions, source import, workload,
pass/skip counts and limitations with release evidence.

The assertion disposition map and release evidence live in
[simulator-test-cleanup.md](../../docs/simulator-test-cleanup.md).

## GPU benchmark and bounded trajectory contracts

### CPU/GPU acceleration benchmark

The standalone benchmark compares the existing public `run_rollout` call on
CPU and one CUDA device. It preloads the scenario and dynamic `(s, S)` policy,
then uses the same host wall-clock timer for both. The harness explicitly
synchronizes CUDA at the timing boundaries; synchronization and result
materialization inside `run_rollout` remain part of the measured workload.

Run the TS1 comparison from the repository root:

```bash
uv run --directory inventory-lab python scripts/benchmark_cpu_gpu.py \
  --scenario ts1 --cuda-device cuda:0 \
  --batch-sizes 1 8 32 128 512 \
  --horizon 365 --cycles-per-sample 3 \
  --warmups 2 --repeats 10 \
  --cpu-threads 4 \
  --output artifacts/benchmarks/ts1-cpu-gpu.json
```

The timed scope includes fresh rollout state and buffers, fixed-horizon
simulation, KPI calculation, and result materialization. It excludes imports,
scenario loading, policy construction, tracking, trajectory storage, and
output writes. Each device is warmed immediately before its contiguous sample
block, and the first device alternates by batch size. Increase
`--cycles-per-sample` until both median samples are at least 0.5 seconds;
do not use a speedup with either sample marked short as a headline result. Use
`--cpu-only` for a local smoke run without CUDA.

The JSON report contains raw timings, median throughput, CPU-median divided by
CUDA-median speedup, the exact device order, runtime and scenario metadata, and
maximum PyTorch allocated/reserved memory peaks. The same seeds and execution
shape are used on both devices, but CPU and CUDA random generators do not
promise bitwise-identical trajectories. Allocator peaks describe absolute
PyTorch footprint, not total process VRAM, memory bandwidth, or whether the
algorithm is compute-bound. Reserved memory can depend on earlier batches in
the same process.

Do not substitute `RolloutResult.wall_clock_seconds` for the synchronized
external measurement, and do not assert a hardware-specific speedup in CI.
Profiler runs are separate diagnostics and must not supply headline benchmark
timings.

The maintained GPU benchmark CLI and its measurement boundaries are documented
in [GPU simulator performance](../../docs/gpu_simulator_performance.md).
`test_gpu_benchmark_*` in `regression/test_gpu_improvement_contracts.py` protects fixed-work scaling,
summary statistics, explicit lead-time modes, multi-cycle reset and seeded replay.

`test_pipeline_reference_aliases_and_resets` compares the transition to an
independent bucket-shift oracle on CPU/CUDA at depths 1/3/8. It covers dirty
scratch, fixed and mixed explicit lead-time assignments, overlapping arrivals,
multiple wraps, full/partial/metric resets, costs, observations, KPIs, and public
pipeline writes/views in both buffered and unbuffered modes. Benchmark tests
also protect nonzero override restoration across repeated and multi-cycle resets
and restoration of the caller's deterministic-algorithm setting after failure.

Bounded trajectory regressions in `tests/regression/test_gpu_improvement_contracts.py` compare
chunk sizes 1, 3, and larger than the horizon against the legacy full recorder
through partial batches, three reset cycles, warmup, and returned-buffer reuse.
The same parameterized parity tests run on available CUDA and CPU devices.
`test_evaluation.py` covers selective/full artifact round trips, invalid late
groups before any write, and timestamp collisions.

## Running normalization residency

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_normalization.py -m "not gpu" -q
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider tests/unit/test_normalization.py tests/performance/test_normalization.py tests/performance/test_rollout.py -m "gpu and not slow" -q
```

Normalization profiler gates warm observation/reward training and the frozen
restoration factory used by simulator policies before entering protected ranges.
Every normalization range requires linked CUDA work and rejects scalar extraction,
D2H transfers, synchronization and dynamic `nonzero`. A tiny real transformed
`env.step` verifies both statistics counts advance and normalized outputs are
produced; nested ranges cover the complete observation/reward normalization calls.
The entire step additionally rejects synchronization, D2H and dynamic `nonzero`.
ATen's simulator `index_put_` can internally read CPU scalar constants outside
those normalization calls; that is not a GPU transfer or a normalization read.
Setup, checkpoint loading, device moves and profiler shutdown are outside the
warmed ranges. These gates establish residency, not throughput or NCCL behavior.
