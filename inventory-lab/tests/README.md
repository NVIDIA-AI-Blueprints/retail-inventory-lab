# Simulator testing guide

Tests establish simulator arithmetic, configuration boundaries, reproducibility,
and GPU execution behavior. A learning curve or execution coverage percentage
alone does not establish correctness. Simulator semantics belong to `inventory_lab/sim`;
adapters and examples should delegate to it.

## Layout and ownership

- `unit/`: state/buffer contracts, graph compilation, demand and lead-time
  samplers, rationing, costs, KPIs, actions, observations, environment adapters,
  configuration, and serialized policy validation.
- `property/`: explicit seeded invariant rollouts and repeatable randomized cases.
  `rollout_helpers.py` shares construction and iteration; conservation oracles
  remain in test bodies. Process and action generators have separate replayable
  seeds. Every rollout creates a fresh state.
- `regression/`: rollout/trajectory/replay contracts, retail topology and configured
  rollout correctness, evaluation, artifacts, installed packaging,
  and distributed runtime helpers.
- `smoke/`: short public-API scenario evaluation checks. Smoke markers can
  additionally identify short checks in other directories. Trusted local-policy
  construction and validation are covered in `unit/test_local_python_policy.py`.
- `performance/`: actual CUDA profiling, retail batch scaling, and explicitly slow
  large-scale stress. Ordinary rollout and retail correctness moved to
  `regression/test_rollout.py` and `regression/test_retail_rollout.py`.
- `profiler_helpers.py`: one CPU-parent/correlation-aware event attribution
  helper. Its synthetic unit regression lives in `unit/test_profiler_helpers.py`.
- `rollout_fixtures.py` and `retail_fixtures.py`: fresh component factories shared
  by regression and performance tests; no shared mutable session state.
- `scenario_cases.py`: immutable internal fixture identity/dimension expectations.

`unit/test_torchrl_env.py` is also copied into the disposable TorchRL endpoint
checks; preserve this path or update the release checker in the same change.

## Fixtures versus packaged scenarios

Graph CSV fixtures use baseline and `retail_18n_100sku_v1`. Baseline
`fixtures/configs` inputs are separate from packaged scenario bundles; retail
rollout fixtures load the complete bundle. Lead-time unit tests author their
fixed/Normal variants inline. Do not substitute one for the other.

| Source | Nodes / edges / SKUs / actions | Pipeline depth |
| --- | --- | --- |
| Baseline graph with fixed test lead times | 5 / 7 / 10 / 37 | 5 |
| Baseline graph with stochastic test lead times | 5 / 7 / 10 / 37 | 11 |
| Internal `baseline` fixture scenario | 5 / 7 / 10 / 37 | 11 |
| Internal `retail_18n_100sku_v1` fixture scenario | 18 / 32 / 100 / 2,800 | 14 |
| Packaged `constrained_economic_sku_classes` scenario | 10 / 16 / 2,000 / 24,000 | 14 |
| Generated `retail_10n_2000sku_constrained_v1` workspace scenario | 10 / 16 / 2,000 / 24,000 | 14 |

Explicit edge-day support and projection cases author other depths to verify
configuration changes propagate. The obsolete composite simulator/training YAML
fixtures are removed. Only `constrained_economic_sku_classes` is packaged. Small legacy bundles live in
`tests/fixtures/scenarios`, reached through explicit test-only catalog helpers;
they are excluded from the wheel and cannot resolve through the public catalog. The shared
`economic_scenarios` fixture prepares the constrained reference and economic
variants in temporary output directories.
`regression/test_retail_2000sku_scenario.py` checks the three-tier assortment,
all authored demand/inventory values, lane laws, actual shipments/costs, public
evaluation and Gym replay.
`regression/test_retail_constrained_scenario.py` loads the packaged scenario directly
and checks the six shared dispatch pools, weekly boundaries, allocation across
SKUs and destinations, stock-before-capacity rationing, and measured cost
reconciliation/replay. `regression/test_economic_scenarios.py` owns generated
bundle inheritance, economic rates, and generated evaluation-protocol checks. Synthetic requests prove every pool binds without
depending on the native primary-only heuristic to exercise alternate suppliers.
`regression/test_retail_network_scenario.py` independently checks retail v1
routing, assortment, moments, initial-inventory and cost arithmetic, primary
and alternate shipment flow, and reproducible public evaluation. Legacy
`scenario_cases.py` golden facts remain specific to baseline.

`regression/test_customer_scenario.py` checks the optional customer-scale
scenario generator with a tiny recipe and the development preset. It covers
repeatable identities, supply paths and sparse assortments, demand/cost/capacity
arithmetic, overloaded dispatch, and a two-episode 7-day warm-up / 14-day
measurement baseline replay. It does not generate or evaluate the representative
or upper-range presets.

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
evidence. TorchRL is optional for package consumers but required for this
release gate.

Focused diagnostics should cover changed contracts first. The bounded
library-only release selections are:

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider -m "not gpu and not slow and not performance and not multi_gpu and not live" --durations=15
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider -m "gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check inventory_lab tests scripts
uv run --python 3.11 --directory inventory-lab --extra dev --extra torchrl python -m mypy inventory_lab
```

For final coverage, append `--cov=inventory_lab/sim --cov=inventory_lab/config --cov=inventory_lab/graph
--cov=inventory_lab/envs --cov-branch --cov-report=json:OUTPUT` to the CPU command and set
`COVERAGE_FILE` to an external run directory. Report branch coverage separately
from independent assertion coverage. Do not add tests only to execute defensive
or unreachable code.

Slow stress, performance, multi-GPU, and live-service checks are intentionally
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
The endpoint gate exercises the supported TorchRL 0.14.1 minimum and latest 0.14 series in fresh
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

The retail scaling gate preserves 32 episodes, horizon 64, batch sizes 1/8/32,
one warmup and five CUDA-event measurements per size. It requires monotonic median
throughput and at least 1.25x throughput at batch 32 versus batch 1, recording peak
allocated memory. These are batch-scaling measurements, not before/after speedups.
GPU workloads and children must hold the shared UUID-specific lock for the entire
command. Check competing GPU processes before timing and wait for occupied or
uncoordinated resources. Record actual device, versions, source import, workload,
pass/skip counts and limitations with release evidence.

## GPU benchmark and bounded trajectory contracts

### CPU/GPU acceleration benchmark

The standalone benchmark compares the warm-cache, full public
`run_scenario_evaluation` workflow on CPU and one CUDA device. Each timed sample
loads the scenario, builds the baseline SS policy and public runtime and
evaluation models, runs the evaluation, and materializes episode, node/SKU, and
summary KPI records. CUDA is synchronized immediately before and after timing.

Run the retail comparison from the repository root:

```bash
uv run --directory inventory-lab python scripts/benchmark_cpu_gpu.py \
  --scenario constrained_economic_sku_classes --cuda-device cuda:0 \
  --batch-sizes 1 8 32 128 512 \
  --horizon 365 --cycles-per-sample 3 \
  --warmups 2 --repeats 10 \
  --cpu-threads 4 \
  --output artifacts/benchmarks/retail-cpu-gpu.json
```

For each batch size, the benchmark generates demand and stochastic lead times
once on CPU, before warmup, and replays those exact values for every CPU and
CUDA sample. Device staging, scenario loading, rollout, and public KPI
materialization are timed; the shared one-time generation cost is reported
separately. Samples are interleaved by repeat, alternating which device runs
first to reduce ordering bias.

The JSON contains raw timings, replay shapes and storage, the one-time CPU
generation cost, median throughput, per-batch CPU-median divided by CUDA-median
speedup, the exact repeat order, and basic scenario/runtime metadata. Increase
`--cycles-per-sample` until both medians are at least 0.5 seconds; shorter
comparisons are marked informational and are not headline eligible. The final
qualified GPU-over-CPU result is also printed to stderr. Use `--cpu-only` for a
local smoke run without CUDA.

Do not substitute `MonteCarloResult.wall_clock_seconds` for the synchronized
external measurement because it excludes setup. Do not assert a
hardware-specific speedup in CI.

The maintained GPU benchmark CLI and its measurement boundaries are documented
in [GPU simulator performance](../../docs/development/performance.md).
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


## Comparable accelerator measurement contracts

These test-only harnesses print one key-sorted JSON object per test to stdout;
no benchmark files are written. Their purpose is to establish reproducible
measurement commands for a future CUDA change. They make no speedup claim and
impose no new synchronization or throughput threshold on current production.
The existing batched KPI transfer implementation is measured as it stands.

```bash
uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py::test_accelerator_benchmark_payload_is_stable_without_cuda -q -s -p no:cacheprovider
uv run --directory inventory-lab python -m pytest tests/performance/test_rollout.py::test_external_provider_baseline_ss_has_bounded_cuda_validation tests/performance/test_retail_structure.py::TestRetailExternalProviderMonteCarloScaling::test_baseline_ss_external_provider_batch_scaling tests/performance/test_retail_structure.py::TestRetailMonteCarloMaterialization::test_group_materialization_scaling -q -s -p no:cacheprovider
```

Use the same UUID-specific GPU lock, idle device, pinned runtime, source snapshot,
CPU thread counts, command, and case ordering for matched measurements. The JSON
records hardware UUID, driver, Python/PyTorch/CUDA versions, thread topology,
scenario digest and dimensions, seeds, units, warmup and trial counts. Capture
source commit and dirty diff alongside the JSON. A future CUDA plan ledger must
store the **exact key-sorted JSON stdout, command, exit code, and concise
interpretation**. Collection, a CUDA skip, or an unpersisted terminal result is
not CUDA evidence. CUDA-marked tests skip honestly when CUDA is unavailable;
the unmarked schema test constructs and serializes a CPU payload without calling
CUDA discovery or property APIs.

External-provider timing uses the internal retail test fixture, baseline SS, 32 episodes, horizon 64,
batches 1/8/32 and seed labels 0..31. The provider returns configured moments and
costs through the ordinary external validation boundary. Materialization timing
uses configured baseline SS, 32/512 episodes, horizon 64, batch 32, seed labels
0..episodes-1, and node/SKU records off/on. Both disable trajectories and retained
rollouts. Each case has one warmup and five synchronized full-evaluation wall-time
trials. Scenario and policy construction are outside timing; evaluation setup,
rollout, transfers, metadata and summaries are inside. Raw trials include CPU
process seconds, CPU/wall ratio (one fully occupied core is 1.0), throughput and
absolute peak CUDA allocated bytes. External scaling also reports median
throughput and its ratio to batch 1; this is not a before/after speedup.

All profiler work is untimed and starts after that harness's timing cases.
The external profiler captures one warmed resolver-plus-policy decision at the
scenario initial inventory and clock zero, separately for each batch size. Its
counts are per decision, not estimated full-evaluation totals. Despite its
historical `has_bounded_cuda_validation` name, the test records current counts;
a future optimization must define and enforce its own justified bound.
The materialization profiler wraps existing functions only during the separate
profiling run. It opens one range per real rollout group from KPI transfer through
scalar row conversion and optional node/SKU construction, closing before the next
rollout. It reports each group and aggregate boundary CPU self-time, CUDA activity
time and counts. Rollout, evaluation metadata, summary and profiler shutdown are
excluded from boundary attribution. CPU parent ancestry and linked CUDA
correlation IDs select events. D2H/transfer counts use device activity events;
synchronization, scalar extraction and nonzero counts use named runtime/ATen
events. Categories can overlap and must not be added as distinct transfers.

Host RSS uses `getrusage` converted to bytes: it is a **cumulative process
high-water mark**, including earlier tests/cases and warmups, not an isolated
case peak or memory delta. CUDA allocation peaks reset before each trial and
include resident scenario/policy allocations. Neither metric includes profiler
memory as part of the same trial, although earlier tests may affect allocator or
process history. Keep test ordering identical when comparing. Profiler runs
measure attribution and counts, never throughput; their observer cost is excluded
from timing trials. Replay is fixed-topology only: changing batch size changes
the named random streams even with identical seed labels.
