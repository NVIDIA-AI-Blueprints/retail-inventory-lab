# GPU simulator performance

Run from the repository root on an otherwise idle CUDA device, holding the
host's shared GPU lock when coordinating with other jobs:

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite execution --repeats 5 --output-dir /tmp/inventory-execution
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite pipeline --repeats 5 --output-dir /tmp/inventory-pipeline
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/benchmark_gpu_simulator.py --suite trajectories --repeats 5 --output-dir /tmp/inventory-trajectories
```

Each suite writes `results.json` and separate warmed baseline/TS1 Chrome traces.
Results include resolved lead-time configuration, GPU UUID, runtime, source HEAD,
construction time, first-call time, at least five warmed samples, median wall and
CUDA-event times, throughput, full relative spread `(max-min)/median`, and peak
allocated/reserved CUDA memory. The source HEAD does not identify uncommitted
edits; pair results with the implementation run's frozen diff fingerprint.
Allocator caches are cleared between workloads, not between repetitions; the
allocated and reserved amounts before each sample make retained storage explicit.
OOM rows are reported as unavailable, never successful measurements.

Execution covers baseline and TS1, fixed and stochastic lead times, and horizons
8/64. Fixed horizon-8 scaling compares batches 1/8/32 at 32 total episodes and
128/512 at 512 total episodes. Horizon-64 and stochastic comparisons use batch
32 and 32 episodes. Do not claim speedups between the two episode-count groups.
These are benchmark fixture variants of scenario-owned lead-time parameters:
fixed mode sets standard deviations to zero; stochastic mode sets them to one,
including overrides. The original support is preserved. TS1's bundled lead-time
process itself is stochastic.

Three execution modes answer different questions:

- `simulator_only` runs production transitions, demand/lead-time sampling and
  costs with constant unit requests. It excludes policy/observations/KPI export.
- `complete` runs configured input resolution, dynamic `(s, S)`, transition,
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

Pipeline baselines cover TS1 batches 32/128/512 and depths 1/8/32, including the
complete cycle and public rollout. Trajectory baselines compare enabled/disabled
recording at batch 32, horizons 8/64 and episode counts 32/128. They currently
measure total allocator peaks, not isolated trajectory allocations; subsequent
memory work extends these comparisons. GPU result retention, CPU result memory,
and CUDA allocator reservation are different quantities.

## Phase 2 measurements and compiler decision

The September 11, 2026 experiment used NVIDIA GB300
`GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d`, Python 3.11.16,
PyTorch 2.13.0+cu130 and CUDA 13.0, following synchronization repairs at
`16b08b00a8fe61dcc7eff180eb592b4f147cef9f`.
Representative warmed TS1 profiling (batch 32, two eight-step cycles) attributed
52.3 ms CPU / 4.86 ms kernels to transitions, 27.8 ms / 2.26 ms to policy, and
7.0 ms / 0.52 ms to observations. These instrumented durations establish
attribution, not production throughput; CPU dispatch and launch gaps dominate
this small workload.

A runtime-local `torch.compile(fullgraph=True)` observation prototype was tested
with five warmed complete-cycle samples for both scenarios. It preserved matched
state tensors and observations, but failed the retention threshold (median
improvement greater than both 5% and observed spread). Detailed measurements are
recorded in the implementation report. Eager execution remains the supported mode;
this change introduces no compilation option or production semantic changes.

| Candidate / scenario | Eager median ms | Compiled median ms | Eager / compiled spread | Cold compilation seconds |
| --- | ---: | ---: | ---: | ---: |
| Observation / baseline | 23.005 | 22.991 | 1.67% / 1.44% | 4.40 |
| Observation / TS1 | 23.441 | 24.143 | 3.39% / 1.58% | 3.76 |
| Rationing / baseline | 24.285 | 17.868 | 18.20% / 2.70% | 7.45 |
| Rationing / TS1 | 20.260 | 18.509 | 2.90% / 2.21% | 2.79 |

All rows used batch 32 and eight-step complete cycles with identical reset state
and seed within each before/after pair. Rationing compilation, evaluated as a
runtime-local replacement inside the production transition, passed full state
parity and improved warmed complete-cycle medians by 26.4% / 8.6%. This is a
promising measured candidate, not a shipped speedup. Its cold cost requires
roughly 1,160 / 1,580 repeated cycles to amortize at these medians; the maintained
short evaluation matrix does not amortize it. Baseline eager variability was
large and must be remeasured before generalizing the gain. No unconditional
compilation is installed: graph/shape guard diversity and broader mutation
contracts need qualification before choosing a future execution API. There is
no public compiler option in this plan. Prototype allocator peaks include
retained parity snapshots and compiler caches, so they do not isolate compiler
memory overhead. Maintained eager benchmark memory figures remain separate.
