# TS1 `(s, S)` GPU Acceleration Benchmark Plan

## Current Phase

**Current Phase: Complete through Phase 9 - Cross-Directory CPU/GPU Results Review [x]**

The accepted Phase 6/7 benchmark remains complete, and Phase 8 recorded the
recommended fixed GPU `num_envs` follow-up in `GPU_UPDATED_RESULTS/`. Phase 9
compares CPU evidence from `UPDATED_RESULTS/` against GPU evidence from
`GPU_UPDATED_RESULTS/` using the same analysis shape as Phase 7.

Status convention:

- `[ ]` Not started
- `[~]` In progress
- `[x]` Complete

When completing a phase:

1. Mark the phase `[x]`.
2. Add a short completion note with validation or review evidence.
3. Move **Current Phase** to the next incomplete phase.
4. Record known gaps before proceeding.

## Objective

Measure compute time for the TS1 network running the configured `(s, S)` policy
at representative SKU counts `50`, `250`, and `500` while episode count scales
across `1,000`, `5,000`, and `10,000` episodes. The benchmark will compare a CPU
baseline against one concurrent 8-GPU rollout run and report GPU speedup by SKU
count and episode count.

The benchmark workload grid is every `(SKU count, episode count, execution_mode)`
tuple for SKU counts `50`, `250`, and `500`, episode counts `1,000`, `5,000`,
`10,000`, and execution modes:

- `cpu_single_process`: CPU rollout with `num_envs=128`
- `gpu_8x_concurrent`: one distributed rollout across all 8 visible CUDA GPUs
  with global `num_envs=196608`

The GPU result is a single 8-GPU concurrent measurement. It must not be computed
by averaging separate one-GPU-at-a-time benchmark rows.

## Scope And Semantics

This benchmark should not change simulator transition, feasibility, demand,
lead-time, cost, reward, KPI, or policy semantics.

MDP impact:

- State variables: `K` changes across the sweep, which scales tensors such as
  inventory `(B, N, K)` and pipeline `(B, E, K, L_max)`.
- Decision variables: `|F|` changes with generated eligible `(edge, SKU)` pairs.
- Exogenous information: demand entries are generated from the existing TS1
  demand pattern; TS1 lead-time semantics remain unchanged.
- Transition function: unchanged and owned by the simulator.
- Objective function: unchanged TS1 cost semantics.

Benchmark-only workload impact:

- `num_episodes` changes the number of independent rollout episodes collected
  for timing; it does not change state, action, exogenous process, transition,
  cost, reward, KPI, or policy semantics.

## Current Repo Anchors

- Existing TS1 experiment: `configs/experiments/ts1_experiment.yaml`
- Existing TS1 compiled graph: `configs/networks/test_structure_1`
- Existing TS1 `(s, S)` policy: `configs/policies/ss_policy_ts1.yaml`
- Rollout timing source: `src/inventory_lab/sim/rollout.py`
- Existing TS1 validation: `tests/performance/test_ts1_structure.py`

TS1 currently has `K=40` in checked-in source configs. The benchmark uses
reproducible generated TS1-derived variants for `K=50`, `K=250`, and `K=500`.

## Benchmark Acceptance Criteria

The benchmark is accepted only when:

- CPU and concurrent 8-GPU timing rows exist for every planned
  `(SKU count, episode count)` pair, or failure rows explicitly record timeout,
  execution mode, exception, and rerun context.
- Every timing row uses one of the accepted episode counts, TS1 horizon `90`,
  trajectory storage disabled, the same seed schedule, and the same generated
  TS1-derived variant for CPU and GPU for that `(SKU count, episode count)`
  pair. CPU timing rows must use `num_envs=128`; concurrent GPU timing rows must
  use global `num_envs=196608` across world size `8`.
- The concurrent GPU run launches all 8 visible CUDA devices in one distributed
  execution and records one aggregate timing row per workload. Per-rank metadata
  may be persisted, but speedup uses the aggregate 8-GPU wall time, not an
  average of per-GPU or serial one-GPU runs.
- CUDA timings synchronize each rank immediately before and after measured
  rollout work, then aggregate wall-clock evidence across ranks.
- Summary rows report CPU median seconds, GPU median seconds, and
  `gpu_speedup = cpu_median_seconds / gpu_median_seconds` for each
  `(SKU count, episode count)` pair with enough raw rows to reproduce the
  medians.
- Generated TS1-derived configs preserve topology, lead-time semantics, demand
  semantics, cost semantics, `(s, S)` action semantics, and simulator transition
  semantics.
- Hardware metadata, git SHA, command line, generated config paths, seeds,
  episode counts, repeat counts, failures, and output hashes are persisted
  outside chat history.

## Phase 1 Design Contract

### SKU Sweep And Template Mapping

The active Phase 6 benchmark SKU counts are exactly:

```text
50, 250, 500
```

The TS1 base SKU template is the sorted SKU registry from
`configs/networks/test_structure_1/compiled_edge_skus.csv`:

```text
1001, 1002, ..., 1040
```

Generated variants use contiguous integer SKU IDs starting at `1001`:

```text
generated_sku_id(position) = 1001 + position
position = 0, 1, ..., K - 1
```

Each generated SKU maps back to a TS1 template SKU by position modulo the
40-SKU base template:

```text
template_sku_id(generated_sku_id) =
  1001 + ((generated_sku_id - 1001) % 40)
```

This preserves the original SKU IDs for positions `0..39`; new IDs such as
`1041` repeat the semantics of `1001`, `1042` repeats `1002`, and so on. The
mapping is deterministic, does not depend on wall-clock time, and must be
recorded in each generated variant manifest.

Expected action count for a generated variant:

```text
F(K) = floor(K / 40) * 375 + prefix_action_count(K % 40)
```

where `prefix_action_count(r)` is the number of TS1 base
`compiled_edge_skus.csv` rows whose SKU is among the first `r` base template
SKUs. Examples: `F(50)=625`; `F(500)=4785`.

### Episode Count Sweep

The benchmark episode counts are exactly:

```text
1000, 5000, 10000
```

Episode count is a benchmark workload dimension, not a generated-config
dimension. Each generated `K` variant is reused across all three episode counts.
The benchmark runner must execute the active cross product:

```text
3 SKU counts * 3 episode counts * 2 execution modes
```

Warmups and timed repeats are performed independently for every
`(sku_count, num_episodes, execution_mode)` tuple.

### Parallel Environment Counts And GPU Execution Mode

The active benchmark comparison is a defensible CPU baseline versus one
concurrent 8-GPU rollout run.

CPU baseline:

```text
execution_mode = cpu_single_process
num_envs = 128
world_size = 1
```

GPU benchmark:

```text
execution_mode = gpu_8x_concurrent
global_num_envs = 196608
world_size = 8
per_rank_num_envs = 24576
```

`global_num_envs=196608` is treated as the total batch across all 8 GPUs. The
benchmark launcher must shard this evenly across ranks, so each rank/GPU advances
`24576` environments. If a later benchmark wants `196608` environments per GPU,
that is a different workload with `global_num_envs=1572864` and must be recorded
as a separate plan amendment.

The GPU result is not a mean of `cuda:0` through `cuda:7` serial timings. It is
one distributed run where all ranks execute at the same time and rank-level
results are aggregated into one row for the workload.

### Generated Config Rules

For each `K`, the generator writes a self-contained TS1-derived variant. It
must not modify checked-in TS1 source configs.

Variant identity:

- `variant_id`: `ts1_ss_sku_sweep_k{K:03d}`
- `compiled_graph_id`: `ts1_sku_sweep_k{K:03d}`
- `graph_name`: `test_structure_1_k{K:03d}`

Network CSV generation:

- Copy `compiled_nodes.csv`, `compiled_edges.csv`,
  `compiled_capacity_constraints.csv`, and
  `compiled_capacity_constraint_members.csv` from TS1, replacing only
  `compiled_graph_id` with the variant value.
- Write `compiled_graphs.csv` as one deterministic row derived from the TS1 row,
  replacing `compiled_graph_id` and `graph_name` only. Keep the base
  `compile_ts`, horizon, scenario ID, and compiler version so regenerated CSV
  bytes do not depend on run time.
- Generate `compiled_edge_skus.csv` by repeating TS1 eligibility by template SKU.
  For each generated SKU and each base row whose `sku_id` equals its template
  SKU, emit the same `edge_id`, `flow_status`, `lead_time_days`,
  `cost_per_unit`, and `min_ship_qty` values with the variant
  `compiled_graph_id` and generated `sku_id`.
- Sort generated edge-SKU rows by numeric `edge_id` order and then `sku_id`.

Demand config generation:

- Start from `configs/demand/normal_iid_ts1.yaml`.
- Preserve `family`, sampling/projection settings, and seed strategy.
- For each retailer node and generated SKU, copy the base demand parameters
  only when the template SKU exists in that retailer's base `per_sku` map.
- Omit generated SKUs with no template demand entry for that retailer; do not
  invent fallback demand in the benchmark generator.

Policy config generation:

- Start from `configs/policies/ss_policy_ts1.yaml`.
- Preserve `(s, S)` family, inventory-position definition, action space,
  `primary_inbound` edge selection, and nonnegative/clipping settings.
- For each non-supplier policy node and generated SKU, copy the template SKU's
  base `(s, S)` values only when that template SKU exists in the node's base
  `per_sku` map.
- Omit generated SKUs with no template `(s, S)` entry for that node; do not
  create scalar fallback thresholds.

Experiment config generation:

- Write one experiment YAML per `K`.
- Point `network`, `demand`, and `policy` to the generated variant artifacts.
- Reuse existing TS1 lead-time, cost, simulator, training, evaluation, and
  tracking config paths unless a later phase explicitly documents a benchmark
  override.

Cost and lead-time semantics:

- Reuse `configs/costs/ts1_costs.yaml`; it is node-level with
  `sku_broadcast: uniform`.
- Reuse `configs/lead_times/stochastic_ts1.yaml`; it is edge-level with
  `sku_broadcast: uniform`.
- Do not generate per-SKU cost or lead-time overrides unless the TS1 source row
  already contains edge-SKU override values, in which case copy those values
  exactly into `compiled_edge_skus.csv`.

### Artifact Layout

Generated configs and benchmark results are runtime artifacts, not committed
fixtures. Focused tests should generate variants in temporary directories.

Default benchmark run directory:

```text
artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/
```

`<run_id>` is a UTC timestamp such as `20260513T153000Z` plus an optional short
suffix when needed to avoid collisions.

Required layout:

```text
<run_dir>/
  manifest.json
  generated/
    k_050/
      network/compiled_graphs.csv
      network/compiled_nodes.csv
      network/compiled_edges.csv
      network/compiled_edge_skus.csv
      network/compiled_capacity_constraints.csv
      network/compiled_capacity_constraint_members.csv
      demand/normal_iid_ts1_k050.yaml
      policies/ss_policy_ts1_k050.yaml
      experiments/ts1_experiment_k050.yaml
      sku_template_map.csv
      file_hashes.json
    ...
  results/
    timing_rows.jsonl
    rank_timing_rows.jsonl
    summary.csv
    summary.json
  logs/
    benchmark.log
```

`file_hashes.json` must include SHA-256 hashes for every generated file. The
top-level `manifest.json` must include the command line, git SHA, dirty-worktree
flag, base input file hashes, generated variant paths, generator settings,
benchmark settings, episode counts, CPU `num_envs`, GPU `global_num_envs`,
GPU `world_size`, GPU `per_rank_num_envs`, software versions, hardware metadata,
and result file hashes when results exist.

### CLI Contract

Config generation command:

```bash
uv run python scripts/generate_ts1_sku_sweep.py \
  --output-dir artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/generated \
  --sku-counts 50 250 500
```

Benchmark command:

```bash
uv run python scripts/benchmark_ts1_ss_sku_sweep.py \
  --generated-dir artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/generated \
  --output-dir artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/results \
  --execution-mode cpu_single_process \
  --sku-counts 50 250 500 \
  --episode-counts 1000 5000 10000 \
  --episode-horizon 90 \
  --num-envs 128 \
  --warmups 1 \
  --repeats 3

uv run torchrun --standalone --nproc_per_node=8 \
  scripts/benchmark_ts1_ss_sku_sweep.py \
  --generated-dir artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/generated \
  --output-dir artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/results \
  --execution-mode gpu_8x_concurrent \
  --sku-counts 50 250 500 \
  --episode-counts 1000 5000 10000 \
  --episode-horizon 90 \
  --global-num-envs 196608 \
  --warmups 1 \
  --repeats 3 \
  --skip-existing
```

The benchmark runner may expose extra options for `--num-envs`,
`--global-num-envs`, `--world-size`, `--cpu-timeout-seconds`,
`--cuda-timeout-seconds`, `--seed-start`, `--fail-fast`, `--skip-existing`, and
`--finalize-only`. Defaults must preserve the accepted benchmark workload grid
and concurrent 8-GPU policy for the active run.

### Timeout And Failure Records

The runner records failures as data and continues by default.

Default per timed repeat timeout:

- CPU: `7200` seconds
- CUDA: `1800` seconds

Timeouts are per `(sku_count, num_episodes, execution_mode, repeat)` timed
rollout.
Warmup failures or setup failures are recorded with `phase="warmup"` or
`phase="setup"` and cause remaining timed repeats for that
`(sku_count, num_episodes, execution_mode)` pair to be skipped with
`status="skipped_after_failure"`, unless `--fail-fast` is set.

Failure rows must include:

- `status`: `timeout`, `error`, `setup_error`, or `skipped_after_failure`
- `error_type`
- `error_message`
- `timeout_seconds`
- `sku_count`
- `num_episodes`
- `execution_mode`
- `device`
- `repeat`
- paths to the generated variant artifacts
- enough seed and command context to rerun the failed unit

### Timing Row Schema

`results/timing_rows.jsonl` contains one JSON object per aggregate setup,
warmup, timed repeat, timeout, error, or skip record. For concurrent GPU runs,
each timed row is one aggregate 8-GPU row. `results/rank_timing_rows.jsonl`
contains optional per-rank details for debugging and memory inspection; those
rows are not used as independent speedup observations.

Required fields:

- `schema_version`
- `run_id`
- `variant_id`
- `sku_count`
- `num_nodes`
- `num_edges`
- `num_skus`
- `num_actions`
- `device`
- `device_type`
- `execution_mode`
- `world_size`
- `rank`
- `local_rank`
- `phase`
- `repeat`
- `status`
- `num_episodes`
- `episode_horizon`
- `num_envs`
- `global_num_envs`
- `per_rank_num_envs`
- `seed_start`
- `seed_count`
- `wall_clock_seconds`
- `episodes_per_second`
- `sim_steps_per_second`
- `gpu_peak_memory_bytes`
- `timeout_seconds`
- `started_at_utc`
- `finished_at_utc`
- `experiment_config`
- `network_dir`
- `demand_config`
- `policy_config`
- `error_type`
- `error_message`

Successful CPU rows set `gpu_peak_memory_bytes` to `null`. Failed rows set
timing rates to `null`.

### Summary Schema

`results/summary.csv` and `results/summary.json` are derived from successful
aggregate timed rows only. Summary rows are keyed by `(sku_count, num_episodes)`.

Required summary fields:

- `sku_count`
- `num_episodes`
- `execution_mode`
- `num_actions`
- `cpu_successful_repeats`
- `gpu_successful_repeats`
- `cpu_num_envs`
- `gpu_global_num_envs`
- `gpu_world_size`
- `gpu_per_rank_num_envs`
- `cpu_median_seconds`
- `gpu_median_seconds`
- `gpu_speedup`
- `cpu_median_episodes_per_second`
- `gpu_median_episodes_per_second`
- `gpu_peak_memory_bytes_max`
- `failure_count`
- `status`

`gpu_speedup` is `null` unless both CPU and the concurrent 8-GPU execution mode
have at least one successful aggregate timed row for the `(sku_count,
num_episodes)` pair.

### Completed Phase Amendment Review

The episode-count sweep amended the workload scope from fixed `10,000` episodes
to `1,000`, `5,000`, and `10,000` episodes. The new GPU requirement replaces
serial one-GPU-at-a-time rows with one concurrent 8-GPU rollout measurement per
workload.

Review of completed phases:

- Phase 0 is amended but does not need to be redone. The objective, scope,
  acceptance criteria, and MDP framing now include concurrent 8-GPU rollout.
- Phase 1 is amended but does not need to be redone. This document now updates
  the design contract, CLI contract, timing row schema, and summary schema.
- Phase 2 does not need to be redone. The completed SKU sweep config generator
  is independent of CPU/GPU launch topology; generated graph, demand, policy,
  and experiment variants are unaffected.
- Phase 3 was reopened because the earlier runner benchmarked `cuda:all` as
  separate serial per-GPU runs; it did not launch one concurrent 8-GPU rollout.
- Phase 4 was reopened because the summary needed to aggregate rank-level
  concurrent execution into one GPU row per workload, not one row per CUDA
  device.
- Phase 5 was reopened for distributed runner validation.
- Phase 6 was rerun because the existing completed Phase 6 artifacts were
  exploratory serial/calibrated per-GPU evidence and are not accepted for the
  concurrent 8-GPU requirement.

Concurrent closeout note:

- Completed on 2026-05-14. The reopened Phase 3 through Phase 6 work was
  reworked, validated, and rerun as one concurrent 8-GPU benchmark. Phase 7
  review artifacts are in `UPDATED_RESULTS/results/`.

No generated config artifacts need to be discarded. Existing timing artifacts
should be retained as exploratory evidence, but they do not satisfy the new
benchmark acceptance criteria.

## Phases

### [x] Phase 0 - Plan And Scope Alignment

Define the benchmark goal, workload, semantic boundaries, phases, and acceptance
criteria before development begins.

Planned work:

- Confirm benchmark scope: TS1-derived `(s, S)` CPU-vs-GPU rollout timing.
- Lock workload assumption: `1,000`, `5,000`, and `10,000` episodes per
  `(SKU count, execution_mode)` pair.
- Define the comparison as CPU single-process rollout versus one concurrent
  8-GPU rollout.
- Document MDP impact and simulator semantics that must remain unchanged.
- Identify repo anchors and validation paths.
- Leave development work unstarted until this plan is accepted.

Completion criteria:

- `benchmark-plan.md` includes phased work, current phase, status markers, and
  benchmark acceptance criteria.
- The user accepts the plan or requests specific changes.

Completion note:

- Completed on 2026-05-13 after review against the current TS1 repo anchors.
  The benchmark remains scoped to TS1-derived `(s, S)` CPU-vs-GPU rollout
  timing with episode counts `1,000`, `5,000`, and `10,000` per
  `(SKU count, execution_mode)` pair, CPU `num_envs=128`, concurrent 8-GPU
  global `num_envs=196608`, no simulator semantic changes, and explicit
  acceptance criteria for timing rows, summaries, generated config semantics,
  hardware metadata, and failure records.

Amendment review:

- Reviewed on 2026-05-13 after changing the GPU benchmark from serial per-GPU
  rows to one concurrent 8-GPU rollout. Phase 0 remains complete because the
  workload scope and acceptance criteria have been amended.

Review evidence:

- `configs/experiments/ts1_experiment.yaml` points to
  `configs/networks/test_structure_1`, `configs/demand/normal_iid_ts1.yaml`,
  `configs/lead_times/stochastic_ts1.yaml`, `configs/costs/ts1_costs.yaml`,
  `configs/policies/ss_policy_ts1.yaml`, and
  `configs/simulator/gpu_batched_ts1.yaml`.
- `tests/performance/test_ts1_structure.py` currently asserts TS1 dimensions
  `N=18`, `E=25`, `K=40`, `|F|=375`, provides CPU smoke coverage, and includes
  selectable CUDA smoke and large-scale performance paths.
- `src/inventory_lab/sim/rollout.py` is the existing rollout timing boundary;
  rollout hot-path logic stays simulator-owned and GPU-native.

Known gaps:

- The previous serial per-GPU timing remains exploratory only under the
  concurrent 8-GPU requirement.
- Publishable artifacts should use the timestamped `artifacts/benchmarks/`
  layout before external reporting.

### [x] Phase 1 - Benchmark Design Contract

Turn the plan into an implementation contract for generated configs, timing
rows, artifact layout, and CLI behavior.

Planned work:

- Define the generated SKU ID scheme for `K=50`, `K=250`, and `K=500`.
- Define how TS1's 40-SKU eligibility, demand, and `(s, S)` templates repeat
  across larger SKU counts.
- Define the episode-count workload sweep and how it keys timing and summary
  rows.
- Define CPU single-process and concurrent 8-GPU execution modes and how their
  timing evidence is recorded.
- Specify output locations for generated configs and benchmark results.
- Specify timeout and failure-record behavior for slow CPU runs.
- Decide whether generated config artifacts are temporary benchmark outputs or
  committed fixtures.

Completion criteria:

- Config generation rules are unambiguous and reproducible.
- Result schema is documented before code is written.
- No simulator semantic changes are required.

Completion note:

- Completed on 2026-05-13. Defined deterministic SKU IDs, template repetition,
  edge-SKU generation, demand and `(s, S)` config generation, the
  `1,000`/`5,000`/`10,000` episode-count sweep, execution modes, artifact
  layout, CLI behavior, timeout/failure rows, timing rows, and summary schemas.
  Generated configs are runtime artifacts under `artifacts/`, not committed
  fixtures.

Amendment review:

- Reviewed on 2026-05-13 after changing the GPU benchmark from serial per-GPU
  rows to one concurrent 8-GPU rollout. Phase 1 remains complete because the
  design contract has been amended before distributed runner rework resumes.

Review evidence:

- TS1 base edge-SKU table has `40` unique SKUs and `375` eligible `(edge, SKU)`
  pairs; generated `F(K)` is defined from this table rather than hard-coded in
  simulator logic.
- TS1 demand and policy configs already use per-SKU maps, so larger variants can
  repeat template entries without adding scalar fallback semantics.
- TS1 cost and stochastic lead-time configs are uniform across SKUs, so variants
  can reuse them without changing cost or lead-time semantics.

Known gaps:

- The previous serial per-GPU timing remains exploratory only under the
  concurrent 8-GPU requirement.
- Timeout defaults were exercised in the accepted run without recorded timeout
  rows, but broader timeout tuning remains workload-specific.

### [x] Phase 2 - SKU Sweep Config Generator

Implement deterministic generation of TS1-derived benchmark inputs.

Planned work:

- Add a generator such as `scripts/generate_ts1_sku_sweep.py`.
- Preserve TS1 topology, node roles, edge metadata, lane priorities, capacities,
  lead-time config, and cost config.
- Generate `compiled_edge_skus.csv` for each SKU count by repeating TS1's
  existing eligibility pattern.
- Generate matching demand and `(s, S)` policy configs only for serviceable SKUs.
- Generate experiment YAMLs pointing at each variant.

Completion criteria:

- Variants compile for `K=50` and `K=500`.
- `validate_experiment_consistency` passes for generated variants.
- Generated artifacts can be reproduced deterministically.

Completion note:

- Completed on 2026-05-13. Added
  `scripts/generate_ts1_sku_sweep.py`, which writes deterministic
  TS1-derived SKU sweep variants, repeats edge-SKU eligibility by the Phase 1
  template rule, emits generated demand and `(s, S)` policy configs, writes
  generated experiment YAMLs, records SKU template maps, and hashes generated
  files.

Validation commands:

- `uv run python scripts/generate_ts1_sku_sweep.py --output-dir /tmp/ts1_sku_sweep.ZmD0Wk/generated --sku-counts 50 500`
- Loaded generated `K=50` and `K=500` experiment YAMLs with
  `load_experiment(..., base_dir=repo_root)`, compiled both graphs on CPU, and
  ran `validate_experiment_consistency`; both returned `[]`.
- Verified generated dimensions: `K=50` produced `N=18`, `E=25`, `K=50`,
  `|F|=625`; `K=500` produced `N=18`, `E=25`, `K=500`, `|F|=4785`.
- Re-ran the generator with `--force` against the same temporary output and
  confirmed the `K=500` `file_hashes.json` SHA-256 was unchanged.
- `uv run python -m ruff check scripts/generate_ts1_sku_sweep.py`

Known gaps:

- Generated artifacts are runtime outputs and were validated in `/tmp`, not
  committed fixtures.

Amendment review:

- Reviewed on 2026-05-13 after changing the GPU benchmark from serial per-GPU
  rows to one concurrent 8-GPU rollout. Phase 2 remains complete because config
  generation is independent of runtime launch topology. No generated graph,
  demand, policy, or experiment rule needs to be redone.

### [x] Phase 3 - Concurrent 8-GPU Benchmark Runner Rework

Rework the benchmark runner so GPU measurements execute one distributed rollout
across all 8 GPUs at the same time.

Planned work:

- Rework `scripts/benchmark_ts1_ss_sku_sweep.py`.
- For each generated experiment, build `SSPolicy`, `DemandSampler`,
  `LeadTimeModule`, `CostModule`, and call `run_rollout`.
- Run the full cross product of `K=50`, `K=250`, `K=500`, episode counts
  `1000`, `5000`, `10000`, and execution modes `cpu_single_process` and
  `gpu_8x_concurrent`.
- Use TS1 horizon `90`, no trajectory storage, and the same seed schedule
  across execution modes for each `(K, num_episodes)` pair.
- Use CPU `num_envs=128`.
- Use concurrent GPU `global_num_envs=196608`, `world_size=8`, and
  `per_rank_num_envs=24576`.
- Use one warmup and at least three timed repeats per
  `(K, num_episodes, execution_mode)` pair.
- Launch GPU work with `torchrun --standalone --nproc_per_node=8`.
- Synchronize CUDA immediately before and after each timed rollout on every
  rank, then aggregate rank evidence into one workload row.

Completion criteria:

- The runner records valid aggregate timing rows for CPU and concurrent 8-GPU
  execution when hardware is visible.
- The runner records rank-level detail rows for concurrent GPU execution without
  treating them as separate speedup observations.
- CUDA timing uses explicit synchronization.
- Failures and timeouts are recorded as data, not hidden.

Prior completion note:

- Completed on 2026-05-13. Added
  `scripts/benchmark_ts1_ss_sku_sweep.py`, a parent/worker benchmark runner
  that consumes generated variants, supports manual `--num-envs` overrides,
  calibrates `num_envs`, records selection rows, runs warmup and timed rollout
  rows over the `(K, num_episodes, device)` grid, synchronizes CUDA before and
  after timed rollout work, and records setup errors, rollout errors, timeouts,
  and skipped-after-failure rows as JSONL data.

Prior validation commands:

- `uv run python scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir /tmp/ts1_sku_sweep.ZmD0Wk/generated --output-dir /tmp/ts1_sku_sweep.ZmD0Wk/results_smoke --devices cpu --sku-counts 50 --episode-counts 2 --episode-horizon 2 --warmups 1 --repeats 1 --num-envs 2 --force`
- Verified the smoke output contained `calibration_selection`, `warmup`, and
  `timed` success rows with `num_actions=625` and `num_episodes=2` for rollout
  rows.
- `uv run python scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir /tmp/ts1_sku_sweep.ZmD0Wk/generated --output-dir /tmp/ts1_sku_sweep.ZmD0Wk/results_calibration_smoke --devices cpu --sku-counts 50 --episode-counts 2 --episode-horizon 2 --warmups 0 --repeats 1 --calibration-episodes 2 --calibration-repeats 1 --cpu-calibration-num-envs 1 2 --force`
- Verified the calibration smoke output contained two `calibration` success
  rows, one `calibration_selection` success row, and one `timed` success row
  using the selected `num_envs`.
- `uv run python scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir /tmp/ts1_sku_sweep.ZmD0Wk/generated --output-dir /tmp/ts1_sku_sweep.ZmD0Wk/results_timeout_smoke --devices cpu --sku-counts 50 --episode-counts 2 --episode-horizon 2 --warmups 1 --repeats 1 --num-envs 2 --cpu-timeout-seconds 0.001 --force`
- Verified the timeout smoke output contained a `timeout` warmup row and a
  `skipped_after_failure` timed row with generated artifact paths populated.
- `uv run python -m ruff check scripts/generate_ts1_sku_sweep.py scripts/benchmark_ts1_ss_sku_sweep.py`

Amendment review:

- Reopened on 2026-05-13 after changing the GPU requirement to one concurrent
  8-GPU rollout. Existing runner work remains useful, but serial per-GPU
  execution is no longer sufficient.

Concurrent completion note:

- Completed on 2026-05-14. Reworked
  `scripts/benchmark_ts1_ss_sku_sweep.py` for `gpu_8x_concurrent`, launched by
  `torchrun`, with aggregate `cuda:all` timing rows and per-rank detail rows.
  CPU runs use `num_envs=128`; concurrent GPU runs use
  `global_num_envs=196608`, `world_size=8`, and `per_rank_num_envs=24576`.
  CUDA ranks synchronize around measured rollout work, and failure/timeout rows
  remain data artifacts.

Concurrent validation commands:

- `uv run python -m pytest tests/performance/test_ts1_sku_sweep_benchmark.py -q`
  passed: `8 passed`.
- `uv run python -m ruff check scripts/generate_ts1_sku_sweep.py scripts/benchmark_ts1_ss_sku_sweep.py tests/performance/test_ts1_sku_sweep_benchmark.py`
  passed.

Known gaps:

- No Phase 3 blocker remains. A follow-up regression should explicitly cover
  GPU-mode `--finalize-only` and row-derived manifest settings.

### [x] Phase 4 - Concurrent Artifact And Summary Reporting

Persist benchmark evidence in machine-readable form.

Planned work:

- Write a benchmark manifest with command, git SHA, generated config paths,
  workload settings, CPU `num_envs`, GPU global/per-rank `num_envs`, world size,
  and hardware metadata.
- Write aggregate timing rows and optional rank timing rows as JSONL or CSV.
- Write a summary with CPU median, concurrent GPU median, and GPU speedup per
  `(SKU count, episode count)` pair.
- Record CUDA device name, CUDA version, visible device count, and peak GPU
  memory by rank for concurrent CUDA runs.
- Record CPU thread count and available processor metadata where practical.

Completion criteria:

- Benchmark output can be inspected without chat history.
- Summary rows include enough data to reproduce each speedup calculation.
- Failure rows include enough context to rerun or diagnose.

Prior completion note:

- Completed on 2026-05-13. Extended
  `scripts/benchmark_ts1_ss_sku_sweep.py` to finalize benchmark artifacts after
  execution: derive `summary.csv` and `summary.json` from `timing_rows.jsonl`,
  compute CPU/GPU medians and speedups by `(sku_count, num_episodes)`, include
  selected CPU/CUDA `num_envs`, preserve failure counts/statuses, write
  hardware metadata, row counts, result file paths, and result SHA-256 hashes
  into `manifest.json`, and preserve generator provenance when updating the
  top-level run manifest.

Prior validation commands:

- `uv run python scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir /tmp/ts1_sku_sweep.ZmD0Wk/generated --output-dir /tmp/ts1_sku_sweep.ZmD0Wk/results_smoke --devices cpu --sku-counts 50 --episode-counts 2 --episode-horizon 2 --warmups 1 --repeats 1 --num-envs 2 --force`
- Verified `timing_rows.jsonl`, `summary.csv`, `summary.json`, and
  `manifest.json` were written; summary recorded one successful CPU timed row
  for `(K=50, num_episodes=2)` with selected CPU `num_envs=2`; manifest recorded
  hardware metadata, row counts, selected `num_envs`, and result file hashes.
- `uv run python scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir /tmp/ts1_sku_sweep.ZmD0Wk/generated --output-dir /tmp/ts1_sku_sweep.ZmD0Wk/results --devices cpu --sku-counts 50 --episode-counts 2 --episode-horizon 2 --warmups 0 --repeats 1 --num-envs 2 --force`
- Verified the planned `<run_dir>/results` layout updated the top-level
  `<run_dir>/manifest.json`, preserved generator `variants` and
  `generator_command`, and added `benchmark_command`, result hashes, and
  selected `num_envs`.
- `uv run python scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir /tmp/ts1_sku_sweep.ZmD0Wk/generated --output-dir /tmp/ts1_sku_sweep.ZmD0Wk/results_timeout_summary --devices cpu --sku-counts 50 --episode-counts 2 --episode-horizon 2 --warmups 1 --repeats 1 --num-envs 2 --cpu-timeout-seconds 0.001 --force`
- Verified failure summary handling: failure count `2`, status `failed`,
  `warmup:timeout` and `timed:skipped_after_failure` row counts in the manifest,
  and populated generated artifact paths in failure rows.
- `uv run python -m ruff check scripts/generate_ts1_sku_sweep.py scripts/benchmark_ts1_ss_sku_sweep.py`

Amendment review:

- Reopened on 2026-05-13 after changing the GPU requirement to one concurrent
  8-GPU rollout. Existing artifact hashing and manifest logic remains useful,
  but summary semantics must change from per-device rows to aggregate 8-GPU
  rows.

Concurrent completion note:

- Completed on 2026-05-14. `UPDATED_RESULTS/results/timing_rows.jsonl` contains
  aggregate CPU and `cuda:all` timing rows, while
  `UPDATED_RESULTS/results/rank_timing_rows.jsonl` contains per-rank CUDA
  detail rows. `summary.csv` and `summary.json` report CPU medians, concurrent
  GPU medians, speedups, repeat counts, failure counts, and GPU peak memory.
  `manifest.json` records hardware metadata, commands, row counts, file hashes,
  and Phase 7 closeout artifacts.

Concurrent validation commands:

- `wc -l UPDATED_RESULTS/results/timing_rows.jsonl UPDATED_RESULTS/results/rank_timing_rows.jsonl UPDATED_RESULTS/results/summary.csv`
  reported `72` aggregate timing rows, `288` rank rows, and `10` summary CSV
  lines.

Known gaps:

- Result artifacts currently live under `UPDATED_RESULTS/` rather than the
  default timestamped `artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/` layout.

### [x] Phase 5 - Focused Distributed Validation

Add focused validation for generated variants and benchmark wiring.

Planned work:

- Add tests for generated `K=50` and `K=500` graph dimensions.
- Test generated demand and `(s, S)` configs against serviceable SKU checks.
- Run a tiny CPU rollout on a generated variant.
- Add a local multi-rank CUDA smoke path when GPU is visible, without assuming
  GPU visibility in sandboxed environments.
- Validate that rank-level rows aggregate into one GPU summary row.
- Run existing TS1 structure validation to protect the maintained TS1 scenario.

Completion criteria:

- Focused generator and benchmark tests pass.
- Existing TS1 validation still passes.
- Ruff passes for changed scripts and tests.

Prior completion note:

- Completed on 2026-05-13. Added
  `tests/performance/test_ts1_sku_sweep_benchmark.py` covering generated
  `K=50` and `K=500` dimensions and consistency, serviceable generated demand
  and `(s, S)` policy entries, tiny CPU rollout on a generated variant, runner
  summary/manifest artifacts, and a CUDA runner smoke path when CUDA is visible.

Prior validation commands:

- `uv run python -m pytest tests/performance/test_ts1_sku_sweep_benchmark.py -v`
  passed: `6 passed in 17.32s`. The CUDA smoke ran and passed on this
  GPU-visible machine.
- `uv run python -m pytest tests/performance/test_ts1_structure.py -m "smoke and not slow" -v`
  passed: `59 passed, 1 deselected in 5.55s`, covering existing TS1 smoke on
  CPU and visible CUDA without running the slow large-scale stress test.
- `uv run python -m ruff check src/ tests/ scripts/` passed.

Amendment review:

- Reopened on 2026-05-13 after changing the GPU requirement to one concurrent
  8-GPU rollout. Existing generator and CPU smoke coverage remains useful, but
  distributed GPU validation must be added.

Concurrent completion note:

- Completed on 2026-05-14. Focused benchmark tests validate generated variants,
  summary rollup for concurrent GPU rows, runner artifact writing, and a
  visible-GPU distributed smoke path. Existing TS1 smoke validation still
  passes.

Concurrent validation commands:

- `uv run python -m pytest tests/performance/test_ts1_sku_sweep_benchmark.py -q`
  passed: `8 passed`.
- `uv run python -m pytest tests/performance/test_ts1_structure.py -m "smoke and not slow" -q`
  passed: `59 passed, 1 deselected`.
- `uv run python -m ruff check scripts/generate_ts1_sku_sweep.py scripts/benchmark_ts1_ss_sku_sweep.py tests/performance/test_ts1_sku_sweep_benchmark.py`
  passed.

Known gaps:

- Large-scale TS1 stress validation was not rerun in this phase; the selected
  TS1 validation intentionally excluded `slow` tests.

### [x] Phase 6 - Full Concurrent 8-GPU Benchmark Execution

Run the accepted benchmark on hardware with real GPU visibility.

Planned work:

- Verify GPU visibility before timing.
- Run CPU timing with `num_envs=128`.
- Run GPU timing as one concurrent `torchrun --standalone --nproc_per_node=8`
  rollout with global `num_envs=196608`.
- Run the benchmark over `K=50`, `K=250`, `K=500`, episode counts
  `1,000`, `5,000`, `10,000`, and execution modes `cpu_single_process` and
  `gpu_8x_concurrent`.
- Review artifact completeness after the run.
- Inspect outliers, failed rows, and memory usage before claiming speedup.

Completion criteria:

- CPU and GPU timing data exists for every planned `(SKU count, episode count)`
  pair, or failures are explicitly recorded.
- Summary includes GPU speedup by SKU count and episode count.
- Summary identifies CPU `num_envs=128`, GPU global `num_envs=196608`, world
  size `8`, and per-rank `num_envs=24576`.
- Hardware metadata and generated config references are persisted.

Prior completion note:

- Prior serial/calibrated per-GPU run completed on 2026-05-13 in
  `artifacts/benchmarks/ts1_ss_sku_sweep/20260513T213349Z`. That run is now
  exploratory evidence only because it executed `cuda:0` through `cuda:7`
  one at a time rather than one distributed 8-GPU rollout.

Prior serial validation commands:

- `nvidia-smi -L` showed eight `NVIDIA A100-SXM4-80GB` GPUs.
- `uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"`
  returned `True` and `8`.
- `uv run python scripts/generate_ts1_sku_sweep.py --output-dir artifacts/benchmarks/ts1_ss_sku_sweep/20260513T213349Z/generated --sku-counts 50 250 500`
- `uv run python scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir artifacts/benchmarks/ts1_ss_sku_sweep/20260513T213349Z/generated --output-dir artifacts/benchmarks/ts1_ss_sku_sweep/20260513T213349Z/results --devices cpu cuda:all --sku-counts 50 250 500 --episode-counts 1000 5000 10000 --episode-horizon 90 --cpu-calibration-num-envs 32 64 128 256 512 1024 2048 --warmups 1 --repeats 3 --force`
- `uv run python scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir artifacts/benchmarks/ts1_ss_sku_sweep/20260513T213349Z/generated --output-dir artifacts/benchmarks/ts1_ss_sku_sweep/20260513T213349Z/results --devices cpu cuda:all --sku-counts 50 250 500 --episode-counts 1000 5000 10000 --episode-horizon 90 --finalize-only`
- Artifact completeness check: `516` timing rows, `192` calibration rows,
  `72` summary rows, `72` complete summary statuses, `27` selected-`num_envs`
  keys, devices `cpu cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 cuda:6 cuda:7`,
  SKU counts `[50, 250, 500]`, episode counts `[1000, 5000, 10000]`, and `0`
  failure rows.

Concurrent completion note:

- Completed on 2026-05-14 in `UPDATED_RESULTS/`. Real GPU visibility was
  confirmed with eight `NVIDIA A100-SXM4-80GB` devices and PyTorch
  `cuda.is_available() == True`, `device_count == 8`. The accepted workload
  completed with `27` successful CPU timed rows, `27` successful aggregate
  concurrent GPU timed rows, `288` per-rank GPU detail rows, `9` complete
  summary rows, and `0` failure rows.

Concurrent execution commands:

- `uv run python scripts/generate_ts1_sku_sweep.py --output-dir UPDATED_RESULTS/generated --sku-counts 50 250 500`
- `uv run python scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir UPDATED_RESULTS/generated --output-dir UPDATED_RESULTS/results --execution-mode cpu_single_process --sku-counts 50 250 500 --episode-counts 1000 5000 10000 --episode-horizon 90 --num-envs 128 --warmups 1 --repeats 3`
- `uv run torchrun --standalone --nproc_per_node=8 scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir UPDATED_RESULTS/generated --output-dir UPDATED_RESULTS/results --execution-mode gpu_8x_concurrent --sku-counts 50 250 500 --episode-counts 1000 5000 10000 --episode-horizon 90 --global-num-envs 196608 --warmups 1 --repeats 3 --skip-existing`

Known gaps:

- Results should be moved or rerun under a timestamped
  `artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/` directory before publishing
  outside this working tree.

### [x] Phase 7 - Results Review And Closeout

Summarize benchmark findings and decide whether follow-up implementation or
performance work is needed.

Planned work:

- Review the speedup curve across SKU counts and episode counts.
- Check whether timings reflect rollout compute rather than host-side artifact
  overhead.
- Identify any high-SKU memory or timeout limits.
- Document known gaps and recommended follow-up work.

Completion criteria:

- Benchmark results are summarized with artifact references including summary CSV, graphs, and heatmaps.
- Known gaps and next actions are recorded.
- No performance claims are made without measured evidence.

Completion note:

- Completed on 2026-05-14. Results are summarized in
  `UPDATED_RESULTS/results/phase7_results_review.md`; supporting figures are in
  `UPDATED_RESULTS/results/figures/`; closeout artifact paths and hashes are
  recorded in `UPDATED_RESULTS/manifest.json`.

Review evidence:

- Summary CSV: `UPDATED_RESULTS/results/summary.csv`
- Speedup curve: `UPDATED_RESULTS/results/figures/speedup_curve.png`
- Median-time graph: `UPDATED_RESULTS/results/figures/median_seconds.png`
- Speedup heatmap: `UPDATED_RESULTS/results/figures/speedup_heatmap.png`
- GPU memory heatmap: `UPDATED_RESULTS/results/figures/gpu_memory_heatmap.png`

Findings:

- All `9` workload summaries are complete with `3` CPU and `3` GPU successful
  timed repeats each.
- Best measured speedup was `72.65x` at `K=50`, `10000` episodes.
- Weakest measured speedup was `2.24x` at `K=500`, `1000` episodes.
- Peak GPU memory was `33.9 GiB` at `K=500`, `10000` episodes, leaving
  material headroom on the recorded A100 80GB devices.
- GPU medians are nearly constant across episode counts for each SKU count
  because the accepted GPU workload uses a very large
  `global_num_envs=196608`; these results are valid for this benchmark but are
  not a general per-episode GPU scaling curve.

Known gaps and next actions:

- Publishable artifacts should use the timestamped `artifacts/benchmarks/`
  layout instead of `UPDATED_RESULTS/`.
- Add focused regression coverage for GPU-mode `--finalize-only` and
  row-derived manifest settings.
- Add optional rank-imbalance summaries if per-rank skew becomes a future
  tuning concern.
- Run a separate episode-scaling study if GPU throughput as a function of
  episode count matters independently of this accepted workload.

### [x] Phase 8 - Fixed GPU `num_envs` Recommendation

Record a recommended fixed GPU batch size for follow-up runs that keep
`num_envs` constant across the Phase 7 episode-count sweep.

Planned work:

- Keep simulator, generated TS1 variants, demand, lead-time, cost, reward, KPI,
  and `(s, S)` policy semantics unchanged.
- Use the Phase 7 review to select a fixed GPU `global_num_envs` that is closer
  to the accepted episode counts than the completed benchmark's
  `global_num_envs=196608`.
- Preserve `world_size=8` for the concurrent GPU comparison unless a separate
  world-size sweep is explicitly planned.
- Document candidate values for a small follow-up sweep before replacing the
  fixed recommendation.

Recommended fixed GPU setting:

- Primary recommendation: `global_num_envs=16384`, `world_size=8`,
  `per_rank_num_envs=2048`.
- Rationale: the accepted episode counts are `1000`, `5000`, and `10000`, so
  `16384` remains above the largest requested episode count while avoiding the
  roughly 12x oversized batch work of `global_num_envs=196608`.
- Sweep candidates, if measuring rather than adopting a single value:
  `global_num_envs=8192`, `16384`, `32768`, and `65536`, corresponding to
  per-rank values `1024`, `2048`, `4096`, and `8192` on 8 GPUs.
- Throughput-only large-run caveat: if future runs use episode counts at or
  above `196608`, keep `196608` in the sweep and optionally test larger values
  such as `262144` or `393216`, since Phase 7 peak memory at `K=500` was only
  `33.9 GiB` on A100 80GB devices.

Completion criteria:

- The chosen fixed GPU `global_num_envs`, `world_size`, and
  `per_rank_num_envs` are recorded in benchmark commands or config before
  running follow-up timing.
- Any follow-up summary distinguishes the Phase 8 fixed-`num_envs` workload
  from the accepted Phase 6/7 `global_num_envs=196608` benchmark.
- Timing claims cite measured Phase 8 rows, not only this recommendation.

Completion note:

- Completed on 2026-05-14 in `GPU_UPDATED_RESULTS/`. Ran the recommended fixed
  GPU setting with `global_num_envs=16384`, `world_size=8`, and
  `per_rank_num_envs=2048` over the Phase 7 SKU/episode grid. This was a
  GPU-only follow-up run, so Phase 8 summary rows are intentionally `partial`
  and no self-contained CPU/GPU speedup claims are made from Phase 8 alone.

Execution commands:

- `uv run python scripts/generate_ts1_sku_sweep.py --output-dir GPU_UPDATED_RESULTS/generated --sku-counts 50 250 500`
- `uv run torchrun --standalone --nproc_per_node=8 scripts/benchmark_ts1_ss_sku_sweep.py --generated-dir GPU_UPDATED_RESULTS/generated --output-dir GPU_UPDATED_RESULTS/results --execution-mode gpu_8x_concurrent --sku-counts 50 250 500 --episode-counts 1000 5000 10000 --episode-horizon 90 --global-num-envs 16384 --world-size 8 --warmups 1 --repeats 3`

Review evidence:

- Summary CSV: `GPU_UPDATED_RESULTS/results/summary.csv`
- Aggregate timing rows: `GPU_UPDATED_RESULTS/results/timing_rows.jsonl`
- Per-rank timing rows: `GPU_UPDATED_RESULTS/results/rank_timing_rows.jsonl`
- Review report: `GPU_UPDATED_RESULTS/results/phase8_fixed_gpu_num_envs_review.md`
- GPU timing curve:
  `GPU_UPDATED_RESULTS/results/phase8_figures/phase8_gpu_median_seconds.png`
- GPU throughput curve:
  `GPU_UPDATED_RESULTS/results/phase8_figures/phase8_gpu_throughput.png`
- GPU memory heatmap:
  `GPU_UPDATED_RESULTS/results/phase8_figures/phase8_gpu_memory_heatmap.png`
- Phase 7/8 GPU time-ratio heatmap:
  `GPU_UPDATED_RESULTS/results/phase8_figures/phase8_vs_phase7_time_ratio_heatmap.png`

Findings:

- The run produced `27` successful aggregate GPU timed rows, `9` successful
  aggregate GPU warmup rows, `288` rank-detail rows, and `0` failure rows.
- Highest measured Phase 8 throughput was `31401.6` episodes/s at `K=50`,
  `10000` episodes.
- Slowest measured Phase 8 GPU median was `1.427077` seconds at `K=500`,
  `10000` episodes.
- Peak Phase 8 GPU memory was `3.18 GiB` at `K=500`, `10000` episodes,
  substantially below the accepted Phase 7 large-batch peak.

Known gaps and next actions:

- This run is GPU-only. Use the existing Phase 7 CPU baseline for informal
  context, or rerun CPU rows in `GPU_UPDATED_RESULTS` if a self-contained Phase
  8 speedup summary is required.
- The optional sweep candidates `8192`, `32768`, and `65536` were not run.
- Add a separate fixed-`num_envs` sweep if choosing a production default
  requires a throughput/memory tradeoff curve rather than the single recommended
  value.

### [x] Phase 9 - Cross-Directory CPU/GPU Results Review

Run a Phase 7-style results review that compares CPU rows from
`UPDATED_RESULTS/` against GPU rows from `GPU_UPDATED_RESULTS/`.

Planned work:

- Treat `UPDATED_RESULTS/` as the CPU evidence source and
  `GPU_UPDATED_RESULTS/` as the GPU evidence source.
- Load CPU timing rows from `UPDATED_RESULTS/results/timing_rows.jsonl` and GPU
  timing rows from `GPU_UPDATED_RESULTS/results/timing_rows.jsonl`, preserving
  GPU per-rank detail from `GPU_UPDATED_RESULTS/results/rank_timing_rows.jsonl`
  when available.
- Join CPU and GPU rows by `sku_count`, `num_episodes`, `episode_horizon`,
  generated variant identity, and workload semantics; reject or flag rows that
  do not match those keys.
- Recompute the Phase 7 summary metrics from the merged evidence:
  `cpu_median_seconds`, `gpu_median_seconds`, `gpu_speedup`,
  CPU/GPU `episodes_per_second`, successful repeat counts, failure counts,
  world size, global/per-rank GPU `num_envs`, action counts, and peak GPU
  memory.
- Regenerate the Phase 7 analysis artifacts for the cross-directory comparison:
  summary CSV, summary JSON, aggregate timing references, speedup curve,
  median-time graph, speedup heatmap, GPU memory heatmap, manifest references,
  and review markdown.
- Keep the analysis read-only with respect to simulator, generated network,
  demand, lead-time, cost, reward, KPI, and policy semantics.

Output expectations:

- Preferred output root:
  `artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/phase9_cross_directory_review/`.
- If the analysis is intentionally kept beside the ad hoc source artifacts,
  write a clear review artifact such as
  `GPU_UPDATED_RESULTS/results/phase9_cpu_gpu_results_review.md` and record the
  source directories in the manifest.
- The review markdown should explicitly state that CPU and GPU rows came from
  different artifact roots, not one unified benchmark run.

Completion criteria:

- Every planned `(sku_count, num_episodes)` pair has one CPU summary and one GPU
  summary, or an explicit failure/skip reason.
- Summary rows report the recomputed CPU/GPU medians and speedups from the
  cross-directory evidence.
- Figures and heatmaps are regenerated from the merged Phase 9 summary rather
  than copied from Phase 7 or Phase 8.
- The review includes artifact references for both `UPDATED_RESULTS/` and
  `GPU_UPDATED_RESULTS/`, plus any new Phase 9 outputs.
- No performance claims are made without measured rows from the two source
  directories.

Completion note:

- Completed Phase 9 cross-directory review under
  `artifacts/benchmarks/ts1_ss_sku_sweep/20260514T023620Z/phase9_cross_directory_review/`.
- The merged summary contains `9` complete workload rows, with `3` CPU timed
  successes and `3` GPU timed successes for every planned `(sku_count,
  num_episodes)` pair.
- Aggregate timing references preserve `54` timed rows: `27` CPU rows from
  `UPDATED_RESULTS/results/timing_rows.jsonl` and `27` GPU rows from
  `GPU_UPDATED_RESULTS/results/timing_rows.jsonl`.
- GPU rank detail references preserve `288` rows from
  `GPU_UPDATED_RESULTS/results/rank_timing_rows.jsonl`.
- Regenerated Phase 9 outputs include `phase9_summary.csv`,
  `phase9_summary.json`, `phase9_aggregate_timing_refs.jsonl`,
  `phase9_gpu_rank_timing_refs.jsonl`,
  `figures/phase9_speedup_curve.png`,
  `figures/phase9_median_seconds.png`,
  `figures/phase9_speedup_heatmap.png`,
  `figures/phase9_gpu_memory_heatmap.png`,
  `phase9_cpu_gpu_results_review.md`, and `phase9_manifest.json`.
- Best cross-directory speedup was `397.11x` at `K=50`, `10000` episodes.
  Weakest speedup was `24.52x` at `K=500`, `1000` episodes. Peak GPU memory
  was `3.18 GiB` at `K=500`, `10000` episodes.
- Generated network, demand, policy, and SKU map hashes match exactly across
  the source directories. Experiment YAML hashes differ only because each file
  points at its own artifact root paths; normalized workload semantics match.

Validation:

- `uv run python - <<'PY' ... PY` artifact validation passed with
  `summary_rows=9`, `complete_rows=9`, `aggregate_refs=54`, `rank_refs=288`,
  and `4` regenerated figure files.
- `uv run python -m pytest tests/performance/test_ts1_sku_sweep_benchmark.py -q`
  passed with `8` tests.
- `uv run python -m ruff check ...` passed for the benchmark generator,
  benchmark runner, and performance test.

Known gaps:

- This is a cross-directory comparison, not a single unified benchmark run.
- Phase 9 GPU evidence uses the Phase 8 fixed `global_num_envs=16384`
  configuration and should not be conflated with the accepted Phase 7 GPU rows
  that used `global_num_envs=196608`.

## Benchmark Flow

```mermaid
flowchart LR
  phase0["Phase 0: Plan"] --> phase1["Phase 1: Design contract"]
  phase1 --> phase2["Phase 2: Config generator"]
  phase2 --> phase3["Phase 3: Concurrent 8-GPU runner"]
  phase3 --> phase4["Phase 4: Concurrent artifacts"]
  phase4 --> phase5["Phase 5: Distributed validation"]
  phase5 --> phase6["Phase 6: Full concurrent benchmark"]
  phase6 --> phase7["Phase 7: Review"]
  phase7 --> phase8["Phase 8: Fixed GPU num_envs"]
  phase8 --> phase9["Phase 9: Cross-directory review"]
```

## Metrics

Record at least:

- `sku_count`
- `num_episodes`
- `num_nodes`
- `num_edges`
- `num_actions`
- `execution_mode`
- `device`
- `world_size`
- `rank`
- `local_rank`
- `repeat`
- `episode_horizon`
- `num_envs`
- `global_num_envs`
- `per_rank_num_envs`
- `wall_clock_seconds`
- `episodes_per_second`
- `sim_steps_per_second`
- `gpu_peak_memory_bytes` when running on CUDA
- `cpu_median_seconds`
- `gpu_median_seconds`
- `gpu_speedup = cpu_median_seconds / gpu_median_seconds`

## Validation Commands

Before a full benchmark run, verify GPU visibility:

```bash
nvidia-smi -L
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

Focused validation after implementation:

```bash
uv run python -m pytest tests/unit/test_config.py tests/performance/test_ts1_structure.py
uv run python -m pytest tests/performance/test_ts1_sku_sweep_benchmark.py
uv run python -m ruff check src/ tests/ scripts/
```

Proposed full benchmark commands:

```bash
run_id=$(date -u +%Y%m%dT%H%M%SZ)
run_dir="artifacts/benchmarks/ts1_ss_sku_sweep/${run_id}"

uv run python scripts/generate_ts1_sku_sweep.py \
  --output-dir "${run_dir}/generated" \
  --sku-counts 50 250 500

uv run python scripts/benchmark_ts1_ss_sku_sweep.py \
  --generated-dir "${run_dir}/generated" \
  --output-dir "${run_dir}/results" \
  --execution-mode cpu_single_process \
  --sku-counts 50 250 500 \
  --episode-counts 1000 5000 10000 \
  --episode-horizon 90 \
  --num-envs 128 \
  --warmups 1 \
  --repeats 3

uv run torchrun --standalone --nproc_per_node=8 \
  scripts/benchmark_ts1_ss_sku_sweep.py \
  --generated-dir "${run_dir}/generated" \
  --output-dir "${run_dir}/results" \
  --execution-mode gpu_8x_concurrent \
  --sku-counts 50 250 500 \
  --episode-counts 1000 5000 10000 \
  --episode-horizon 90 \
  --global-num-envs 196608 \
  --warmups 1 \
  --repeats 3 \
  --skip-existing

uv run python scripts/benchmark_ts1_ss_sku_sweep.py \
  --generated-dir "${run_dir}/generated" \
  --output-dir "${run_dir}/results" \
  --finalize-only
```

## Risks And Safeguards

- CPU timing may be slow at high SKU counts. Record timeout or failure rows
  explicitly instead of dropping results.
- CUDA timing must synchronize around timed regions to avoid under-reporting GPU
  work.
- Generated benchmark inputs should be reproducible and referenced by manifest.
  Avoid committing large generated artifacts unless later approved.
- Benchmark claims require real GPU visibility; sandboxed CUDA failures are not
  evidence that no GPU exists.
