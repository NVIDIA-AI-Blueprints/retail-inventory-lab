# TS1 `(s, S)` CPU vs GPU Benchmark Plan
## Objective

Regenerate CPU vs GPU timing evidence for the TS1-derived `(s, S)` SKU sweep.
The benchmark compares a CPU single-process baseline against one concurrent
8-GPU rollout and reports median seconds, speedup, throughput, and GPU memory for
each `(sku_count, num_episodes)` pair.

The benchmark code, generated-config code, and simulator code already exist. Do
not redevelop them while executing this plan.

## Workload Contract

| Field | Value |
| --- | --- |
| SKU counts | `50`, `250`, `500` |
| Episode counts | `1000`, `5000`, `10000` |
| Horizon | `90` days |
| Warmups | `1` |
| Timed repeats | `3` |
| CPU mode | `cpu_single_process` |
| GPU mode | `gpu_8x_concurrent` across 8 CUDA devices |

CPU batch contract:

| SKU count | `--num-envs` | CPU threads |
| ---: | ---: | ---: |
| 50 | 256 | 8 |
| 250 | 256 | 16 |
| 500 | 256 | 16 |

Use the selected CPU thread count for `OMP_NUM_THREADS`,
`MKL_NUM_THREADS`, and `OPENBLAS_NUM_THREADS`. CPU `world_size` remains `1`.

GPU batch contract:

| num_episodes | `--global-num-envs` | `per_rank_num_envs` on 8 GPUs |
| ---: | ---: | ---: |
| 1000 | 1024 | 128 |
| 5000 | 5120 | 640 |
| 10000 | 10240 | 1280 |

The GPU result is one aggregate `cuda:all` row per workload from a distributed
8-GPU run. Do not average serial per-GPU runs.

## Semantic Guardrails

This rerun must not change simulator transition, feasibility, demand, lead-time,
cost, reward, KPI, graph, or `(s, S)` policy semantics.

MDP impact is limited to workload scale:

- State variables: `K` changes across the SKU sweep, scaling tensors such as
  inventory `(B, N, K)` and pipeline `(B, E, K, L_max)`.
- Decision variables: `|F|` changes with generated eligible `(edge, SKU)` pairs.
- Exogenous information: generated demand repeats the existing TS1 demand pattern
  by template SKU.
- Transition function: unchanged and simulator-owned.
- Objective function: unchanged TS1 cost semantics.
- `num_episodes` and `num_envs` affect timing workload only; they do not change
  simulator semantics.

## Artifacts

Use a fresh timestamped run directory:

```text
benchmarking/ts1_ss_sku_sweep/results/<run_id>/
  generated/
  results/
    timing_rows.jsonl
    rank_timing_rows.jsonl
    summary.csv
    summary.json
    benchmark.log
    analysis/
      results_review.md
      figures/
        speedup_curve.png
        median_seconds.png
        speedup_heatmap.png
        gpu_memory_heatmap.png
```

The manifest or result metadata should preserve command lines, hardware metadata,
row counts, generated artifact references, result artifact references, and file
hashes where the runner already supports them.

## Execution Runbook

Set the run directory:

```bash
run_id=$(date -u +%Y%m%dT%H%M%SZ)
run_dir="benchmarking/ts1_ss_sku_sweep/results/${run_id}"
```

Verify GPU visibility before GPU timing:

```bash
nvidia-smi -L
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

Generate TS1-derived SKU variants:

```bash
uv run python benchmarking/ts1_ss_sku_sweep/generate_ts1_sku_sweep.py   --output-dir "${run_dir}/generated"   --sku-counts 50 250 500
```

Run CPU timing. The commands are split because CPU tuning selected different
thread counts by SKU count.

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
uv run python benchmarking/ts1_ss_sku_sweep/benchmark_ts1_ss_sku_sweep.py   --generated-dir "${run_dir}/generated"   --output-dir "${run_dir}/results"   --execution-mode cpu_single_process   --sku-counts 50   --episode-counts 1000 5000 10000   --episode-horizon 90   --num-envs 256   --warmups 1   --repeats 3

OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
uv run python benchmarking/ts1_ss_sku_sweep/benchmark_ts1_ss_sku_sweep.py   --generated-dir "${run_dir}/generated"   --output-dir "${run_dir}/results"   --execution-mode cpu_single_process   --sku-counts 250   --episode-counts 1000 5000 10000   --episode-horizon 90   --num-envs 256   --warmups 1   --repeats 3

OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
uv run python benchmarking/ts1_ss_sku_sweep/benchmark_ts1_ss_sku_sweep.py   --generated-dir "${run_dir}/generated"   --output-dir "${run_dir}/results"   --execution-mode cpu_single_process   --sku-counts 500   --episode-counts 1000 5000 10000   --episode-horizon 90   --num-envs 256   --warmups 1   --repeats 3
```

Run GPU timing. The commands are split because each episode count uses a distinct
`--global-num-envs` value.

```bash
uv run torchrun --standalone --nproc_per_node=8   benchmarking/ts1_ss_sku_sweep/benchmark_ts1_ss_sku_sweep.py   --generated-dir "${run_dir}/generated"   --output-dir "${run_dir}/results"   --execution-mode gpu_8x_concurrent   --sku-counts 50 250 500   --episode-counts 1000   --episode-horizon 90   --global-num-envs 1024   --world-size 8   --warmups 1   --repeats 3   --skip-existing

uv run torchrun --standalone --nproc_per_node=8   benchmarking/ts1_ss_sku_sweep/benchmark_ts1_ss_sku_sweep.py   --generated-dir "${run_dir}/generated"   --output-dir "${run_dir}/results"   --execution-mode gpu_8x_concurrent   --sku-counts 50 250 500   --episode-counts 5000   --episode-horizon 90   --global-num-envs 5120   --world-size 8   --warmups 1   --repeats 3   --skip-existing

uv run torchrun --standalone --nproc_per_node=8   benchmarking/ts1_ss_sku_sweep/benchmark_ts1_ss_sku_sweep.py   --generated-dir "${run_dir}/generated"   --output-dir "${run_dir}/results"   --execution-mode gpu_8x_concurrent   --sku-counts 50 250 500   --episode-counts 10000   --episode-horizon 90   --global-num-envs 10240   --world-size 8   --warmups 1   --repeats 3   --skip-existing
```

Finalize summary and manifest data from existing rows:

```bash
uv run python benchmarking/ts1_ss_sku_sweep/benchmark_ts1_ss_sku_sweep.py   --generated-dir "${run_dir}/generated"   --output-dir "${run_dir}/results"   --sku-counts 50 250 500   --episode-counts 1000 5000 10000   --episode-horizon 90   --finalize-only
```

## Acceptance Checks

The run is accepted when:

- `summary.csv` contains 9 complete workload summaries.
- Aggregate timing rows include 27 successful CPU timed rows and 27 successful
  GPU timed rows.
- Rank timing rows include 216 successful GPU timed rank rows
  (`3 SKU counts * 3 episode counts * 3 repeats * 8 ranks`), plus warmup rows.
- CPU rows record `num_envs=256` for all SKU counts, with CPU thread settings
  `8` for K=50 and `16` for K=250/K=500.
- GPU summary rows record `global_num_envs` values `1024`, `5120`, and `10240`
  for episode counts `1000`, `5000`, and `10000`, respectively.
- GPU rows record `world_size=8` and per-rank values `128`, `640`, and `1280`
  for episode counts `1000`, `5000`, and `10000`, respectively.
- Failure rows are explicitly present if any workload fails or times out.
- Claims cite fresh artifacts from this run directory, not historical runs.

## Analysis Expectations

Create standard analysis artifacts under `results/analysis/` from the new
`summary.csv` and raw timing rows:

- `results_review.md`
- `figures/speedup_curve.png`
- `figures/median_seconds.png`
- `figures/speedup_heatmap.png`
- `figures/gpu_memory_heatmap.png`

The review should state benchmark inputs, hardware visibility, result
completeness, best and weakest measured speedups, throughput envelope, memory
envelope, and known gaps.

## Risks And Safeguards

- CPU timing may be slow at high SKU counts; record failures or timeouts as data
  rather than omitting them.
- CUDA timing must synchronize around measured rollout work.
- The benchmark runner accepts one `--global-num-envs` value per command, so GPU
  timing is intentionally split by episode count.
- Do not change simulator, generated-config, or policy semantics to improve
  benchmark results.
