# Phase 8 Fixed GPU `num_envs` Follow-up

Generated: 2026-05-14T02:28:45Z

## Artifact References

- Summary CSV: `GPU_UPDATED_RESULTS/results/summary.csv`
- Summary JSON: `GPU_UPDATED_RESULTS/results/summary.json`
- Aggregate timing rows: `GPU_UPDATED_RESULTS/results/timing_rows.jsonl`
- Per-rank timing rows: `GPU_UPDATED_RESULTS/results/rank_timing_rows.jsonl`
- Manifest: `GPU_UPDATED_RESULTS/manifest.json`
- GPU timing curve: `GPU_UPDATED_RESULTS/results/phase8_figures/phase8_gpu_median_seconds.png`
- GPU throughput curve: `GPU_UPDATED_RESULTS/results/phase8_figures/phase8_gpu_throughput.png`
- GPU memory heatmap: `GPU_UPDATED_RESULTS/results/phase8_figures/phase8_gpu_memory_heatmap.png`
- Phase 7/8 time-ratio heatmap: `GPU_UPDATED_RESULTS/results/phase8_figures/phase8_vs_phase7_time_ratio_heatmap.png`

## Workload

Phase 8 ran the recommended fixed GPU setting: `global_num_envs=16384`, `world_size=8`, and `per_rank_num_envs=2048`. It preserved the Phase 7 SKU counts (`50`, `250`, `500`), episode counts (`1000`, `5000`, `10000`), TS1 horizon `90`, generated TS1 variants, demand, lead-time, cost, reward, KPI, and configured `(s, S)` policy semantics.

This was a GPU-only follow-up run. No CPU rows were rerun in `GPU_UPDATED_RESULTS`, so summary status is intentionally `partial` and this report does not claim Phase 8 CPU/GPU speedup.

## Completeness

The run produced `27` successful aggregate GPU timed rows, `9` successful aggregate GPU warmup rows, and `288` rank-detail rows. Summary rows are all `partial`: `True`. Total recorded failures are `0`.

## Phase 8 GPU Summary

| SKU | Episodes | 8-GPU median s | 8-GPU eps/s | Peak GPU GiB | Repeats | Status  |
| --- | -------- | -------------- | ----------- | ------------ | ------- | ------- |
| 50  | 1000     | 0.164071       | 6094.9      | 0.29         | 3       | partial |
| 50  | 5000     | 0.228583       | 21873.9     | 0.29         | 3       | partial |
| 50  | 10000    | 0.318455       | 31401.6     | 0.32         | 3       | partial |
| 250 | 1000     | 0.666136       | 1501.2      | 1.42         | 3       | partial |
| 250 | 5000     | 0.732910       | 6822.1      | 1.44         | 3       | partial |
| 250 | 10000    | 0.819880       | 12196.9     | 1.60         | 3       | partial |
| 500 | 1000     | 1.263198       | 791.6       | 2.83         | 3       | partial |
| 500 | 5000     | 1.328564       | 3763.5      | 2.87         | 3       | partial |
| 500 | 10000    | 1.427077       | 7007.3      | 3.18         | 3       | partial |

## Findings

- Highest measured Phase 8 throughput: `31401.6` episodes/s at `K=50`, `10000` episodes.
- Slowest measured Phase 8 GPU median: `1.427077` seconds at `K=500`, `10000` episodes.
- Peak Phase 8 GPU memory was `3.18` GiB at `K=500`, `10000` episodes, much lower than the accepted Phase 7 large-batch peak.
- The fixed batch size remains above the largest requested episode count and avoids the oversized `196608` global batch from Phase 7 for this episode-count sweep.

## Comparison To Accepted Phase 6/7 GPU Run

This comparison uses the accepted Phase 6/7 GPU rows in `UPDATED_RESULTS/results/summary.csv` only as a baseline reference. Phase 8 timing claims use measured rows from `GPU_UPDATED_RESULTS/results/timing_rows.jsonl`.

| SKU | Episodes | Phase 7 GPU s | Phase 8 GPU s | Time ratio | Peak memory reduction |
| --- | -------- | ------------- | ------------- | ---------- | --------------------- |
| 50  | 1000     | 1.482         | 0.164         | 9.0x       | 91.6%                 |
| 50  | 5000     | 1.598         | 0.229         | 7.0x       | 91.5%                 |
| 50  | 10000    | 1.741         | 0.318         | 5.5x       | 90.5%                 |
| 250 | 1000     | 6.947         | 0.666         | 10.4x      | 91.6%                 |
| 250 | 5000     | 7.058         | 0.733         | 9.6x       | 91.5%                 |
| 250 | 10000    | 7.208         | 0.820         | 8.8x       | 90.6%                 |
| 500 | 1000     | 13.802        | 1.263         | 10.9x      | 91.6%                 |
| 500 | 5000     | 13.869        | 1.329         | 10.4x      | 91.5%                 |
| 500 | 10000    | 14.033        | 1.427         | 9.8x       | 90.6%                 |

## Known Gaps And Next Actions

- This run is GPU-only. Use the existing Phase 7 CPU baseline for informal context, or rerun CPU rows in `GPU_UPDATED_RESULTS` if a self-contained Phase 8 speedup summary is required.
- `global_num_envs=16384` is now measured, but the optional sweep candidates (`8192`, `32768`, `65536`) were not run.
- Add a separate fixed-`num_envs` sweep if choosing a production default requires a throughput/memory tradeoff curve rather than a single recommended value.
