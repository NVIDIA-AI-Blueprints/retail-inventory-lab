# TS1 `(s, S)` SKU Sweep Benchmark Closeout

Generated: 2026-05-14T02:16:28Z

## Artifact References

- Summary CSV: `UPDATED_RESULTS/results/summary.csv`
- Summary JSON: `UPDATED_RESULTS/results/summary.json`
- Aggregate timing rows: `UPDATED_RESULTS/results/timing_rows.jsonl`
- Per-rank timing rows: `UPDATED_RESULTS/results/rank_timing_rows.jsonl`
- Manifest: `UPDATED_RESULTS/manifest.json`
- Speedup curve: `UPDATED_RESULTS/results/figures/speedup_curve.png`
- Median-time graph: `UPDATED_RESULTS/results/figures/median_seconds.png`
- Speedup heatmap: `UPDATED_RESULTS/results/figures/speedup_heatmap.png`
- GPU memory heatmap: `UPDATED_RESULTS/results/figures/gpu_memory_heatmap.png`

## Workload And Completeness

The accepted workload ran SKU counts `50`, `250`, and `500`; episode counts `1000`, `5000`, and `10000`; CPU `num_envs=128`; and one concurrent 8-GPU execution with global `num_envs=196608`, `world_size=8`, and per-rank `num_envs=24576`.

The run produced `27` successful CPU timed rows, `27` successful aggregate GPU timed rows, and `288` rank-detail rows. All 9 summary rows are `complete` and total recorded failures are `0`.

## Summary Table

| SKU | Episodes | CPU median s | 8-GPU median s | Speedup | 8-GPU eps/s | Peak GPU GiB |
| --- | -------- | ------------ | -------------- | ------- | ----------- | ------------ |
| 50  | 1000     | 12.362       | 1.482          | 8.34x   | 674.9       | 3.4          |
| 50  | 5000     | 64.570       | 1.598          | 40.41x  | 3129.0      | 3.4          |
| 50  | 10000    | 126.461      | 1.741          | 72.65x  | 5744.5      | 3.4          |
| 250 | 1000     | 20.266       | 6.947          | 2.92x   | 144.0       | 16.9         |
| 250 | 5000     | 115.203      | 7.058          | 16.32x  | 708.5       | 16.9         |
| 250 | 10000    | 229.344      | 7.208          | 31.82x  | 1387.3      | 17.0         |
| 500 | 1000     | 30.974       | 13.802         | 2.24x   | 72.5        | 33.8         |
| 500 | 5000     | 155.568      | 13.869         | 11.22x  | 360.5       | 33.8         |
| 500 | 10000    | 297.858      | 14.033         | 21.23x  | 712.6       | 33.9         |

## Findings

- Best speedup: `72.65x` at `K=50`, `10000` episodes.
- Weakest speedup: `2.24x` at `K=500`, `1000` episodes.
- Speedup improves with episode count for every SKU count because CPU time scales with episode count while the configured GPU batch is very large relative to these episode counts.
- Speedup falls as SKU/action count grows at fixed episode count: K=500 uses `4785` actions and has materially higher GPU memory and compute cost than K=50 with `625` actions.
- Peak GPU memory was `33.9` GiB at `K=500`, `10000` episodes. On the recorded A100 80GB devices this leaves material headroom; no GPU OOM, timeout, or failure rows were recorded.

## Rollout Compute Versus Host Overhead

The timing rows measure the rollout call and exclude summary/manifest/plot writing. The GPU medians are nearly constant across episode counts for each SKU count, especially at K=250 and K=500. That is expected for this benchmark shape because `global_num_envs=196608` is much larger than `num_episodes`, so each rank executes a very large rollout batch and the measured wall time is dominated by fixed per-workload rollout tensor work and synchronization rather than by host-side artifact overhead.

This means the results are valid for the accepted benchmark comparison, but they should not be interpreted as a general per-episode GPU scaling curve. A follow-up per-episode scaling study should either use larger episode counts or a GPU `global_num_envs` closer to the requested episode count.

## Known Gaps

- Results live under `UPDATED_RESULTS/`, not the default timestamped `artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/` layout.
- The summary reports aggregate GPU timing and max peak memory, while deeper rank imbalance analysis remains in `rank_timing_rows.jsonl`.
- The benchmark covers the configured TS1 `(s, S)` policy only; it does not establish performance for learned policies or other network structures.
- GPU timing uses one large concurrent batch per workload. That is the accepted Phase 6 workload, but it intentionally differs from a small-batch episode-scaling study.

## Recommended Follow-up

1. Move or rerun the accepted artifact set under a timestamped `artifacts/benchmarks/ts1_ss_sku_sweep/<run_id>/` directory before publishing.
2. Add a focused regression test for GPU-mode `--finalize-only` and row-derived manifest settings.
3. Add optional rank-imbalance summaries if per-rank skew becomes important for future distributed tuning.
4. If episode-scaling behavior matters, run a separate workload with GPU `global_num_envs` near episode count or with episode counts much larger than `196608`.
