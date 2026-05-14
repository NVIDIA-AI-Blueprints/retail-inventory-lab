# TS1 (s, S) CPU vs 8-GPU Benchmark Review

- Run directory: `/home/shadeform/git/inventory-lab/benchmarking/ts1_ss_sku_sweep/results/20260514T213821Z`
- Benchmark date: `20260514T213821Z`
- Workloads: SKU counts `[50, 250, 500]`, episode counts `[1000, 5000, 10000]`, horizon `90`, warmups `1`, timed repeats `3`.
- CPU mode: `cpu_single_process`, `num_envs=256`; threads `8` for K=50 and `16` for K=250/K=500.
- GPU mode: `gpu_8x_concurrent`, `world_size=8`; global envs `1024`, `5120`, `10240` for episode counts `1000`, `5000`, `10000`.
- Hardware visibility: PyTorch saw `8` CUDA devices; GPU model `NVIDIA A100-SXM4-80GB`; CUDA `12.4`; torch `2.5.1+cu124`.
- Result completeness: summary rows `9`; CPU timed aggregate successes `27`; GPU timed aggregate successes `27`; GPU timed rank successes `216`.
- Failure rows: `0`.

## Summary Table

| SKU | Episodes | CPU median s | 8-GPU median s | Speedup | CPU eps/s | 8-GPU eps/s | GPU GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 1000 | 3.652 | 0.211 | 17.34x | 273.9 | 4748.8 | 0.02 |
| 50 | 5000 | 18.440 | 0.324 | 56.99x | 271.1 | 15453.2 | 0.12 |
| 50 | 10000 | 37.139 | 0.469 | 79.19x | 269.3 | 21322.8 | 0.24 |
| 250 | 1000 | 11.635 | 0.242 | 48.09x | 85.9 | 4133.3 | 0.12 |
| 250 | 5000 | 55.307 | 0.400 | 138.35x | 90.4 | 12507.9 | 0.58 |
| 250 | 10000 | 111.717 | 0.745 | 150.01x | 89.5 | 13427.4 | 1.15 |
| 500 | 1000 | 19.588 | 0.274 | 71.59x | 51.1 | 3654.8 | 0.23 |
| 500 | 5000 | 94.772 | 0.623 | 152.01x | 52.8 | 8019.9 | 1.15 |
| 500 | 10000 | 188.699 | 1.136 | 166.13x | 53.0 | 8804.1 | 2.30 |

## Envelope

- Best measured speedup: `166.13x` at K=500, episodes=10000.
- Weakest measured speedup: `17.34x` at K=50, episodes=1000.
- CPU throughput envelope: `51.1` to `273.9` episodes/s.
- 8-GPU throughput envelope: `3654.8` to `21322.8` episodes/s.
- GPU memory envelope: `0.02` to `2.30` GiB peak max across aggregate rows.

## Known Gaps

- CPU K=250 and K=500 commands were resumed with `--skip-existing` after the runner refused to append to an existing timing file without that guard; completed rows were preserved, not overwritten.
- GPU `torchrun` emitted non-fatal NCCL barrier device-mapping warnings on startup; all three distributed GPU commands exited successfully.
- No simulator, demand, lead-time, cost, reward, KPI, graph, or `(s, S)` policy semantics were changed for this rerun.
