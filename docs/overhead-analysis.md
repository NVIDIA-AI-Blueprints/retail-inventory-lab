# TS2 8-GPU Memory Overhead Analysis

Diagnostic notes from sizing the `test_structure_2` production training run on
8x 80 GiB H100s.

**Resolution (2026-04-30):** The "persistent overhead" hypothesized below
turned out to be a real bug, not an infrastructure tax. `RolloutBuffer.get_batches`
was eagerly materializing all minibatches into a Python list before the PPO
update loop, pinning ~38 GiB/rank of obs minibatch copies for the entire
update at TS2 scale. Converting `get_batches` to a generator (one minibatch
live at a time) removes the leak. The investigation history below is
preserved because the diagnostic data is unusual and may help if a
similar pattern reappears at larger scale.

This is a notes document, not governance. It does not override
`docs/agent_governance.md`, `docs/math_appendix.md`, or
`configs/networks/test_structure_2/README.md`.

## Resolution: minibatch list materialization

The instrumentation experiment with `INVENTORY_LAB_MEM_DEBUG=1` produced
this rank-0 trace on the 1,280/rank x 768/rank/minibatch run:

| Checkpoint                  | allocated | reserved | peak alloc |
|-----------------------------|----------:|---------:|-----------:|
| `before_compile`            | 0.19 GiB  | 0.21 GiB | 0.19 GiB   |
| `after_compile`             | 0.19 GiB  | 0.21 GiB | 0.19 GiB   |
| `before_initial_reset`      | **29.44** | 29.45    | 29.44      |
| `after_initial_reset`       | 34.58     | 34.82    | 34.78      |
| `after_first_rollout`       | 34.58     | 39.41    | **38.21**  |
| OOM during first `update()` | -         | -        | **75.18**  |

The trace immediately falsified two of the seven candidate hypotheses
listed under "Suspected components" below:

- `torch.compile` is not the culprit. allocated did not change between
  `before_compile` and `after_compile`. The CUDA Graphs private pool
  (~600 MiB at OOM) gets allocated lazily during the first traced
  forward, but it is two orders of magnitude smaller than the missing
  ~25 GiB.
- The rollout-buffer + state allocations explain the
  `after_first_rollout` peak of ~38 GiB cleanly (rollout buffer + sim
  state + small RunningMeanStd + optimizer state).

The smoking gun is the +37 GiB jump between `after_first_rollout` and
the OOM during `update()`. At minibatch=768/rank that single step should
allocate ~1-3 GiB of forward/backward activations. Instead it allocated
~37 GiB, on top of the existing 38 GiB.

Reading `src/inventory_lab/training/rollout_buffer.py:get_batches` and
`src/inventory_lab/training/ppo.py:update` together explains it:

```python
# rollout_buffer.py (pre-fix)
batches: list[dict[str, Tensor]] = []
for start in range(0, self.total_size, minibatch_size):
    ...
    batches.append({"obs": flat_obs[idx], ...})  # fancy indexing -> NEW alloc
return batches

# ppo.py:update (consumer)
for _epoch in range(self.config.update_epochs):
    batches = self.buffer.get_batches(self._minibatch_size, ...)
    for batch in batches:
        ... PPO step over `batch` ...
```

Fancy-indexed slicing (`flat_obs[idx]` where `idx` is a `LongTensor`)
allocates a new tensor — it is not a view. The list comprehension then
holds **all minibatches** alive for the duration of the `for batch in
batches` loop, even though the loop body only ever uses one at a time.

For TS2 at 1,280/rank, T=90, minibatch=768:

- `total_size = 1,280 * 90 = 115,200` samples per rank per rollout.
- `num_minibatches = 115,200 / 768 = 150`.
- `obs` minibatch tensor = `768 * 89,601 * 4 B = 262 MiB`.
- Pinned by the list = `150 * 262 MiB = 38.4 GiB`.
- Plus `actions` minibatch = `768 * 7,740 * 4 B = 23 MiB * 150 = 3.4 GiB`.
- Plus 4 scalar minibatch tensors = ~140 MiB.
- **Total: ~42 GiB pinned per rank**, exclusively from the list-of-minibatches.

Adding ~38 GiB (rollout-buffer peak) + ~42 GiB (minibatch list) =
**~80 GiB**, matching the observed OOM at ~75 GiB allocated +
fragmentation + AMP transients.

### Fix

`get_batches` is now a generator that yields one minibatch at a time
(`src/inventory_lab/training/rollout_buffer.py`). The minibatch dict
returned each iteration is freed when the next iteration overwrites
the loop variable, so the per-rank PPO update peak drops by ~42 GiB.
Test updated: `tests/test_ppo.py::test_minibatch_shapes` now wraps
`list(buf.get_batches(...))` because it iterated the result twice.

### Why the earlier num_envs / minibatch sweeps barely moved peak

The pre-fix get_batches behavior makes the peak equal to:

```
peak ~ rollout_buffer + (num_minibatches * minibatch_obs_bytes) + ...
     = rollout_buffer + (total_size / minibatch * minibatch * obs_dim * 4)
     = rollout_buffer + (total_size * obs_dim * 4)
     = 2 * rollout_buffer  (approximately)
```

The minibatch-list memory **scales with `total_size`, not minibatch_size
or num_envs/minibatch_size separately**. Halving `minibatch_size` halves
each minibatch but doubles the number of minibatches in the list, leaving
the total list size unchanged — exactly what experiment 2->3 showed
(0.4 GiB delta from a 50% minibatch cut). And shrinking `num_envs`
shrinks the rollout buffer AND the minibatch list proportionally, but
both terms are roughly equal so a 17% num_envs cut frees ~10 GiB total
peak — yet experiment 1->2 showed only 0.2 GiB. The remaining
discrepancy is allocator behavior: peak is recorded at the high-water
mark, and the allocator likely held onto buffer-sized blocks across
runs in the same Python process, masking the change. The OOM kept
hitting roughly the same line because the high-water mark was
fundamentally set by the minibatch-list pattern.

The diagnostic value of the original "noise" was that it showed both
levers were ineffective at the same time — a rollout-buffer-only
problem would have moved with `num_envs`, an update-only problem
would have moved with `minibatch_size`. Neither moved peak, which
pointed at "something proportional to total_size that is not the
rollout buffer" — i.e. exactly the materialized minibatch list.

## Hardware and software context

- 8x NVIDIA H100 SXM, **80 GiB each** (79.10 GiB usable per `nvidia-smi`).
  The README's calibration assumed 92 GiB usable cards.
- PyTorch (.venv version), NCCL backend, torchrun standalone launcher.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is **not supported on
  this platform** — the runtime emits
  `CUDAAllocatorConfig.h:28] Warning: expandable_segments not supported`
  and falls back to the default allocator. Allocator fragmentation is
  therefore not a tunable lever on this host.
- Scenario: `configs/experiments/ts2_multigpu_scaleout_experiment.yaml`,
  i.e. test_structure_2 with N=82, E=150, K=400, |F|=7,740, L_max=7,
  obs_dim=89,601, T=90, MLP `[256, 256]`, `mixed_precision: true`.

## Experimental data

Three OOM runs on the same hardware. All share `WORLD_SIZE=8`,
`update_epochs=2`, AMP enabled. Peak numbers are the
`Allocated by PyTorch` value reported in the OOM trace (CUDA Graphs
private pool reported separately):

| Run | Global `num_envs` | Per-rank `num_envs` | Global minibatch | Per-rank minibatch | Peak allocated | CUDA Graphs pool | Buffer+state at MB/env=36.9 |
|-----|------------------:|---------------------:|------------------:|--------------------:|---------------:|-----------------:|----------------------------:|
| 1   | 12,288            | 1,536                | 6,144            | 768                 | 75.27 GiB      | 826 MiB          | ~55.4 GiB                   |
| 2   | 10,240            | 1,280                | 6,144            | 768                 | 75.10 GiB      | 826 MiB          | ~46.1 GiB                   |
| 3   | 10,240            | 1,280                | 3,072            | 384                 | 75.48 GiB      | 562 MiB          | ~46.1 GiB                   |

Two clean controlled experiments fall out of these runs:

**1 -> 2: cut per-rank `num_envs` 17% (1,536 -> 1,280), hold minibatch.**
Predicted buffer drop from the README's 36.9 MiB/env footprint: ~9.3 GiB.
Observed peak drop: **0.17 GiB**. The rollout buffer is not at the
ceiling at 1,280/rank.

**2 -> 3: cut per-rank minibatch 50% (768 -> 384), hold `num_envs`.**
Halving the minibatch should approximately halve the update-phase
forward-activation peak. Observed peak change: **+0.38 GiB** (slightly
worse, plausibly run-to-run noise). The PPO update phase is not at
the ceiling either.

## Implication

If neither the rollout buffer nor the update-phase activations were
binding at 1,280/rank, ~25 GiB of allocated memory at peak is something
else. Subtract the known terms from peak:

```
peak (75.10 GiB)
  - buffer+state at 1280/rank (~46.1 GiB)
  - update activations at minibatch=768/rank (~3-4 GiB rough estimate)
  - CUDA Graphs private pool (~0.8 GiB)
  = persistent overhead ~24-25 GiB
```

That ~25 GiB is the bucket this document is about. The README's
"per-env footprint table" implicitly treats it as zero. On the actual
hardware it is the binding constraint, not the rollout buffer.

## Suspected components of the persistent overhead

Listed in rough order of suspected size. **None of these have been
isolated by direct measurement yet.** This is the agenda for the
follow-up investigation, not a finding.

1. **Observation normalizer (`RunningMeanStd`) at `obs_dim = 89,601`.**
   The default normalizer keeps `mean`, `var`, `count`, and possibly a
   bessel-corrected variance copy at full obs dimensionality. At fp32
   that's ~360 KiB per replica, which is small in isolation but the
   rolling-update path may hold transient `(T, obs_dim)` standardized
   tensors during normalization that get freed asynchronously. Worth
   checking whether `RunningMeanStd.update` allocates a per-batch copy
   instead of in-place on the rollout buffer.
2. **AMP fp16 scratch.** With `mixed_precision: true` and an MLP whose
   first weight is `89,601 x 256 = 22.93M params`, the AMP autocast
   path holds fp16 copies of activations alongside fp32 master weights.
   At minibatch 768/rank the input activation is `768 x 89,601 x 2 B
   ~= 131 MiB` per layer, but PPO's forward+backward holds at least
   two of these (current + old policy) plus value-head activations.
   AMP can also hold separate fp16 GEMM workspaces that don't release
   between minibatches.
3. **DDP gradient buckets.** `DistributedDataParallel` reserves a flat
   tensor of size ~= total model params for allreduce coalescing
   (default bucket size 25 MiB, but for a tens-of-millions-of-params
   model the cumulative reserved space is meaningful). Adam's first
   and second moment buffers add 2x model size on top of the params.
   At ~25M params that's ~300 MiB total — small. But the relevant
   allocation might be a *temporary* gradient buffer held during each
   backward pass that isn't freed until the next rollout.
4. **cuDNN / CUTLASS workspaces.** Large GEMMs at obs_dim=89,601 may
   allocate persistent algorithm-selection workspaces (`cudnnSetWorkspace`,
   CUTLASS scratch). These can be hundreds of MiB to a few GiB and
   are owned by the runtime, not the model. They show up in
   `torch.cuda.memory_stats()` under `reserved` but not `allocated`,
   *unless* a kernel actively uses them at the moment of OOM.
5. **`torch.compile` / Inductor compiled graph state.** The OOM logs
   include `compile_fx.py` warnings about TF32. Inductor compiles the
   policy forward and backward into static graphs and may pin
   intermediate buffers in a private pool that isn't reflected as
   "rollout buffer." The 562-826 MiB CUDA Graphs private pool seen in
   the OOM messages is part of this, but the persistent overhead is
   ~30x bigger than that pool, so it's not the whole story.
6. **Reward / advantage normalization buffers.** `RunningMeanStd` for
   rewards is 1-d so cheap, but advantage normalization may allocate a
   `(T, num_envs)` tensor each rollout; at 1,280/rank x 90 that's only
   ~440 KiB so probably not the answer.
7. **Allocator slack from non-expandable segments.** Without
   `expandable_segments:True` the caching allocator over-reserves to
   serve future allocations from the same size class. With a workload
   that mixes 33 GiB obs buffers and 132 MiB minibatch acts, fragmentation
   can pin an extra few GiB that shows as "reserved by PyTorch but
   unallocated" (35-360 MiB observed in the OOM logs — small in this
   case, probably not the explanation).

## What we DO know vs what we DON'T

**Know:**

- The README's per-env footprint (~36.9 MiB/env) is consistent with
  the buffer-side delta we see when changing `num_envs`.
- Persistent overhead is roughly constant across the three runs
  (peak - buffer ~ const at 25 GiB).
- The persistent overhead does not scale meaningfully with minibatch
  size in the range we tested.
- `expandable_segments:True` is unavailable on this platform.
- `mixed_precision: true` is enabled in all three runs; we did not
  test `false`.

**Don't know:**

- Which of the suspected components actually dominate the 25 GiB.
- Whether disabling `mixed_precision: true` would *reduce* peak (by
  removing fp16 scratch) or *increase* it (by widening every
  activation tensor 2x). Both are plausible at TS2's obs_dim.
- Whether `RunningMeanStd` is allocating a per-batch standardized obs
  copy that the rollout buffer doesn't account for.
- Whether `torch.compile` for the policy forward is holding onto
  inductor scratch outside the visible CUDA Graphs pool.

## Investigation plan (when revisiting)

1. **Snapshot allocator state at peak.** Add a one-shot
   `torch.cuda.memory_snapshot()` dump immediately before the first
   PPO update completes (just before peak), serialize via
   `torch.cuda._dump_snapshot()`. The snapshot identifies the call
   site of every live allocation. This single artifact will probably
   resolve the question on its own.
   [reference](https://pytorch.org/docs/stable/torch_cuda_memory.html)
2. **Bisect the persistent overhead by feature flag.** With a fixed
   `num_envs=896/rank` (so peak fits), measure peak with each flag
   toggled independently and report the delta:
   - `mixed_precision: false`
   - `normalize_observations: false`
   - `normalize_rewards: false`
   - DDP off (`WORLD_SIZE=1` on a single rank, same num_envs/rank)
   - `torch.compile` off (whatever path enables it currently)
3. **Re-derive the README's memory model.** The current model omits
   model + optimizer + DDP + AMP + RunningMeanStd. Augment the
   `configs/networks/test_structure_2/README.md` budget table with a
   "persistent overhead" row equal to the empirical 25 GiB on these
   cards, and a "hardware-usable" column for 80 GiB vs 92 GiB H100s.
   Document the effective per-rank num_envs ceiling each implies.
4. **Decide whether the overhead is reducible or structural.** Two
   levers worth pricing:
   - Replace per-obs `RunningMeanStd` with per-feature-group
     normalization (groups: inventory, pipeline, lost_sales, scalar).
     Reduces normalizer state by ~10x but is a code change, not a
     config knob. The training_rules contract may already permit
     this; check before proposing.
   - Drop `mixed_precision: true`. At TS2's obs_dim the input GEMM is
     bandwidth-bound, not flops-bound, so AMP may be giving negligible
     speedup while costing memory.

## Where the production target lands today

Until this investigation is done, the working production config is:

- `configs/simulator/gpu_batched_ts2_multigpu.yaml`: global `num_envs: 7168`
  (per-rank 896).
- `configs/training/ppo_small_ts2_multigpu_{fast,scaleout}.yaml`: global
  `minibatch_size: 6144` (per-rank 768), `update_epochs: 2`,
  `mixed_precision: true`.
- Expected per-rank peak: ~62-64 GiB on 80 GiB H100s.

This is **0.58x the README's projected production scale** (7,168 vs
12,288 global num_envs). Reducing the persistent overhead would unlock
the missing 5,120 envs without buying more or larger GPUs.

## Cross-references

- `configs/networks/test_structure_2/README.md` -- README memory
  projection that this document refines.
- `configs/simulator/gpu_batched_ts2_multigpu.yaml` -- current
  production sim config, with inline sizing history.
- `configs/training/ppo_small_ts2_multigpu_fast.yaml` -- diagnostic
  history table in the notes block.
- `configs/training/ppo_small_ts1.yaml` -- the original "PPO update
  phase pins peak" finding at TS1 scale, which extrapolated this
  pattern's existence but underestimated its size at TS2.
- `future-work.md` -- candidate destination for the investigation
  agenda above once it becomes a tracked workstream.
