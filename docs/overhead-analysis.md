# TS2 8-GPU Memory Overhead Analysis

Compatibility and diagnostic note for `test_structure_2` production-scale
training. This is not governance; `docs/agent_governance.md`,
`docs/math_appendix.md`, and `configs/networks/test_structure_2/README.md`
remain the authority for simulator and network contracts.

## Resolved Finding

The apparent TS2 "persistent overhead" was a real memory bug:
`RolloutBuffer.get_batches` eagerly materialized every PPO minibatch into a
Python list. At TS2 scale, fancy-indexed observation/action minibatches are new
tensors, so the list pinned roughly 42 GiB per rank for the full PPO update.

The fix is to make `get_batches` yield one minibatch at a time. With only one
minibatch live, the 8-GPU TS2 target can use the README production sizing:

- Global `num_envs=12288`, or 1536 envs per rank on 8 GPUs.
- Global `minibatch_size=6144`, or 768 samples per rank.
- `rollout_length=90`, `update_epochs=2`, `mixed_precision=true`.
- Expected peak after the fix: about 63-66 GiB per 80 GiB H100 rank.

## Diagnostic Signature

The pre-fix OOM signature was unusual:

- Reducing per-rank `num_envs` from 1536 to 1280 barely changed peak memory.
- Reducing per-rank minibatch from 768 to 384 barely changed peak memory.
- OOM stayed near 75 GiB allocated because all minibatches were retained
  simultaneously.

For TS2 at 1280 envs per rank, `T=90`, and minibatch 768:

- samples per rollout: 115200
- minibatches: 150
- one observation minibatch: about 262 MiB
- pinned observation minibatches: about 38 GiB
- pinned action minibatches: about 3.4 GiB

This explained the missing memory and matched the OOM trace.

## Current Cross-References

- `configs/networks/test_structure_2/README.md` records the TS2 dimensions and
  production memory budget.
- `configs/simulator/gpu_batched_ts2_multigpu.yaml` sets the 8-GPU simulator
  budget and summarizes the fix.
- `configs/training/ppo_small_ts2_multigpu_fast.yaml` and
  `configs/training/ppo_small_ts2_multigpu_scaleout.yaml` use the post-fix
  minibatch settings.
- `configs/experiments/ts2_multigpu_fast_experiment.yaml` and
  `configs/experiments/ts2_multigpu_scaleout_experiment.yaml` are the default
  TS2 DDP gates.

## Remaining Questions

If TS2 memory pressure reappears, collect allocator evidence before changing
budgets:

1. Capture `torch.cuda.memory_snapshot()` around the first PPO update peak.
2. Compare runs with `mixed_precision`, observation normalization, reward
   normalization, DDP, and policy compilation toggled independently.
3. Update `configs/networks/test_structure_2/README.md` if model, optimizer,
   DDP, AMP, or normalizer state becomes a meaningful budget row.

Do not remove this file while configs reference it; keep it as the durable
pointer to the resolved minibatch-list materialization bug.
