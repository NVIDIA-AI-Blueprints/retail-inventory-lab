# Learning Config Findings

Date: 2026-05-05

This note records TS1 multi-GPU PPO configuration findings from the recent
8-GPU training runs. These are training and execution findings only. They do not
change simulator state, transition, feasibility, cost, reward, KPI, demand,
lead-time, or network semantics.

## Source Runs

- `ts1-multigpu-scaleout-20260505-213629`
- `ts1-multigpu-my-run1-repro-20260505-224043`
- `ts1-multigpu-my-run1-r90-globalbatch-20260505-230711`
- `ts1-multigpu-my-run1-r90-4x-klguard-20260505-233252`

## Key Findings

- High raw GPU utilization is not the same as best objective improvement. The
  scaleout run kept GPUs highly saturated, but its very large rollout batches
  produced fewer policy iterations per wall-clock minute and plateaued near the
  mid-6M cost range.
- The r90 global-batch run learned faster in wall-clock time despite low memory
  use because it preserved the smaller, more frequent optimizer dynamics of the
  successful my-run-1 shape. At update 1000 it reached cost 6.392M and fill
  0.973.
- The r90 global-batch run was also too aggressive without a KL guard. Just
  before eval update 1100, PPO KL jumped to 23.4216 with clip fraction 0.876.
  The next eval regressed to cost 11.805M and fill 0.584.
- The same r90 global-batch run recovered after the destructive policy jump,
  reaching cost 6.899M at update 1200, cost 6.379M at update 1300, and cost
  6.215M with fill 0.974 at update 1400. That recovery makes the optimizer
  shape promising, but the unguarded variant should not be treated as stable.
- The best next step is to scale the fast r90 global-batch shape up moderately,
  not return directly to the earlier scaleout shape. A 4x scale-up should
  improve GPU utilization while preserving 180 gradient steps per PPO update.
- A PPO `target_kl` guard is now justified. The old no-`target_kl` setting was
  useful for exploration, but the observed KL spike shows that the smaller r90
  batch needs trust-region protection.
- The 4x r90 KL-guarded run completed cleanly and is the best stable 8-GPU
  result so far. It finished 1800 updates in 2026.8 seconds at 5.238M steps/s,
  with final eval cost 6.085M and fill 0.967. This beat the scaleout run's best
  logged cost of 6.337M while avoiding the unguarded r90 collapse.

## Compared Shapes

- Scaleout run:
  `num_envs=229376`, `rollout_length=90`, `minibatch_size=180224`,
  `update_epochs=2`, about 20.64M global env steps per update, and about 230
  gradient steps per update. This shape has strong hardware throughput but
  slower policy iteration.
- Per-rank my-run-1 reproduction:
  `num_envs=131072`, `rollout_length=64`, `minibatch_size=262144`,
  `update_epochs=4`, about 8.39M global env steps per update, and about 128
  gradient steps per update. This was a useful middle point but did not clearly
  outperform the newer r90 shape.
- R90 global-batch reproduction:
  `num_envs=16384`, `rollout_length=90`, `minibatch_size=32768`,
  `update_epochs=4`, about 1.47M global env steps per update, and 180 gradient
  steps per update. This shape improved fastest in wall-clock time but produced
  destructive KL outliers.
- 4x r90 global-batch with KL guard:
  `num_envs=65536`, `rollout_length=90`, `minibatch_size=131072`,
  `update_epochs=4`, `target_kl=0.08`, about 5.90M global env steps per update,
  and 180 gradient steps per update. This shape preserved the useful optimizer
  dynamics, raised GPU utilization, and completed stably.

## Recommended Config

The best validated stable variant is the 4x r90 global-batch KL-guarded run:

- Experiment:
  `configs/experiments/ts1_multigpu_my_run1_r90_4x_klguard_experiment.yaml`
- Simulator:
  `configs/simulator/gpu_batched_ts1_multigpu_my_run1_r90_4x_klguard.yaml`
- Training:
  `configs/training/ppo_small_ts1_multigpu_my_run1_r90_4x_klguard.yaml`

Validated values:

- `num_envs: 65536`
- `rollout_length: 90`
- `minibatch_size: 131072`
- `update_epochs: 4`
- `total_steps: 10616832000`
- `lr: 2.0e-4`
- `lr_schedule: constant`
- `entropy_coef: 0.005`
- `log_std_max: 1.5`
- `target_kl: 0.08`

At WORLD_SIZE=8, this gives 8192 envs per rank and 16384 minibatch samples per
rank. Each PPO update consumes 5,898,240 global env steps, and 10,616,832,000
total steps gives exactly 1800 PPO updates.

Observed final result:

- Final eval: update 1800, cost 6.085M, fill 0.967.
- Runtime: 2026.8 seconds for 10.617B env steps.
- Throughput: 5.238M steps/s overall.
- Artifacts: checkpoint `checkpoint_001800.pt` and `manifest.json` saved.
- Grade: A-; best stable 8-GPU configuration observed so far, but still short
  of the historical 5.9M target and 97.7% fill rate.

## Watch Criteria

- Prefer the 4x KL-guarded run over the unguarded r90 run. It was slightly
  slower than the unguarded run's best transient objective, but it avoided the
  destructive collapse and finished cleanly.
- If GPUs remain meaningfully underutilized and the 4x run keeps the objective
  curve healthy, try an 8x variant next:
  `num_envs=131072`, `minibatch_size=262144`, `rollout_length=90`,
  `update_epochs=4`, and `target_kl=0.08`.
- If the 4x run still shows repeated large-KL events or eval collapses, keep the
  4x batch shape but reduce `lr` from `2.0e-4` to `1.5e-4`.
- The 4x run showed frequent late `kl_stop` events, but they were protective
  rather than harmful. The next single-change experiment should keep the 4x
  shape and relax `target_kl` from `0.08` to `0.10`.

## Current Interpretation

The objective appears most sensitive to optimizer dynamics, not raw samples per
second. The current best hypothesis is that TS1 PPO benefits from episode-aligned
rollouts, frequent policy updates, and enough batch size to avoid destructive
policy jumps. The 4x r90 KL-guarded config is now the best stable point on that
frontier. The next search direction is a narrow trust-region relaxation
(`target_kl=0.10`) before changing rollout size, minibatch size, or learning
rate.
