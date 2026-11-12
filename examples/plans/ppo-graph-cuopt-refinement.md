# PPO cohort/refill refinement — retained experiment plan

This is a portable summary of the approved historical plan and material amendments. It is not a new authorization to repeat the full campaign. The original plan hash and code revision are retained in [provenance](../src/ppo-graph-cuopt-refinement/assets/provenance.json).

## Objective, protocol, and amendments

Test whether adaptive replenishment controls improve on the fixed reported cuOpt parent mean of 19,391,849.6796875 CU. The 5% target is <=18,422,257.195703125 CU; the conditional interval criterion also treats the parent mean as fixed. The parent is a 256-row validation result, not a matched reserved evaluation.

The approved total budget was twelve elapsed hours across research, training, validation, and finalization. Important amendments rejected the original horizon-dependent terminal objective, quarantined its checkpoints, and required causal business observations and continuing-task bootstrapping. Failed forecast-arrival allocation maps were also excluded. These superseded paths are not retained as runnable examples.

The selected path uses 157 cohort observations, 54 latent controls, a fixed three-pass refill allocator, and daily native simulator reward. The selected continuation loads the trace-a-0512 ancestor with fresh Adam state: 512 updates, 128 environments, rollout 256, gamma 0.999, GAE lambda 0.99, reward `(51700-native_cost)/20000`, 64 critic-only updates, then actor learning rate 3e-5. Administrative episode cutoffs use the recorded 1400..2800-day streams and bootstrap from the actual next physical observation. Training has no day-180 reward switch or metric reset.

Independent validation selected discount-a-0512 before the 1,000-row final test (180 warmup + 365 measured days, GB300). Separate 32/eight-row fresh-process diagnostic replay passed. The final 3.856797% descriptive improvement missed the 5% target. Preserve the recorded SUCCESS lifecycle status while explicitly reporting the negative target result. The repository supports the selected continuation, not every historical exploration branch.

## Current reproduction scope

Use the commands, prerequisites, and output paths in the [experiment report](../src/ppo-graph-cuopt-refinement/README.md). Run bounded compatibility checks first; write all new results to fresh directories under `runs/`. Full historical numbers remain evidence from the recorded revision and hardware, not promises about a current-device rerun. Inventory Lab remains authoritative for scenario, transitions, feasibility, and KPIs.
