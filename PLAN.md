# Phased Development Plan

GPU-native tensorized simulator for multi-echelon inventory control.
Scoped to the baseline-structure scenario (1 supplier, 2 warehouses, 2 retailers, 7 edges, 10 SKUs), (s,S) baseline, centralized MLP, single-GPU.
Primary audience: Claude, as a working document to guide implementation sessions.

**Build order follows `CLAUDE.md`:** config schema, graph-to-tensor compilation, batched simulator state, transition kernel, demand and lead-time modules, cost and KPI accounting, baseline policies, vectorized environment interface, RL training integration, experiment orchestration.

## Current Phase

**Milestone 4 complete.** All phases through 4D are merged.

Update this marker as each phase is merged into `main`. When a phase is complete and merged, prefix its heading with `[DONE]`. This file is the single source of truth for which phase is active.

# Execution Rules

## General workflow
- Complete exactly one phase at a time.
- Do not begin the next phase until the current phase is merged into `main` with passing tests.
- Only change files required for the current phase.
- If a prerequisite is missing, stop and explain it before proceeding.

## Branching
- Branch name format: `phase-<N>-<short-name>` (from latest `main`)

## Commits
- Commit message format: `phase-<N>: <what changed>`

## Pull requests
- PR title format: `Phase <N>: <phase title>`
- PR body: summary, files changed, test plan, risks/follow-ups.

## Merge process
- Rebase onto latest `main`, prefer squash merge.
- After merge: switch to `main`, pull, delete branch, update Current Phase marker, prefix heading with `[DONE]`, create next branch.

---

## Milestone 1: Simulator Core [DONE]

## Milestone 2: Baseline Evaluation [DONE]

## Milestone 3: RL Integration [DONE]

## Milestone 4: Experiment Orchestration [DONE]

---

## TODOs

### Performance: Investigate `torch.compile` for transition kernel
- `torch.compile` is applied to the MLP policy in PPO training but not to the transition `step()` function, which is called thousands of times per rollout.
- The step function consists of sequential element-wise operations (scatter_add, arithmetic, clamp, where) that are strong candidates for kernel fusion.
- May require adaptation for in-place operations and generator-based RNG.
- Profile before/after with `torch.profiler` to measure actual gain on H100.
- Start with the rollout loop in `run_rollout()` since it has a simpler call graph than the PPO training loop.

### Regularization: Reduce PPO overfitting
- **Reduce update epochs**: `update_epochs` is currently 6. Reducing to 3-4 limits how many gradient steps are taken on the same rollout data — the most common fix for PPO overfitting.
- **Increase entropy coefficient**: `entropy_coef` is currently 0.01. Raising to 0.02-0.05 prevents the policy from collapsing to a narrow action distribution too early. Consider an entropy schedule (high early, decay later).
- **Tighten clip ratio**: `clip_ratio` is currently 0.2. Reducing to 0.1-0.15 constrains per-update policy change. Most impactful when combined with high `update_epochs`.
- **Target KL early stopping**: Monitor approximate KL each inner epoch and stop the update loop early if KL exceeds a threshold (e.g., 0.01-0.02). Prevents large policy changes even when clipping is insufficient.
- **Separate policy and value networks**: Currently `shared_backbone: true`. Value-function loss gradients can distort policy feature representations. Separate backbones for policy and value heads avoid this interference.
- **Reduce network capacity**: `[256, 256]` with 121 obs dims / 37 action dims gives ~100K parameters. Smaller networks (`[128, 128]` or `[64, 64]`) generalize better.
- **Weight decay**: Add small `weight_decay` (e.g., 1e-4) to Adam as L2 regularization on weights.
