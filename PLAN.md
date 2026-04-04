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
