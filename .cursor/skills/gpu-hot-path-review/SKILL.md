---
name: gpu-hot-path-review
description: Review simulator and training-adjacent changes for hidden synchronization, CPU fallbacks, per-step allocations, and violations of the repo's GPU-first rules. Use when touching sim, policies, envs, rollout, or performance-sensitive training code.
---

# GPU Hot Path Review

## Purpose

Use this skill for performance-focused reviews of code that runs every step or every rollout.

This repo is GPU-first and simulator-first.
The main job is to preserve:
- on-device execution
- thin wrappers
- stable simulator semantics
- scalable rollout throughput

## Read First

Always read:
- `docs/agent_governance.md`
- `docs/math_appendix.md`
- `docs/simulator_tests.md`

Read these when relevant:
- `docs/training_rules.md`
- `docs/future-work.md`
- `code-review.md`

Focus especially on:
- `src/inventory_lab/sim/transition.py`
- `src/inventory_lab/sim/rollout.py`
- `src/inventory_lab/sim/rationing.py`
- `src/inventory_lab/sim/buffers.py`
- `src/inventory_lab/policies/ss_policy.py`
- `src/inventory_lab/envs/vec_env.py`
- `src/inventory_lab/training/ppo.py`

## When To Use

Use this skill when changing:
- simulator step logic
- rollout loops
- baseline policy hot paths
- observation or action construction
- batched KPI or cost computation
- PPO rollout collection
- device placement logic
- performance-sensitive shape handling

## Mandatory Classification

Before reviewing or editing, state which MDP elements change:
- state variables
- decision variables
- exogenous information
- transition function
- objective function

If that is unclear, stop.
Do not treat a performance change as "just optimization" if it alters semantics.

## Review Checklist

### Hidden Sync Points

Look for:
- `.item()`
- `.cpu()`
- `.numpy()`
- Python truth-value checks on CUDA tensors
- `.any()` or `.all()` used in Python branching in hot loops
- `torch.where(...)` patterns that force data-dependent host decisions

### CPU-Side Drift

Reject or question:
- Python loops over environments in the hot path
- repeated host-device transfers during rollout generation
- wrapper-owned transition or reward logic
- logging that synchronizes every step

### Allocation Pressure

Look for:
- per-step `zeros_like`, `clone`, or tensor creation that could be reused
- missed use of preallocated buffers
- repeated shape transforms that could be hoisted out of the loop
- dense temporary tensors that scale badly with `B`, `E`, `K`, or `L_max`

### Shape and Sparsity Awareness

Call out any logic where:
- `|F|` grows faster than expected
- dense `E x K` tensors dominate memory despite sparse eligibility
- larger networks could behave differently from the baseline graph
- rollout storage or policy output scales poorly with topology size

### Thin Wrapper Rule

Verify that:
- simulator semantics stay in `sim/`
- `envs/` exposes simulator outputs but does not redefine them
- training code consumes simulator semantics rather than rewriting them

## Required Validation After Changes

If the hot path changed, run or specify:
- relevant unit tests
- one seeded smoke rollout
- one throughput-sensitive check
- scaled validation if larger-network behavior could differ from baseline

Do not claim performance improvement without measurement.

## Findings Format

Order findings by severity:
- high
- medium
- low

For each finding include:
- affected file or symbol
- why it matters on GPU
- whether it risks correctness, throughput, or both
- the smallest safe fix

If no findings are found, say so explicitly and mention any remaining unmeasured risks.

## Stop Conditions

Stop and escalate if:
- the optimization would change simulator semantics
- wrapper code starts becoming the source of truth
- the change introduces CPU-heavy logic without measurement
- tensor shape growth makes the current dense design questionable and unacknowledged
