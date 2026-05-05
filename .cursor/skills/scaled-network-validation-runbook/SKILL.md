---
name: scaled-network-validation-runbook
description: Validate larger network changes against this repo's simulator, graph, and experiment standards. Use when changing graph compilation, topology CSVs, experiment wiring, scaled scenarios, or any change that could affect larger N, E, K, or |F|.
---

# Scaled Network Validation Runbook

## Purpose

Use this skill when a change may affect larger maintained scenarios, especially
`test_structure_1` or `test_structure_2`.

The goal is to catch:
- graph shape regressions
- config-wiring mismatches
- scaled rollout failures
- hidden throughput or memory regressions

This repo's rule is not "baseline only". When scaled-network behavior is in
scope, validate the baseline structure and every maintained scaled scenario, or
cite a full-suite run that covered them in the same environment.

## Read First

Read these before validating:
- `docs/agent_governance.md`
- `docs/simulator_tests.md`
- `PLAN.md`
- `README.md`

If the change touches simulator semantics, also read:
- `docs/math_appendix.md`

If the change touches experiment wiring, also read:
- `docs/config_schema.md`
- `src/inventory_lab/config/experiment.py`

## When To Use

Use this skill when changing:
- `src/inventory_lab/graph/`
- `configs/networks/`
- `configs/experiments/`
- `configs/demand/`
- `configs/lead_times/`
- `configs/costs/`
- `configs/policies/`
- `src/inventory_lab/sim/`
- `tests/performance/test_ts1_structure.py`
- `tests/performance/test_ts2_structure.py`
- `tests/unit/test_graph_compiler.py`
- `tests/unit/test_config.py`

## Validation Workflow

1. Identify whether the change affects:
- graph compilation
- simulator transition semantics
- config consistency
- rollout memory/shape behavior
- baseline policy behavior

2. Always check the maintained scaled scenario:
- baseline structure
- `configs/networks/test_structure_1`
- `configs/experiments/ts1_experiment.yaml`
- `configs/networks/test_structure_2`
- `configs/experiments/ts2_experiment.yaml`

3. Run the most specific tests first.
Default scaled-network checks:
- `uv run python -m pytest tests/unit/test_graph_compiler.py`
- `uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py`

If `uv run python -m pytest -v` passed with the required hardware visible, cite
that full-suite result instead of rerunning the explicit scaled paths.

4. If graph or experiment wiring changed, include:
- the relevant `tests/unit/test_config.py` consistency coverage
- at least one explicit scaled rollout-oriented check

5. If the hot path changed, include one throughput-sensitive check.
Do not claim performance is unchanged unless you checked it or clearly say it is unverified.

## Required Questions

Before signing off, answer:
- Does the baseline graph still pass?
- Do `test_structure_1` and `test_structure_2` still pass?
- Did `N`, `E`, `K`, `N_ret`, or `|F|` change intentionally?
- Could the change behave differently on the larger graph than on baseline?
- Is there any remaining uncertainty around memory, reproducibility, or throughput?

## Reporting Format

Report:
- tests run
- tests not run
- known gaps
- whether semantics remain uncertain
- whether throughput remains uncertain

If only baseline was tested for a scaled-sensitive change, call that out as a gap.

## Stop Conditions

Stop and escalate if:
- topology semantics are unclear
- the compiled graph contract is underspecified
- a scaled scenario loads piecemeal but not as a full experiment
- the change passes baseline but fails or is untested on a maintained scaled
  scenario

## Repo-Specific Notes

Follow `docs/simulator_tests.md`:
- use explicit test paths when needed
- do not assume marker-based smoke coverage includes the scaled scenario
- cite full-suite coverage instead of rerunning scaled paths when the full suite
  was already run in the same environment
- run or specify at least one scaled rollout-oriented check when larger `N`, `E`, `K`, or `|F|` may stress shapes or memory differently from baseline
