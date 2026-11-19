---
name: inventory-policy-development
description: Developer guidance for implementing, reviewing, training, and evaluating inventory policies with Inventory Lab, and writing final experiment reports. Use for policy hypotheses, observation/action/model design, TorchRL integration, experiment configuration and native API usage, portable policy bundles, proof-of-life validation, fair comparison with parent and baseline policies, or documenting completed and failed experiments. Do not use for installing Inventory Lab or managing experiment lifecycle and orchestration.
---

# Inventory Policy Development

Develop policy candidates without duplicating simulator semantics or experiment
orchestration. Use the execution context requested by the user; this skill does
not require Arena for direct developer work.

## Configuration and Common Operations

Read [configuration.md](references/configuration.md) when setting up a run or
changing configuration. It explains scenario, policy, runtime, training, and
evaluation ownership; native loading and schema validation; runtime resolution;
and how to find maintained entry points. Use public Inventory Lab APIs where their
behavior fits instead of duplicating their schemas or simulator semantics.

Before launching, explicitly provide the number of days to simulate. State the
training episode horizon and, when evaluating, warmup plus measurement days.
Keep episode days distinct from rollout length and total training transitions,
and record the effective values with the run evidence.

For Python implementation and readability work, also use
[python-development](../python-development/SKILL.md). Keep custom training code
with its experiment and only genuinely useful shared code in
`src/common/`.

## Ownership Boundary

- Inventory Lab owns topology, state transitions, demand, lead times, costs,
  rewards, constraints, and KPIs.
- Policy code owns the mapping from observations to valid actions.
- The training framework owns collection, losses, optimization, and checkpoints.
- The developer owns policy implementation, technical investigation,
  validation, and artifact production.
- When Arena is used, it owns experiment and worker lifecycle state. Do not
  recreate that lifecycle in policy code. Direct local development and checks
  remain valid when requested; recording validation evidence is not Arena state.
- Arena's built-in evaluation process invokes the configured project runner
  with the root `evaluation/` directory and named inputs after development. The
  installed Inventory Lab adapter executes the native CLI; projects can customize
  it for remote execution. No evaluator agent is involved. Development owns candidate
  changes and the report; evaluation writes native artifacts and a generic receipt.

## Workflow

1. Inspect the parent policy, its evaluation context, and the closest maintained
   example under `examples/`.
2. For a new policy or numerical change, state one falsifiable hypothesis and
   the expected operational effect. For a refactor, identify the existing behavior
   that must be preserved rather than inventing a new policy hypothesis.
3. Implement the smallest candidate that tests it using public Inventory Lab
   APIs. Keep simulator semantics in the library.
4. Match validation to the change. New numerical recipes progress through
   focused checks, CPU smoke, production-shape launch smoke, and a serious run.
   A readability refactor can use focused checks, local smoke, and comparison
   with pre-change artifacts; do not require full retraining merely for cleanup.
5. For a policy candidate, export and reload the deployable bundle before evaluation.
6. Evaluate a candidate under the parent's evaluation context and compare it
   with both its parent and an appropriate heuristic baseline.
7. Tune only after the candidate demonstrates full-run proof of life.

For Arena development, record the project-relative `policy_bundle` input and
optional `catalog` input. These let the judge dispatch the explicit Evaluation
stage. The root `evaluation/` directory owns the project-wide settings and
protocol. Keep `SCENARIO`, `HORIZON`, `DEVICE`, `NUM_ENVS`, `POLICY_SEED`, and
`PROTOCOL` constants in `evaluation/run.sh`; it passes them to
`evaluation/evaluate_inventory_lab.py` as CLI flags. The installed protocol
uses 90 warmup days and 365 measurement days, for a 455-day horizon. Do not
create an evaluator configuration file or supply scenario, protocol, or runtime
settings per experiment. Arena hashes the whole evaluation directory and inputs
without interpreting Lab settings.
Smoke and development measurements remain useful validation evidence;
the final Arena metrics come from that stage's persisted evaluation receipt.
The report may leave final evaluation pending. The judge reads the receipt
independently, so copying final metrics into the report is optional.

## Required Evidence

For experiment runs, write the report to the user-specified path or the path
supplied in an Arena developer prompt; otherwise use `src/<slug>/README.md`.
Keep implementation under `src/<slug>/` and generated evaluation artifacts
under `runs/<slug>/`. For refactors, report the affected checks and their limits
without implying that a new training run or policy comparison occurred.

Read [experiment-report.md](references/experiment-report.md) before writing or
reviewing a final experiment report. It owns the report layout and evidence
requirements: Abstract, Method, Results (KPIs), Learnings, Conclusions, and
References, in that order. Use it for both successful and failed experiments.

Local smoke and launch readiness are not proof of life. Proof of life requires a
completed serious run and comparable evaluation results.

## References

- Read [experiment-report.md](references/experiment-report.md) for final report
  structure, KPI tables, evidence links, and conclusions.
- Read [configuration.md](references/configuration.md) for configuration ownership,
  loading, runtime setup, simulation-day units, and common commands.
- Read `references/policy-design.md` when changing observations, actions, model
  structure, graph handling, or training integration.
- Read `references/validation-and-evaluation.md` when testing, exporting,
  evaluating, comparing, or deciding whether to tune a candidate.
- Use the separate `run-slurm-cluster` skill for remote Slurm execution.
