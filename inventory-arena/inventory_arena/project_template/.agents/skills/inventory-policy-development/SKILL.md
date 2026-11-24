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
- The developer owns policy implementation, training, native development
  evaluation, matched development comparisons, and the evidence report.
- When Arena is used, it owns experiment and worker lifecycle state. Do not
  recreate that lifecycle in policy code. Direct local development and checks
  remain valid when requested; recording validation evidence is not Arena state.
- After the developer freezes the candidate and reports development results,
  Arena dispatches official evaluation through a deterministic process, and a
  read-only judge reviews a valid result for integrity.
  The project runner owns that evaluation's settings and receipt. The developer
  does not run reserved official seeds, write official receipts, or finalize the
  experiment. No evaluator agent is involved.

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
5. Export and reload the deployable bundle, then run native development
   evaluation yourself. Use development seeds and fresh output paths separate
   from the official protocol and its reserved seeds.
6. Compare the candidate with its parent and an appropriate heuristic baseline
   under matched development settings. Disclose bounded horizons and incomplete
   comparisons; total costs from different measurement windows are incomparable.
7. Record the development results and limitations, freeze the handoff bundle,
   and finish your job; Arena then dispatches official evaluation. Tune using
   development evidence, keeping the reserved official protocol out of
   candidate selection.

For Arena work, read the actual `evaluation/run.sh` and its protocol to identify
the shared official settings and reserved seeds. Do not choose per-experiment
official settings or change that shared protocol to accommodate a candidate.
Publish the final candidate at `<experiment.run_dir_path>/policy-bundle`,
including `policy.py` with `load_policy(bundle_dir)` and all inference assets.
Use a real directory with regular files and real subdirectories throughout
the handoff path and contents. Export or copy the final assets, including any
nested linked assets, into place; the default runner rejects symlinks even within the project.
Track the actual exported files using the project's Git LFS rules as applicable.
Record that fixed handoff and reload evidence in the report. Arena dispatches
the evaluator when the developer job completes; manual evaluation uses
`dispatch_experiment(experiment_id=..., subagent="evaluator")`, and
managed developer work uses the same tool with `subagent="developer"` and optional
`message` and `thread_id`. The message joins the shared experiment conversation
alongside worker final responses and judge replies. Workers receive that history;
the code evaluator ignores it. These lifecycle calls belong to Arena, the
manager, and the judge, not the developer's policy code.

The development report must include the developer's own native measurements.
It may leave official evaluation pending. Final Arena metrics come from the
official process receipt; the judge reads it independently, so copying official
metrics into the report is optional. A failed or invalid evaluation, or a judge
send-back, resumes the developer with the error or feedback in the
conversation: fix the cause, update the bundle and report, and finish again.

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
