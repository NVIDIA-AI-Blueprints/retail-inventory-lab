# Validation and Evaluation

## Validation Ladder

For a new policy or numerical training change, advance only when the previous
tier passes. For a behavior-preserving refactor, use the affected focused checks
and local smoke, compare relevant saved artifacts, and state the limits of that
evidence; full retraining is not required for a formatting or readability pass.

Before each run, state the training horizon in simulated days and the evaluation
warmup/measurement windows. See [configuration.md](configuration.md) for input
ownership, units, and loading patterns.

The policy validation tiers are:

1. Focused unit tests for shapes, masks, bounds, serialization, and deterministic
   behavior.
2. Tiny CPU smoke covering environment creation, rollout, one optimization
   update, checkpointing, bundle export/reload, and evaluation.
3. Production-shape launch smoke covering realistic topology and tensor shapes
   on the intended device.
4. A completed training run at the agreed budget, followed by native development
   evaluation and an appropriate matched candidate/parent/baseline comparison.

CPU smoke proves wiring. A GPU or Slurm launch smoke proves launch readiness.
Neither proves the policy can learn or outperform a baseline.

Watch for NaN or infinite values, invalid actions, silent broadcasting, wrong
device placement, nondeterministic reloads, missing gradients, exploding losses,
and throughput or memory regressions.

## Developer-Owned Evaluation

When implementing or training a candidate, run native evaluation yourself;
exporting a bundle and leaving all measurements to the official stage is not a
complete development handoff. Use the Inventory Lab evaluator CLI or maintained
example entry points, with simulator-owned KPIs and the reloaded candidate.
Run smoke checks first, then choose development measurement depth appropriate to
the agreed training budget and decision. A bounded run can demonstrate wiring
and reveal a poor candidate without establishing production policy quality.

Keep development protocols and seed labels separate from reserved official
evaluation. Store development outputs under fresh, clearly named paths such as
`runs/<slug>/development/<run-id>/`; never claim the official attempt's output
directory or overwrite an official receipt. Check the project's actual
`evaluation/run.sh` and referenced protocol to identify the reserved settings.
Do not run those official seeds for tuning, checkpoint selection, or validation.

Compare the candidate with its direct parent and an appropriate heuristic such
as `(s, S)` under the same development protocol. Reuse saved baseline evidence
only when its scenario, measured window, seeds, grouping, code, and metric
definitions match; otherwise run a matched development baseline within the
agreed scope or identify the missing comparison explicitly.

## Fair Comparison

Hold constant:

- scenario and topology;
- horizon, warmup, demand samples, and episode count;
- seed policy or paired random streams;
- cost, constraint, and KPI definitions;
- evaluation code and bundle-loading path.

State the warmup and measurement windows separately, with episode count,
device, batch grouping, and seed labels for every comparison. Total cost is
cost per measured trajectory, averaged across episodes. A 42-day total cannot
be ranked against a 365-day total. Daily normalization can explain scale but
does not correct differences in warmup, random streams, or evaluation context.

Report simulator-owned KPIs rather than training reward alone. At minimum,
include total cost, fill rate, and service level when available. Include
dispersion and tail-risk summaries such as standard deviation, VaR, or CVaR when
the evaluation configuration produces them.

Distinguish measured facts from interpretation. A candidate is ready for tuning
only after a serious run completes, its bundle reloads, and matched evaluation
shows a credible signal or yields a specific learning result worth refining.

## Official Evaluation After Frozen Handoff

For Arena work, finish the development report with native development results,
limitations, and reload evidence for the final candidate at
`<experiment.run_dir_path>/policy-bundle`, normally `runs/<slug>/policy-bundle`.
A plain `policy.py` with `load_policy(bundle_dir)` and all inference assets is
sufficient; legacy manifests remain supported. Export a real directory of
regular files and real subdirectories, with no symlinks in the handoff path or
contents. Verify the copied/exported candidate reloads with its nested assets.
Leave official metrics pending.
Arena then dispatches the evaluator without selecting input paths, and a
read-only judge reviews a valid result. Manual evaluation uses
`dispatch_experiment(experiment_id=..., subagent="evaluator")`, and developer
jobs use that same tool with `subagent="developer"` and
optional `message` and `thread_id`. Messages become part of the experiment
conversation shared with workers and the judge; evaluation ignores its prose.
Dispatch and finalization remain
Arena, manager, and judge work.

The official worker is a deterministic process. The default adapter hashes the root
`evaluation/` directory and fixed policy folder, excluding prior `eval/` outputs
and caches. The project runner uses its shared settings and collects the complete
results; the default Lab adapter writes native artifacts and the generic receipt.
Developer runtime settings are not inherited. Do not choose per-experiment
official settings, run the reserved protocol yourself, create a substitute
official receipt, or finalize the experiment.

Read the completed evaluator job's JSON response and its `result_path` receipt when official
results are available. Each attempt keeps `settings.json` and `native/` beside
the receipt under `policy-bundle/eval/<request-id>/`. The receipt's
`metadata.settings` records the effective values and protocol hash; input
hashes identify the policy and evaluation files.
Any later candidate or evaluator changes require a new official evaluation
attempt, preserving previous attempts.
