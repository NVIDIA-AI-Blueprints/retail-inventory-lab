# Final Experiment Reports

Write a self-contained Markdown report at the requested report path, normally
`src/<slug>/README.md`; for Arena work use the experiment's `report_md_path`.
Read the approved plan, parent report, implementation, resolved configuration,
and saved run/evaluation artifacts before writing. Use existing evidence; a
report-writing request alone does not authorize new training or evaluation.

Start with an experiment title and use the following six second-level headings
in this order. Keep supporting detail within these sections. Write reports for
failed and incomplete attempts too, making the evidence limits explicit.

## Abstract

Summarize the problem, falsifiable hypothesis, approach, principal measured
result, and outcome in one short paragraph. State when the goal was not met or
the evidence was insufficient. Summarize only results supported below.

## Method

Explain what was tested and how to reproduce it:

- Identify the experiment and parent, the approved plan, and the exact change
  from the parent. State the success criteria before interpreting results.
- Describe the policy and relevant observation, action, graph, and device
  contracts. Reference simulator-owned semantics rather than redefining them.
- Record the code revision and relevant local changes, configuration paths and
  effective overrides, commands, software/runtime context, and hardware used.
- Record the training horizon in simulated days separately from rollout length
  and total transitions. For evaluation, record warmup and measurement days,
  episodes, seeds, scenario, and topology.
- Identify the parent and heuristic baseline, explain how their evaluation
  contexts were matched, and disclose deviations that limit comparison.
- Record the validation tiers actually completed and policy bundle export and
  reload evidence. For a refactor, describe the preservation checks instead of
  implying that training or policy evaluation occurred.
- For policy implementation or training, include the developer's own native
  development evaluation, alongside smoke and reload evidence. Record the
  separate development protocol, seeds, fresh outputs, and matched candidate,
  parent, and heuristic baseline settings. Disclose bounded budgets and missing
  comparisons rather than leaving all measurement to the official stage.
- For Arena handoff, publish the final candidate at
  `<experiment.run_dir_path>/policy-bundle`, normally `runs/<slug>/policy-bundle`.
  Include `policy.py` with `load_policy(bundle_dir)` and all inference assets,
  as regular files in real directories, with no symlinks in the handoff path
  or contents, and record reload evidence for that exported copy. Reference the
  actual shared `evaluation/run.sh` settings and protocol without choosing
  per-experiment official settings. The
  judge dispatches `dispatch_experiment(experiment_id=..., subagent="evaluator")`
  after development, without selecting an input path. Label official metrics
  pending until that process succeeds and publishes its receipt; the developer
  does not run the reserved protocol or finalize the experiment.

Link configurations, checkpoints/bundles, logs, and raw results where they are
used, with reproducible commands rather than only a narrative description.

## Results (KPIs)

Present measured facts in a KPI table. For Arena experiments use the configured
metric definitions supplied with the task or discover them with
`list_experiment_metrics` when available; do not assume a fixed metric catalog.
Keep exact metric keys, units, and optimization directions visible. Include
simulator cost and service KPIs when evaluated, rather than training reward alone.

For each KPI include the candidate value, parent and baseline values when
available, the comparison delta, and a link to the source evaluation artifact.
Label absolute versus relative deltas, percentage points versus percentages,
and whether higher or lower is better. Include sample counts and the dispersion,
confidence intervals, or tail-risk summaries actually produced by evaluation.

Keep the full numeric values needed by Arena visible even when also displaying
rounded or abbreviated values. Distinguish training, smoke, development, and
official evaluation results. Mark missing or incomparable values as unavailable with the reason;
never substitute zero, invent measurements, or present unmatched runs as a fair
comparison. A failed run can report partial measurements and validation outcomes
without claiming final KPIs or successful completion.

Include warmup days, measurement days, and episode count beside each comparison.
Total cost is cost per measured trajectory, averaged across episodes. Do not
rank a 42-day cost against a 365-day cost or describe such a difference as a
policy improvement. Match the development windows or mark the runs incomparable.

For Arena's explicit evaluation stage, the developer owns this report and must
include development results before the frozen handoff. Arena's official process
writes its receipt independently. The report may leave official evaluation
pending; that is separate from missing development measurements. Copying official
numbers into the report is optional. When adding official metrics, link the `result_path` in the completed evaluator job's JSON final response and use that
receipt's `metrics` mapping with full numeric values and units. Link its
`settings.json` when discussing effective settings;
receipt `metadata.settings` records the scenario, horizon, device, environment
count, policy seed, protocol path, and protocol hash. Use receipt input hashes
to identify the policy and evaluation files. The judge reads
the receipt as the authoritative source for final metrics. Do not promote
development-only metrics or manually author a substitute receipt. If the
candidate or protocol changes, the revised inputs require another evaluation
before final results are valid.

## Learnings

Explain what the evidence teaches about the hypothesis, policy behavior, and
tradeoffs. Separate observations from proposed explanations. Record failed
approaches, unexpected behavior, limitations, and remaining uncertainty. Relate
each material learning to a result or artifact; avoid causal claims the experiment
cannot support.

## Conclusions

Answer whether the hypothesis and success criteria were supported. State the
recommended next decision and its justification: retain the parent, adopt the
candidate, revise the approach, or gather specific missing evidence. A negative
result is useful when it explains what failed and why. Writing this section does
not itself change Arena state or authorize another run.

## References

List the approved plan, parent/baseline reports, relevant implementation and
configuration files, evaluation outputs, and any external methods or documentation
actually used. Use links relative to the report where possible and identify run
IDs or revisions where needed. Every quantitative claim should be traceable to
saved evidence through its inline link or reference; do not invent citations.
