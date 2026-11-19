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
- For Arena development, record the named `inputs`: `policy_bundle` and optional
  `catalog`. Reference the shared `evaluation/run.sh` settings and
  `evaluation/protocol.yaml`; do not create an evaluator config or choose separate
  scenario, protocol, or runtime settings per experiment. These let the judge
  dispatch the explicit evaluation stage without building a Lab command.
  Label final metrics as pending until its
  generic receipt and successful runner job exist.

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
rounded or abbreviated values. Distinguish training, smoke, and final evaluation
results. Mark missing or incomparable values as unavailable with the reason;
never substitute zero, invent measurements, or present unmatched runs as a fair
comparison. A failed run can report partial measurements and validation outcomes
without claiming final KPIs or successful completion.

For Arena's explicit evaluation stage, the developer owns this report and Arena's
evaluation process writes the receipt independently. The report may leave final
evaluation pending; copying its final numbers is optional. When adding final
metrics, link `evaluation.result_path` from the experiment record and use that
receipt's `metrics` mapping with full numeric values and units. The judge reads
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
