# GNN route-feature repair: 10 nodes, 2,000 SKUs

## Authorization and scope

The user approved restarting experiment
`experiment-8a7533b6-b093-4501-b7a2-a9bd737576ff` on 2026-10-16, fixing the
normalization/route-distinction defect, and focusing on
`retail_10n_2000sku_v1`. Dispatch immediately through Arena. The old cuOpt
completion dependency has been satisfied and no longer gates execution.

This plan supersedes the [first-phase plan](history/gnn-phase1.md). Preserve its
report, bundles, immutable configurations and evidence under
`runs/gnn/20261016-gnn/`. Before editing the existing report, archive its exact
contents in the new run directory. Implementation remains in `src/gnn/`, configs
in `configs/`, new evidence in a fresh `runs/gnn/<run-id>/`, and the full current
report at `src/gnn/README.md`, with links to historical results.

**Hard resource ceiling: eight GPUs total concurrently across all work for this
phase**, including independent candidates, distributed ranks, probes and controls.
This overrides the earlier 16-GPU experiment authorization. Use the existing
cluster connection and execution skills. Do not modify their project-wide
16-GPU authorization; the narrower phase limit governs this developer assignment.
Choose a finite total GPU-hour/wall-time budget from measured production-shape
throughput before serious runs, reserve final-evaluation capacity, and record
actual resources including failed jobs. Eight GPUs is a concurrency ceiling,
not a requirement to allocate eight for every task.

Do not restart baseline or 18-node searches. Small baseline regression tests are
allowed only to preserve existing policy/bundle behavior. Train scenario-specific
models; do not presume that the tuned small-baseline model or the failed
width-128 scale recipe is appropriate unchanged.

## Problem and hypothesis

The previous large-scenario GNN imitation policies had 6.1–6.7 times the `(s,S)`
cost and 10–18% fill on confirmation. Their PPO stages were correctly withheld.
The route-alias diagnostic found equal shared-decoder inputs for eligible routes
with different teacher gate labels. Position-specific centering erased static
route priority and other constant attributes. The shared head could not represent
both decisions in those states. This is a demonstrated representational defect,
not proof that it explains every failure.

Hypothesis: preserving decision-relevant differences between routes removes the
observed contradictory-input cases, improves teacher gate/quantity fidelity, and
enables a qualified imitation parent for PPO on the 2,000-SKU scenario.

The operational goal remains lower native cost than untuned `(s,S)` with aggregate
and late-window fill/service degradation no greater than 0.5 percentage points.
Evaluate model seeds 42 and 43 separately. Claim superiority only if final paired
95% cost-improvement intervals are positive for both seeds and service gates pass.
This goal may be unattainable within practical limits; report negative outcomes
honestly. Comparison with the matched MLP is separate from the operational goal.

## Required representation fixes

1. Reproduce the prior conflicting-route examples from saved teacher validation
   observations. Trace raw features, normalization, graph embeddings, shared-head
   inputs and labels; preserve a concrete before/after diagnostic.
2. Stop independently centering away constant per-route attributes in the GNN
   actor. Use statistics shared across routes/nodes within each semantic feature
   type, fixed physically meaningful scales, or explicit categorical encoding
   where appropriate. Fit any statistics exclusively on training observations.
   Prioritize route priority, lead-time moments, fixed/variable/shipping costs,
   roles and eligibility; audit all static features, not only priority.
3. Inspect the existing `feature_type` implementation and its earlier trials
   before reusing it. It did not establish scale success. Verify its pooling and
   variance-floor rules actually retain the distinctions needed here. Do not
   equate enabling that option with fixing the defect.
4. Keep categorical masks as masks, handle constant fields without division by
   zero, and preserve missing-field indicators and supplier-sentinel handling.
   Keep normalization frozen during PPO and deployment. Retain the original MLP
   preprocessing and critic as the initial controlled comparison unless evidence
   warrants a separately recorded change.
5. Prove known priority-distinct routes no longer collapse to identical decoder
   inputs; scan broader validation batches for remaining contradictory aliases.
   Test that a small supervised problem can learn different gates for the former
   conflicting routes. Input separability alone does not prove learned fidelity.
6. Preserve graph/action ordering, eligibility masks, causal information, bounded
   quantities and gated distributions. No future realized data, teacher calls at
   inference, or unreported route-ID memorization workaround. If new semantic
   distinguishing features are needed, document availability and the mutation.
7. Version the normalization/feature contract in exported bundles. Preserve old
   loaders and weights; do not reinterpret historical bundles with new statistics.
   Recheck permutations, CPU/GPU gradients/actions, and fresh-process reload.

Inventory Lab owns transitions, feasibility, demand, costs and KPIs. Keep native
APIs and the pinned simulator revision; never patch the installed simulator.

## Targeted training and validation

Use existing fixed raw teacher data only after verifying scenario identity,
feature completeness, horizon, stream hashes and rank/batch compatibility. Its
old normalized representation must not constrain the repaired features. Collect
matched views together if raw fields needed for the fix are absent.

Training episodes remain 425 simulated days. Start with the established 64/16
teacher train/validation split and seeds 42/43, with no overlap with evaluation.
Choose and record realistic imitation epochs, minibatches, model width/depth and
PPO transition budgets for 2,000 SKUs after profiling. Do not simply reuse the
previous 200-epoch scale budget or the baseline 10-SKU minibatch. Preserve global
batch meaning when adjusting ranks, microbatches or gradient accumulation.

Progress through:

- Focused route-distinction, normalization, gradient, action, serialization and
  small-subset supervised fit checks.
- An eight-day target-scenario CPU smoke with reduced batch size, then allocated
  GPU production-shape forward/backward and rollout checks with a 425-day reset.
- Full imitation with per-route gate recall/precision, supported-route misses,
  unsupported-route false positives, positive quantity errors, loss curves and
  native development rollouts. Aggregate supervised loss is insufficient.
- Imitation qualification: native cost within 1% of `(s,S)` and aggregate/late
  fill/service losses at most 0.5 points; inspect demanded-pair failures and
  startup behavior. Investigate failure and continue bounded repair/tuning.
  Do not run PPO from an unqualified imitation parent or silently loosen gates.
- PPO from each qualified repaired parent, followed by development checkpoint
  selection. Compare against the exact imitation parent, native `(s,S)`, and
  matched MLP controls at the same declared data/runtime/training budgets.
- Fresh-process and relocated reload before frozen final evaluation.

## Evaluation and search discipline

Full evaluation is 60 warmup plus 365 measured days, without reset. Preserve CPU
simulation, two environments and one process for the established paired context;
verify actual demand and lead-time streams, not just labels. Preserve the audited
CPU/GPU scenario identity handling and strict loader compatibility.

The old scale confirmation labels 180001–180016 are already exposed. Register a
new disjoint confirmation protocol before tuning and keep it untouched until
freeze. Declare its episode count from measured cost, at least the previous 16,
and report the uncertainty limits of a small sample. Existing development labels
140001–140016 may remain development data. Use additional predeclared development
labels when needed for near-tied candidates; never relabel old confirmation as
an unseen holdout. Run all comparators on the same new final streams.

Continue optimizing after the first repair or first failure until a practical
limit. Preserve the best candidate and record hypotheses, rejected alternatives,
resource use and decisions. First isolate the normalization repair; then tune
width/depth, semantic feature representation, optimization and training budget
as justified by target-scenario diagnostics. Do not expand to other scenarios.

Use the previous bounded search discipline: initial repaired candidate plus up
to six substantive variants, or three consecutive completed variants without a
0.5% service-qualified improvement, or the prospectively recorded compute limit,
whichever applies first. Before any imitation parent qualifies, use qualification
and declared route-fidelity progress to assess progress, and explain remaining
structural or optimization barriers. Correctness repairs require evidence and
count against compute even when not counted as policy variants. No repeated
budget resets. Reserve final evaluation for the best valid frozen candidate even
if the goal remains unmet; label imitation-only outcomes accurately if PPO never
qualifies. Do not use final results to tune again.

## cuGraph/WholeGraph and performance

Use the working PyTorch/PyG backend for the representation repair. The existing
experiment name is historical and does not establish cuGraph usage. The missing
legacy convolution backend does not imply that current cuGraph-PyG/WholeGraph is
unavailable. Profile simulation, feature preparation/transfers, graph aggregation,
forward/backward, distributed synchronization and memory separately on the target
scenario. Assess current storage/loading integration against measured bottlenecks;
do not undertake an unrelated backend migration or neighbor-sampling study at the
expense of the authorized repair. Any integrated backend must pass parity and
end-to-end timing checks. Describe actual backend use precisely.

## Report and Arena handoff

Provide target-scenario tables for both seeds, matching `(s,S)`/MLP comparisons,
native mean/sample SD/CVaR, fill/service, late-window and demanded-pair outcomes,
failed attempts, route-alias diagnostics, practical stopping rationale, and exact
commands/configuration/seed/source/bundle hashes. Separate scientific success,
implementation completion and backend scope.

The previous Arena metrics incorrectly came from the seed-42 eight-day reload
smoke (mean cost 116715.2734375, fill 30.032%). Restart clears those values. Do not
reuse them or substitute old baseline metrics into the new target-scenario record.

Before opening confirmation, select the canonical model seed using development
results and record the decision. At handoff, write a single clearly named
`final-metrics.json` containing only native final metrics for that frozen model on
`retail_10n_2000sku_v1`, and a manifest with scenario, protocol, episode count,
warmup/measurement days, seed, bundle hash and exact evaluation source. Preserve
both seeds' results separately. Re-read Arena's configured metric catalog. The
report and handoff must explicitly identify these five-key final metrics for the
manager/judge; smoke/reload metrics are ineligible for leaderboard submission.
Do not claim baseline leaderboard comparability across different scenarios.
