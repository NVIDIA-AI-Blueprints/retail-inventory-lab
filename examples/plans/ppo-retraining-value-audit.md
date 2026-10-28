# MLP-PPO and GNN-PPO retraining value audit

Authorized by the user's request to audit both experiments and evaluate whether
retraining is worthwhile. This is a diagnostic investigation, not a replacement
policy campaign. Experiment: experiment-964a1a97-e2b4-4556-a1eb-340b37fc6a2e.

## Subjects and evidence

- MLP-PPO reproduction: experiment-98aff5c9-d9e0-4026-be30-34bead676b36;
  src/ppo/README.md; src/ppo/techblog/; plans/baseline-ppo.md;
  runs/baseline-ppo/20261017-techblog-reproduction/.
- GNN-PPO challenger: experiment-7393a6e3-4a6c-4229-8f95-f073bd577258;
  src/gnn-ppo-challenger/README.md; plans/gnn-ppo-challenger.md;
  runs/gnn-ppo-challenger/20261021-preflight/.
- Prior diagnostic evidence: src/hybrid-ppo-learning-diagnosis/README.md and
  runs/hybrid-ppo-learning-diagnosis/. Its artifact ID is
  experiment-b912d7f6-2237-49f4-b873-605af2a43f76; local evidence remains useful
  even if that record is not listed by Arena.

Arena has one parent slot: the audit is linked to GNN-PPO for organization, but
both subjects are equally in scope. Preserve their SUCCESS records, source,
checkpoints, historical reports, selected policies and original final evidence.
Audit source/report: src/ppo-retraining-value-audit/README.md.
New evidence: runs/ppo-retraining-value-audit/.

## Questions and constraints

1. Does sampled versus deterministic action decoding cause a measurable reversal
   or limitation of deployed cost improvement in either subject?
2. Do gate changes explain that behavior independently of quantity changes?
3. Are value/advantage targets defective under each subject's ACTUAL discounted,
   continuing-task return and cutoff rules, or is the hybrid-specific defect absent?
4. Is the recoverable benefit large and credible enough to warrant retraining,
   continuation from a checkpoint, or only additional diagnosis?

Cost is the ranking objective; report service, fill, risk and component costs as
informative. Preserve/report the original service acceptance criteria separately;
do not silently reinterpret old successful experiments. No clock, warmup flag,
remaining horizon or equivalent phase feature may enter actor OR critic. No
phase-specific correction may enter a proposed production policy or training
method. Phase stratification is permitted for diagnosis only. Use native public
Inventory Lab APIs and authoritative simulator metrics, never edit installed code.

## Stage 1: freeze and audit contracts

Freeze hashes/manifests for initialization/early, selected and final checkpoints
per subject (avoid duplicates when selected equals final). Establish whether full
critic/optimizer state exists; never reconstruct missing state and call it exact.
Verify portable reload and identities before simulation. Review training and
selection histories, rollout boundaries, warmup costs, gamma, GAE, bootstrap/reset
masks, advantage scaling, critic fitting, per-update and cumulative KL, quantity
spread and the sampled/deployed gate rules. Verify the GNN copied reference path
rather than assuming identity. Distinguish structural risk from measured failure.

## Stage 2: matched frozen-policy simulations

Before new simulations, register disjoint diagnostic group/stream identities,
checkpoint choices, primary comparisons and fixed sample sizes. Use each subject's
native 180-warmup + 365-measured protocol if confirmed by the source; report any
necessary deviation. Preserve complete native group composition and RNG semantics;
identical integer seeds alone do not prove identical exogenous trajectories.

Use at least 32 fresh exogenous episodes per subject for initial screening, with
three independently registered action-sampling seeds for sampled policies. Pair
all modes and checkpoints on the same exogenous streams. Treat exogenous groups
as the resampling unit when required by simulator coupling; action-seed repetitions
are nested, not independent extra demand episodes. Report uncertainty accordingly.

Compare deterministic deployment and the actual sampled training distribution.
Report cost deltas between checkpoints within each mode and their difference;
a difference between modes alone does not establish learning deterioration.
For informative checkpoint pairs, run reciprocal gate/quantity swaps on full
trajectories: source gates + later quantities and later gates + source quantities.
Preserve compatible reference transforms, route order and quantity/spread semantics;
report probability threshold crossings, route costs, order frequency and inventory.
Validate swaps against their unmixed originals. A mixed diagnostic policy is not
an automatically eligible deployable candidate.

Confirm the primary promising or adverse findings on 64 additional fresh episodes,
registered before opening them, within budget. Keep selection and confirmation
separate. Summarize weaker evidence as inconclusive rather than extending samples
until a desired result appears. Report both subjects, including negative findings.

## Stage 3: value-target assessment

Assess independent Bellman residuals and return consistency against the actual
training objective; distinguish startup and cutoff behavior. Discounted continuing
values must not be declared wrong merely because they differ from unbootstrapped
finite-window remaining cost. Where affordable use independent longer-horizon
rollouts and disclose residual tail approximation/bounds. Report phase-conditioned
residuals, mean/tail advantages, critic fit against independent targets and missing
pipeline-age limitations. Do not infer a confirmed cause from explained variance
against the learner's own targets or from one correlated observation.

## Conditional short intervention

Only if frozen replay identifies an actionable mechanism, a bounded diagnostic
training pilot is authorized to estimate whether fixing it improves deployed cost.
Pre-register the specific intervention and unchanged-recipe control before running.
Use at most 10 new updates per branch, two training seeds, control versus one repair
per subject (maximum eight branches total). Start from the same verified checkpoint
and match transitions, native streams and compute accounting; disclose any optimizer
reset consistently across control and treatment. Include zero-update checkpoint.
No broad hyperparameter sweep or full retraining. Repair must target established
mechanism, preserve clock exclusion, and pass numerical/reload checks first. Evaluate
on independent held-out streams. Report small-pilot limits and selection uncertainty;
short-run gains are not proof of full-run or independent-seed reliability. If evidence
is insufficient or budget cannot support a fair pilot, omit it with a precise reason.

## Resources and stopping

Use applicable inventory-policy-development, python-development,
my-slurm-cluster-connection and run-slurm-cluster skills. Work is developer-owned
via Arena. Use uv, portable entry points/configuration and shared /data/nvidia for
bulk artifacts according to local cluster skills; keep site details out of example
interfaces. Do not write duplicated full trajectory tensors by default: retain
sufficient aggregates and a small reproducible trajectory subset. Read archived or
compressed checkpoints without altering originals or readers/direct links.

Ceilings: 16 allocated GPU-hours overall, at most four GPUs concurrently, reserve
four GPU-hours for confirmation/report evidence; count failures, idle allocation and
pilots. Profile and forecast before larger jobs. Use idle capacity or queue behind
the active 16-GPU hybrid experiment; do not stop, resize, preempt or edit its work.
Respect any tighter available cluster limits. CPU checks are allowed with a bounded
resource forecast. Stop at budget with an honest recommendation/inconclusive result.

## Deliverable and recommendation

Write a complete lab report at the recorded report path with machine-readable
summaries, exact commands/configurations, versions, seeds, stream identities,
checkpoint hashes, reload evidence, resource ledger and limitations. Give separate
recommendations for MLP-PPO and GNN-PPO: retraining justified, targeted continuation
worth a larger test, not currently justified, or inconclusive. State observed and
plausibly recoverable absolute/percentage cost, uncertainty, which mechanism is
confirmed, estimated training compute and unresolved risk. Show the benefit continuum;
do not invent a customer monetary break-even or arbitrary tolerance. Historical
leaderboard costs are context only; conclusions use matched fresh comparisons to
each subject's own selected policy. Rank which experiment should be pursued first
and specify the minimal next training change if warranted. Genuine frozen-gate
limitations must be disclosed; changing MLP to GNN alone does not fix decoding.

This audit produces diagnostic evidence, not a new leaderboard policy. Do not
fabricate configured metrics or modify original experiment lifecycle/metrics. Report
completion and findings to the manager; any full retraining campaign is a separate
subsequent action.
