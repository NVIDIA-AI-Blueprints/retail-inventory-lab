# Hybrid PPO: diagnosis-driven restart on sixteen GPUs

Experiment: `experiment-fc54f756-1594-4199-8ae6-f9cf5e5635f0`.
Parent and primary baseline: `experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52`.
Diagnosis: `experiment-b912d7f6-2237-49f4-b873-605af2a43f76`.

The user authorized pausing current training, reviewing the diagnosis, revising
this plan and restarting on all16GPUs with up to400 NEW updates per trial.
The user also asked for training diversity across GPUs; use the explicit four
settings by four continuation seeds below. This active plan supersedes the old
600-cumulative-update limit and previous parallel continuation recipe. Preserve
[the preceding plan](history/hybrid-retailer-ss-upstream-ppo-before-diagnosis-repair-20261025.md)
and all earlier artifacts as historical evidence.

## Latest authorized decision: finish at update 160 and confirm

The user accepted the recommendation to finish all sixteen diagnosis-repair
learners at update 160, cancel continuation to 400, and proceed to final evaluation.
This amendment supersedes ALL earlier 400-update targets and extension instructions
in this document, configurations and scheduler declarations. It is a deliberate
validation-informed stopping decision, not a failure or a 400-update completion.
Preserve the prior plan and evidence, and disclose this adaptive stopping decision
in the final report. The current best gain is small; final evidence remains unseen.

## Findings and limits

Read the completed [diagnosis report](../src/hybrid-ppo-learning-diagnosis/README.md)
and its underlying immutable evidence. It verified601frozen inputs and160paired
CPU evaluation episodes; it did not establish a long-run GPU repair.

- Restoring the common source gate FUNCTION while retaining late quantities
  removed89.2% and98.7% of deterministic deterioration in the two inspected
  branches. Reciprocal gate substitutions reproduced deterioration. Gate drift
  is the strongest directly evidenced behavioral mechanism.
- The low-rate late policy improved sampled cost by about54,719 but worsened
  deterministic cost by about56,066 on four fresh exogenous groups. The high-rate
  branch worsened in both modes. Sampled-versus-deployed mismatch is real but
  does not explain every learning failure.
- A clock-free critic trained on bootstrapped finite-horizon targets had large
  independently measured phase-dependent value errors. A diagnostic phase offset
  improved sampled cost by about50,037 versus a matched update but worsened
  deterministic cost by about4,695. Do not present that as a deployable fix.
- Focused reward-sign, indexing, likelihood, KL, GAE masking, aliasing and restore
  checks passed. These do not establish long-run policy improvement.

The user's explicit constraint overrides the report's suggestion of a time-aware
critic: NO episode time, remaining horizon, warmup/measurement phase or equivalent
phase encoding may enter either actor or critic. Do not use a time-conditioned
value-offset table as a production substitute. Time indices remain permitted only
for simulator stepping, defining the existing reward window, computing complete
returns, and diagnostic breakdowns; those are not network inputs.

## Freeze gates and remove the Bernoulli deployment mismatch

After stopping old scheduler work, select the lowest-cost complete finite canonical
128-episode validation checkpoint across the valid subject attempts, including the
original trained starting policy. Tie-break by recorded setting, seed and earlier
update; retain the source on exact ties. At inspection the best is parallel
setting2/seed44/update16 at15,685,041.5078125. Recheck after shutdown, excluding
partial or corrupted evidence; never select from final-confirmation results.

Copy the ENTIRE selected source gate mapping, including its feature/trunk/logit
parameters and normalization, into a separate immutable module. Merely freezing
the linear gate head while updating its shared trunk does NOT freeze gate behavior.
All16trials start with identical selected quantity weights, spread, gate mapping,
reference/prior buffers, normalization and retailer thresholds. Export and hash
all frozen components. Preserve the chosen policy's initial deterministic actions
exactly under a fresh-process relocated replay.

For each observed physical state, use source_gate_logit>=0 as the order/no-order
rule in BOTH collection and deployment. This is a fixed function of current state,
not a replay of source actions or a fixed temporal order schedule. Gate activity
can change with physical state, but its function cannot learn or drift. Retailer
rules remain native and frozen. This deliberately restricts the learned policy
class: routes the source gate never activates cannot be learned open in this phase.
Report activity/coverage; do not pretend all routes are explored stochastically.

Only quantity locations receive actor gradients. Keep the selected per-route
LogNormal spreads fixed to their inherited values for this phase, avoiding a new
learned exploration-scale confound. Keep smooth alternative median bounds and
frozen reference exactly as selected. Collect positive quantities stochastically
only on active routes; deploy their conditional medians. PPO likelihood and KL
include only active quantity distributions; deterministic gates contribute no
Bernoulli terms, entropy bonus or learned gate probability. Keep physical-unit
Jacobian terms correct. Inactive-route quantities must not receive direct density
loss; shared trunk coupling is permitted and documented. If all routes for a SKU
are off, its actor log probability/ratio must be handled consistently without
inventing a trainable action. Retain its costs in native network accounting.

This removes the diagnosed stochastic-gate/hard-threshold mismatch, NOT all
sampling-versus-median mismatch. Monitor sampled and deterministic cost together
on matched fresh development scenarios with independent action repeats. Main
selection and final deployment remain deterministic; no implicit switch to a
stochastic deployable policy. Do not replace sampled orders with clipped actions
while retaining the unclipped likelihood.

## Complete-return learning without clock features

Replace truncated bootstrapped GAE advantages with complete finite-episode
Monte Carlo reward-to-go. Each new update collects32complete425-day episodes
under one unchanged current policy. Reward is zero for the first60warmup days
and negative all-node native per-SKU cost divided by100 for365measurement days.
For every decision use the actual undiscounted reward-to-go through day425;
terminal value is zero. Include warmup actions in credit assignment. No truncated
rollout bootstrap, phase correction or invented terminal salvage is allowed.

Use the clock-free state-only critic as an action-independent BASELINE, not as a
claim that it represents exact phase-dependent finite-horizon value. Compute
advantage=complete_return minus detached pre-update baseline. Fit the critic to
those fixed complete-return targets after freezing the actor advantages, keeping
actor and critic optimizers independent. Use existing pooled advantage RMS scaling
and preserve relative SKU cost contributions; no per-SKU reward whitening or
phase-conditioned recentering. Do not fit a baseline to the same action outcome
and then recompute that update's advantages from it. Evaluate baseline accuracy
against separate complete trajectories and show phase-stratified errors as
DIAGNOSTICS only. Missing phase may still limit variance reduction; it no longer
creates bootstrapped target feedback in these actor advantages. Complete returns
can increase gradient variance; this remedy is a testable hypothesis, not a cure.

Collect/store chunks if needed for memory, but compute exact complete-episode
returns before the update and do not change policy while an episode is collected.
Avoid concatenating full155-feature tensors when dynamic/static storage suffices.
An update now means32x425=13,600environment transitions (27.2millionSKU transitions),
not the old32x128unit. Report both updates and actual transitions so compute and
sample comparisons are not misleading.400newupdates allow at most5,440,000new
environment transitions per trial, including counted production pilots.

Initialize quantity actor from selected policy. Preserve matching critic weights
if available, but reset actor/critic optimizer moments explicitly because the action
likelihood and advantage target have changed. Keep fixed spread and reference out
of both optimizers. No new actor cloning or gate training. If extra critic-only
warmup is necessary, predeclare and count it within400updates; do not add hidden
training budgets. Save complete resumable actor/critic/optimizer/collector/RNG
state, frozen component identities, global counters and source lineage at every
new checkpoint.

## Sixteen-GPU matrix and settings

All16trials use the SAME frozen-gate/complete-return repair. Cross the following
four settings with continuation seeds42,43,44,45; one independent learner per GPU:

| Setting | Actor learning rate | PPO clip |
|---|---:|---:|
| 0 | 1e-5 | 0.1 |
| 1 | 1e-5 | 0.2 |
| 2 | 3e-6 | 0.1 |
| 3 | 3e-6 | 0.2 |

Ordinary native configurations are
`configs/training/hybrid_ppo_repair_setting_0.yaml` through `_3.yaml`.
These modest settings provide diversity around previously tested rates; the
structural corrections, not a generic parameter sweep, are the main intervention.
Retain criticLR3e-4, Adam epsilon1e-8, per-network gradient limit0.5, actor mean
active-quantity KL limit0.02, minibatch8,192SKU transitions, maximum4epochs each,
value coefficient0.5 and reward scale100. Gate entropy coefficient is0 because
there are no learned stochastic gates. Spread is frozen. No phase input, forecast
leakage, changed physical constraints or service eligibility rule.

Use independent action/shuffle/episode namespaces per trial, distinct output paths
and verified device assignments. All trials share pretrained weights, so seed
variation is conditional continuation variation, not independent training from
scratch. Validate every16newupdates, after each counted pilot and at completion;
monitor sampled/deployed divergence on predeclared checkpoints without choosing
seeds or checkpoints from confirmation. Learning settings and budgets are frozen
before main launch. Do not share on-policy data or mutable state across trials.

## Stop, preflight and launch gates

Arena stopping a worker is not proof remote jobs stopped. FIRST cancel all still
running/queued scheduler jobs of the previous SUBJECT training attempt, including
its final-audit dependencies, verify terminal states and count their resource use.
Preserve logs, checkpoints and failed attempts. Do not cancel unrelated experiments
or modify the completed diagnosis. No new GPU training before old work is stopped.

Predeclare the new phase, source hashes, gates, sampled/deployed contracts, streams,
new update unit and budget before collecting data. Preserve frozen retailer YAML
SHA-256 `3aad2937097af2c2a7e11c73a06111555f9f1d6ec975c2e0a58973290c8d6487`.
Do not repeat retailer tuning. Same ten-node/2,000SKU scenario; source gates apply
only to upstream routes and native simulator retains allocation/transition/KPI
ownership. The policy still receives the same allowed155features.

Required checks before scaling:
- Freeze the full gate function, not just its head; compare source/repaired gates
  on identical source and later states, before and after quantity updates.
- Exact initial deterministic action and native validation replay; hash-frozen
  retailers/reference/prior/normalization/spread; relocated bundle reload.
- Independent complete-return/terminal/warmup checks and native cost reconciliation;
  compare lambda1 full-horizon GAE telescoping only as an independent oracle.
- Conditional active-route density and KL checked against independent distribution
  calculations; no Bernoulli terms, stale probability, gate/trunk gradient leak or
  inactive density contribution. Finite actions checked BEFORE native simulation.
- Actor/critic ownership, fixed advantages, budget accounting, save/restore of
  subsequent native rollout/RNG behavior, and unique GPU/process output ownership.

Complete CPU checks and full-shape CUDA smoke, then counted multi-episode pilots
for the four settings, including full425-day deterministic and sampled development
comparisons. Verify that quantities actually learn, gates remain immutable, and
full returns drive the actor. Reuse compatible historical/source checks only when
contract-identical. The gate ablation results were CPU diagnostics; reproduce its
qualitative mechanism on a bounded fresh CUDA comparison before main scaling.
Pilots continue as their seed42matrix cells if unchanged, counting all updates.
When gates/likelihood/returns/reload are valid, launch all16GPUlearners and progress
autonomously to the common remaining new-update budget. A weak cost result is
reported honestly, not fixed by hiding checkpoints or changing business metrics.

If a correctness gate fails, preserve evidence and make targeted documented repairs
within this scope before repeating the affected gate. Do not add time features or
switch to stochastic deployment as a workaround. The report's phase-aware critic
and time-dependent offset are expressly NOT authorized production changes.

## Budgets and selection

Finish all sixteen existing learners at 160 diagnosis-repair updates each,
including counted pilots. Preserve each branch's full training state and allow
its original allocation to complete and validate update 160. Do not cancel original
learners that remain below 160. Never train extra updates solely to match an
overshoot. If any extension already started, stop only the extension work safely,
retain its evidence and costs, and exclude checkpoints above 160 from selection.

First inspect and cancel the subject's queued extension array (last recorded 3459),
and prevent premature or stale final jobs from opening confirmation streams. Current
original array is 3439; final preparation 3470 depends on the extension, and final
evaluation array 3471 depends on preparation. Verify ownership and current scheduler
state before action. Retarget or replace only these subject final jobs so they run
once ALL original learners have complete, valid update-160 evidence and a frozen
selection manifest. Never cancel unrelated experiments or leave duplicate final jobs.
Keep an auditable record of cancellations, replacement dependencies and terminal
states. Version resource declarations and reports; preserve original manifests.

Retain the existing expanded cumulative resource ceiling only as an outer cap;
it is not an instruction to consume it. Release unused extension allocations and
preserve at least 12 GPU-hours for final confirmation. Record actual resource use
including all earlier attempts, pilots, idle time and any extension overshoot.
Experiment-wide concurrent GPU allocation remains at most sixteen. No retraining,
new tuning or policy changes are authorized by this stopping amendment.

Freeze cost-only validation selections using checkpoints through update 160 and
the untouched restart policy. Freeze per-seed selections for the winning setting
before opening final streams. Execute the original matched 1,000-episode CUDA
confirmation protocol below, with the exact tuned parent, restart policy and
secondary comparators. Preserve the restart comparator even when its performance
is close to the selected policy; it answers whether the repair improved cost.
Report paired cost improvement and uncertainty against BOTH restart and primary
parent. Do not choose a new checkpoint from final performance or retune on those
streams. Any later training would require a new untouched final holdout.

Select deterministic validation mean TOTAL COST only, including the untouched
starting trained policy among eligible candidates; exact ties favor source, then
setting, seed and earlier update. Preserve all valid and failed outcomes. If the
repaired family does not improve, retain the original trained source and report
no improvement. All other KPIs remain diagnostic; there is no97%constraint.

## Parent baseline and final evidence

The primary reporting parent is experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52,
recorded cost16,121,494.0625. Historical progress percentage is
100*(16,121,494.0625-candidate_cost)/16,121,494.0625 and MUST be labelled an unmatched
historical reference. Do not relabel B1=15,907,483.359375 as the headline baseline.

After validation selection freezes, use a fresh matched1,000episode CUDA set,
425days=60warmup+365measurement, for selectedH, exact frozen tuned(s,S)parent,
B0/B1/B2 secondary comparators and startingtrainedpolicy ifdifferent. Actual
exogenous stream hashes and ordered group identity must match. Reuse only complete
compatible comparator evidence. If reserved final streams were already inspected,
reserve fresh disjoint streams before new tuning. Do not use diagnosis labels or
final results for checkpoint/setting selection.

Freeze per-seed validation selections for the winning setting and confirm allfour
seeds, reporting variation conditional on a common source. Use20,000whole-group
bootstrap resamples for paired cost intervals. Report allfive native Arena metrics,
cost components, inventory/ordering behavior, fixed-gate activity, sampled-versus-
deterministic development trajectories, full-return baseline errors, resource
accounting and exact deployment reload. Clearly distinguish diagnosis results,
new pilot validity, actual training improvement and matched final evidence.

Implementation: `src/hybrid-retailer-ss-upstream-ppo/`.
Report: `src/hybrid-retailer-ss-upstream-ppo/README.md`.
New phase evidence: `runs/hybrid-retailer-ss-upstream-ppo/<new-attempt>/`.
Use the existing uv environment and native public Inventory Lab APIs. Arena owns
lifecycle; the developer owns implementation, cluster cleanup, checks, training
and final reporting. Preserve historical lineage and evidence; no simulator patch.
