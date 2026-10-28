# Hybrid retailer (s,S) and upstream MLP-PPO: parallel best-checkpoint continuation

Experiment: `experiment-fc54f756-1594-4199-8ae6-f9cf5e5635f0`.
Parent: `experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52`.

The user authorized pausing the experiment, changing training hyperparameters,
and continuing from the best checkpoint, with at most 600 updates INCLUDING
completed updates. This is the active execution plan and supersedes the former
404-update, 16-learner matrix and its four-seed confirmation requirement. The
[previous complete plan](history/hybrid-retailer-ss-upstream-ppo-before-best-checkpoint-continuation-20261025.md)
is preserved for historical design and unchanged protocol details. The
[literature review](hybrid-retailer-ss-upstream-ppo-literature.md) remains applicable.
The user now authorizes up to 16 concurrent GPU continuation trials. This replaces
the single-learner restriction; it does not restart the earlier high-learning-rate
matrix or retune retailers. Each trial retains the cumulative 600-update ceiling.

## Parent and reporting baseline correction

The user explicitly changed the parent and primary reporting baseline to
`experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52`, the completed all-node (s,S)
policy tuned for 97% service. Its recorded Arena mean_total_cost is
16,121,494.0625 from its 64-episode final evaluation. The former native parent
remains B0 as a diagnostic comparator; its role does not define the headline.

For progress reporting, quote candidate cost and percentage reduction against
this parent's recorded cost: 100*(16,121,494.0625-candidate_cost)/16,121,494.0625.
Label this a historical-reference comparison when candidate validation episodes
or protocol differ. Do not present it as paired evidence or confirmed superiority.
The earlier 1.37% figure used B1=15,907,483.359375, the newly frozen retailer
policies with native upstream control; it was NOT a comparison to this parent.
Continue reporting B1 only under that explicit descriptive label.

Promote this parent's already-frozen all-node policy from contextual comparator
to the PRIMARY matched confirmation comparator. Evaluate the exact exported
parent bundle on the same fresh 1,000-episode confirmation streams as selected H,
with the same native scenario, CUDA protocol, warmup and measurement. Report
both the historical recorded-cost percentage and the matched-confirmation cost
difference/percentage with paired uncertainty, clearly distinguished. Retain
B0/B1/B2 and the starting-trained-policy comparisons as secondary diagnostics.
Update the final report's parent identity and baseline terminology accordingly.

This is a lineage/reporting correction only: preserve the current retailer
thresholds, trained actor, objective, continuation settings and cumulative
600-update cap. Do not restart training, retune retailers or import the parent's
97% eligibility constraint into this cost-only experiment. Historical manifests
and reports remain evidence of their original lineage, rather than being rewritten.

## Objective and evidence motivating the change

Keep the same native ten-node, 2,000-SKU network. Minimize expected total native
network cost; fill, service, variation and tail risk remain diagnostic only.
Freeze the existing four retailer-specific (s,S) multiplier pairs and their
verified YAML identity. RL controls only the 8,000 supplier-to-DC actions; the
16,000 retailer actions and native physical semantics remain unchanged.

The revised matrix passed its numerical regression checks, but later validation
costs deteriorated and frequent KL stops restricted optimizer work. At inspection,
all 1e-4 learners hit KL stopping every actor update, with median 1–3 optimizer
steps. The 3e-5 learners performed better but also lost earlier improvements.
The best validated main checkpoint was setting 1, seed 42, update 80, cost
15,689,313.3046875, against B1 15,907,483.359375 on matching validation episodes.
This is development evidence and does not establish final cost superiority.

Hypothesis: continuing this learned policy with a smaller actor step and critic
fitting independent of actor KL stops can preserve or improve validation cost.
These changes are combined; do not claim a separate causal effect for each.

## Pause, select and preserve

The old Arena developer job has been stopped. Before new execution, the developer
must cancel and verify termination of all remaining old scheduler jobs and queued
children belonging ONLY to this experiment. Record their terminal state and GPU
usage. Do not alter other experiments. Preserve all previous snapshots, logs,
checkpoints, validation results, and failure evidence.

After stopping the jobs, audit all COMPLETE, finite, canonical 128-episode PPO
validation results in the revised main matrix AND the current continuation. Select minimum native mean cost;
break ties by setting ID, seed and earlier update. Do not select on service or
confirmation. The original starting candidate was setting 1/seed 42/update 80. The single
continuation has now selected its checkpoint 4 at cost 15,688,745.4765625.
Audit after scheduler shutdown and use the lowest complete validation-cost policy
as the common starting point for every new trial, recording the final manifest. Exclude partial validation and failed bundles.
Reload the chosen bundle and verify its actor, spread, frozen reference, prior,
normalization and retailer hashes before collecting new experience. Record its
checkpoint path and hash, selected update, latest completed source-run update,
validation metrics and actual stream hashes.

## Hyperparameters and optimizer work

Run 16 independent continuation trials, one GPU per learner, all from the same
selected learned actor and matching available critic/training state. Cross actor
learning rates {1e-5,3e-6}, PPO clips {0.1,0.2}, and continuation seeds {42,43,44,45}.
The four native configurations are
`configs/training/hybrid_ppo_parallel_setting_0.yaml` through
`configs/training/hybrid_ppo_parallel_setting_3.yaml`, ordered learning-rate-major
then clip. They retain world_size=1 and num_envs=32: this is parallel trials, not
16-GPU distributed training of one model. Give each trial separate output paths,
optimizer state, sampling/shuffle RNGs and fresh independent training streams.
Do not share on-policy rollouts or mutable state between trials. These seeds measure
variation conditional on a common pretrained source, not independent training
from scratch. Freeze all trial settings and namespaces before collection.

| Setting | Value |
|---|---|
| Actor learning rate | 1e-5 or 3e-6, constant within each trial |
| Spread learning rate | One tenth of actor LR: 1e-6 or 3e-7 |
| Critic learning rate | 3e-4 |
| PPO ratio clip | 0.1 or 0.2 |
| Mean joint actor KL stop | 0.02 |
| Gradient norm limit | 0.5 per separately optimized network |
| Optimizer | Adam, eps 1e-8 |
| Actor / critic epoch budgets | At most four each per collected rollout |
| Minibatch | 8,192 SKU transitions |
| Collection | 32 environments x 128 steps |
| GAE lambda / gamma | 0.95 / 1.0 |
| Gate entropy coefficient | 0.001 |
| Value loss coefficient | 0.5; preserve explicit effective scaling |
| Native cost scale | 100 |
| Validation cadence | Every 16 new updates and final update |

Separate actor and critic optimizers/update loops. KL stopping ends actor updates
on that rollout but does not discard the critic's remaining declared fitting
budget. Freeze rollout advantages and value targets during each update; use the
same finite-horizon GAE and pooled advantage RMS normalization as before. Record
actor steps, critic steps, KL rejection diagnostics, value errors and explained
variance separately. Nonfinite data/loss/gradients stop invalid work, not merely
the actor loop. Do not raise KL tolerance to obtain more actor steps. Keep the
frozen reference excluded from optimizers and assert its identity throughout.

Prefer training state belonging to the EXACT selected checkpoint if available.
If the selected continuation checkpoint has complete training state, preserve its
critic and compatible optimizer moments in every branch; override only declared
learning rates/clip and initialize distinct declared continuation RNG streams.
Verify equal starting actor/critic hashes and independent mutable state. This is
branching from a shared checkpoint, not exact reproduction of its future RNG path.
The inspected bundle contains policy state; its sibling last-training-state.pt
may belong to a later update. Never pair that later critic/optimizer with the
older actor and call it exact checkpoint restoration. If matching critic state is
unavailable, retain the selected actor exactly, initialize a fresh critic and
perform two critic-only rollout updates before actor changes. Those updates count
toward the remaining budget. Reinitialize optimizer state explicitly if matching
state is unavailable or incompatible with separated optimizers; report this as
policy-checkpoint continuation with optimizer/critic reset, not exact resumption.
Never re-clone or reset the selected actor, its spread or frozen reference. Save
complete resumable training state at every NEW checkpoint, including RNG/counters,
collector state where supported, both optimizers, critic, actor and manifest.

## Update accounting and resources

Let U_spent be total completed rollout updates along the common source run,
including its original 224 consumed matrix updates AND all completed updates of
the single continuation before scheduler shutdown. Keep the selected checkpoint's
weight-lineage index separate from this work counter. At inspection the single
continuation had completed 53 updates, so U_spent=277 and each new branch may
execute at most 600-277=323 additional updates. Recheck at the actual stop: jobs
may complete more work after Arena stops the developer. A rollback does not
refund updates performed after the best checkpoint. Include all new production
probes and any critic-only warmup in each branch's remaining budget. Never give
600 NEW updates to a branch. If U_spent>=600, do no additional training.

The 600 cap applies to each branch's inherited-plus-new work, not the sum of work
across all 16 branches. Count shared historical GPU use once in physical accounting
and all new branch GPU use in full. Preserve all current continuation evidence;
do not erase consumed work or overwrite old directories. Seed four independent
branches per setting; no trial can silently exceed the common remaining budget.

Use up to 16 concurrent GPUs for training, one per trial. Shared evaluation and
auxiliary jobs count against the same 16-GPU cap; when all learners are active,
run validation on their allocated devices or release a slot before separate jobs.
Use declared scheduler placement and unique device assignments; do not accidentally
place all trials on cuda:0 of the same host. Release idle allocations. Request
16 GPUs after launch checks pass, subject to actual scheduler availability.

Retain cumulative 160 total GPU-hours and 128 main-training GPU-hours across all
attempts. Parallelism does not reset the budget. Reserve mandatory final evaluation
resources and preflight throughput, host RAM and storage for the 16-run expansion.
If remaining resources cannot cover full 600-update branch ceilings, predeclare a
common feasible lower new-update budget before launch, retaining all 16 trials
where feasible, and report the limit. Do not silently expand the GPU-hour envelope
or count partial comparisons as completed 600-update training.

## Unchanged architecture, objective and numerical protections

Explicit user constraint: neither actor nor critic may receive episode time,
remaining horizon, or warmup/measurement phase as input features. Diagnose scoring
boundary effects without adding these features or changing the objective silently.

Keep the two 256-unit SiLU layers, signed-log1p forecast-scaled dynamic observations,
ordinary Bernoulli gates, bounded spread [0.05,0.30], calibrated alternative-route
median bounds, current frozen reference and deterministic gate/median decoder.
Keep sampling, likelihood and analytic KL consistent; no post-sampling clipping,
NaN substitution, teacher fallback or tolerance relaxation. Primary-route medians
and LogNormal tails remain unbounded; retain first-invalid-value diagnostics.
Check observations, requests BEFORE simulation, native state/cost/reward, targets,
parameters and gradients for finite values. Frozen retailer SHA-256 remains
`3aad2937097af2c2a7e11c73a06111555f9f1d6ec975c2e0a58973290c8d6487`.

Train and evaluate 425-day episodes, 60 warmup plus 365 measured days. Retain
warmup transitions with zero immediate cost, gamma=1, correct rollout bootstrap,
zero finite-terminal value and no cross-reset GAE. Native simulator and all-node
per-SKU cost accounting are authoritative. Do not introduce service constraints,
change observation availability, or import final historical PPO weights.

## Validation and continuation criteria

Freeze a continuation manifest with fresh training streams and source identity
before new simulation. Retain the established validation set; confirmation remains
held out. Before actor updates, reproduce the source policy's deterministic actions
and validation under the same native protocol, including a relocated reload.
Use focused checks for exact selected-actor loading, separate optimizer ownership,
critic progress after an actor KL stop, counted warmup, finite-horizon targets,
unchanged frozen tensors and restoration of complete new training state.

Reuse compatible verified optimizer/reload checks and validate branching/config
loading plus GPU isolation. Run a short counted production segment for each of the
four settings before launching all 16 trials; pilot branches continue in place
when their contract is unchanged. Other branches inherit only the frozen common
source, not trained pilot weights. All pilot updates count toward their branch
budget. Do not repeat old regression work without a relevant implementation change. Report cost trajectory and KL/critic
diagnostics, not only the best checkpoint. If invalid, preserve evidence and make
targeted documented repairs through the developer before continuing. Do not
repeat the unrelated retailer search or old 16-run matrix.

Include the starting trained checkpoint among eligible candidates. Choose the
lowest validation-cost checkpoint among the starting policy and all valid parallel
continuation checkpoints. Break ties by setting ID, continuation seed, earlier
checkpoint, with starting policy retained on an exact cost tie. If further training never improves it, retain the starting trained
policy and report no continuation improvement; never claim successful improvement
from simply returning its old metrics. Do not replace it with a heuristic fallback.

## Final evaluation and reporting

After selection freezes, run the fresh paired 1,000-episode CUDA confirmation for
selected H and the new parent all-node (s,S) policy as the primary comparator,
plus B0/B1/B2 as secondary comparators, reusing only complete compatible evidence with matching actual streams.
Also evaluate the starting trained policy on the same confirmation set if it differs
from selected H, to quantify the continuation's incremental effect. Never select
using confirmation results. If confirmation streams have already been inspected,
reserve new disjoint streams for all comparisons before further tuning.

Report paired whole-rollout-group cost differences and 95% intervals using 20,000
bootstrap resamples, all five native Arena metrics, cost decomposition and behavior
diagnostics. Evaluate the validation-selected checkpoint for each of the four
continuation seeds in the winning setting on the same final set, freezing all
choices before confirmation. Report their dispersion as continuation-seed variation
conditional on shared pretrained weights, not independent end-to-end training
replications. Preserve the preselected deployment seed regardless of confirmation
outcomes. Label the earlier matrix and single continuation as historical development
evidence. Distinguish conditional episode uncertainty from continuation-seed
variation; no causal attribution to one change from a combined intervention.

Implementation: `src/hybrid-retailer-ss-upstream-ppo/`.
Report: `src/hybrid-retailer-ss-upstream-ppo/README.md`.
Evidence: a new directory under `runs/hybrid-retailer-ss-upstream-ppo/`.
Use the existing uv environment and native public Inventory Lab APIs. Manager owns
plan/configuration and Arena lifecycle; the Arena developer owns implementation,
cluster cleanup/execution, validation, continuation, final evaluation and reporting.
Preserve failed attempts and source provenance. Report incomplete or negative
results honestly if validity/resource constraints prevent the intended outcome.
