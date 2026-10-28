# Experiment plan: train one GNN-PPO policy

**User approved development dispatch on 2026-10-21. Arena owns lifecycle status.**
Arena experiment: `experiment-7393a6e3-4a6c-4229-8f95-f073bd577258`.

The user requested one final policy, training on **one node with eight H100 GPUs**,
and a small hyperparameter selection phase focused on useful throughput and
stable learning. The selected total budget is **128 GPU-hours / 16 eight-GPU
node-hours**. This revision supersedes the single-GPU draft preserved in
[`history/gnn-ppo-challenger-single-gpu-20261021.md`](history/gnn-ppo-challenger-single-gpu-20261021.md).
The earlier broad multi-network proposal remains historical. The user has now
explicitly authorized dispatch of this experiment for development and execution
under the scope, qualification gates, and resource ceilings below.

## Scope: one final policy, one architecture, bounded pilot selection

Fit one GNN parent, with model seed **42**, by distillation from an existing
frozen MLP-PPO. Run at most three short PPO pilots from that same parent, then
continue only the selected pilot into the serious PPO run.
Use a fixed architecture: **two directed residual graph layers of width 64**.

The only trained alternatives are the bounded PPO pilots specified below. They
share the same parent, critic initialization, model seed, and registered pilot
streams. There is no seed search, architecture search, new MLP training, ensemble,
hybrid fallback, or open-ended hyperparameter sweep. The pilots run sequentially,
each using all eight GPUs for one synchronized policy. Continue the winner with
its optimizer and RNG state; preserve rejected pilots as tuning evidence only.
Existing MLP-PPO policies remain frozen teachers and evaluation references.
Export one final policy; do not claim that only one training configuration was
tried. Any optional extension continues the selected training lineage.

PPO fits a value estimator alongside the actor in each pilot and the selected run.
Keep the established separate width-256 MLP critic as this training component;
it is not another deployed policy or a comparison arm. The distribution also
retains the existing frozen imitation-reference network described below. Thus
"one network" means one new policy-learning experiment, not removing the value
estimator required by the chosen PPO implementation. Export one selected GNN
policy bundle, including its immutable inference dependencies.

## Objective and evidence limits

On `retail_10n_2000sku_v1`, aim for at least **1% lower native mean total cost**
than the strongest frozen MLP-PPO while preserving aggregate and late-window
fill/service to within **0.1 percentage point**. Evaluate the selected GNN and
existing baselines on identical fresh simulator streams.

Hypothesis: a graph actor that preserves route distinctions, starts from a strong
distilled policy, and receives a bounded, stability-checked adaptation of the
successful PPO recipe can reduce lost-sales penalties enough to offset additional
holding, ordering, and shipping.
The [root-cause review](../src/gnn/README.md#root-cause-review-against-the-current-ppo-result--2026-10-21)
motivates the information-preserving graph representation and the increase from
16 to 500–4,000 optimizer steps per rollout, depending on the selected global
minibatch. Larger minibatches deliberately reduce sequential optimizer steps;
this is a measured tuning choice, not an equivalent reproduction of the MLP run.

This experiment can establish the performance of one trained GNN on the target
scenario. It cannot measure training-seed reliability or isolate architecture
from the benefit of extra training and distillation. Confidence intervals will
measure evaluation uncertainty conditional on the frozen policies. Report those
limits explicitly; do not claim general GNN superiority or equal-compute advantage.

## Frozen teacher and evaluation references

Verify and preserve the following existing artifacts before execution:

| Reference | Use | Artifact SHA-256 |
|---|---|---|
| Uploaded PPO, scheduled-390 | Fixed distillation teacher and primary incumbent | `6a630544a68bb6b7db94b37ab205108937d15857520aa3fa7b42aadf38f383ee` |
| Reproduced PPO, iteration-404 | Secondary frozen incumbent | `c25fbc3f5e535f14283c10385964b7a086098185dec7fef3cec9d46c8d56c44a` |
| Native untuned `(s,S)` | Simulator-owned reference | Record scenario/policy configuration hashes |

Reevaluate these policies without updating their weights. Retain the qualified
pre-PPO checkpoint of the new GNN as its exact parent for an additional comparison;
that checkpoint comes from the same training lineage. No separate imitation
student or historical GNN retraining is required. Missing teacher material blocks
this design rather than silently substituting a weaker benchmark.

Use the successful [PPO reproduction](../src/ppo/README.md) as the numerical
reference. Historical point estimates from different runtime/evaluation protocols
are context only; the new matched evaluations determine the result.

## Observation, graph, and action contracts

Use the information in the existing 635-feature PPO projection: on-hand and total
inbound inventory, demand moments and absolute scales, route costs, lead-time
PMFs/support, bounds, capacities, roles, and canonical connectivity/rank. No clock,
future draws, pipeline age, other-SKU dynamic state, or teacher decisions enter
the actor's observations.

Build a versioned graph view and a column manifest locating every original field
in node features, edge features, or topology. Preserve native eligibility and
canonical action ordering. Keep roles, priority, masks, and finite/unbounded
indicators explicit. Fit continuous-field normalization on training data only,
sharing statistics across positions within semantic fields. Freeze it thereafter.
Do not center away static route distinctions or add a SKU-ID embedding.

The fixed width-64, two-layer actor uses separate upstream/downstream projections,
self-state residual paths, semantic edge-conditioned messages, and shared route
gate/quantity heads. Initialize the trainable priority gate from the repaired
prior. Connecting-route lead-time/cost/priority must influence messages; decoder-
only edge attributes did not resolve the historical aliases. Record edge-gate
saturation and gradients. No architecture search follows a failed fit.

Use the successful Bernoulli plus physical-unit LogNormal quantity distribution,
learned canonical-route spreads, alternate-route exploration floor/prior and
reference residual, joint per-SKU likelihood and analytical KL, and deterministic
conditional-median decoding. Copy the teacher's initial learned spreads. Preserve
the existing immutable imitation-reference network used by its alternate-route
wrapper, including its weights and transforms, in the inference bundle. Account
for its inference cost. It is frozen and is not a new trained MLP or an online
teacher fallback. Do not revert to historical bounded-sigmoid quantities, fixed
spread, or summed route entropy.

Inventory Lab owns demand, lead times, transitions, feasibility, costs, rewards,
and KPIs. Policy code must not duplicate or modify those simulator semantics.

## Fit the single GNN parent

Collect a fixed teacher dataset: **128 training and 128 validation episodes, each
545 days**. Use deterministic teacher actions for 75% of each partition and its
stochastic distribution for the remaining 25%. Collect each partition in four
independent native groups of 32, with three deterministic groups and one stochastic
group. Record grouping and RNG ownership.
Save compact dynamic observations and reconstruct static features by SKU identity;
never train on development, selection, or final evaluation trajectories.

Distill soft gate targets and conditional quantities with teacher-to-student KL
of the effective post-wrapper distribution as the primary matching objective.
Raw quantity-location error is an auxiliary diagnostic; saturated alternate-route
transforms can make it misleading. Also measure deterministic gate disagreements
and requested-shipment errors. Keep copied teacher spreads frozen during the fit.
Supervise every eligible route, including rare alternate routes. Report joint teacher-to-student KL, gate errors,
quantity errors, and separate route/low-demand-cohort diagnostics. Choose gate and
quantity loss weights on one fixed training calibration batch, record the rule
and values, and then freeze them.

Use independently shuffled SKU examples, global minibatch **8,192** (1,024 per
GPU across eight ranks), and an initial **100,000 optimizer steps** at learning rate 3e-4 with cosine decay to 3e-5.
Validate every 5,000 steps. A single continuation to **200,000 total steps** is
allowed if validation KL falls by at least 1% from step 80,000 to step 100,000,
parent qualification remains unmet, and the measured compute forecast fits the
cap. Continue the same optimizer; hold LR at 3e-5 during the extension. Do not
restart or introduce another seed. One training-only fit of shared gate/quantity
intercepts is allowed, with the backbone frozen and changes recorded.

Select the lowest-validation-KL checkpoint that qualifies on development. Parent
qualification requires cost no more than 1% above the teacher, aggregate/late
fill and service losses at most 0.1 pp against the teacher, and the subgroup gates
below. Also evaluate the parent against the secondary incumbent and record any
service gaps: the uploaded teacher's historical minimum mean pair fill was
95.382%, versus 96.439% for the reproduced PPO, so matching the teacher does not
automatically satisfy the final two-incumbent gates. If no checkpoint qualifies
after the bounded fit and calibration, report that outcome and stop. Do not train another network or dispatch a hybrid fallback.

## One-node execution and bounded hyperparameter selection

Use one node and eight H100s for distillation and PPO, with one distributed worker
per GPU and synchronized actor, learned spreads, and critic. Keep architecture,
observations, distribution, FP32 precision, episode horizon, rollout length,
gamma, GAE lambda, clipping, entropy, and four optimization passes fixed. Do not
increase global environment count as part of this search: use 32 globally,
four per rank. This preserves collected sample volume, although native groups
of four change training streams from the historical single-process run.

The tuning allowance is **two node-hours / 16 GPU-hours**, including pilot
collection, learning, and pilot development evaluations. Correctness and short
throughput profiles have a separate one-node-hour allowance. Stop at the first
of the trial-count cap or time cap. Do not consume the final evaluation reserve.

### Throughput profile, without policy-quality selection

On the same saved production-shaped data, compare dense batched and PyG backends
and global PPO minibatches **8,192, 32,768, and 65,536**. The corresponding per-GPU
batches are 1,024, 4,096, and 8,192. Four passes over a rollout imply maxima of
4,000, 1,000, and 500 optimizer steps respectively. Keep distillation's global
batch at 8,192; use its proposed starting recipe without a second search. Its
stability remains to be measured; no GNN distillation result is assumed.

After warmup, time at least 100 complete optimizer steps per shape and one full
collection/update for each shortlisted shape, subject to the profile allowance.
Include feature assembly, the frozen reference, critic, synchronization, and
optimizer work. Record per-GPU utilization distributions, memory peaks, rank
imbalance, communication time, SKU samples/second, and complete rollout/update
wall time. Also record optimizer steps/second: processing examples faster with
fewer optimizer steps is not evidence of faster learning.

Use the fastest numerically validated backend; omit equivalent backend choices
from the learning search. Profile local microbatches/accumulation only as needed
for memory or throughput, holding the global batch fixed. Seek sustained high
utilization (roughly 70–90% during updates is a diagnostic aspiration), but never
make a utilization percentage an acceptance gate or enlarge the model to hit it.
If collection or collectives dominate, record the bottleneck and improve data
movement/synchronization within the validated numerical contract. Eight GPUs do
not promise an eightfold speedup.

### At most three short learning pilots

First fit and qualify the common distilled parent. Start fresh PPO Adam state,
unfreeze learned spreads, initialize the separate critic once, and complete two
critic-only warmup rollouts at global batch 8,192 (8,000 critic optimizer steps).
Save this common iteration-2 state, including optimizer and RNG states, before
branching. These warmups use the registered pilot training streams.

| Pilot | Global minibatch | Actor / spread LR | Purpose |
|---|---:|---|---|
| A | 8,192 | 3e-5 / 3e-6 | Reference update schedule on eight GPUs |
| B | Fastest profiled choice from 32,768 or 65,536 | 3e-5 / 3e-6 | Test throughput with fewer optimizer steps |
| C, conditional | Rule below | Rule below | Resolve one observed stability or batch-size question |

Each pilot starts at the identical iteration-2 state and receives **20 actor
rollouts**, reaching iteration 22 with the same collected sample budget. This
crosses several 545-day episode boundaries. Evaluate at actor rollout 10 and 20
on the same primary-development streams, never on selection or final streams.
Pilot learning curves also report wall time, so equal-data comparisons cannot
hide expensive configurations. A pilot that exhausts the tuning allowance before
its endpoint is incomplete and cannot win. Profile the cost of A and B before
starting them; reserve time to complete both or report infeasibility.

Run C only if time remains for its complete pilot and evaluations. If B has
numerical or KL-stop instability, C uses B's batch with actor/spread LR **1e-5 /
1e-6**. Otherwise C tests the remaining larger-batch choice at **3e-5 / 3e-6**.
If neither question remains meaningful, omit C. Critic LR stays 3e-4 throughout.
Do not automatically multiply learning rates by eight. No further trials follow C.

Reject a pilot for nonfinite values, invalid actions, rank disagreement, or three
consecutive KL-stopped actor rollouts. Monitor global analytical joint KL (limit
0.02), clipping fraction, pre-clip gradient norms, entropy, advantage RMS, spread
bounds, critic return error/explained variance, and service by cohort. Flat or
smooth losses alone do not establish learning. Report early failures honestly;
do not erase them by restarting the same trial.

For the short pilot endpoint, preserve the common distilled parent's aggregate
and late fill/service within 0.1 pp, subgroup/minimum mean-pair fill within 0.5 pp,
and its zero-fill protections; also retain the parent's teacher and native (s,S)
qualification. Require cost no more than 1% above the parent's matched cost.
Record all gaps to both PPO incumbents, but do not require an early pilot to have
already repaired the teacher's historical weak-pair deficit. The stricter
production checkpoint and final gates remain unchanged. Among qualified stable
pilots, find the lowest endpoint development cost;
select the fastest complete rollout/update among those within **0.25%** of that
cost. Resolve timing ties within 5% by smaller global batch, then pilot order.
These are prospective operational tolerances, not statistical equivalence claims.
If none qualifies, stop and report the bounded tuning outcome. Freeze the chosen
batch/LRs/backend and continuation state before serious PPO; do not keep tuning.

### Distributed numerical contract

Use native runtime resolution and PyTorch DistributedDataParallel. Every logical
minibatch has exactly the selected global number of independently shuffled SKU
transitions, partitioned without loss or duplicate sampling across ranks. A local
shuffle alone must not change the intended global permutation. Native simulation
groups, sampling RNG ownership, and rank mapping are frozen across pilots.

Reduce losses, advantage RMS, entropy, and analytical KL with sample-weighted
global statistics. All ranks make the same KL-stop decision and update count.
Accumulate gradients with correct sample weights; synchronize before applying
one logical clipping operation and Adam step to the replicated full gradient.
Keep static graph buffers consistent and avoid unnecessary repeated broadcasts.
Validate actor, spread, and critic updates against a single-process reference on
the same saved samples, with recorded FP32 tolerances; distributed arithmetic is
not claimed bitwise identical. Prove resume preserves rank-specific simulator
and RNG state and the shared optimizer state.

Implementation guidance: [PyTorch DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
and [gradient accumulation guidance](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html).

## Continue the selected GNN with PPO

| Setting | Recipe after bounded pilot selection |
|---|---|
| Model seed | 42; independently owned, recorded critic/sampling/shuffle RNG streams |
| Training episode horizon | 545 simulated days |
| Global environments / world size | 32 / 8; four environments per rank |
| Rollout | 128 days; 4,096 network / 8,192,000 SKU transitions |
| Global minibatch | Selected from 8,192 / 32,768 / 65,536 independently shuffled SKU transitions |
| Optimization passes | Four permutations; at most 4,000 / 1,000 / 500 steps per rollout |
| Critic warmup | Two shared pilot warmups at batch 8,192; 8,000 critic optimizer steps |
| Base budget | 404 iterations including the selected pilot: two warmups plus 402 actor rollouts |
| Base collection | 1,654,784 network / 3,309,568,000 SKU transitions |
| Maximum base actor updates | 1,608,000 / 402,000 / 201,000 before KL stopping, according to selected batch |
| Actor / spread / critic Adam LR | Selected 3e-5 / 3e-6 or 1e-5 / 1e-6; critic 3e-4; no weight decay |
| Gamma / GAE lambda | 0.999 / 0.95 |
| Ratio clip / value coefficient | 0.1 / 0.5 |
| Gate / quantity entropy coefficient | 0.001 averaged over canonical routes / zero |
| Gradient clipping / analytical mean joint SKU KL limit | 0.5 / 0.02 |
| Reward / advantage scaling | Negative native per-SKU cost / 100; rollout RMS without centering |
| Precision | FP32; no autocast/TF32; reference deterministic settings |

Keep the critic's original PPO input/normalization contract. Bootstrap
administrative cutoffs from pre-reset observations; stop GAE recursion across
physical resets. Training includes startup costs. Warmup masking is evaluation-only.

Implement arbitrary `(environment/time, SKU)` minibatching with correct SKU graph
masks, static features, and action geometry. Duplicate SKU IDs in a batch are
valid. Verify output/likelihood/gradient equivalence to the complete-row graph
reference. Merely changing the old YAML to 8,192 violates its batching contract.

Continue the selected pilot at iteration 22; do not reset its optimizer, RNGs,
or simulator. Its first 20 actor rollouts count toward the 402-rollout base run.
Rejected pilots add separate, fully accounted training work. Cache only invariant
data and preserve the selected global batch after tuning. Larger batches change
the optimization schedule, so report both sample exposure and optimizer counts.

Record actual optimizer steps and KL stops; critic explained variance/return
error by cohort; advantage RMS, clipping and gradient statistics; learned spread;
route activation; and requested/accepted shipments. Explain native cost changes
using lost sales, holding, ordering, and shipping components.

## Validation, checkpoint selection, and stopping

1. Verify teacher/scenario hashes and frozen-policy replay. Check representation,
   arbitrary SKU indexing, graph isolation, masks, likelihoods, gradients,
   pre-reset bootstrap, and bundle rejection/loading. Numerical reference checks
   are execution tests, not independently trained comparison policies.
2. Run an eight-day CPU lifecycle smoke with two warmups and two actor updates;
   smoke evaluation is two warmup plus eight measured days. Then run a full-shape
   accelerator check crossing a 545-day reset. Test fixtures are not candidates
   and cannot supply reported policy-quality metrics.
3. Validate eight-rank reductions, shuffling, checkpoint/resume, and saved-batch
   equivalence; profile distillation, PPO, and sharded evaluation. Forecast the
   complete parent fit, bounded pilots, main continuation, and final evaluation.
4. Fit and qualify the GNN parent, complete bounded pilot selection, and continue
   the winner. Preserve its iteration-2 parent and pilot checkpoints at 12 and 22.
   Thereafter save/evaluate at the iterations in
   [`retail2000_ppo_techblog.yaml`](../configs/training/retail2000_ppo_techblog.yaml)
   greater than 22. Evaluate checkpoints on primary development only. Rejected
   pilot checkpoints are ineligible for later selection or final confirmation.
5. One **404-to-804-iteration continuation** is allowed if the iteration-404 policy
   passes service, its development cost is at least 0.5% lower than iteration 340,
   and the remaining budget covers continuation plus final evaluation. Preserve
   model/optimizer/RNG state; no reinitialization or hyperparameter change. For the
   continuation, evaluate at 454, 504, 554, 604, 654, 704, 754, and 804. Otherwise
   stop at 404. This rule is fixed before training and never uses final results.
6. Rank primary-development checkpoints by native cost after service qualification.
   Evaluate only the three lowest-cost qualified checkpoints on the independent
   selection set; choose its lowest-cost qualified checkpoint, breaking exact ties
   by earlier iteration. These are checkpoints of the one GNN. Freeze one bundle
   and all identities before opening final confirmation.
7. Confirm that bundle once against frozen references and its exact pre-PPO parent.
   If no PPO checkpoint qualifies, retain/report the parent separately and label
   PPO qualification unsuccessful. No final-result tuning or second training run.

Failures and all pilot branches consume the same budget. An infrastructure
recovery may resume the same saved state; it must not add a seed or exceed the
specified three-pilot limit.
A correctness change that invalidates the serious run is a stop-and-report event,
not automatic permission for repeated retraining.

## Data and evaluation protocol

The label ranges below remain provisional until a pre-execution collision audit
against retained evidence. Register exact lists, runtime groups, RNG identities,
and hashes before use. Previously exposed final labels are not a fresh holdout.

| Partition | Proposed labels | Episodes | Days per episode |
|---|---|---:|---:|
| Distillation train | 31,000,000–31,000,127 | 128 | 545 |
| Distillation validation | 31,100,000–31,100,127 | 128 (four independent groups) | 545 |
| Common pilot training, model seed 42 | 40,400,000–40,400,191 | 192 labels in frozen rank-local groups of four | 545 |
| Selected PPO continuation | Consecutive groups within 40,420,000–40,429,999 | Reserve up to 10,000 labels; finish active pilot episodes before switching | 545 |
| Primary development, including pilot selection | 32,000,000–32,000,511 | 512 (16 independent groups) | 180 warmup + 365 measured |
| Independent checkpoint selection | 32,100,000–32,100,511 | 512 (16 independent groups) | 180 warmup + 365 measured |
| Final confirmation | 33,000,000–33,001,023 | 1,024 | 180 warmup + 365 measured |

All full evaluation groups use one process and 32 environments on H100, with
ordered groups of 32. Shard complete groups across the eight GPUs; never split
or regroup a native evaluation group to fill devices. Pair each policy on the
same group definitions and verify actual demand/lead-time stream equality.
Aggregate native episode records centrally, never average shard SDs or CVaRs.
Final uncertainty resamples complete independent groups. Reset counters after
warmup without resetting physical inventory, pipeline, clock, or RNG. Report
startup and the last 125 measured days. Evaluation streams never feed gradients.

Primary development is deliberately reused for bounded hyperparameter and
checkpoint screening. Independent selection remains unopened until the winning
training lineage is complete; final confirmation remains unopened until one
bundle is frozen. Development gates use point estimates; final acceptance uses
the stated confidence bounds. Distillation validation measures fidelity on its
four independent native groups; it is not a policy-quality confidence claim.

Freeze slow-SKU groups and demand quartiles from training information. Collect
native cost components, sample SD/CVaR95, aggregate and subgroup fill/service,
demanded retailer-SKU pairs, and requested versus realized route flows. Do not
select favorable groups after reading final results.

## Acceptance and uncertainty for the one frozen policy

Against each frozen PPO incumbent, require:

- At least 1% lower mean total cost, with a positive one-sided 95% lower bound
  for cost improvement.
- Aggregate and last-125-day fill/service loss at most 0.1 pp, including the
  corresponding one-sided noninferiority bounds.
- Slow-SKU and training-defined quartile fill/service loss at most 0.5 pp,
  inspected per retailer as well as pooled.
- No persistently zero-fill demanded pair, and no zero-fill episode/pairs where
  the comparator has none on the same streams. Minimum mean pair fill may fall
  by at most 0.5 pp versus the comparator.

Parent qualification uses the primary teacher; PPO checkpoint qualification uses
both frozen PPO references. For every stage, also preserve aggregate and late
native `(s,S)` fill/service within 0.5 pp. Apply these `(s,S)` margins separately
from the stricter PPO margins. Compare final PPO to its own pre-PPO parent and
report the actual improvement, including any regression.

Use 10,000 preregistered paired resamples of complete independent evaluation
groups, retaining common streams across policies. Report native point estimates
and paired intervals. Do not resample training seeds, claim robustness across
seeds, or treat SKU-days as independent trials. Evaluation confidence is conditional
on this single fitted policy. Failure against either PPO benchmark is not an
overall win, and missing a threshold must not trigger another network search.

## Selected compute budget: one node, eight H100s

The user selected **128 allocated H100 GPU-hours**, equivalent to **16 hours
with all eight GPUs allocated**. GPU-hours include idle allocated GPUs, failed
attempts, pilot branches, setup, and evaluation; this is not 128 node-hours.
Use up to 32 CPU cores (four per GPU worker) with a corresponding **512 CPU
core-hour ceiling**. Record actual allocations and avoid CPU oversubscription.
Portable runtime configuration exposes device, world size, global environments,
batch, and CPU threads; hostnames and scheduler/container details stay in local
execution skills and run evidence.

| Phase | Eight-GPU node-hours | GPU-hours |
|---|---:|---:|
| Correctness, distributed validation, and throughput profiles | 1 | 8 |
| Teacher collection, distillation, and parent qualification | 3 | 24 |
| Bounded PPO pilots, including pilot evaluations | 2 | 16 |
| Selected PPO continuation and optional extension | 8 | 64 |
| Frozen-reference/final evaluation and relocated reload | 1 | 8 |
| Contingency, including failures | 1 | 8 |
| **Total ceiling** | **16** | **128** |

The selected pilot's work counts toward the scientific base-run iteration budget
but remains charged to the pilot phase; do not charge it twice. Reference
caching, development evaluations, and checkpoint-selection evaluations belong
in their respective phase forecasts, not outside accounting. Reserve at least
eight GPU-hours for final evaluation/reload; increase that reservation if profiling
shows eight is insufficient, reducing other prospective allowances accordingly.

Before serious fitting, forecast the complete base plan with **25% overhead**
from measured full-shape timings, including both required pilots. Reforecast
before the PPO continuation using the selected pilot's measured throughput.
If required work will not fit, report the feasibility problem before continuing;
do not silently cut the base run, validation sample counts, or final reserve.
Omit optional pilot C and the optional training extension first. Phase allowances
may be rebalanced prospectively within the total ceiling, but tuning remains at
most two node-hours and three pilots. No second node or additional GPU is planned.

## Authorized deliverables

Use the existing `uv` environment and locked Inventory Lab simulator. Keep new
code in `src/gnn-ppo-challenger/`, ordinary configs under `configs/`, and evidence
under `runs/gnn-ppo-challenger/<run-id>/`. Preserve the completed PPO reproduction,
historical GNN results, and existing bundle loaders. Record exact commands after
implementation rather than presenting proposed CLIs as already available.

Deliver one selected deployable GNN policy, its pre-PPO parent/checkpoint history,
and a report at `src/gnn-ppo-challenger/README.md`. Include source/scenario/bundle
hashes; normalization and graph/action contracts; the fixed seed and all RNG
streams; optimizer counts; pilot configurations and rejection reasons; per-rank
throughput/utilization and stability curves; resume lineage; failures; allocated
resource use; selection records; matched native comparisons; and uncertainty
conditional on the single selected seed and policy. Report the pilot search
honestly, including its selection bias and absence of seed-robustness evidence.

Reload the selected bundle in a fresh process and relocated directory, including
its immutable reference dependency. Verify deterministic actions and native
trajectory/metric agreement before final reporting. No new model is trained for
reload verification. Report negative or incomplete outcomes honestly.

**Dispatch and execution are authorized under this plan. Preserve all stated
budget, qualification, and stopping limits; use Arena for lifecycle changes.**
