# Draft experiment: train one GNN-PPO policy

**Status: DRAFT, revised 2026-10-21. Planning only; do not dispatch or train.**
Arena experiment: `experiment-7393a6e3-4a6c-4229-8f95-f073bd577258`.

The user requested a single trained policy. This revision replaces the previous
multi-network design, preserved in
[`history/gnn-ppo-challenger-multi-network-20261021.md`](history/gnn-ppo-challenger-multi-network-20261021.md).
It does not authorize implementation, compute allocation, or development dispatch.

## Scope: one policy, one architecture, one training lineage

Train exactly one GNN actor, with model seed **42**, first by distillation from
an existing frozen MLP-PPO and then by PPO refinement of that same actor.
Use a fixed architecture: **two directed residual graph layers of width 64**.

There are no additional model seeds, architecture trials, learning-rate sweeps,
new MLP training runs, ensembles, residual-hybrid candidates, or fallback policies
trained as part of this experiment. Existing MLP-PPO policies are frozen teachers
and evaluation references only. Checkpoints are successive versions of the same
GNN, not independent candidates. Any optional training extension continues this
same model and optimizer state.

PPO still fits a value estimator alongside the actor in the single training run.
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
distilled policy, and receives the successful PPO optimizer schedule can reduce
lost-sales penalties enough to offset additional holding, ordering, and shipping.
The [root-cause review](../src/gnn/README.md#root-cause-review-against-the-current-ppo-result--2026-10-21)
motivates the information-preserving graph representation and the increase from
16 to at most 4,000 optimizer steps per rollout.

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

Collect a fixed teacher dataset: **128 training and 32 validation episodes, each
545 days**. Use deterministic teacher actions for 75% of each partition and its
stochastic distribution for the remaining 25%. Record grouping and RNG ownership.
Save compact dynamic observations and reconstruct static features by SKU identity;
never train on development, selection, or final evaluation trajectories.

Distill soft gate targets and raw conditional quantity locations, checking the
effective distribution after the shared wrapper. Supervise every eligible route,
including rare alternate routes. Report joint teacher-to-student KL, gate errors,
quantity errors, and separate route/low-demand-cohort diagnostics. Choose gate and
quantity loss weights on one fixed training calibration batch, record the rule
and values, and then freeze them.

Use independently shuffled SKU examples, minibatch **8,192**, and an initial
**100,000 optimizer steps** at learning rate 3e-4 with cosine decay to 3e-5.
Validate every 5,000 steps. A single continuation to **200,000 total steps** is
allowed if validation KL falls by at least 1% from step 80,000 to step 100,000,
parent qualification remains unmet, and the measured compute forecast fits the
cap. Continue the same optimizer; hold LR at 3e-5 during the extension. Do not
restart or introduce another seed. One training-only fit of shared gate/quantity
intercepts is allowed, with the backbone frozen and changes recorded.

Select the lowest-validation-KL checkpoint that qualifies on development. Parent
qualification requires cost no more than 1% above the teacher, aggregate/late
fill and service losses at most 0.1 pp against the teacher, and the subgroup gates
below. If no checkpoint qualifies after the bounded fit and calibration, report
that outcome and stop. Do not train another network or dispatch a hybrid fallback.

## Refine that same GNN with PPO

| Setting | Fixed recipe |
|---|---|
| Model seed | 42; independently owned, recorded critic/sampling/shuffle RNG streams |
| Training episode horizon | 545 simulated days |
| Environments / initial world size | 32 / 1 |
| Rollout | 128 days; 4,096 network / 8,192,000 SKU transitions |
| Global minibatch | 8,192 independently shuffled SKU transitions |
| Optimization passes | Four permutations; at most 4,000 steps per rollout |
| Critic warmup | Two rollouts; 8,000 critic optimizer steps |
| Base budget | 404 iterations: two critic warmups plus 402 actor rollouts |
| Base collection | 1,654,784 network / 3,309,568,000 SKU transitions |
| Maximum base actor updates | 1,608,000 optimizer steps before KL stopping |
| Actor / spread / critic Adam LR | 3e-5 / 3e-6 / 3e-4; no weight decay |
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

Start on one H100. Profile the fixed actor with dense batched graph operations
and PyG and choose a backend by correctness and end-to-end timing, not validation
reward. This is an implementation choice for the same network. Microbatching
must retain 8,192 global samples, one gradient clipping operation, and one Adam
step. Cache only invariant data. Do not enlarge the batch to improve throughput.

Record actual optimizer steps and KL stops; critic explained variance/return
error by cohort; advantage RMS, clipping and gradient statistics; learned spread;
route activation; and requested/accepted shipments. Explain native cost changes
using lost sales, holding, ordering, and shipping components.

## One-run validation, checkpoint selection, and stopping

1. Verify teacher/scenario hashes and frozen-policy replay. Check representation,
   arbitrary SKU indexing, graph isolation, masks, likelihoods, gradients,
   pre-reset bootstrap, and bundle rejection/loading. Numerical reference checks
   are execution tests, not independently trained comparison policies.
2. Run an eight-day CPU lifecycle smoke with two warmups and two actor updates;
   smoke evaluation is two warmup plus eight measured days. Then run a full-shape
   accelerator check crossing a 545-day reset. Test fixtures are not candidates
   and cannot supply reported policy-quality metrics.
3. Profile distillation, one complete PPO rollout/update, and evaluation. Freeze
   the predicted cost and finite budget before the single serious fit begins.
4. Fit and qualify the GNN parent, then refine it with the fixed PPO recipe.
   Save checkpoints at the validation iterations already listed in
   [`retail2000_ppo_techblog.yaml`](../configs/training/retail2000_ppo_techblog.yaml).
   Evaluate checkpoints on primary development only.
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

Failures consume the same budget. An infrastructure recovery may resume the
same saved state; it must not become a fresh seed or another hyperparameter trial.
A correctness change that invalidates the serious run is a stop-and-report event,
not automatic permission for repeated retraining.

## Data and evaluation protocol

The label ranges below remain provisional until a pre-execution collision audit
against retained evidence. Register exact lists, runtime groups, RNG identities,
and hashes before use. Previously exposed final labels are not a fresh holdout.

| Partition | Proposed labels | Episodes | Days per episode |
|---|---|---:|---:|
| Distillation train | 31,000,000–31,000,127 | 128 | 545 |
| Distillation validation | 31,100,000–31,100,031 | 32 | 545 |
| Online PPO, model seed 42 | Consecutive groups within 40,420,000–40,429,999 | Reserve up to 10,000 labels | 545 |
| Primary development | 32,000,000–32,000,063 | 64 | 180 warmup + 365 measured |
| Independent checkpoint selection | 32,100,000–32,100,127 | 128 | 180 warmup + 365 measured |
| Final confirmation | 33,000,000–33,001,023 | 1,024 | 180 warmup + 365 measured |

Multiple simulator episodes estimate policy quality; they do not train multiple
networks. All full evaluations use one process, 32 environments on the same device
class, and ordered groups of 32. Verify actual demand/lead-time stream equality
between policies. Reset native counters after warmup without resetting physical
inventory, pipeline, clock, or RNG. Report startup and the last 125 measured days.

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

## Reduced proposed compute budget

Replace the earlier 256–512 GPU-hour multi-network campaign with a proposed
**64 H100 GPU-hour ceiling** and **256 CPU core-hours** for this single-policy
experiment. These are planning limits, not execution authorization or measured
runtime promises. The actual small-batch GNN implementation still needs profiling.

| Phase | GPU-hour allowance |
|---|---:|
| Correctness checks and profiling | 4 |
| Teacher collection, distillation, and parent qualification | 12 |
| PPO base run and optional same-model continuation | 32 |
| Frozen-reference/final evaluation and relocated reload | 8 |
| Contingency, including failed attempts | 8 |
| **Total ceiling** | **64** |

Reserve the eight evaluation/reload hours. Before serious fitting, forecast the
complete base run from measured timings with 25% overhead. If it will not fit,
report the feasibility problem before proceeding. Drop the optional extension
before compromising final evaluation or silently reducing the base optimizer
schedule. Phase allowances can be rebalanced prospectively within the total cap,
with the evaluation reserve preserved. Extra capacity is not permission to train
additional candidates.

Use **one training GPU by default**; the two available eight-H100 nodes are
capacity, not a requirement to occupy 16 GPUs. This plan contains no multi-node
training or parallel model runs. Evaluate frozen policies sequentially on the same
runtime for pairing. Any later distributed-training proposal must preserve one
logical policy, the 8,192 global minibatch, and the optimizer-step schedule, and
must be specified separately before execution. GPU-hours count every allocated
GPU, not just elapsed wall time.

## Deliverables if subsequently authorized

Use the existing `uv` environment and locked Inventory Lab simulator. Keep new
code in `src/gnn-ppo-challenger/`, ordinary configs under `configs/`, and evidence
under `runs/gnn-ppo-challenger/<run-id>/`. Preserve the completed PPO reproduction,
historical GNN results, and existing bundle loaders. Record exact commands after
implementation rather than presenting proposed CLIs as already available.

Deliver one selected deployable GNN policy, its pre-PPO parent/checkpoint history,
and a report at `src/gnn-ppo-challenger/README.md`. Include source/scenario/bundle
hashes; normalization and graph/action contracts; the fixed seed and all RNG
streams; optimizer counts; resume lineage; failures; resource use; selection
records; matched native comparisons; and the single-model uncertainty limitation.

Reload the selected bundle in a fresh process and relocated directory, including
its immutable reference dependency. Verify deterministic actions and native
trajectory/metric agreement before final reporting. No new model is trained for
reload verification. Report negative or incomplete outcomes honestly.

**The Arena experiment stays in DRAFT. This revision updates the plan only and
must not dispatch development.**
