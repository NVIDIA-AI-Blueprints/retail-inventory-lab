# Draft experiment: give a graph actor a competitive PPO training regime

**Status: draft only, 2026-10-21. No dispatch, implementation, training, evaluation,
or resource reservation is authorized by this document.** It proposes a new
experiment and does not activate or replace the historical GNN assignment.

## Objective and falsifiable hypotheses

On `retail_10n_2000sku_v1`, develop a GNN-PPO policy that lowers native total cost
relative to the strongest available MLP-PPO while preserving service. Target at
least **1% additional cost reduction**, with a positive one-sided 95% lower
confidence bound for improvement and no more than **0.1 percentage point** loss
in aggregate or late-window fill/service. Establish reliability across training
seeds, rather than promoting one unusually good seed.

The [root-cause review](../src/gnn/README.md#root-cause-review-against-the-current-ppo-result--2026-10-21)
identified a 16-versus-4,000 optimizer-step difference per rollout, historical
route aliasing, parent calibration error, and substantial seed variability.
The repaired GNN's 14.12% / 2.82% savings and newer PPO's 23.80% savings were
measured under different protocols. Those numbers motivate this plan but do not
constitute a paired comparison or an architectural ceiling.

Test the following hypotheses in order:

1. A graph actor with repaired route information can reproduce a strong MLP-PPO
   policy closely enough to avoid starting PPO with a service disadvantage.
2. With independent SKU minibatches, the successful PPO numerical contract, and
   adequate critic fitting, that graph actor can improve beyond its teacher.
3. Directed route-conditioned messages improve replenishment decisions beyond
   a similarly initialized MLP at the same information and training budget.

Expected operational mechanism: better upstream/downstream replenishment lowers
lost-sales penalties sufficiently to pay for any additional holding, ordering,
and shipping. Cost components and requested-versus-realized flows must support
this interpretation; training reward alone is insufficient.

## Comparators and what each comparison means

Use the successful [PPO reproduction](../src/ppo/README.md) as the numerical
reference. Freeze these artifact identities before any new learning:

- Uploaded PPO `scheduled-390`: SHA-256
  `6a630544a68bb6b7db94b37ab205108937d15857520aa3fa7b42aadf38f383ee`.
  This is the primary frozen incumbent and proposed distillation teacher because
  its verified historical result is stronger than the fresh reproduction.
- Fresh PPO `iteration-404`: SHA-256
  `c25fbc3f5e535f14283c10385964b7a086098185dec7fef3cec9d46c8d56c44a`.
  Retain as the reproducible secondary incumbent.
- Native untuned `(s,S)`, pristine imitation, and both repaired historical GNN
  seeds: reevaluate as contextual references, not as substitutes for strong PPO.

Reevaluate all on the new development protocol. Do not choose a weaker teacher
or benchmark after seeing results. Verify artifacts and scenario inputs; missing
teacher material blocks this exact design rather than permitting substitution.

| Arm | Initialization and training | Purpose |
|---|---|---|
| M0 | Frozen uploaded PPO; no new learning | Primary deployment incumbent |
| M1 | Exact M0 actor/spread, fresh critic and optimizers; more PPO | Controls for additional reinforcement-learning budget |
| M2 | Fresh width-256 MLP distilled on the same data as GNN; same PPO | Controls for distillation and parent fitting |
| G | Fresh graph actor distilled from M0; same PPO | Main graph-actor challenger |
| H, conditional | Frozen M0 actor plus a zero-output graph correction; same PPO | Best-performance fallback if distillation limits G |
| HM, conditional | Frozen M0 actor plus a zero-output MLP correction; same PPO | Controls for residual capacity and incumbent reuse in H |

The main scientific comparison is G versus M2, supplemented by G versus M1.
An operational improvement must also beat both frozen PPO incumbents. G versus
M0 alone cannot distinguish architecture from additional training. H is explicitly
an **MLP-plus-GNN hybrid**, not evidence that a standalone graph actor is superior.
If H is used, include HM; otherwise omit both. Charge teacher acquisition, extra
supervision, and distillation separately when reporting end-to-end compute.

## Information, architecture, and distribution contracts

Use exactly the information available to the 635-feature PPO projection:
on-hand and total inbound stock at the six destinations; demand moments and
absolute scales; route costs, lead-time PMFs/support, bounds, capacities, roles,
and canonical connectivity/rank. Do not add pipeline age, a clock, future draws,
other-SKU dynamic state, or teacher actions as inference inputs. Richer observations
would require a separate matched MLP experiment and are outside this search.

Create a versioned graph view of those same fields. Maintain an explicit column
manifest showing where every PPO field appears in the graph inputs or topology;
check reconstruction of the canonical fields and explain any redundancy removed.
Preserve categorical roles, priority, support/finite masks, and canonical location
information already available to MLP. Do not introduce a SKU-ID embedding or
normalize constant route fields independently until all distinctions vanish.
Fit shared continuous-field statistics on training data only; freeze them during
PPO and deployment. The critic retains the verified PPO normalization unchanged.

Initial graph candidate: two directed residual message-passing layers, width 64,
with separate upstream and downstream projections, semantic edge-conditioned
message weights, explicit self-state paths, and shared route gate/quantity heads.
Initialize the route-priority gate from the repaired prior, while keeping it
trainable. Preserve each connecting route's lead-time/cost/priority information
in the message; decoder-only edge features are insufficient. Keep the edge gate's
initial scale controlled and record its saturation/gradient statistics.

The short architecture search contains only G64×2, G128×2, and G64×3. Start with
G64×2 to reduce computation without reverting the route repair. If capacity probes
and qualified parents show it is insufficient, test the alternatives one change
at a time. Neither depth nor width is assumed to improve quality. Audit residual
connections and canonical role encoding together with any symmetry claims.

Use the successful PPO **Bernoulli + physical-unit LogNormal** distribution,
learned per-canonical-route spreads, alternate-route floor/prior and reference
residual, joint per-SKU likelihood/KL, and deterministic conditional-median decoder.
Do not port the historical sigmoid quantity cap, fixed spread, or summed entropy.

For distillation, match teacher raw gate logits/probabilities and quantity
locations, then verify the effective distribution after the common wrapper.
Copy the teacher's learned spreads as the initial spreads for G, M1, and M2.
Retain the same immutable imitation-reference network used by the incumbent's
alternate-route wrapper. Thus G has a graph **trainable actor**, but its inference
bundle still includes that common frozen MLP reference; include its compute in
all timings. It is not a hidden teacher fallback or a fully MLP-free deployment.
H additionally retains the full frozen PPO actor, and must be labeled accordingly.

For H/HM, add zero-initialized output corrections to incumbent gate logits and
raw quantity locations, with the same reference wrapper and initial spreads.
Freeze the incumbent actor; train only corrections and spreads. Initial effective
actions/distributions must match M0 exactly. Use a nonzero initialized correction
backbone with zero final heads, and verify backbone gradients appear after head
updates. Match HM's trainable parameter count to H within 10% and give it the same
inputs, tuning allowance, and optimizer schedule.

## Distillation: start from a policy worth improving

Collect a new, fixed dataset before candidate selection: 128 training and 32
validation episodes, **545 days each**, using the same native runtime/grouping
and raw observations for all students. Include a declared 75% of training
episodes from deterministic M0 and 25% from its stochastic distribution. This
covers incumbent behavior and nearby states; no development/final states enter
supervision. Save compact dynamic observations and reconstruct static fields by
SKU identity to avoid materializing repeated 635-column tensors unnecessarily.

Train students on soft gate targets and conditional quantity-location targets,
with separate reporting for primary/alternate routes and low-demand SKUs.
Choose the initial loss scales by equalizing nonzero gate/quantity gradient norms
on one fixed training calibration batch, then freeze them for every student.
Supervise quantities on every eligible route; do not let rare alternate-route
activation remove their entire learning signal. Report teacher-to-student joint
KL in addition to classification and conditional quantity errors.

Use independently shuffled SKU examples and minibatch 8,192. Initial supervised
budget: 100,000 optimizer steps at 3e-4, with a predetermined cosine decay to 3e-5
and validation every 5,000 steps; allow one extension to 200,000 steps only if
held-out fidelity is still improving and native parent qualification is unmet.
Apply the same rule and work ceiling to M2. Pick the lowest validation joint-KL
checkpoint that passes native qualification; do not pick on final data.

A parent qualifies on development only if cost is no more than 1% above M0,
aggregate and late fill/service are within 0.1 pp of M0, and the demanded-pair
and slow-SKU gates below pass. Report per-route recall, positive-quantity error,
false alternate requests, first-180-day behavior, and all calibration changes.
A training-only two-intercept calibration is allowed once per student with the
backbone frozen and must be equally available to M2. Never silently loosen gates.

If no G parent qualifies after the bounded fit/extension and capacity diagnosis,
report that result and activate H/HM if the reserved budget allows. Do not spend
full PPO training trying to repair a clearly inferior G parent. A single optional
training-only dataset aggregation round may replace the supervised extension:
collect 32 student-rollout episodes, label them with M0, and give the identical
union dataset and update budget to G and M2. Register this choice before collection;
it counts within the same distillation and search budget.

## PPO recipe and optimization work

Use the successful PPO collector, detailed native per-SKU reward, reset/bootstrap
semantics, and loss arithmetic as the starting point. Adapt interfaces in a new
experiment package and prove MLP parity; preserve the completed reproduction.

| Setting | Proposed common value |
|---|---|
| Training episode horizon | 545 simulated days |
| Simulation environments / initial world size | 32 / 1 |
| Rollout | 128 days; 4,096 network / 8,192,000 SKU transitions |
| Global minibatch | 8,192 independently shuffled SKU transitions |
| Optimization passes | Four fresh permutations; at most 4,000 steps per rollout |
| Initial critic warmup | Two rollouts; 8,000 critic optimizer steps |
| Full budget | 404 iterations: two warmups plus 402 actor rollouts |
| Total collection | 1,654,784 network / 3,309,568,000 SKU transitions |
| Maximum actor optimizer work | 1,608,000 steps before KL stopping |
| Actor / spread / critic Adam LR | 3e-5 / 3e-6 / 3e-4; no weight decay |
| Gamma / GAE lambda | 0.999 / 0.95 |
| Ratio clip / value coefficient | 0.1 / 0.5 |
| Gate / quantity entropy coefficient | 0.001 averaged over canonical routes / zero |
| Gradient norm / analytical mean joint SKU KL limit | 0.5 / 0.02 |
| Reward / advantage scaling | Negative native per-SKU cost / 100; rollout RMS, no centering |
| Precision | FP32, no autocast/TF32; reference deterministic settings |

Keep a separate width-256 MLP critic for every actor. For each paired seed,
initialize critics from identical tensors and give them the same inputs.
Administrative cutoffs bootstrap from pre-reset observations; GAE stops across
physical resets. Training includes startup cost; warmup masking is evaluation-only.

The old GNN requires `[environment-row, all-SKUs, features]`. Implement an indexed
SKU adapter that accepts arbitrary `(environment/time, SKU)` samples, gathers the
correct graph masks/static features/action geometry, and batches independent small
graphs. Duplicate SKU IDs in a minibatch are valid. Prove output, likelihood, and
accumulated-gradient equivalence against the full-row reference on matched examples.
Setting the old YAML minibatch to 8,192 alone is invalid.

Begin on one device. Use measured dense batched graph kernels or PyG, whichever
passes parity and gives lower end-to-end time; the graph is small, so neighbor
sampling and storage migration are not priorities. Microbatching is allowed only
with gradients accumulated to the same 8,192 global samples, one clipping operation,
and one Adam step. Do not inflate batches to fit memory or improve throughput.
Cache only invariant inputs, not embeddings affected by trainable parameters.

Record actual steps, KL stops, critic explained variance/return error by demand
cohort, advantage RMS, clip fraction, actor/critic gradient norms before clipping,
spread values, alternate-route support, bound/median behavior, and route-level
requested/accepted quantities. Inspect lost-sales versus inventory-cost changes.
Do not infer critic convergence from two warmup rollouts or optimizer count alone.

## Stages, selection, and bounded search

1. **Freeze and replay.** Verify the two PPO artifacts and scenario hashes; evaluate
   all frozen contextual references on development. Prove the adapted MLP trainer
   matches original numerical behavior on fixed batches and a short rollout.
2. **Representation and execution checks.** Reproduce historical contradictory
   routes; test current graph separability and a small supervised fit. Check graph
   isolation, arbitrary SKU indices, masks, finite actions, all intended gradients,
   and incompatible-bundle rejection. Run eight-day CPU smoke (two warmups, two
   actor updates; evaluation two warmup plus eight measured days), then a full-shape
   accelerator smoke crossing the 545-day administrative boundary. Neither is a
   quality result.
3. **Profile and qualify parents.** Measure complete rollout/update/evaluation time
   at minibatch 8,192 and estimate the full campaign before serious training.
   Complete distillation/qualification for G64×2 and M2, then one full common-recipe
   PPO run for each discovery seed before hyperparameter tuning.
4. **Bounded development.** Discovery seeds are 42, 43, 44. The ceiling is four
   substantive GNN candidates total: the initial G64×2 plus up to three changes
   chosen from width, depth, actor LR, or H. A width/depth or LR change is a new
   candidate; H counts as one. Test actor LR only at 1e-5, 3e-5, or 1e-4, leaving
   critic/distribution fixed. Give M1/M2 (and HM if active) the same LR choices and
   number of tuning trials. Record each hypothesis before its run. Do not create
   a Cartesian-product search or re-label failed variants as infrastructure work.
5. **Select recipes, then replicate.** On development, rank each recipe by mean
   relative cost across all three seeds, subject to every seed's service gates;
   break differences below 0.25% by lower worst-seed cost, then inference latency.
   Choose one graph-family recipe and its strongest applicable MLP control on the
   independent selection set. No winner is chosen by minimum single-seed cost.
   Freeze recipes and run five new paired seeds: 101–105. The final learning
   roster is G, M1, and M2 if G wins development, or H, HM, and M1 if H wins.
   This preserves both the strongest continuation control and the architectural
   control, even when one is weaker on development. Parent fitting is repeated
   where applicable; M1 always starts from the same frozen incumbent.
6. **Freeze bundles, then confirm once.** Each replication seed selects its
   checkpoint using the same development rule. Freeze all bundle/source hashes
   and the canonical deployment seed (lowest qualified selection-set cost) before
   opening final evaluation. Evaluate all five seeds and comparators, even if the
   first results are unfavorable. No tuning follows confirmation.

Use the original recorded validation iterations from
[`retail2000_ppo_techblog.yaml`](../configs/training/retail2000_ppo_techblog.yaml)
for all arms, including iteration 404. At each landmark, select the lowest-cost
service-qualified checkpoint; earliest iteration breaks exact ties. Use M0,
secondary frozen PPO, and native baseline for checkpoint qualification; compare
selected learned controls only after their own checkpoints are frozen, avoiding
a circular selection dependency. Report unqualified runs and fallback-to-parent
explicitly, not as successful PPO.

Reserve one possible **404-to-804-iteration extension** for the selected graph
recipe and its matched strongest MLP control. Decide during discovery only: permit
it if the graph's across-seed qualified cost improves by at least 0.5% between
iterations 340 and 404, every seed passes service at 404, and measured resources
fit the reserve. Continue existing optimizer/RNG state; give both arms the same
400 additional actor rollouts. Freeze the resulting horizon before seeds 101–105.
A tested resume path is required. Do not extend because a final result disappoints.

Stop new variants after the four-candidate ceiling, two consecutive completed
variants with less than 0.5% qualified across-seed improvement, or the prospectively
fixed resource limit. Numerical failures pause that run for diagnosis; all wasted
work remains charged. Insufficient resources yield an incomplete experiment,
not a shortened run represented as a matched full-budget comparison.

## Data partitions and evaluation

Proposed label namespaces are provisional until a repository/evidence collision
audit verifies them before execution. Freeze exact lists, ordered groups, RNG
streams, and configuration hashes in a preregistration manifest. Historical
confirmation labels are exposed data and cannot become the new holdout.

| Partition | Proposed labels | Episodes | Days per episode | Use |
|---|---|---:|---:|---|
| Distillation train | 31,000,000–31,000,127 | 128 | 545 | 96 deterministic / 32 stochastic teacher episodes |
| Distillation validation | 31,100,000–31,100,031 | 32 | 545 | 24 deterministic / 8 stochastic; fitting diagnostics only |
| Online PPO training | 40,000,000 + 10,000 × seed, consecutive groups | Up to 10,000 reserved/seed | 545 | Same exogenous label schedule for paired arms |
| Primary development | 32,000,000–32,000,063 | 64 | 180 + 365 | Checkpoints and bounded search |
| Independent selection | 32,100,000–32,100,127 | 128 | 180 + 365 | Recipe ranking and frozen deployment-seed selection |
| Final confirmation | 33,000,000–33,001,023 | 1,024 | 180 + 365 | Open once after all freezes |
| Optional aggregated student data | 31,200,000–31,200,031 | 32 | 545 | Training only; joint dataset for G/M2 |

Allocate distinct seed/arm subranges for optional student data if more than one
student requires collection; record the complete union before fitting. Reserved
online ranges must cover actual resets, including any extension, without overlap.

Full evaluation uses one process, 32 environments on a fixed device class, and
ordered groups of 32; all arms use the same evaluator and actual demand/lead-time
streams. Native counters reset after 180 days while physical inventory, pipeline,
clock, and RNG state continue. Also report startup and the last 125 measured days.
An evaluator must accept explicit frozen policy callables without changing native
transitions. Do not compare separate CPU/two-env and GPU/32-env streams as paired.

Preserve slow-SKU classes and demand quartiles defined from training information.
Collect total/native component costs, sample SD/CVaR95, fill/service, all demanded
retailer-SKU pairs, route activation, and requested versus accepted shipments.
No new group definitions or favorable metric subsets may be chosen on final data.

## Success criteria and uncertainty

For parent qualification, apply the gates below against M0 and native baseline.
For PPO checkpoint qualification, apply them against M0, the reproducible frozen
PPO, and native baseline. For recipe ranking and final claims, additionally apply
them against the independently selected matched MLP controls; use the strictest
applicable comparator. Never select two checkpoints conditional on each other.

- Aggregate and last-125-day fill/service loss no greater than 0.1 pp.
- Slow-SKU and training-defined demand-quartile fill/service loss no greater than
  0.5 pp, reported for each retailer as well as pooled.
- No persistently zero-fill demanded pair; no zero-fill episode/pairs if the
  comparator has none on those same streams. Minimum mean pair fill may decline
  by at most 0.5 pp relative to the comparator. Report the worst individual pairs.
- Native `(s,S)` service must also remain within the historical 0.5 pp limits.

For a robust superiority claim, require at least 1% mean cost reduction across
five new training seeds versus M0 and the strongest matched MLP control, a positive
one-sided 95% lower bound for each cost improvement, and service noninferiority
with one-sided bounds at the declared margins. Require every GNN seed to pass the
point-estimate service gates and at least four of five to improve cost against
their paired MLP run. Also require a positive cost-improvement bound versus the
secondary frozen PPO. All required comparisons must pass; do not select whichever
comparator gives the favorable claim.

Use 10,000 preregistered paired resamples, resampling training-seed pairs and
independent evaluation groups while preserving common streams across policies.
Report per-seed paired intervals, the across-seed estimate/interval, and all raw
seed results. Do not treat millions of SKU-days as independent replicates or
multiply sample size by pairing every seed with the same final episodes. Five
training seeds still provide limited evidence about training variability.

Report cost/SD/CVaR and inference latency even if they are not primary acceptance
gates. A single superior deployment bundle may be reported as such, but cannot
replace the across-seed result. An H win establishes hybrid improvement; a G win
against M2 supports graph-actor benefit within this fixed scenario and contract.
Neither establishes generalization to other topologies.

## Proposed resource envelope and feasibility decision

This draft proposes, but does not authorize, a ceiling of **512 accelerator-hours**,
**4,096 CPU core-hours**, and **eight concurrent accelerators** for the entire
campaign, including controls, failed jobs, distillation, profiling, and evaluation.
Hardware/site selection belongs to execution settings, not policy code. Do not
inherit resource authorization from earlier experiments.

Reserve at least 40% of accelerator-hours for the five-seed graph/MLP replication
and final evaluation/reload before admitting a new search candidate. Initial
checks/profiling may consume at most 16 accelerator-hours. Before serious work,
use measured full-iteration and evaluation time plus 25% overhead to produce a
finite arm-by-arm budget. If the base discovery, five-seed replication, and final
roster do not fit, reduce optional variants/extension first and settle a revised
prospective scope before training. Do not quietly reduce the main optimizer budget.
A profiler establishes feasibility, not permission to exceed these ceilings.

Report both fixed-data/schedule quality and equal-compute performance. For the
latter, compare retained checkpoints at a common preregistered training compute
cutoff with identical evaluation overhead accounting; label this a separate
comparison. At recipe freeze, set that cutoff to the smallest across-family
median adaptation compute observed in completed discovery runs; freeze it before
replication. Adaptation includes distillation where used and PPO in every arm.
Compare only checkpoints available within the cutoff, with qualification failures
retained. Also report total training cost, inference latency, and amortized
teacher/distillation expense. A quality gain purchased by more compute is valid
when disclosed, but is not evidence of better compute efficiency.

## Implementation and deliverables if later authorized

Use the existing `uv` environment and locked native simulator; public Inventory
Lab APIs own demand, lead times, feasibility, costs, rewards, and metrics.
Keep new policy/trainer/adapter code in `src/gnn-ppo-challenger/`,
ordinary configs under `configs/`, and evidence under a new
`runs/gnn-ppo-challenger/<run-id>/`. Preserve historical bundles/loaders and the
successful PPO reproduction. Introduce only adapters that are necessary for
actor interchange, indexed SKU batching, evaluation, and tested resume.

The implementation deliverable must include validated config readers, separate
training/evaluation/selection entry points, versioned portable inference bundles,
and exact runnable commands recorded after implementation. CLI names and configs
are intentionally not presented here as already existing.

Before full confirmation, reload every selected bundle in a fresh process and
relocated directory; verify deterministic actions, native trajectory/metric
agreement, topology/action identity, frozen transforms, and reference-network
identity. Capture source/scenario/bundle hashes, seeds and RNG ownership, all
actual optimizer counts, resume lineage, failures, resource accounting, checkpoint
selection, and teacher-versus-new-result provenance. Write the final report with
all arms and rejected seeds, including negative or inconclusive outcomes.

**Current deliverable is this plan only. Execution requires a subsequent user
instruction; no experiment is dispatched as part of drafting it.**
