# Hybrid retailer (s,S) and upstream MLP-PPO

Experiment: `experiment-fc54f756-1594-4199-8ae6-f9cf5e5635f0`.
Parent: `experiment-de15a62a-43de-4e8a-be6a-b81c8e7fa773`.
Execution and numerical-recovery restart authorized by the user on 2026-10-25.
This revision supersedes earlier numerical-recovery predeclarations. Proceed with the plan below;
Arena owns the current experiment and worker lifecycle status.

Read the [academic literature review](hybrid-retailer-ss-upstream-ppo-literature.md)
for findings, primary-source links and limits. The settings below are the approved design, to be frozen in execution manifests
before experiments begin.

## User requirements and hypothesis

Use the existing `retail_10n_2000sku_v1` network. Minimize expected total native
network cost. Fill, service, cost dispersion and tail risk are informative only:
no 97% floor, KPI feasibility filter, service bonus, multiobjective reward or
service-based early stopping. Existing physical constraints remain mandatory.
Native lost-sales penalties remain part of total cost.

Tune a separate pair of retailer multipliers for each of the four retailers,
shared across that retailer's 2,000 SKUs. Tune once, then freeze the multipliers
throughout PPO training, checkpoint selection and final evaluation. Use MLP
policy functions trained with PPO for all controllable upstream replenishment.
Assume all 16 GPUs are available; total concurrent experiment allocation may not
exceed 16, including evaluation and auxiliary jobs.

Hypothesis: with the same frozen retailer rules, state-dependent upstream
MLP-PPO can reduce out-of-sample mean total cost relative to native upstream
(s,S), and may improve on a separately cost-tuned upstream (s,S) comparator.
A valid negative result is informative; successful execution does not imply
cost superiority or global optimality.

## Decision ownership and model

The graph has four suppliers (IDs 1–4), two DCs (5–6), and four retailers (7–10).
Use public graph role/eligibility masks in code rather than hard-coded IDs.
The suppliers have infinite stock and no replenishment decisions of their own.
Here, upstream RL means ordering into both DCs from eligible suppliers; it does
not create manufacturing or supplier-stock decisions absent from the scenario.

| Decisions | Owner | Expected eligible action entries |
|---|---|---:|
| Supplier-to-DC requests, including eligible alternative sourcing | Joint upstream MLP actor | 8,000 |
| DC-to-retailer requests | Frozen retailer (s,S) rules; native primary-route selection | 16,000 |
| Accepted shipments, inventory rationing, arrivals, demand and costs | Native Inventory Lab | Unchanged |

Each SKU has four eligible upstream routes and eight eligible retailer routes.
The retailer rule uses its native primary routes; unused alternatives remain
zero. Ownership masks cover all 24,000 actions without overlap. A retailer's
incoming edge is its replenishment decision even though the source is a DC;
PPO must not overwrite it. RL does not separately allocate DC stock among
retailers in this experiment. Native feasibility still governs accepted shipments.

State: observable on-hand inventory, total inbound inventory, published demand
and new-order lead-time forecasts, costs, graph eligibility and current retailer
thresholds/requests computed from that same pre-transition state. The upstream
actor may observe all six inventory destinations for its SKU. Forecasts and
retailer requests are available before decisions; no future demand, sampled
transit time, hidden pipeline arrival bucket, seed or reset flag enters either
network. Do not silently expose simulator-private state. These aggregate
observations may not be fully Markov under stochastic lead times; that is an
explicit feed-forward-model limitation, not a claim of full observability.

Decisions are composed once from the same state and submitted together. Exogenous
information is native demand and lead-time realization. Transition and feasibility
are native APIs. The scored objective is expected sum of native costs over 365
measurement days after 60 warmup days, with continuous physical state across the
warmup boundary. Every full training/evaluation episode lasts 425 days.

## Stage 1: tune and freeze retailer (s,S)

For retailer r and SKU k, let the native dynamic thresholds be s0 and S0, with
Q0 = S0 - s0. Apply:

```
s[r,k] = ceil(a[r] * s0[r,k])
Q[r,k] = ceil(b[r] * Q0[r,k])
S[r,k] = s[r,k] + Q[r,k]
```

There are eight tunable scalars: four a values and four b values. Freeze the
multipliers, not the state-dependent native threshold calculation. Preserve the
native inventory-position definition, zero-demand handling and ordering rule.

Hold upstream control at the native untuned policy during this calibration.
Evaluate each full eight-dimensional vector in the whole network and select by
network cost, never by independent retailer-local objectives. All candidates
use matched exogenous streams. Proposed bounds are a in [0.5,3.0] and b in
[0.25,2.0], allowing reductions as well as increases because there is no service
constraint. Bounds and candidate generation are frozen before simulation.

1. Verify the all-unit vector exactly reproduces the native policy, including
   full-horizon CUDA replay, before tuning.
2. Evaluate 128 unique joint vectors on 32 tuning episodes: the unit vector,
   the historical shared (1.5,0.75) setting applied only to retailers, and 126
   fixed-seed Sobol vectors. The historical setting is an anchor, not an assumed
   winner or an inherited service target.
3. Refine around the four lowest-cost vectors using 32 unique joint proposals
   per center, with deterministic clipped offsets in [-0.25,0.25] per coordinate.
   Deduplicate and regenerate before evaluation to cap the search at 256 unique
   vectors. Complete the first stage before choosing refinement centers.
4. Reevaluate the eight lowest tuning-cost vectors on a separate 128-episode
   retailer-selection set. Select minimum mean network cost; exact ties break
   by fixed candidate ID. Report sampling intervals and boundary hits.
5. Export the four named multiplier pairs, source/config hashes and selection
   record; reload and hash-freeze them before any PPO training.

This bounded joint search avoids the 20,736 combinations of four independent
12-point retailer grids. It is not exhaustive. Calibration remains conditional
on native upstream control, so the final hybrid is not jointly optimized. Do not
alternate retailer search with PPO or retune retailers after seeing PPO results.

## Stage 2: upstream MLP-PPO

Start from the closest maintained public MLP/TorchRL example and inspect the
verified [repository PPO implementation](../src/ppo/README.md). Reuse supported
interfaces and proven components without importing its service constraints,
545-day horizon, final weights or unrelated experiment execution machinery.

Proposed actor: one parameter-shared feed-forward network applied per SKU,
with two 256-unit SiLU hidden layers. It sees the SKU's six-destination observable
network state, role/route/cost/forecast features and four frozen retailer requests,
and jointly outputs decisions for both DCs' four eligible upstream routes.
This is centralized upstream coordination with shared parameters across SKUs,
not independent DC agents pursuing local rewards. No GNN or recurrent policy.
An independent MLP critic uses the same permissible observations.

Use a Bernoulli order gate plus a positive conditional quantity distribution for
each upstream route, with fixed forecast-based physical-unit scaling. Begin with
the repository's verified gated LogNormal likelihood pattern; exclude deterministic
retailer actions from PPO log probabilities and entropy. The initial log spread is
0.1 with declared smooth bounds [0.05,0.30]. Restore smooth alternative-route
median bounds using a demand-based prior and a frozen copy of this attempt's
native-cloned actor, not the completed all-node PPO weights. For each alternative
route let prior=max(1,0.25*destination_mean_daily_demand), deriving DC demand
from the actual downstream network as in the previous PPO. Set the effective
log location to log(prior/quantity_scale) + log(4)*tanh((raw_location -
frozen_reference_location)/log(4)). The conditional median therefore lies
between prior/4 and 4*prior. Freeze and export the reference actor and prior.
This explicitly replaces the former prohibition on reference-based quantity
bounds. Primary-route locations initially remain unrestricted; neither bounded
medians nor bounded spread are a hard bound on sampled LogNormal quantities.
All eligible upstream routes remain reachable. Preserve ordinary Bernoulli gates;
do not add the old alternative-route probability floor as an untested extra change.
Use the same effective locations and actual gate probabilities in sampling,
physical-unit likelihood, KL, entropy where applicable, and deterministic decoding.
The inference decoder uses gate probability >=0.5 and conditional median; use
this decoder for selection and final comparison. Do not clip executed samples
while retaining a likelihood for unclipped samples. Requested and accepted
actions remain distinct.

Apply signed log1p to forecast-scaled dynamic quantity observations before both
actor and critic, using the same transformation in cloning, collection, PPO
minibatches and deployment. Persist the normalization version and reject old
incompatible bundles. Preserve native units in the simulator and native cost
reward; observation compression does not change the business objective.

Use native detailed cost attribution: per-SKU reward is the negative cost at
ALL nodes for that SKU divided by a single fixed scale (initial proposal 100).
The sum must reconcile with native total network cost. The current graph has no
listed shared capacity pools; nevertheless verify SKU-separable dynamics and
costs before treating SKU transitions as PPO units. Each ratio then covers all
four upstream route decisions for one SKU. If runtime evidence reveals coupling
that invalidates this factorization, revise the learning formulation explicitly
before training; do not silently substitute a locally optimized reward.

Train on the same finite 425-day objective: no immediate cost contribution during
60 warmup days, negative native costs for the following 365 days, and gamma=1.
Retain warmup transitions for credit assignment. Bootstrap at ordinary rollout
boundaries using the actual successor before any reset; the end of this declared
finite objective has zero terminal value. GAE must not bridge episode resets.
Do not silently treat this as the old continuing-task gamma=0.999 recipe. Keep
clock/terminal flags out of the actor to limit terminal-specific behavior, and
report startup and late-window diagnostics separately.

Use a short behavior-cloning initialization to reproduce native upstream requests
under the frozen retailers using training-only trajectories. Predeclare its data,
budget and loss; export the initialization separately. PPO thereafter uses native
network cost and ordinary exploration regularization, with no permanent cloning
penalty, teacher fallback or service guardrail. Existing final learned-policy
weights are not initialization data. Native imitation has no positive quantity
labels on unused alternative routes; do not treat those quantity heads as trained.
The demand prior and frozen-reference residual above supply their initial median.
Record per-route positive-label coverage and initial action magnitudes.

Fit the independent critic for the first two rollout updates while keeping actor,
reference actor and spread fixed, following the previous PPO warmup pattern.
Count these two updates within the 404-update budget, leaving at most 402 joint
updates. Recompute returns from the unchanged finite-horizon objective. Keep
per-update actor/spread hash evidence proving critic-only warmup.

Proposed PPO defaults: 32 environments per learner, 128-day rollout segments,
4,096 environment transitions per update, four optimizer epochs, minibatches of
8,192 SKU transitions, GAE lambda 0.95, critic learning rate 3e-4, value coefficient
0.5, gate entropy coefficient 0.001, gradient norm limit 0.5, and KL early-stop
threshold 0.02. Sample every SKU uniformly; do not normalize away relative cost
magnitudes with per-SKU reward whitening. Record environment and SKU transitions
separately. These defaults require a successful full-shape proof of life.

After the revised regression gates below and a 64-update serious pilot with
reload/evaluation pass, run four fixed PPO settings:
actor learning rate {3e-5,1e-4} crossed with ratio clip {0.1,0.2}. Use model seeds
42,43,44,45 for every setting: 16 independent learners, one GPU each. Each learner
has a maximum of 404 updates (1,654,784 environment transitions) and an initial
8-hour wall cap. Use identical sample budgets and checkpoint schedule across
settings; evaluate every 16 updates and at the last completed update. The pilot
may continue as its declared setting/seed only if its configuration and data
contract were unchanged; otherwise preserve it as a separate attempt.

Select each run's lowest-validation-cost checkpoint. Select the deployable run
and checkpoint solely by minimum mean cost on the PPO validation set, with ties
by configuration ID, seed, then earlier update. Publish every run's results and
failures, plus the four seed results for the selected configuration. Never choose
on confirmation or label a numerical-failure fallback as a trained winner.
No performance-based early stopping on service; KL/numerical checks are optimizer
validity checks, not alternative business objectives.

## Data separation, baselines and final confirmation

Reserve fresh, disjoint episode-label namespaces before collecting data, and
check against earlier experiments. Persist exact labels, ordered groups and
actual exogenous hashes. The worker must write the manifest before the first
simulation; no historical confirmation set is used for tuning this experiment.

| Purpose | Episodes | Use |
|---|---:|---|
| Smoke/reload | 2 plus declared repeat subsets | Wiring, device and export checks |
| Retailer search | 32 shared across vectors | Candidate generation/refinement |
| Retailer selection | 128 | Freeze the retailer multipliers |
| PPO training and optional cloning | Fresh, separately seeded streams | Gradient updates only |
| PPO validation | 128, distinct from retailer selection | Checkpoints and configuration/seed selection |
| New final confirmation | 1,000 | Frozen policies and comparators only |
| Historical parent replay | Parent's 64 labels | Optional continuity audit; not new held-out evidence |

All scored evaluations use CUDA, identical native scenario/revision and two-row
ordered rollout groups. Parallelize complete groups or whole policies across
GPUs without changing group-derived RNG seeds or batch-row identities. Compare
actual demand and lead-time realizations, not seed lists alone. Training may use
larger batches on independent streams. Test cross-GPU replay before scaling.

Required comparisons on the same new 1,000 confirmation episodes:

| ID | Retailer policy | Upstream policy | Question |
|---|---|---|---|
| B0 | Untuned native | Untuned native | Improvement over the direct parent |
| B1 | Newly tuned and frozen | Untuned native | Incremental value of upstream PPO |
| B2 | Same frozen retailers | Cost-tuned DC-specific (s,S) | Value beyond additional static upstream tuning |
| H | Same frozen retailers | Selected MLP-PPO | Proposed hybrid |

For B2, tune two DC-specific multiplier pairs using the same proposed bounds,
128 joint vectors on 32 development episodes and eight finalists on 128 separate
selection episodes, with native routes and no service constraint. Do not modify
the frozen retailers. Allocate separate baseline-selection labels or explicitly
predeclare shared development streams; final labels remain untouched.

Also reevaluate the already-frozen all-node tuned (s,S) bundle from
`experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52` as a contextual comparator. It
was selected with a service constraint and shared multipliers, so label those
differences. An existing all-node PPO bundle may be added as context if reload
and observation contracts match; its different training budget/horizon cannot
support an equal-budget architecture claim. Do not retrain unrelated experiments.

Evaluate the four seeds of the selected PPO configuration on the final set,
including the preselected deployment seed. Final results never change selection.
Report paired cost differences and 95% whole-rollout-group bootstrap intervals
(20,000 resamples with a fixed analysis seed), plus all four training-seed outcomes
and their dispersion. Sampling uncertainty conditional on one policy is distinct
from learning variability. Do not treat 2,000 SKUs or correlated rollout rows as
independent training replications. Report secondary contrasts descriptively and
avoid a universal superiority claim from a single selected comparison.

The primary scientific comparison is H minus B1 mean total cost. An interval
entirely below zero supports an improvement for this scenario/protocol; an interval
crossing zero is inconclusive, not proof of equivalence. H versus B2 determines
whether PPO adds evidence of value beyond tuned upstream thresholds. These are
cost-based evidence criteria, not service acceptance filters.

Report all five Arena metrics: `mean_total_cost`, `mean_fill_rate_percentage`,
`mean_service_level_percentage`, `total_cost_std`, `cvar_95_total_cost`. Use native
definitions. Also report holding/lost-sales/ordering/shipping breakdown, order
variability, inventory/pipeline levels, requested versus accepted shipments,
retailer/SKU service distributions, and the last 125 measurement days. Those
metrics explain behavior but never enter reward, selection, or stopping. Keep
project-wide Arena metric configuration unchanged; do not use its service/fill
leaderboard tie-breaks to select this experiment's policy.

## Sixteen-GPU execution and resource limits

| Phase | Proposed GPU use | Dependency |
|---|---|---|
| Focused checks, CUDA smoke, replay | 1, then cross-device checks up to 16 | Validate composition and randomness |
| Retailer search | Up to 16 independent candidate evaluations | Finish each search stage before selecting its next stage |
| Full-shape PPO proof of life and regression | Up to 4 independent GPUs | Frozen retailers, valid collector, revised likelihood and normalization |
| PPO comparison | 16 GPUs: 4 configurations x 4 seeds | Pilot passes; no stale-policy experience shared between learners |
| Baselines and confirmation | Up to 16 policy/group tasks | All policies and selection frozen |

The plan assumes all 16 GPUs are available, rather than requiring 16-GPU DDP for
one small MLP. Do not change per-learner batch sizes merely to fill the machine.
Allow up to 128 allocated GPU-hours for the 16 main learners and a proposed
additional 32 GPU-hours for calibration, pilot, comparators and confirmation.
This 160 GPU-hour envelope is a cumulative cap across original and restarted
attempts, not a runtime estimate; the 128 main GPU-hours also count earlier main
attempts. A restart does not reset either budget. Measure
throughput/RAM/storage during probes and record a feasible phase budget before
launch. A cap hit yields an explicitly incomplete result; do not silently expand
compute or skip required final comparisons. Release idle allocations between
phases and never exceed 16 GPUs across all jobs belonging to this experiment.

Size host RAM from observed peak per-process usage; the previous eight-GPU search
used hundreds of GiB for exports. Keep large evidence on configured shared storage
through the developer execution skills. Preserve native metrics/stream hashes for
all trials; retain full reproducibility evidence for finalists and comparators.
Use compressed/chunked native exports or a declared retention scheme rather than
replicating full trajectory tensors for every training checkpoint. Do not modify
historical compressed archives, readers or links. Infrastructure paths and job
scripts belong in run evidence or local skills, not portable code/configuration.

## Numerical-recovery restart and regression gates

The user requested stopping the current attempt, updating this plan and restarting.
Preserve all earlier code snapshots, logs, checkpoints, failures and manifests.
Before any new cluster launch, the developer must identify all scheduler jobs
belonging to this experiment and cancel remaining old-attempt work, including
queued children, verifying it has stopped. Arena stopping a developer process
alone is not evidence that remote allocations stopped. Do not touch other
experiments. Record cancellation IDs, terminal states and resource accounting.

Reuse the verified frozen retailer multipliers and compatible B0/B1/B2 evidence;
do not repeat retailer tuning or change thresholds. Audit hashes, protocol and
actual exogenous streams before reuse. Start a new source snapshot, initialization,
optimizer state and attempt directory; do not resume weights trained with the old
observation/action contract. Freeze an updated manifest before simulation. Retain
untouched confirmation labels if not previously examined; if any were examined,
reserve fresh disjoint confirmation streams for every comparator.

Observed failures were NaN in cost/reward reconciliation and invalid requested
actions in setting 3 seeds 42 and 45. They do not establish the initiating route
or arithmetic operation. Treat exponential-output/input feedback as a hypothesis,
not a proven cause. Preserve the separate normalization-only recovery attempt.

Required protections and diagnostic evidence:

- Check finite observations, actor outputs, effective locations, sampled and
  deterministic requests before native simulation; require nonnegative requests.
  Check native rewards, costs, state quantities, value targets, loss, gradients
  and parameters at appropriate boundaries. Do not replace NaNs with zeros or
  relax reconciliation tolerances to hide nonfinite arithmetic.
- At first failure save a bounded reproducible snapshot: source/checkpoint hashes,
  seed and RNG state, day, environment row, SKU and route identity, primary versus
  alternative role, input magnitudes, raw/effective log locations, spread, and
  requested/accepted quantities where available. Stop that learner cleanly before
  invalid actions enter the simulator. Keep logs small and omit secrets.
- Report maxima and upper quantiles of quantities, inventory/pipeline features,
  effective log locations and per-SKU KL, plus bound saturation and alternative
  route use. Mean KL alone can hide rare large changes and does not constrain
  actions at unseen states. The existing gradient and KL limits remain active.
- Verify smooth alternative bounds and calibrated initialization, transformed
  likelihood/KL consistency, actor immutability during critic warmup, finite
  behavior on large but finite stress observations, and identical deployment
  after fresh-process relocated reload. Do not claim log1p guarantees bounded
  outputs or safety for arbitrary floating-point inputs.

Before the main matrix, complete CPU wiring and full-shape CUDA checks, then
64-update full-horizon regression runs for setting 0 seed 42 and setting 3 seeds
42 AND 45. Use declared fresh streams; include full 425-day deterministic
validation and relocated bundle reload for each. All must have finite actions,
state, costs and training quantities, exact frozen retailer identity, valid
likelihood/GAE, and actual actor learning after critic warmup. Cost is measured
against matched B1, with no service eligibility criterion or forced superiority.
An old passing pilot is not proof for this new architecture.

Use one matched setting-3/seed-42 64-update normalization-only control, reusing
compatible already-recorded evidence if available, to compare the joint repair
against input compression alone. Label a failed control honestly. Do not claim
separate causal effects for bounds versus critic warmup from this combined
comparison; such an ablation would require additional declared runs. Control
results never substitute for passing revised-policy regression gates.

If a revised regression fails, do not launch the main matrix. Diagnose the first
nonfinite value and route through the developer; preserve the failed attempt.
Further targeted numerical repairs are authorized within the fixed business and
resource scope, but must be documented and predeclared before new simulation,
then repeat the affected gates. A primary-route or sampling-tail failure requires
addressing that path, not merely tightening alternative medians. Any changed
quantity support must have a consistent distribution, likelihood and inference
contract and report the resulting policy-class restriction. Do not silently
change objective, physical constraints, horizon or retailer tuning.

The 16-run matrix starts from the new initialization only after these gates pass.
Retain the original four settings and four seeds for comparable coverage, subject
to the cumulative cap. Preflight remaining resources for mandatory final evaluation;
report an explicit incomplete result if the cap prevents required work.

## Verification, artifacts and review gates

Required checks before scaling: role-mask disjointness/completeness; unit-multiplier
parent parity; fixed retailer multipliers unchanged by optimizer steps; identical
retailer requests for identical state before/after an upstream optimizer update;
PPO likelihood excludes retailer outputs; gradients reach both DC decisions;
quantity distribution/log-probability agreement; native cost/reward reconciliation;
correct finite-horizon GAE and reset behavior; no hidden-state leakage; explicit
CUDA execution; distinct worker outputs; and reproducible bundle reload.

Run a small CPU wiring test and full-shape CUDA smoke, then a completed serious
pilot with matched B1 evaluation before launching the tuning matrix. A weak pilot
is evidence to diagnose or record, not permission to alter service objectives.
After selection, verify fresh-process and relocated-source reload of the whole
hybrid: retailer YAML, model weights, normalization, role masks and deterministic
decoder. Frozen retailer hashes must match at training start, selection and final
evaluation. Fail closed on corrupted evidence, incomplete required episodes or
unmatched comparison streams.

Source: `src/hybrid-retailer-ss-upstream-ppo/`.
Report: `src/hybrid-retailer-ss-upstream-ppo/README.md`.
Configuration: ordinary scenario/policy/training/evaluation files under `configs/`.
Evidence: `runs/hybrid-retailer-ss-upstream-ppo/<attempt>/`.

Deliver a predeclaration, literature-linked design, all search traces, four retailer
parameter pairs, native comparator bundles, 16 training histories, checkpoint
selection manifests, frozen hybrid exports, hashes and dependency provenance,
GPU/resource accounting, native episode results, paired comparisons, diagnostics,
failures/limitations and a final-metrics.json for the preselected deployable policy.
The full report must separate successful execution from measured cost superiority.
Do not claim a jointly optimal policy: retailer calibration is conditional on the
initial upstream controller, PPO is approximate, and search/seed budgets are finite.

Use `inventory-policy-development`, `python-development`, and the applicable
cluster execution skills through one Arena developer assignment when execution
is requested. The manager owns this plan and experiment lifecycle; it does not
implement or run the experiment while drafting it. Preserve the parent and other
experiments unchanged.
