# Frozen retailer rules with learned upstream quantities

**Completed: all 16 learners finished the authorized 160 repair updates; the unused 400-update extension was cancelled before starting. Matched confirmation supports lower cost versus both the exact parent and the restart policy, and full portable reload passed.**

Experiment `experiment-fc54f756-1594-4199-8ae6-f9cf5e5635f0`.
The primary parent is `experiment-4621ebec-48d4-48ec-ab8d-7bc09c77fe52`.
The active protocol is [the diagnosis-driven plan](../../plans/hybrid-retailer-ss-upstream-ppo.md).
The preceding report, including calibration and failed attempts, is preserved in
[the immutable prior report](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/report-before-diagnosis-repair.md).

## Confirmed results

The preselected hybrid **H (setting 1 / seed 44 / repair update 144)** achieved
mean native network cost **15,679,783.899** over 1,000 fresh paired
425-day episodes (60 warmup + 365 measured days). Relative to the exact primary
parent, it saved **443,863.531 (2.752873%)**,
with paired 95% bootstrap interval **[442,548.969, 445,173.057]**.
Relative to the restart policy, the incremental repair saved
**7,609.467 (0.048507%)**,
with interval **[7,177.156, 8,040.714]**. Both intervals
exclude zero. The incremental gain is modest; the larger parent comparison also
reflects policy development before this repair.

All 16 learners finished exactly 160 repair updates. The user cancelled the
400-update extension based on diminishing validation improvement **before final
results were opened**. This adaptive stopping decision limits the conclusion to
the completed protocol; it is not evidence about training through update 400.
No checkpoint, setting, decoder or parameter was changed using confirmation data.

These are exactly the five current Arena metric keys, taken from H's canonical
final evaluation:

| Configured metric key | Canonical value |
|---|---:|
| `mean_total_cost` | 15679783.899 |
| `mean_fill_rate_percentage` | 99.81036968827247 |
| `mean_service_level_percentage` | 99.77404584884644 |
| `total_cost_std` | 19590.761512545672 |
| `cvar_95_total_cost` | 15723963.1 |

The [canonical metric artifact](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/results.csv) contains only those five
keys. Full paired results and all comparator metrics are in
[results.csv](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/results.csv). Cost was the only optimized and
selected business metric; fill rate, service level, dispersion and tail cost are
reported without eligibility gates.

### Matched comparisons

Positive savings below mean H costs less than the reference. All comparisons use
the same ordered 500 two-episode groups, with exact actual demand/lead-time hashes.
Intervals use 20,000 whole-group bootstrap resamples (analysis seed 250129), not
independent resampling of rows within a group. They are per-contrast intervals
conditional on the frozen policies, not uncertainty for an entire repeated search.

| Reference | Mean native cost | H savings [95% interval] |
|---|---:|---|
| Exact tuned all-node (s,S) parent — primary | 16,123,647.430 | 443,863.531 [442,548.969, 445,173.057] |
| Restart policy — incremental repair | 15,687,393.366 | 7,609.467 [7,177.156, 8,040.714] |
| B0: native policy | 21,052,688.090 | 5,372,904.191 [5,354,549.317, 5,391,173.595] |
| B1: frozen retailers / native upstream | 15,912,755.011 | 232,971.112 [229,393.704, 236,555.279] |
| B2: frozen retailers / cost-tuned upstream (s,S) | 15,900,529.675 | 220,745.776 [218,900.218, 222,598.193] |

The matched parent cost is 16,123,647.430; its earlier
recorded 16,121,494.0625 is only an unmatched historical reference. The exact frozen
parent policy and configuration were replayed, without importing its former service
constraint into this cost-only experiment. Parent source/configuration SHA256:
`a7445c14970398e9d386d19add6f4cdc548ed8412ae897523619f4c7e9815a49` /
`2b79cea8e05f456ab903eebcec7a5041c1b3c3eb376d5892d106db0175447bde`.

Secondary accounting contrasts also support lower cost: B1 saves
5,139,933.079 [5,122,953.009, 5,156,678.388] versus B0, and B2 saves
12,225.336 [9,289.961, 15,179.469] versus B1. These do not replace the primary
parent comparison.

### Four conditional continuation seeds

All four checkpoints below were selected by validation cost before confirmation.
They share one pretrained source and are **not independent end-to-end training
replications**. H remains the preselected seed-44 policy; confirmation never
reselected among these policies.

| Seed | Selected repair update | Final mean cost | Savings vs restart [95% interval] | Savings vs parent [95% interval] |
|---|---:|---:|---|---|
| 42 | 64 | 15,683,062.450 | 4,330.916 [3,974.516, 4,696.652] | 440,584.980 [439,187.447, 441,975.543] |
| 43 | 128 | 15,682,266.666 | 5,126.700 [4,728.918, 5,526.682] | 441,380.764 [440,020.411, 442,729.611] |
| 44 | 144 | 15,679,783.899 | 7,609.467 [7,177.156, 8,040.714] | 443,863.531 [442,548.969, 445,173.057] |
| 45 | 96 | 15,682,702.879 | 4,690.487 [4,252.651, 5,129.288] | 440,944.551 [439,623.390, 442,267.293] |

Across these four conditional seed selections, mean confirmation cost is
15,681,953.9735, sample standard deviation 1,482.855, and range
[15,679,783.899, 15,683,062.450]. Every seed's paired restart interval supports
lower cost. This is evidence for improvement in this continued family, not an
isolated causal estimate for any one of the simultaneous repair changes.

### Native cost and behavior diagnostics

The table preserves native component accounting. Small floating-point summation
differences between component totals and the native total are retained.

| Native cost component | Parent | Restart | H |
|---|---:|---:|---:|
| Holding | 4,155,813.936 | 3,707,353.989 | 3,690,232.185 |
| Lost sales | 366,681.318 | 308,092.189 | 288,771.384 |
| Fixed ordering | 967,181.068 | 1,033,893.117 | 1,061,378.421 |
| Variable ordering | 0.000 | 0.000 | 0.000 |
| Shipping | 10,633,971.095 | 10,638,054.137 | 10,639,401.849 |

| Native behavior diagnostic | Parent | Restart | H |
|---|---:|---:|---:|
| Average on-hand units | 591,218.827125 | 415,574.315562 | 410,697.589031 |
| Average pipeline units | 418,427.348000 | 418,595.650906 | 418,642.761063 |
| Requested order frequency | 0.143275 | 0.156436 | 0.157974 |
| Average accepted order size | 24.212080 | 22.554197 | 22.319460 |
| Constraint-binding frequency | 0.000773 | 0.041100 | 0.040512 |

H's first-60-day startup cost was 2,659,996.196, reported
separately from the optimized measurement window. Its last-125-day mean daily cost
was 42,958.368, versus full-window daily cost
42,958.312. Late-window fill and
service were 99.810312% and
99.773970%. These are descriptive checks, not stopping
or eligibility conditions. Mean daily requested-quantity variance was
256.672467 upstream and 21.640676 at
retailers; the diagnostic retains any floating-point roundoff rather than clipping it.

| Retailer | Pooled fill % | Mean service % | SKU fill p01 % | SKU service p01 % |
|---|---:|---:|---:|---:|
| retailer_0 | 99.872739 | 99.858382 | 99.163764 | 99.733970 |
| retailer_1 | 99.728185 | 99.700138 | 98.797207 | 99.370677 |
| retailer_2 | 99.853717 | 99.810511 | 98.998173 | 99.653942 |
| retailer_3 | 99.793974 | 99.727152 | 98.744647 | 99.538899 |

SKU quantiles pool all confirmation episodes for each retailer/SKU; they are not
quantiles of individual episode KPIs. Full component, inventory, ordering and
retailer-tail diagnostics for every comparator are retained in
[final-diagnostics.json](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/final-diagnostics.json).

### Portable deployment and verification

The complete six-file hybrid is available as [hybrid-policy.zip](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/hybrid-policy.zip)
and [the deployment directory](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/deployment/). It includes the actor, complete
frozen gate function, inherited spread, reference/prior, observation normalization
and frozen retailer rules. A fresh-process relocated bundle reproduced **all
1,000 canonical episode records exactly**. CUDA actions matched exactly after
export/reload; CPU weights and normalization matched exactly and CPU inference
was finite. No cross-device trajectory equality is claimed.

See [reload evidence](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/README.md) and
[portable checks](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/README.md). With the locked native catalog:

```sh
uv run --frozen python <extracted-bundle>/bundle_reload.py \
  --catalog configs/scenarios \
  --protocol configs/evaluation/hybrid_confirmation.yaml \
  --output <fresh-evaluation-directory> --device cuda
```

The scored runtime was Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0 and
Inventory Lab 0.2.0 on H100 80 GB GPUs, with the existing `uv.lock` SHA256
`c38f77b0b3c729a5e0c060031a895b49be4f6ab997441dd82c8ca3b3993cbb2c`.

### Final resource accounting

Cumulative allocated usage, including earlier failed/cancelled attempts and idle
time within allocations, was **119.576944 GPU-hours**;
conservative main-training classification was **110.858611 GPU-hours**.
This is within the retained 300 total / 280 main outer caps. Final confirmation,
including relocated replay, used 3.774167 GPU-hours;
selection preparation used 0.071111 GPU-hours. The
12-GPU-hour final reserve was sufficient. The unused extension consumed zero
GPU-hours and zero updates. All subject scheduler work is terminal and allocations
are released; unrelated audits and cluster diagnostics are excluded from subject use.

Measured main GPU utilization averaged 33.95–36.40% by learner, with peak physical
GPU memory 14,969 MiB. The peak tensor allocation and host RSS are reported below.
The largest full-window native cost reconciliation difference was 26 cost units,
within the unchanged `rtol=2e-6, atol=0.01` checks; no tolerance was relaxed.
Large checkpoints and episode evidence remain on shared storage, while the portable
bundle and compact report artifacts are local. See
[final resource accounting](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/final-resource-accounting.json) and
[measured training resources](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/measured-training-resources.json).

## What this experiment tests

Four retailers retain eight jointly cost-tuned `(s,S)` multipliers. An MLP controls
only replenishment into the two distribution centers. All supplier, transition,
allocation and cost semantics come from Inventory Lab's native public APIs.
Total network cost is the sole business objective and checkpoint-selection
criterion. Fill rate and service level are diagnostics: there is no 97% constraint,
service eligibility filter, service reward or service-driven stopping rule.

The completed [learning diagnosis](../hybrid-ppo-learning-diagnosis/README.md)
found strong evidence that gate drift caused deterministic policy deterioration.
On two inspected CPU groups, substituting the full common source gate function
removed 89.2% and 98.7% of deterioration in the low- and high-rate branches.
It also found sampled/deployed cost disagreement and large phase-dependent errors
in a clock-free bootstrapped critic. Those findings are diagnosis evidence, not
proof of a production repair; the completed confirmation above supplies separate
performance evidence. The user prohibits time or phase
features in **both actor and critic**, including a phase-dependent value offset.

## Historical shutdown, source selection and lineage

At the start of diagnosis repair, before its new simulation, all 16 old subject learner tasks (`3411_0`–`3411_15`) and
queued follow-up 3427 were cancelled and verified
terminal. No unrelated jobs were cancelled. The old array consumed 29.013333 GPU-hours;
its branches completed 175–211 updates. Complete checkpoints, partial work, logs
and validations remain preserved. Detailed identities and accounting are in
[old-stop.json](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/old-stop.json).

Across 181 complete pre-repair matrix validations and the earlier candidate audit,
the repair restart was setting 2 / seed 44 / update 16, deterministic 128-episode cost
**15,685,041.5078125**. Policy SHA256:
`9c1dd59fa78b2c40aef88dfa472bbeb5db90f64fb5f80af49989bb84d9599be5`.
Its matching complete training-state SHA256 is
`96969e654293b9038398b40f24dd0e46a16f5c590712ddffdc8d4149027092c5`.
The matching critic weights were retained and both optimizer moment states were
reset for the changed learning contract. The learned actor was copied exactly at
branch initialization; its inherited native-cloned reference remained frozen.

The source cost is 2.7073% below the parent's recorded 16,121,494.0625, an
**unmatched historical reference**, not a paired improvement estimate. The final
primary comparison above replayed the exact parent policy on the same 1,000 episodes.
B1's historical 15,907,483.359375 is secondary diagnostic context only.

## Policy and learning contract

The same 155 per-SKU features comprise 24 dynamic and 131 static values. Dynamic
physical observations retain signed-log1p after forecast scaling. Neither network
receives episode time, remaining horizon, reward phase, future noise or service
eligibility. The projection and its normalization buffers remain frozen.

The repair copies the complete trained source gate trunk and logit head into a
separate immutable network, retaining frozen normalization. Both collection and
deployment apply `source_logit >= 0`. Training the quantity trunk cannot alter
this gate function. Gate activity can still change as physical state changes.
Routes the source function never opens cannot learn to open in this phase.


```mermaid
flowchart LR
    S["Physical state; no clock"] --> R["Frozen retailer rules"]
    S --> X["Frozen observation projection"]
    R --> X
    X --> G["Frozen source gate network"]
    X --> Q["Learned quantity locations"]
    G --> D["Deterministic DC requests"]
    Q --> D
    R --> N["Native transition and costs"]
    D --> N
```

The diagram shows deployment: active quantities use conditional medians. Training
uses the same gates with sampled quantities and the unchanged inherited spread.

Only the quantity trunk and location head receive actor gradients. Inherited
per-route spread is frozen. Reference network, calibrated demand priors and
smooth alternative-route median bounds are unchanged. The physical-unit
conditional LogNormal log density includes its Jacobian; only active routes
contribute to likelihood and KL. There is no Bernoulli probability or entropy
term. An all-off SKU has log probability 0 and ratio 1, with no trainable-action
gradient; its native costs remain included. Shared quantity trunk coupling across
routes is permitted. Requests are checked for finiteness before native transitions,
without post-sampling clipping, NaN substitution or relaxed tolerances.

Training samples positive quantities on active routes. Deployment uses conditional
medians. Freezing gates removes the stochastic-gate versus hard-threshold mismatch;
**quantity sampling versus median deployment remains** and is monitored on matched
development streams with three independent action repeats.

One new update is 32 complete 425-day episodes: 60 warmup days with zero reward and
365 measurement days with reward equal to negative native all-node per-SKU cost/100.
Undiscounted Monte Carlo reward-to-go runs through day 425, with no bootstrap,
terminal salvage or phase offset. Warmup actions receive their full downstream
return credit. Advantage is complete return minus the detached **pre-update**
state-only critic. Advantages are frozen before actor fitting and scaled by one
pooled RMS, preserving relative SKU costs. The separate critic then fits those
fixed returns; actor KL stopping does not truncate critic fitting.

The clock-free critic is an action-independent variance-reduction baseline, not a
claim to represent exact phase-dependent finite-horizon value. Complete returns
remove bootstrapped target feedback but may increase variance. Independent
complete-trajectory baseline errors are reported by phase only as diagnostics.

## Matrix, budget and evidence boundaries

| Setting | Actor LR | Clip | Continuation seeds |
|---|---:|---:|---|
|0|1e-5|0.1|42,43,44,45|
|1|1e-5|0.2|42,43,44,45|
|2|3e-6|0.1|42,43,44,45|
|3|3e-6|0.2|42,43,44,45|

Each independent learner owns one GPU, 32 environments, its own mutable state and
fresh episode/action/shuffle streams. There is no DDP or rollout sharing. All
learners share a pretrained source, so reported seed variability is conditional
continuation variability. Critic LR is 3e-4; Adam epsilon 1e-8; separate network
clipping 0.5; actor mean active-quantity KL limit 0.02; minibatch 8,192 SKU transitions;
maximum 4 epochs each; value coefficient 0.5; entropy coefficient 0; spread frozen.

The final authorized ceiling is **160 diagnosis-repair updates per learner**,
including the four counted pilots. This is 2,176,000 environment transitions per
learner and 34,816,000 across the matrix. Pre-repair updates remain historical work.
The user explicitly cancelled the queued extension to 400 after reviewing diminishing
validation improvements. This is **adaptive, validation-informed stopping**, not
completion of a 400-update experiment. Final outcomes were still unseen.

The original 16 allocations finished their existing `--stop-at 160` commands and
validated update 160. No learner was restarted, reset or cancelled. The pending
extension array and its dependent selection/confirmation jobs were cancelled with
zero allocated runtime; there was no overshoot and no extension GPU consumption.
Their declarations and scripts remain preserved. Replacement final jobs depend
on all original branches completing, then freeze validation selections through
update 160 before any confirmation data is opened. No further training is authorized.

The expanded **300 total / 280 main GPU-hour** limits remain outer caps, with at
least **12 GPU-hours reserved for final confirmation**, and at most 16 concurrent
GPUs including auxiliaries. Before this main matrix, cumulative consumption was
48.263889 total and 43.390833 main GPU-hours. The original 5h15m allocations bound
cumulative main use at 127.390833 GPU-hours and total use including a 30-minute
preparation job and the final reserve at 144.763889 GPU-hours. Actual accounting
is reported above; these are preserved planning bounds. Unused extension allocations
have been released; unrelated work remains untouched.

See the [stop-at-160 execution amendment](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/execution-stop160-v3.json)
and [resource declaration](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/resource-budget-stop160-v3.json).
The serialized training manifests and native configurations remain unchanged;
the newer authorization and existing CLI stop limit govern actual work. Original
400-update reservations do not imply that those transitions were collected.
Actor, critic, optimizer, RNG, collector and frozen-component states are preserved.
No numerical, policy, data or objective contract changed for this stopping amendment.

The initial predeclaration is immutable. A namespace audit before production
training found overlap in proposed training/development labels and moved training
to 981-million-based disjoint reservations. The discarded check streams do not
enter production training. See [execution.json](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/execution.json)
and [stream audit](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/stream-audit.json).
Validation retains its predeclared 128 episodes. The reserved 1,000 confirmation episodes
were unopened until selection froze and were excluded from all tuning.


| Stream purpose | Episode labels |
|---|---|
| Actual training for learner index `i=4*setting+(seed-42)` | `981000000+100000*i` through that base + 5119 |
| Validation | `925030000`–`925030127` |
| Final confirmation | `925080000`–`925080999` |
| Sampled/median development comparison | `948000000`–`948000007` |

Each branch reserved 12,800 training labels in its unchanged manifest but used
only its first 5,120 at the amended 160-update limit. Development quantity-action
seeds were `975000001`–`975000003`. Owned branch RNG seed was
`949000000+1000000*i`, with separate action/actor-shuffle/critic-shuffle offsets
100000/200000/300000. Complete manifests and actual stream hashes are retained.

## Validation protocol and completed checks

Focused CPU checks passed: exact source actions, all 16 source model identities and
independent streams, optimizer reset/ownership, gate invariance under quantity
trunk perturbation, conditional density/KL oracles, zero inactive density gradient,
full-return/lambda-1 telescoping/warmup checks, budget rejection and exact subsequent
sampled/native transition after restore. CUDA repeats, canonical 128-episode source replay and relocated replay passed
exactly. The bounded CUDA gate intervention removed 91.59% and 98.60% of inspected
late-policy deterioration on two fresh groups, corroborating the mechanism without
establishing a long-run repair. That intervention used the diagnosis's common
pretrained checkpoint 4 for gate substitution; production separately freezes the
selected matrix checkpoint 16. The combined production repair does not isolate
the individual long-run effect of freezing gates, freezing spread or using MC returns. All four two-update production pilots passed. Each
actor and critic completed 13,284 optimizer steps per update; frozen components stayed
exact; all requests, gradients and targets remained finite. Full-window cost
reconciliation errors were 10–14 currency units on roughly 15.7 million cost, within
the unchanged native floating-point tolerance. Exact physical GPU ownership and
all 16 common initial model/independent RNG identities were verified before scaling.
Full native cost reconciliation remains inside collection.

Validation cost alone selects among the untouched source and complete valid new
checkpoints, with source priority on exact ties. Every 16 updates, counted pilots
and completion receive deterministic validation. Failed and degraded checkpoints
are retained. The source remained eligible throughout; the predeclared rule would retain it and
report no improvement if no new checkpoint reduced validation cost.

After selection froze, final confirmation used matched 1,000 episodes for
H, exact parent, B0 native, B1 frozen retailers/native upstream, B2 frozen retailers/
cost-tuned upstream `(s,S)`, and source if different. The winning setting's four
seed selections were frozen before confirmation. Actual exogenous hashes matched.
Paired intervals use 20,000 whole two-episode-group bootstrap resamples. The final
portable bundle reproduced canonical evaluation after relocation. Exactly the five
configured Arena keys came from the selected deployable policy's canonical final
evaluation; no baseline or partial result was substituted for trained results. The completed confirmation results appear above.


### Counted pilot development evidence

| Setting | Update 2 validation cost | Eight-episode median cost | Three sampled-repeat costs |
|---|---:|---:|---|
|0|15,685,022.4140625|15,689,147.125|15,695,974.75;15,694,741.125;15,697,362.875|
|1|15,685,796.46875|15,688,108.5|15,694,742.25;15,696,252.625;15,696,311.0|
|2|15,684,554.9921875|15,688,263.625|15,693,448.625;15,690,017.875;15,696,744.25|
|3|15,686,881.1484375|15,689,499.25|15,696,355.5;15,696,287.375;15,694,285.875|

These are development measurements. The best pilot improves validation by 486.52
relative to the source; no confirmation claim follows. The source's matched
eight-episode median cost was 15,688,456.875 versus sampled-repeat costs
15,692,704.625;15,696,272.25;15,694,252.75. Thus quantity sampling versus deployment
mismatch remains visible after gates are made deterministic. Independent complete
trajectory critic residuals by phase are retained with each development checkpoint.

Primary-route activation was about 14.7% and 18.2% in the pilots. One alternative
activated only 4.4e-7–8.5e-7 of decisions and the other never activated. Gradient
coverage reflects this restriction; no probability floor or gate exploration was
added to conceal it. Shared quantity trunk changes can affect inactive location
outputs, while inactive routes receive no direct density gradient.

## Completed training and frozen validation selection

All 16 learners completed exactly 160 repair updates, including the counted pilots:
2,560 updates and 34,816,000 native environment transitions in total. All final
validations completed. The audit verified all 180 branch validation records,
checkpoint actor/critic/optimizer consistency, actual matched validation streams,
and unchanged retailer, gate, spread, projection, reference and prior tensors.
There were no numerical failures in this repair phase. Each actor and critic
completed 2,125,440 optimizer steps per learner; no actor KL stop reduced fitting.

The selected deployable policy is **setting 1 / seed 44 / update 144**: actor LR
`1e-5`, clip `0.2`, validation cost **15,677,538.171875**. This is 7,503.3359375
below the restart policy on the development validation set. Its canonical
128-episode replay reproduced all five metrics and actual stream identities exactly.
The selection and all four winning-setting seed checkpoints were frozen before
confirmation began. Final results cannot change these selections.

| Setting | Seed | Selected update | Best validation cost | Update-160 validation cost |
|---|---:|---:|---:|---:|
| 0 | 42 | 48 | 15,681,533.59 | 15,688,183.20 |
| 0 | 43 | 128 | 15,682,836.44 | 15,684,814.23 |
| 0 | 44 | 32 | 15,681,530.24 | 15,684,372.92 |
| 0 | 45 | 96 | 15,682,519.30 | 15,686,147.96 |
| 1 | 42 | 64 | 15,680,352.52 | 15,683,057.99 |
| 1 | 43 | 128 | 15,680,900.26 | 15,682,200.70 |
| 1 | 44 | 144 | 15,677,538.17 | 15,679,890.49 |
| 1 | 45 | 96 | 15,681,449.12 | 15,685,010.09 |
| 2 | 42 | 64 | 15,681,095.60 | 15,685,324.21 |
| 2 | 43 | 128 | 15,680,321.42 | 15,684,071.41 |
| 2 | 44 | 144 | 15,680,895.82 | 15,681,575.13 |
| 2 | 45 | 160 | 15,678,482.49 | 15,678,482.49 |
| 3 | 42 | 160 | 15,680,389.61 | 15,680,389.61 |
| 3 | 43 | 160 | 15,681,529.60 | 15,681,529.60 |
| 3 | 44 | 64 | 15,680,066.88 | 15,685,711.57 |
| 3 | 45 | 0 | 15,685,041.51 | 15,690,525.49 |

Update 0 denotes the unchanged restart policy. In particular, setting 3 / seed 45
never improved its validation cost. Later checkpoints often degraded relative to
a branch's best checkpoint; those outcomes remain in the record. Winning-setting
seed selections are updates 64, 128, 144 and 96 for seeds 42–45 respectively.
These are continuations of one shared pretrained source, not four independent
end-to-end training replications.

The 400-update extension was cancelled before allocation, with zero overshoot.
Old `complete_budget` fields retain their original 400-update reservation semantics;
the version-3 authorization and completed 160-update selection audit establish
completion of the **amended** experiment. No historical result was rewritten.

Mean measured training-update time was 85.567 seconds (maximum 91.540 seconds).
Peak tensor allocation was 9,990,550,528 GPU bytes and peak host RSS 2,109,140 KiB.
The main array consumed 67.467778 allocated GPU-hours, including validation and
idle time inside its allocations. Final evaluation and full cumulative accounting
are reported above.

Frozen deployment SHA256:
`380f6836a147103c2d24aa91d3c31dc2358e2033bd472c69b806d68085b43aa9`.
See the [complete selection audit](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/README.md)
and [confirmation freeze](../../runs/hybrid-retailer-ss-upstream-ppo/20261025-diagnosis-repair/README.md).

### Sampled quantities and clock-free baseline diagnostics

The selected branch's predeclared development trajectory uses the same eight
fresh episodes and three independent quantity-action repeats at each checkpoint.
These observations did not select checkpoints and are not confirmation results.
The exact deployed checkpoint is update 144; the trajectory below shows the
scheduled diagnostic checkpoints around it, rather than an unmeasured update-144
sampling comparison.

| Repair update | Deterministic median cost | Three sampled costs | Mean sampled minus deterministic |
|---|---:|---|---:|
| 0 | 15,688,456.875 | 15,692,704.625; 15,696,272.250; 15,694,252.750 | 5,953.000 |
| 64 | 15,681,989.125 | 15,694,072.250; 15,692,155.500; 15,690,907.375 | 10,389.250 |
| 128 | 15,682,701.000 | 15,687,167.500; 15,689,207.250; 15,688,402.375 | 5,558.042 |
| 160 | 15,683,858.375 | 15,686,474.250; 15,693,511.500; 15,689,313.250 | 5,907.958 |

Quantity sampling versus median deployment remains measurable after gate freezing.
The combined repair does not isolate the causal contribution of gate freezing,
spread freezing or Monte Carlo returns individually. It does not establish that
400 updates would have improved cost.

At this branch's final training update, route gate activity was approximately
15.70%, 0.000110%, 18.41% and 0%; all four gates were off for 69.67% of SKU
states. This is training-state activity, not an assertion that frozen functions
have constant activation rates across changing states. The last route received
no direct quantity-likelihood gradient; no exploration floor was added.

Independent complete-trajectory baseline RMSE at update 160 was 42.06, 33.05,
10.07, 24.51 and 48.26 reward units for days 0–60, 60–150, 150–250, 250–350 and
350–425. Phase-dependent baseline errors remain large. These bins are diagnostics
only: neither actor nor critic receives time/phase inputs, and no phase offset
is applied. Complete returns remove bootstrapped target feedback; they do not
make a clock-free critic an exact finite-horizon value function.

## Entry points

Use the existing `uv` environment and native scenario catalog. Infrastructure
submission details remain in local run evidence and project skills.

```sh
uv run --frozen python src/hybrid-retailer-ss-upstream-ppo/check_repair.py \
  --manifest <execution.json> --output <check-directory> --device cpu
uv run --frozen python src/hybrid-retailer-ss-upstream-ppo/repair_train.py \
  --manifest <execution.json> --setting 0 --seed 42 \
  --stop-at <declared-new-update-ceiling> --output <learner-directory>
```

Resume with `--resume <checkpoint>/training-state.pt` and the same learner output.
Every new checkpoint includes actor, frozen components, critic, both optimizers,
owned RNGs, native collector state, streams and counters. Changed learning contracts
are not represented as exact continuation of old optimizer state.


## Preserved calibration and simulator checks

The native scenario has four infinite-stock suppliers, two DCs, four retailers and
2,000 SKUs. Graph-derived ownership assigns 8,000 upstream requests to the actor and
16,000 retailer requests exclusively to the frozen native rule. Requested orders
are distinct from accepted shipments. The graph has no shared capacity pools or
finite supplier output capacity; the prior one-SKU perturbation test left other
SKUs' state and cost exactly unchanged. Its verified per-SKU factorization applies
to this scenario, not arbitrary networks; the scenario digest remains unchanged.

Retailer search evaluated 128 joint vectors and 128 unique local refinements, then
evaluated eight finalists on 128 separate selection episodes. Candidate 140 minimized
native network cost, 15,901,050.3359375 on that development selection set. Its
whole-group 95% mean-cost interval was [15,889,136.45,15,913,358.29]. No selected
multiplier hit its allowed bound. Calibration was frozen once and not repeated.

| Retailer | Reorder multiplier a | Gap multiplier b |
|---|---:|---:|
|0|1.681214302778244|0.6055718511343002|
|1|1.5464696288108826|0.7317914813756943|
|2|1.6490512490272522|0.7425595372915268|
|3|1.5932607650756836|0.5841359049081802|

The rules use `s=ceil(a*s0)`, `Q=ceil(b*(S0-s0))`, `S=s+Q`, preserving native
inventory position, routing and zero-demand handling. Frozen retailer YAML SHA256:
`3aad2937097af2c2a7e11c73a06111555f9f1d6ec975c2e0a58973290c8d6487`.
B2 independently cost-tuned DC reorder multipliers are [1.3647868037223816,
1.0369989573955536] and gap multipliers [0.6053935959935188,0.7928078696131706].

The quantity reference remains the verified new native-cloned actor from the
preceding numerical repair, including its positive-label coverage evidence.
For an alternative route, `prior=max(1,0.25*DC_primary_downstream_mean_demand)` and
`mu=log(prior/scale)+log(4)*tanh((raw_mu-reference_raw_mu)/log(4))`. Its deployed
median is between prior/4 and 4*prior; primary locations remain unrestricted.
This does not bound sampled LogNormal tails. The inherited spread remains exactly
fixed within its original smooth [0.05, 0.30] parameterization.

The original linear-observation attempt failed numerically, including setting 3
seeds 42 and 45. A diagnostic reproduced nonfinite requests before transition
with a raw log location near 1,445 and an absolute input near 21,816. The
normalization-only control reached 64 updates but was interrupted at 114/128
validation episodes; its later completed evaluation is separately labelled.
Permission and missing-catalog startup failures also consumed allocated resources
and remain recorded. Later numerically valid matrices and continuations were
stopped by explicit user decisions; they are not represented as completed trials.

Earlier signed-log normalization, cloned reference/prior bounds, numerical
regressions and normalization-only control remain documented in the preserved
prior report and run evidence. The earlier combined repair was not a componentwise
causal experiment. Earlier numerical failures, permission/startup failures and
later cost degradation remain part of the record and cumulative resource use.
