# GNN route-feature repair on 10 nodes and 2,000 SKUs

This report documents the authorized route-feature repair for experiment
`experiment-8a7533b6-b093-4501-b7a2-a9bd737576ff`. The target is
`retail_10n_2000sku_v1`; the phase has an eight-GPU concurrent ceiling.
The repaired policy met the registered operational goal on the fresh 32-episode
confirmation: native cost fell **14.1205% for seed 42** and **2.8179% for seed 43**
versus untuned `(s,S)`, both paired approximate 95% cost-improvement intervals
were positive, and both seeds passed aggregate, late-window and demanded-pair
service gates. Seed 42 is the development-selected canonical model. Seed 43's
aggregate service change was -0.4842 percentage points, only 0.0158 points inside
the allowed -0.5-point limit. This is a bounded target-scenario result, with
substantial seed variability and no optimality claim.

The exact previous report is preserved at
[`phase-one-README.md`](../../runs/gnn/20261016-route-repair/archive/phase-one-README.md),
with SHA-256 `d6151406a80e282fdbef9df74b39a40e29e858e7f670de6fac315b8de2267b83`.
All previous evidence and bundles remain under `runs/gnn/20261016-gnn/`.
The current approved plan is [`plans/gnn.md`](../../plans/gnn.md).
The canonical native results are in
[results.csv](../../runs/gnn/20261016-route-repair/results.csv),
with the exact scenario, seed, frozen bundle, protocol and source artifacts in
[run summary](../../runs/gnn/20261016-route-repair/README.md).
New evidence is under [`runs/gnn/20261016-route-repair/`](../../runs/gnn/20261016-route-repair/).

The first reproduction recovered 16,908 contradictory route-pair examples in
32 saved validation states. Position-specific normalization erased static route
attributes. The old `feature_type` transform separates this limited sample;
that is not evidence that it can learn or qualify on the target scenario.
The repaired `semantic_v2` actor pools raw training population moments within
semantic fields, retains ordinal route priority and binary eligibility, and
keeps the original critic preprocessing. Bundle schema 4 preserves schemas 1–3
loading with their original transforms.

Focused target CPU checks and the eight-day CPU imitation/reload smoke passed.
The two smoke evaluations matched all nine native trajectory tensors exactly.
Their metrics are **smoke evidence only and ineligible for Arena submission**.
The previous Arena values, cost 116715.2734375 and fill 30.032%, were also smoke
results, not final target results.

Before tuning, fresh confirmation was registered as 32 episodes, labels
280001–280032, with 60 warmup plus 365 measured days, CPU, one process and two
environments. Model seed selection used development only. Both seeds were frozen before
confirmation, with seed 42 designated canonical. See the complete rules in
[`preregistration.json`](../../runs/gnn/20261016-route-repair/preregistration.json).
The final handoff identifies a separately named `final-metrics.json` and its
manifest; neither smoke metrics nor historical small-scenario metrics qualify.

## What changed

The actor keeps two directed graph layers of width 128, the gated action
distribution, native eligibility/action ordering, and the unchanged 128×128 MLP
critic. Each SKU remains an independent graph. The repaired actor uses:

- Raw training population moments pooled within each continuous semantic field.
  Pooling precedes the MLP's constant-column standard-deviation fallback, so
  static route differences retain their proper scale.
- Native ordinal priority and binary eligibility without centering. Node roles,
  missing retailer-field indicators, and supplier-sentinel handling remain
  explicit. Numeric endpoint identifiers do not enter the actor.
- A shared linear gate on seven route features. Each message is multiplied by
  `2 * sigmoid(route_gate(features))`, then averaged over the physical eligible
  neighbors. The same edge weights apply in both directions. Reverse messages
  exchange information; they do not create shipment actions.

The raw per-SKU observation has 186 entries: on-hand inventory, total inbound
pipeline, causal demand mean/standard deviation, holding and lost-sales costs,
lead-time moments, fixed/variable/shipping costs, and route metadata. Inventory
and demand quantities use the inherited fixed scale 128 before learned statistics.
The actor reshapes these into 11 node features and 7 route features; numeric source
and destination IDs are discarded. Supplier infinite-inventory sentinels become
zero with an explicit supplier-role mask. Missing retailer fields have separate
indicators. No episode clock, future realized demand, or teacher call enters
inference. Pipeline arrival buckets are collapsed to total inbound inventory,
which remains a representation limitation.

Each eligible route has a Bernoulli gate and a bounded logistic-normal quantity,
with quantity standard deviation 0.1 and the parent's unsupported-route prior
and exploration floor 0.005. Bounds are four times native baseline order-up-to
levels, obtained through the public policy API. Native eligibility and action
ordering define the 24,000 flat actions. Deterministic deployment uses the gate threshold and bound times the sigmoid
of the quantity location; this is not the mathematical expectation of a
logistic-normal quantity. Inventory Lab retains all feasibility, allocation,
transition and KPI ownership.

For each continuous semantic field, the shared population variance is
`mean(position_variance + (position_mean - shared_mean)^2)`. A wholly constant
field uses scale 1. The historical `feature_type` calculation instead pooled
position standard deviations after their constant-column fallback to 1; that
artificial variance could compress meaningful static differences. The actor
repair uses the raw training moments, while the critic retains its old transform.

The earlier trained `feature_type` ablations were small-baseline experiments at
widths 128 and 64. They did not replace that campaign's selected incumbent and
did not establish target-scale success. Their source, pooling rule and archived
outcomes were inspected before this repair. No small-baseline score is reused
for this target experiment, and no other-scenario optimization was restarted.

The message gate adds eight actor parameters: 150,795 total actor parameters,
with 40,577 critic parameters. Historical position and `feature_type` policies
retain their original behavior. Current bundles use schema 4, preserving schemas
1–3; the `semantic_v2` feature contract stores the raw population variances and
checks their consistency with the frozen actor and critic transforms.

## Representation evidence

| Audit | States | Contradictory route-pair/SKU instances |
|---|---:|---:|
| Historical position normalization, original prefix | 32 | 16,908 |
| Historical `feature_type`, same prefix | 32 | 0 |
| Repaired shared normalization, unweighted messages, full validation | 6,800 | 8,683 |
| Repaired normalization and route-conditioned messages, full validation | 6,800 | 0 |

The full scan covers 13.6 million SKU states and all 120 route pairs per state,
subject to native eligibility. The second defect involved routes 0/1 and 4/5,
which serve different distribution centers. In a recorded example, both centers
held 13 units with no pipeline inventory and identical own-route attributes, but
the teacher requested zero versus 18 units. The original mean aggregation lost
the downstream priority distinctions needed to distinguish their demand groups.

The small supervised test selected up to 64 equally spaced training conflicts
per route pair before fitting. Both gates were correct for every selected example
in all six pairs and all eight probe initializations, seeds 42–49. Adam-only
attempts left rare errors; bounded L-BFGS refinement established that the repaired
model could fit this finite problem. Those diagnostic weights are not training
parents or deployment candidates. Full imitation starts from new random GNN
actors, never from MLP weights.

See [`representation-findings.json`](../../runs/gnn/20261016-route-repair/representation-findings.json),
the per-rank audit files, and the preserved failures ledger. Finite input
separation and supervised fit do not establish operational policy quality.
The eventual policy also changes optimization, initialization and calibration.
Its native improvement is not an isolated causal estimate of normalization's
contribution to the historical scale failure.

The normalization-isolation audit holds the historical **GNN** actor weights
fixed; it does not load MLP weights or create a training parent. The added
eight-parameter message gate uses the same seed-42 initialization on every
audit rank. Contradictory aliases mean exactly equal shared-decoder inputs with
different teacher gates. This finite audit does not rule out near-equal inputs,
unseen-state aliases, or later optimization errors.

## Runtime and measured budget

The serious recipe reuses the verified raw 64/16 teacher split: training labels
60001–60064 and validation labels 70001–70016, each with 425 days. The native
layout remains eight ranks and 32 global environments. Each training rank owns
four environments; validation ranks each have two episodes. All shard hashes,
scenario identity, grouping and recorded actual demand/lead-time stream hashes
were checked. No claim of replay under a different partitioning is made.

Initial imitation uses 400 epochs, a global minibatch of 2,048,000 SKU
observations (128 complete environment rows per rank), and model seeds 42/43.
The minibatch has 27 optimizer steps per epoch, including its shorter last batch.
Matched MLP controls use the same teacher shards, layout, epoch and optimizer
budgets. PPO is permitted only after native imitation qualification. The
conditional initial PPO budget is 200 updates / 819,200 global network
transitions, 128-step collection, and two critic warmups.

The two initial GNN trainings took 2,057.98 and 2,059.39 seconds, with about
44.24 GB rank-zero peak allocated memory. The calibrated-parent PPO trainings
took 698.71 and 706.23 seconds, with about 38.31 GB peak. Allocation time includes
additional container/setup/checkpoint work and is accounted separately.
The selected priority-parent PPO attempts took 766.46 and 762.14 seconds of
training, or 841 and 831 seconds including allocation overhead. They retained
the same 200-update budget and approximately 38.31 GB peak allocated memory.

The fixed phase ceiling is 48 allocated GPU-hours, including failed jobs, and
eight wall hours from 15:32:10 UTC on 2026-10-16. Optimization ends by 21:32:10 UTC;
the final two wall hours and two GPU-hours are reserved for final evaluation and
reload checks. GPU dependencies serialized the eight-rank attempts, and recorded
allocation intervals verified a peak of eight concurrent GPUs. The budget is not reset
between variants. See [`compute-budget.json`](../../runs/gnn/20261016-route-repair/compute-budget.json)
and [`resource-accounting.json`](../../runs/gnn/20261016-route-repair/resource-accounting.json).

Final accounting is **35.338889 allocated GPU-hours** and **349.524444 allocated
CPU-hours**, with a measured peak of **eight concurrent GPUs**. This includes
all controls, unsuccessful probes, calibration preflights and unused extra
precollections. The final roster consumed 0.054444 GPU-hours and 27.962222
CPU-hours, below its finite 0.25/44.8-hour ceilings. All 136 submitted jobs are
terminal: 126 completed, nine failed as documented, and one was cancelled before
allocation. The last allocation ended at 22:04:45 UTC, 6 hours 32 minutes 35
seconds after the original phase start. Report closeout is recorded in the
handoff. Neither the Arena restart nor any variant reset the budget.


## Performance and backend scope

These are model-only measurements; they are separate from native policy quality.
GPU measurements use NVIDIA H100 80 GB devices, with 128 training rows per rank.
CPU deployment rows are two environments, using one Torch compute thread.
TF32 is disabled. GPU timings use 20 measured repetitions after 20 warmups;
CPU timings use five measured repetitions after 20 warmups. Memory peaks are
PyTorch allocated tensor bytes, not whole-device reserved memory.

| Actor / backend | GPU forward/backward, ms | GPU peak, GB | GPU forward/backward, million SKU items/s | GPU two-env inference, ms | CPU two-env inference, ms |
|---|---:|---:|---:|---:|---:|
| MLP | 6.31 | 1.71 | 40.55 | 0.75 | 11.48 |
| GNN 128 / PyG | 186.12 | 37.55 | 1.38 | 2.18 | 412.35 |
| GNN 128 / reference | 151.84 | 31.64 | 1.69 | 1.91 | 279.64 |
| GNN 64 / PyG | 89.04 | 19.07 | 2.88 | 1.97 | 184.04 |
| GNN 64 / reference | 73.82 | 16.31 | 3.47 | 1.65 | 113.48 |

Throughput counts per-SKU model inputs in synthetic forward/backward calls;
it excludes simulator collection and optimizer work. MLP has 46,640 actor and
40,577 critic parameters (87,217 total). GNN 128 has 150,795 actor and 40,577
critic parameters (191,372 total). GNN 64 has 38,539 actor and the same critic
(79,116 total); it was profiled only, not treated as a trained quality result.

A full distributed three-epoch launch took 20.33 seconds after data setup, with
44.24 GB peak allocated on rank zero including resident data. Data loading and
hash verification took 11.91 seconds on rank zero. The GPU native rollout probe
ran eight 425-day episodes in 4.154 seconds with four environments, verifying the
reset between two complete batches. Feature preparation occupied 0.150 seconds
of CUDA event intervals, policy evaluation 2.925 seconds, and the remaining
1.079 seconds included simulation, host overhead and export. A fixed
128-row host-to-device transfer probe took 3.542 ms; serious imitation keeps
its shards resident on GPU rather than repeating that transfer per minibatch. The eight-rank model benchmark
measured 186.663 ms per forward/backward, and an isolated 765,488-byte
gradient-sized all-reduce took 0.067 ms. These timings have different scopes;
profiler events overlap and are not summed as independent costs. Named matrix
multiplication events dominated the training operation profile.

This implementation uses PyTorch/PyG messages and a dense PyTorch reference
backend for CPU deployment. It does not use cuGraph convolution acceleration or
WholeGraph storage. Current [WholeGraph installation documentation](https://docs.nvidia.com/cugraph/26.10/wholegraph/installation/getting_wholegraph/)
and [cuGraph-PyG feature storage documentation](https://docs.rapids.ai/api/cugraph/legacy/api_docs/api/cugraph-pyg/cugraph_pyg.data.feature_store.featurestore/)
describe supported storage interfaces; missing historical convolution packages
do not imply those interfaces are unavailable. Here the graph is small and the
teacher shards occupy about 6.868 GB per rank and fit in GPU memory; graph
buffers occupy about 2.945 MB. The WholeGraph 26.10 installation page documents
CUDA-major wheels and currently uses nightly packages. Exact package
compatibility, installation, parity and speedup were not tested in this runtime. Eliminating the measured 11.91-second initial load entirely would save only
about 0.6% of the initial 2,058-second imitation training time, before other
overheads. This is a component-based bound, not a measured WholeGraph speedup.
A storage migration would not address the observed dense model computation. No unrelated backend migration was made.

## Development and bounded optimization

These are the 16 development episodes 140001–140016, not confirmation results.
Native demand and lead-time tensors matched exactly, and native counters
reconciled with saved trajectories. Imitation qualification requires cost within
1% of `(s,S)`, aggregate and late fill/service losses no greater than 0.5 points,
positive minimum demanded-pair mean fill, and no completely omitted
teacher-active action. These gates were not loosened.

| Imitation policy | Mean cost | Sample SD | CVaR95 | Fill, % | Service, % | Late fill / service Δ, pp | Qualified |
|---|---:|---:|---:|---:|---:|---:|---|
| Native `(s,S)` | 21,159,377.875 | 294,032.21 | 21,691,340.00 | 94.7960 | 95.7403 | reference | reference |
| gnn-initial-s42 | 21,313,724.375 | 286,563.97 | 21,837,946.00 | 94.6693 | 95.1532 | -0.1322 / -0.5872 | No |
| gnn-initial-s43 | 21,380,456.625 | 296,983.58 | 21,916,470.00 | 94.6152 | 95.1083 | -0.1857 / -0.6340 | No |
| mlp-initial-s42 | 21,183,704.875 | 298,022.30 | 21,709,178.00 | 94.7740 | 95.3250 | -0.0290 / -0.4183 | Yes |
| mlp-initial-s43 | 21,200,526.875 | 291,330.12 | 21,710,330.00 | 94.7578 | 95.2796 | -0.0477 / -0.4628 | Yes |
| gnn-priority-s42 | 21,318,724.000 | 298,692.95 | 21,840,840.00 | 94.6645 | 95.1603 | -0.1409 / -0.5837 | No |
| gnn-priority-s43 | 21,280,296.250 | 303,362.09 | 21,825,774.00 | 94.6977 | 95.1628 | -0.1038 / -0.5796 | No |
| gnn-calibrated-s42 | 21,189,770.000 | 290,807.00 | 21,704,282.00 | 94.7707 | 95.2769 | -0.0266 / -0.4613 | Yes |
| gnn-calibrated-s43 | 21,221,290.500 | 284,798.92 | 21,717,076.00 | 94.7463 | 95.2618 | -0.0479 / -0.4763 | Yes |
| mlp-calibrated-s42 | 21,186,776.125 | 301,216.97 | 21,724,576.00 | 94.7711 | 95.3134 | -0.0337 / -0.4296 | Yes |
| mlp-calibrated-s43 | 21,186,586.000 | 293,786.92 | 21,714,606.00 | 94.7700 | 95.3054 | -0.0342 / -0.4372 | Yes |
| gnn-refined-s42 | 21,173,546.125 | 286,740.82 | 21,669,654.00 | 94.7807 | 95.3231 | -0.0172 / -0.4126 | Yes |
| gnn-refined-s43 | 21,160,894.875 | 287,602.31 | 21,662,954.00 | 94.7913 | 95.3245 | -0.0134 / -0.4147 | Yes |
| mlp-refined-s42 | 21,183,398.000 | 308,660.72 | 21,748,288.00 | 94.7747 | 95.3213 | -0.0241 / -0.4176 | Yes |
| mlp-refined-s43 | 21,182,605.500 | 299,159.74 | 21,705,034.00 | 94.7744 | 95.3195 | -0.0313 / -0.4242 | Yes |
| gnn-priority-calibrated-s42 | 21,178,848.500 | 298,700.85 | 21,727,856.00 | 94.7784 | 95.3230 | -0.0245 / -0.4184 | Yes |
| gnn-priority-calibrated-s43 | 21,162,751.000 | 291,996.83 | 21,687,432.00 | 94.7933 | 95.2973 | -0.0041 / -0.4410 | Yes |

Initial repaired GNN seeds fail the service gate despite removing observed
aliases. Seed 42's first-60-day fill/service are 95.0357%/95.3377%, versus
95.1308%/95.8734% for `(s,S)`. Its service shortfall occurs in all four
training-defined SKU demand quartiles. Lost-sales cost rises by 192,950.19;
holding, ordering and shipping costs decrease slightly. No teacher-active action
is entirely omitted, but worst-pair changes are larger than aggregate changes.

Priority initialization changes only the eight existing message-gate parameters:
initial route weights are `2 * sigmoid(12 - 8 * priority)`, then remain trainable.
It improves supported-route macro-F1 from 94.33%/91.99% to 97.68%/98.24%, but
both native policies still fail the service criterion. It is a fidelity gain,
not evidence of qualified operational improvement.

Training-only head calibration fits two shared intercepts: eligible gate BCE
and positive-request quantity-logit squared error. Backbone, critic, normalization
and action geometry remain frozen. Validation is reporting-only. Both calibrated
GNN parents qualify and enter the registered 200-update PPO stage. Matched MLP
parents receive the same calibration procedure. The offline CPU/Gloo adapter was
checked against a single-process fit on identical fixed tensor rows; counts
were exact and numerical statistics matched within 2e-5. It does not change
native simulator grouping or random streams.

The low-rate refinement adds 200 imitation epochs at 3e-5 from each family's
development-selected parent, using a fresh optimizer and deterministic shuffle.
It is not an optimizer-state resume. Normalization and critic remain fixed.
CPU fresh-training regression, relocated reload and a three-epoch production
GPU launch passed before serious refinements were submitted. A separate
registered variant applies the same two-intercept calibration to the priority
parents. All variants share the original finite phase budget.

The initial matched MLP PPO controls completed all 200 actor updates. Their
update-200 development costs are 19,109,960.5 and 19,168,874.75, with aggregate
fill/service above `(s,S)`, but both have zero-fill demanded pairs in the
lowest-demand quartile. They are rejected by the existing subgroup gate.
Earlier scheduled checkpoints fail aggregate service or the same subgroup gate.
These are controls inside the GNN pipeline; the separate draft PPO experiment
is outside this assignment. See
[`ppo-development-results.json`](../../runs/gnn/20261016-route-repair/ppo-development-results.json)
for every checkpoint, including failures.

The calibrated GNN seed-42 PPO update-50 checkpoint qualifies on primary
development: cost 20,432,718.625, a 3.4342% reduction, fill 95.3026% and service
95.8279%. Its paired candidate-minus-reference cost interval is approximately
[-758,495.48, -694,823.02]. Later checkpoints fail the demanded-pair gate despite
larger aggregate gains. All four calibrated GNN seed-43 checkpoints fail service
or demanded-pair qualification. This is development evidence, not a final
two-seed superiority claim.

Priority-initialized and calibrated parents qualified for both seeds. Their
PPO attempts completed all 200 updates. All four seed-42 checkpoints passed
service qualification; cost fell from 20,013,282.25 at update 50 to
18,146,530.75 at update 200. Seed 43 passed at updates 50 and 200, while updates
100 and 150 failed aggregate and late service. Its update-200 primary cost was
20,546,432.00. These trials supplied the frozen finalists after the registered
near-tie checks below. No failed checkpoint was promoted because of its lower
aggregate cost.

The calibrated matched MLP PPO controls also completed 200 updates. Endpoint
costs were 19,129,491.625 and 19,106,491.00. Both endpoints, and all earlier
scheduled checkpoints, failed the service or demanded-pair gates. The lower
aggregate cost of seed-43 MLP PPO therefore did not make it a qualified policy.
The best qualified MLP imitation alternatives were the 600-epoch refinements;
they are reported separately from the 400-epoch matched parents.

![Native development cost and service across PPO checkpoints](../../runs/gnn/20261016-route-repair/ppo-development-tradeoffs.png)

The [standalone PDF](../../runs/gnn/20261016-route-repair/ppo-development-tradeoffs.pdf)
and [complete development tables](../../runs/gnn/20261016-route-repair/development-tables.md)
retain the rejected alternatives. The figure's minimum service change is the
minimum of aggregate and late-window fill/service changes; a cross can also
indicate a zero-fill demanded pair even when this aggregate minimum passes.

Extra development uses all 32 predeclared labels 140101–140132 for qualified
candidates within 0.5% primary cost. The selection statistic pools the 16 primary
and 32 extra native episode costs; original service limits are checked on both
sets. The rule was recorded before any extra results. Neither this pooled
selection statistic nor any development metric is eligible for Arena.

Additional training expansion was closed prospectively at 19:45 UTC, after
registering both priority-parent PPO trials. Measured remaining training plus
complete primary and possible extra development comparisons left no reliable
room for another paired recipe before the original 21:32:10 optimization cutoff.
All remaining registered work completed; no refined-parent PPO or further
learning-rate, width, depth, or longer-run variant was added. This stopping
decision protects the final reserve and does not imply that all GPU-hours were
consumed or that the policy is optimal. See
[`training-expansion-stop.json`](../../runs/gnn/20261016-route-repair/training-expansion-stop.json).

The late priority-PPO checkpoints had fixed extra-development collections
scheduled in advance to protect that reserve. Only seed-43 updates 50 and 200
triggered the original primary near-tie rule. The six other precollections were
not read for selection and did not affect the freeze. This changed collection timing,
not the selection statistic, qualification thresholds or confirmation protocol;
see [`extra-precollection.json`](../../runs/gnn/20261016-route-repair/extra-precollection.json).

The initial repaired recipe and four substantive variants completed. The table
includes each variant's assigned MLP controls, checks and failed allocations;
shared representation, profiling, reference and final-evaluation work is counted
separately. CPU allocation hours measure reserved CPUs multiplied by elapsed
allocation time, not processor utilization.

| Trial | Hypothesis and decision | Allocated GPU-hours | Allocated CPU-hours |
|---|---|---:|---:|
| Initial repair | Shared normalization plus route-conditioned messages removed observed aliases; both full imitation parents still failed native service. PPO withheld. | 10.909 | 53.673 |
| Priority initialization | Improve downstream route distinction early in training. Fidelity improved, but both parents still failed native service. PPO withheld. | 9.391 | 42.602 |
| Head calibration | Correct shared gate and quantity intercept errors using training data only. Both parents qualified; seed-42 PPO update 50 became a valid interim incumbent. | 4.258 | 72.431 |
| Low-rate refinement | Test residual optimization error with 200 more epochs at one-tenth learning rate. Both parents qualified on primary and extra development; further PPO was excluded by the prospective wall-time stop. | 5.207 | 37.387 |
| Priority plus calibration | Combine improved route fidelity and corrected intercepts. Both parents qualified; their update-200 PPO checkpoints became the frozen seed winners. | 3.716 | 105.527 |

The [machine-readable trial ledger](../../runs/gnn/20261016-route-repair/trial-ledger.json)
records each hypothesis, bundle, cost/service result, incumbent decision and
job-level resource assignment. Search stopped because the measured remaining
work needed the original wall-time reserve, before the six-variant ceiling or
total GPU-hour ceiling. There is no claim of optimality or that untried width,
depth, optimization or longer-training alternatives would fail.

Nine Slurm attempts ended with failure status and remain preserved. They include
the first smoke's missing verification-output argument (its completed trajectories
later verified exactly); two probes exposing residual aliases; three small-fit
or profiling diagnostic failures; the profiling-only missing `no_grad` memory
failure; and two CPU distributed-calibration preflights rejected by the native
runtime. The diagnostic small-fit attempts retained their per-pair acceptance
threshold through the bounded L-BFGS check. The offline Gloo calibration adapter
was checked before use and never changed simulator execution. One queued
calibration GPU job was cancelled before allocation when replaced by the CPU
fit; no other experiment's job was cancelled. An extra-reference staging typo
failed before submission and consumed no allocation. Exact errors and repairs
are in [`failures.jsonl`](../../runs/gnn/20261016-route-repair/failures.jsonl).

## Full teacher fidelity and imitation near-ties

| Imitation policy | Selected epoch | Supported-route macro-F1, % | Precision, % | Recall, % | Positive quantity log RMSE | Unsupported-route false positives |
|---|---:|---:|---:|---:|---:|---:|
| gnn-initial-s42 | 400 | 94.332 | 98.750 | 95.472 | 0.022369 | 6,287 |
| gnn-initial-s43 | 400 | 91.993 | 98.244 | 94.315 | 0.023177 | 7,300 |
| mlp-initial-s42 | 400 | 97.835 | 99.241 | 97.838 | 0.020110 | 0 |
| mlp-initial-s43 | 400 | 97.496 | 99.238 | 97.495 | 0.020592 | 0 |
| gnn-priority-s42 | 350 | 97.681 | 99.690 | 96.576 | 0.022894 | 11,102 |
| gnn-priority-s43 | 400 | 98.241 | 99.608 | 96.868 | 0.022410 | 10,185 |
| gnn-calibrated-s42 | 400 | 94.695 | 98.235 | 96.604 | 0.020960 | 7,332 |
| gnn-calibrated-s43 | 400 | 92.538 | 97.554 | 95.804 | 0.020863 | 8,093 |
| mlp-calibrated-s42 | 400 | 97.827 | 99.249 | 97.821 | 0.020075 | 0 |
| mlp-calibrated-s43 | 400 | 97.525 | 99.211 | 97.556 | 0.020460 | 0 |
| gnn-refined-s42 | 200 | 97.425 | 99.285 | 98.140 | 0.019364 | 4,695 |
| gnn-refined-s43 | 200 | 96.760 | 98.984 | 97.981 | 0.019617 | 4,588 |
| mlp-refined-s42 | 200 | 98.278 | 99.366 | 98.235 | 0.019696 | 0 |
| mlp-refined-s43 | 200 | 98.088 | 99.354 | 98.093 | 0.019838 | 0 |
| gnn-priority-calibrated-s42 | 350 | 98.491 | 99.304 | 98.290 | 0.019637 | 14,685 |
| gnn-priority-calibrated-s43 | 400 | 98.571 | 99.247 | 98.199 | 0.020161 | 12,233 |

Refinement epochs are additional to the 400-epoch initial parent. Calibration
does not add epochs: it fits two shared intercepts using training data only.
Quantity log RMSE is over log predicted conditional quantity minus log teacher
quantity on positive teacher requests. It excludes gate misses; requested-quantity
MAE includes them. Per-route confusion counts and both quantity errors remain in
the linked `*-fidelity.json` evidence, together with startup and demand quartiles.

| Imitation near-tie alternative | Extra32 mean cost | Pooled48 development cost | Qualified on extra32 |
|---|---:|---:|---|
| mlp-initial-s42 | 21,163,429.500 | 21,170,187.958 | Yes |
| mlp-initial-s43 | 21,180,397.062 | 21,187,107.000 | Yes |
| gnn-calibrated-s42 | 21,166,624.312 | 21,174,339.542 | Yes |
| gnn-calibrated-s43 | 21,197,437.250 | 21,205,388.333 | Yes |
| mlp-calibrated-s42 | 21,166,407.938 | 21,173,197.333 | Yes |
| mlp-calibrated-s43 | 21,166,033.625 | 21,172,884.417 | Yes |
| gnn-refined-s42 | 21,152,031.312 | 21,159,202.917 | Yes |
| gnn-refined-s43 | 21,137,319.750 | 21,145,178.125 | Yes |
| mlp-refined-s42 | 21,153,164.375 | 21,163,242.250 | Yes |
| mlp-refined-s43 | 21,160,504.250 | 21,167,871.333 | Yes |
| gnn-priority-calibrated-s42 | 21,152,596.688 | 21,161,347.292 | Yes |
| gnn-priority-calibrated-s43 | 21,137,605.000 | 21,145,987.000 | Yes |


Pooled 48-episode costs are development selection statistics. The exact
[route-level parent diagnostics](../../runs/gnn/20261016-route-repair/priority-parent-route-fidelity.md)
include gate recall, false positives, conditional and requested quantity errors,
and training-defined demand quartiles. The lowest-demand quartile remains harder
than the aggregate score suggests. These diagnostics never replace native rollouts.

The exact qualified priority-calibrated imitation parents have the following
route and demand-cohort fidelity:

All 16 teacher-validation episodes (425 days each); these are parent fidelity diagnostics, not final native KPIs.

| Route (zero-based index) | Priority | Recall 42 / 43, % | FP 42 / 43 | Conditional quantity MAE 42 / 43 | Requested quantity MAE 42 / 43 |
|---|---:|---:|---:|---:|---:|
| 1→5 (0) | 1 | 96.948 / 98.942 | 5,594 / 18,231 | 0.4079 / 0.6163 | 2.1204 / 1.1308 |
| 1→6 (1) | 1 | 96.404 / 98.438 | 3,862 / 13,532 | 0.5318 / 0.7287 | 2.7624 / 1.6033 |
| 2→5 (2) | 2 | — | 0 / 0 | — | — |
| 2→6 (3) | 2 | — | 0 / 0 | — | — |
| 3→5 (4) | 1 | 96.941 / 98.924 | 5,483 / 18,155 | 0.4074 / 0.6167 | 2.1102 / 1.1314 |
| 3→6 (5) | 1 | 96.306 / 98.391 | 3,748 / 13,322 | 0.5303 / 0.7284 | 2.8212 / 1.6339 |
| 4→5 (6) | 2 | — | 0 / 0 | — | — |
| 4→6 (7) | 2 | — | 0 / 0 | — | — |
| 5→7 (8) | 1 | 98.421 / 97.769 | 27,077 / 18,261 | 0.1950 / 0.1988 | 0.3087 / 0.3496 |
| 5→8 (9) | 1 | 98.367 / 97.881 | 24,366 / 19,706 | 0.2112 / 0.2091 | 0.3110 / 0.3426 |
| 5→9 (10) | 2 | — | 2,558 / 1,946 | — | — |
| 5→10 (11) | 2 | — | 5,498 / 4,679 | — | — |
| 6→7 (12) | 2 | — | 1,223 / 1,104 | — | — |
| 6→8 (13) | 2 | — | 5,406 / 4,504 | — | — |
| 6→9 (14) | 1 | 98.876 / 98.292 | 23,181 / 12,820 | 0.2045 / 0.2051 | 0.3001 / 0.3461 |
| 6→10 (15) | 1 | 98.759 / 98.414 | 22,807 / 15,177 | 0.2182 / 0.2144 | 0.3227 / 0.3290 |

FP means a positive predicted gate with a zero teacher gate. A dash denotes no teacher-positive example on that route, so recall/positive-quantity MAE is undefined. Both quantity MAEs use teacher-positive examples and native units. Conditional quantity ignores the predicted gate; requested quantity includes gate misses.

| Training-defined SKU demand quartile | Recall 42 / 43, % | F1 42 / 43, % |
|---|---:|---:|
| 1 | 91.669 / 90.554 | 95.043 / 94.406 |
| 2 | 98.224 / 97.754 | 98.714 / 98.467 |
| 3 | 99.128 / 99.014 | 99.254 / 99.218 |
| 4 | 99.129 / 99.464 | 99.275 / 99.370 |

## Frozen final evaluation

Both priority-parent PPO finalists were frozen at **2026-10-16 21:14:32 UTC**,
after every registered training attempt, primary qualification, and triggered
extra-development comparison completed. Seed 42 selects update 200 on the
16-episode primary set. Seed 43 selects update 200 after the triggered extra
comparison: pooled 48-episode costs are 20,527,958.167 for update 200 and
20,540,238.792 for update 50. Both seed-43 checkpoints pass the service gates on
primary and extra development. Seed 43 update 200 has a narrow late-service margin: -0.4882 points on
primary and -0.4874 on extra development, against the -0.5-point limit.

Seed 42 is canonical because its qualified primary cost is 18,146,530.75,
compared with seed 43's 20,546,432.00. This cross-seed difference lies outside
the 0.5% near-tie band. The six untriggered PPO extra precollections were not
used for selection. Confirmation cannot change the canonical seed or bundles.

| Finalist | Frozen bundle SHA-256 | Selected actor updates |
|---|---|---:|
| [GNN seed 42 (canonical)](../../runs/gnn/20261016-route-repair/frozen/gnn-s42.pt) | `2c788dfa11583fc8ea3bb79ba52ddaee3599c2cde2ecdf12ed89919a6145a8cf` | 200 |
| [GNN seed 43](../../runs/gnn/20261016-route-repair/frozen/gnn-s43.pt) | `b97721607aa2a629f15f1e837656753275ac2abebb31bc2d2952de7ccb1bd6d2` | 200 |

The [immutable freeze manifest](../../runs/gnn/20261016-route-repair/freeze.json)
records both finalists, exact imitation parents, matched 400-epoch calibrated
MLP parents and 200-update PPO endpoints, and the best qualified 600-epoch MLP
imitations. The MLP PPO endpoints failed development service qualification and
are retained as explicitly rejected controls. Their final metrics cannot make
them replacement finalists.

The fresh final protocol uses 32 episodes, labels 280001–280032, with 60 warmup
and 365 measured days, no intervening reset, CPU, one process and two
environments. All eleven arms, including native `(s,S)`, use those streams.
The [final submission record](../../runs/gnn/20261016-route-repair/confirmation-submission.json)
links the immutable scripts and jobs. All eleven evaluations and all eight
parent/MLP paired comparisons completed successfully. Confirmation opened at
21:18:52 UTC, after the 21:14:32 freeze and completed portable reload; the last
comparison job finished at 22:04:45 UTC. Every native demand and lead-time stream
matched exactly, and all native counter reconciliations passed.

![Frozen native cost and service comparisons](../../runs/gnn/20261016-route-repair/final-comparisons.png)

The [standalone PDF](../../runs/gnn/20261016-route-repair/final-comparisons.pdf)
and [full verified result summary](../../runs/gnn/20261016-route-repair/results.csv)
retain all final arms. The operational goal is met on this registered confirmation:
both cost-improvement intervals versus `(s,S)` are positive and both GNN seeds
pass the original service gates. PPO is judged by cost improvement and service;
the imitation-only ±1% cost-proximity criterion does not apply to an improved PPO
policy. The native evidence keeps these two qualification fields distinct.

All rows use the same 32 fresh confirmation episodes, 60 warmup + 365 measured days, CPU, one process and two environments.

| Frozen policy | Native mean cost | Sample SD | CVaR95 | Fill, % | Service, % | Service gates |
|---|---:|---:|---:|---:|---:|---|
| Native (s,S) | 21,060,298.500 | 233,368.17 | 21,482,121.00 | 94.8703 | 95.7908 | reference |
| GNN PPO 42 (canonical) | 18,086,472.688 | 141,287.16 | 18,324,123.00 | 97.2375 | 97.4745 | Pass |
| GNN PPO 43 | 20,466,833.000 | 206,906.72 | 20,797,500.75 | 95.2068 | 95.3066 | Pass |
| Exact GNN imitation parent 42 | 21,085,615.875 | 232,366.34 | 21,502,501.50 | 94.8482 | 95.3749 | Pass |
| Exact GNN imitation parent 43 | 21,069,487.125 | 234,497.68 | 21,502,420.75 | 94.8631 | 95.3492 | Pass |
| Matched MLP imitation 42 (400 epochs) | 21,092,704.312 | 229,243.44 | 21,506,933.75 | 94.8410 | 95.3653 | Pass |
| Matched MLP imitation 43 (400 epochs) | 21,095,138.375 | 227,535.33 | 21,496,711.25 | 94.8384 | 95.3557 | Pass |
| Matched MLP PPO 42 (rejected control) | 19,080,985.688 | 165,464.32 | 19,357,323.00 | 96.3132 | 96.2406 | Fail |
| Matched MLP PPO 43 (rejected control) | 19,046,745.312 | 162,421.93 | 19,309,102.25 | 96.3259 | 96.2091 | Fail |
| Best valid MLP imitation 42 (600 epochs) | 21,087,502.625 | 233,339.58 | 21,507,000.50 | 94.8462 | 95.3737 | Pass |
| Best valid MLP imitation 43 (600 epochs) | 21,092,296.188 | 233,258.78 | 21,512,950.75 | 94.8420 | 95.3691 | Pass |

Paired cost reductions are reference minus GNN; a positive interval favors GNN. Intervals are the common comparison API's approximate 95% intervals, not simultaneous confidence bounds.

| GNN seed | Paired reference | Mean cost reduction | Approximate 95% interval | Relative reduction, % | Fill / service change, pp |
|---:|---|---:|---|---:|---:|
| 42 | Native (s,S) | 2,973,825.81 | [2,939,090.28, 3,008,561.35] | 14.1205 | +2.3672 / +1.6837 |
| 42 | Exact GNN imitation parent 42 | 2,999,143.19 | [2,964,679.90, 3,033,606.47] | 14.2236 | +2.3893 / +2.0996 |
| 42 | Matched MLP imitation 42 (400 epochs) | 3,006,231.62 | [2,972,718.40, 3,039,744.85] | 14.2525 | +2.3965 / +2.1092 |
| 42 | Matched MLP PPO 42 (rejected control) | 994,513.00 | [975,491.16, 1,013,534.84] | 5.2121 | +0.9243 / +1.2339 |
| 42 | Best valid MLP imitation 42 (600 epochs) | 3,001,029.94 | [2,966,022.17, 3,036,037.70] | 14.2313 | +2.3913 / +2.1008 |
| 43 | Native (s,S) | 593,465.50 | [560,928.74, 626,002.26] | 2.8179 | +0.3365 / -0.4842 |
| 43 | Exact GNN imitation parent 43 | 602,654.12 | [569,987.10, 635,321.15] | 2.8603 | +0.3437 / -0.0426 |
| 43 | Matched MLP imitation 43 (400 epochs) | 628,305.38 | [595,626.13, 660,984.62] | 2.9784 | +0.3683 / -0.0491 |
| 43 | Matched MLP PPO 43 (rejected control) | -1,420,087.69 | [-1,441,588.34, -1,398,587.04] | -7.4558 | -1.1192 / -0.9025 |
| 43 | Best valid MLP imitation 43 (600 epochs) | 625,463.19 | [592,748.09, 658,178.29] | 2.9654 | +0.3648 / -0.0625 |

The service gate uses aggregate and last-125-day fill/service changes of at least -0.5 points and positive minimum demanded-pair mean fill. The pair minimum averages episodes for each pair/window; zero-fill episode-pair counts instead count individual failures and can include the same pair in both windows.

| Policy | Late fill / service change vs (s,S), pp | Minimum pair mean fill, % | Zero-fill episode-pair/window cases | Omitted (s,S)-active actions |
|---|---:|---:|---:|---:|
| GNN PPO 42 (canonical) | +2.4158 / +1.7043 | 95.3366 | 0 | 0 |
| GNN PPO 43 | +0.3500 / -0.4783 | 92.7461 | 0 | 0 |
| Exact GNN imitation parent 42 | -0.0150 / -0.4151 | 91.2769 | 0 | 0 |
| Exact GNN imitation parent 43 | +0.0026 / -0.4386 | 91.5447 | 0 | 0 |
| Matched MLP imitation 42 (400 epochs) | -0.0254 / -0.4259 | 91.5289 | 0 | 0 |
| Matched MLP imitation 43 (400 epochs) | -0.0300 / -0.4392 | 91.5226 | 0 | 0 |
| Matched MLP PPO 42 (rejected control) | +1.4727 / +0.4574 | 0.0000 | 8,031 | 50 |
| Matched MLP PPO 43 (rejected control) | +1.4893 / +0.4283 | 0.0000 | 7,094 | 40 |
| Best valid MLP imitation 42 (600 epochs) | -0.0207 / -0.4165 | 91.5685 | 0 | 0 |
| Best valid MLP imitation 43 (600 epochs) | -0.0257 / -0.4236 | 91.6705 | 0 | 0 |

Startup diagnostics cover the first 60 saved warmup days, separately from the official 365-day metrics.

| Policy | Startup fill, % | Startup service, % | Initial requested units | First 60 requested units |
|---|---:|---:|---:|---:|
| Native (s,S) | 95.3758 | 96.0732 | 95,230.00 | 4,905,966.50 |
| GNN PPO 42 (canonical) | 97.5093 | 97.5946 | 138,389.08 | 5,065,758.50 |
| GNN PPO 43 | 95.7461 | 95.6722 | 62,835.60 | 4,928,917.50 |
| Exact GNN imitation parent 42 | 95.3594 | 95.6994 | 95,115.76 | 4,907,090.00 |
| Exact GNN imitation parent 43 | 95.3710 | 95.6738 | 95,251.50 | 4,905,608.50 |
| Matched MLP imitation 42 (400 epochs) | 95.3495 | 95.6880 | 91,650.84 | 4,907,541.50 |
| Matched MLP imitation 43 (400 epochs) | 95.3494 | 95.6813 | 84,561.12 | 4,908,913.50 |
| Matched MLP PPO 42 (rejected control) | 96.7333 | 96.5919 | 80,002.76 | 5,023,482.50 |
| Matched MLP PPO 43 (rejected control) | 96.7522 | 96.5702 | 80,989.34 | 5,025,502.50 |
| Best valid MLP imitation 42 (600 epochs) | 95.3575 | 95.6979 | 94,061.03 | 4,907,270.50 |
| Best valid MLP imitation 43 (600 epochs) | 95.3553 | 95.6949 | 90,901.03 | 4,908,124.00 |

Native mean cost components use the saved measured-window episode records. Small component-sum differences reflect native floating-point accumulation.

| Policy | Holding | Lost sales | Fixed ordering | Variable ordering | Shipping |
|---|---:|---:|---:|---:|---:|
| Native (s,S) | 2,389,644.76 | 7,811,883.38 | 745,174.11 | 0.00 | 10,113,598.94 |
| GNN PPO 42 (canonical) | 2,721,167.69 | 4,206,961.02 | 792,229.78 | 0.00 | 10,366,115.16 |
| GNN PPO 43 | 2,160,916.40 | 7,299,503.86 | 856,071.94 | 0.00 | 10,150,342.19 |
| Exact GNN imitation parent 42 | 2,384,715.02 | 7,845,625.91 | 743,873.47 | 0.00 | 10,111,401.50 |
| Exact GNN imitation parent 43 | 2,391,104.16 | 7,822,939.53 | 742,667.20 | 0.00 | 10,112,774.56 |
| Matched MLP imitation 42 (400 epochs) | 2,383,609.54 | 7,856,487.45 | 742,089.08 | 0.00 | 10,110,518.59 |
| Matched MLP imitation 43 (400 epochs) | 2,383,321.41 | 7,860,451.05 | 741,186.48 | 0.00 | 10,110,180.69 |
| Matched MLP PPO 42 (rejected control) | 2,366,899.66 | 5,614,560.05 | 831,999.41 | 0.00 | 10,267,525.22 |
| Matched MLP PPO 43 (rejected control) | 2,324,930.45 | 5,595,171.44 | 857,528.80 | 0.00 | 10,269,114.25 |
| Best valid MLP imitation 42 (600 epochs) | 2,385,147.86 | 7,848,580.86 | 742,648.39 | 0.00 | 10,111,123.94 |
| Best valid MLP imitation 43 (600 epochs) | 2,384,493.36 | 7,854,984.61 | 742,185.28 | 0.00 | 10,110,631.09 |


Seed 42 improves measured fill and service in every training-defined demand
quartile. Seed 43 does not: in quartiles 1–3 its service changes versus `(s,S)`
are -0.6824, -0.9581 and -0.5485 points, while quartile 4 improves by 0.2522.
Its aggregate gate passes, but the worst individual pair loses 3.6593 fill points
and 2.6500 service points. Seed 42's worst pair changes are -0.3575 fill and
-0.1250 service points. Neither GNN policy has a zero-fill episode/pair case in
the measured or late windows, and neither entirely omits an `(s,S)`-active action.

The table below uses demand-weighted subgroup fill and equally weighted demanded
pair service, separately from the official episode-mean KPIs. Full measured and
late tables for every final arm are in
[`final-subgroups.md`](../../runs/gnn/20261016-route-repair/final-subgroups.md),
with per-retailer detail in each native diagnostics file.

| Policy | Demand quartile | Measured subgroup fill, % | Measured subgroup service, % |
|---|---:|---:|---:|
| Native (s,S) | 1 | 96.4578 | 99.1227 |
| Native (s,S) | 2 | 96.9440 | 97.2610 |
| Native (s,S) | 3 | 96.3266 | 95.5827 |
| Native (s,S) | 4 | 93.7744 | 91.1967 |
| GNN PPO 42 | 1 | 98.2481 | 99.4662 |
| GNN PPO 42 | 2 | 98.4005 | 98.3237 |
| GNN PPO 42 | 3 | 98.0809 | 97.4218 |
| GNN PPO 42 | 4 | 96.6071 | 94.6864 |
| GNN PPO 43 | 1 | 95.3467 | 98.4403 |
| GNN PPO 43 | 2 | 96.4299 | 96.3030 |
| GNN PPO 43 | 3 | 96.2447 | 95.0342 |
| GNN PPO 43 | 4 | 94.5156 | 91.4489 |

The matched MLP PPO endpoints reduce aggregate cost and improve aggregate
service versus `(s,S)`, yet fail demanded-pair qualification. Their 8,031 and
7,094 zero-fill episode/pair/window cases all occur in the lowest-demand
quartile; 50 and 40 reference-active flat actions are never requested. Seed-42
GNN costs 5.2121% less than its matched MLP PPO endpoint. Seed-43 GNN costs
7.4558% more and has lower aggregate fill/service than its MLP PPO endpoint,
while avoiding that control's zero-fill failures. This is not a uniform GNN
advantage over MLP PPO. Both GNN seeds beat the qualified MLP imitation controls
and their own exact imitation parents on paired native cost.

Seed 42's principal cost gain is about 3.605 million less lost-sales cost,
offsetting higher holding, fixed ordering and shipping costs. Seed 43 reduces
lost-sales cost by about 0.512 million and holding cost by 0.229 million, while
fixed ordering cost rises by 0.111 million. These are descriptive native cost
components, not a causal decomposition of the learning algorithm. Startup and
late-window results above show that the aggregate gain is not obtained by
counting the warmup period as measured performance.

The final results did not change the frozen bundles or canonical seed. Retain
seed 42 as the best valid candidate found in this bounded target search. The
seed-43 service margin and two-seed variability limit broader reliability claims;
confirmation is now exposed and must not become optimization data for this phase.

## Recovery and validation

Arena was upgraded and the developer redispatched as
`subagent-run-053a0afb-e72c-41c0-a799-396a6d1220e3`. The manager cancelled no
Slurm jobs. All eight recovered training/control attempts retained their exact
staged file and source-archive hashes; see
[`arena-recovery-input-verification.json`](../../runs/gnn/20261016-route-repair/arena-recovery-input-verification.json).
Existing jobs were monitored, not duplicated, and the phase budget and scientific
protocols were preserved. An interrupted developer is not evidence of failed
training.

## Validation and portable reload

Completed checks include CPU/GPU forward and backward parity, deterministic
gates/actions, graph permutations, isolation, malformed-bundle rejection, native
CPU smoke and exact reload trajectories, a 425-day GPU reset, and a production
shape distributed launch. Historical target GNN and MLP outputs/actions, plus a
two-state baseline `feature_type` regression, matched the archived implementation
bit for bit. Historical schema-one outputs/actions also matched exactly, and an
early schema-three bundle retained exact behavior through schema-four re-export.
All static semantic fields were audited; priority and eligibility remained
bit-for-bit unchanged. Strict CPU validation accepted a GPU-trained target bundle
without an identity override.

Serious training, native development qualification, bounded optimization and
bundle freeze are complete. Frozen relocated reload and the fresh 32-episode
confirmation have separate evidence. Frozen reload completed before confirmation
opened: all ten policy bundles reproduced all nine native CPU trajectory arrays
exactly after relocation, using two eight-day episodes. For both GNN finalists,
32 fixed teacher-validation rows also passed CPU-reference versus CUDA/PyG
forward checks (`rtol=5e-4`, `atol=2e-4`) and gradient checks
(`rtol=1e-3`, `atol=2e-3`). The largest absolute output difference was 0.00024414;
no eligible gate decision changed. Seed 43 had two eligible logits within
0.0002 of the threshold, so this finite parity test is not a universal guarantee
for unseen near-threshold states. See the
[frozen reload summary](../../runs/gnn/20261016-route-repair/README.md)
and adjacent per-seed GPU parity records.

The fresh 32-episode confirmation completed for every frozen arm. Native demand
and lead-time arrays match exactly for all 32 paired episodes, and native
counters reconcile with saved trajectories. Exact executed scripts, source manifests, configs,
Slurm job records and failure artifacts remain in the evidence directory.
Development results are not final leaderboard results.

## Statistical and operational limits

The fresh confirmation has 32 episodes for each of two trained seeds. It is the
registered target protocol, not the superseded 1,000-episode first-phase recipe.
The common comparison API reports a paired mean cost difference with margin
`1.96 * sample_standard_deviation / sqrt(32)`. Its intervals are approximate,
with no simultaneous-coverage adjustment across policies or guarantee about
unseen scenarios. Service qualification uses point estimates. Native cost
standard deviation is the sample standard deviation. Native CVaR95 averages the
upper 5% probability mass, including a fractional boundary episode; with 32
episodes its tail contains only 1.6 episodes of mass. Tail estimates therefore
have substantial sampling limitations.

An aggregate service pass does not bound every individual SKU's degradation.
The report separately exposes the worst demanded-pair change, zero-fill cases,
training-defined demand quartiles, startup and the last 125 saved days. Startup
diagnostics use the first 60 saved warmup days; they do not replace the 365-day
native metrics. Reconciliation uses the common verifier's explicit floating
tolerances (`rtol=2e-5`, quantity `atol=0.1`, cost `atol=1`), while integer
counters and paired demand/lead-time arrays are exact.

The GNN and MLP comparisons match data, environment grouping, random streams,
epoch/update budgets and evaluation semantics. They do not match parameter
count or elapsed training time. The calibrated MLP parents are the budget
matched controls; the 600-epoch MLP parents are additional best-valid-imitation
comparators. Seed variability, CPU GNN latency, total-pipeline observations
without arrival buckets, and a finite representation audit limit generalization.
Independent per-SKU graphs also omit direct coordination of competition among
SKUs for shared capacity; the native simulator still enforces feasibility.
The working backend is PyTorch/PyG; cuGraph acceleration and WholeGraph storage
remain outside the measured implementation. No finite search establishes an
optimal policy, and no result here implies cross-scenario leaderboard comparability.

## Reproduction and provenance

All Python runs use the existing locked `uv` environment. Inventory Lab is
0.2.0 at revision `7a3370d0421c7ce1c718e4d61f98e82fd3758d7e`.
The allocated runtime is Python 3.13.16, PyTorch 2.14.1+cu130, PyG 2.8.1,
CUDA 13.0 and NVIDIA driver 580.159.04. No installed simulator code was changed.
The working repository also contains unrelated experiments; each attempt records
its own immutable source archive and per-file hashes rather than claiming that
a dirty repository revision alone reproduces the run.
The repository HEAD observed at handoff preparation is
`7d7730881215186c1df0f208d504d407873de3c2`; the per-attempt archives remain the
authoritative tested source. All 33 frozen numerical source/configuration/lock
identities still matched during confirmation, as recorded in
[`post-freeze-source-consistency.json`](../../runs/gnn/20261016-route-repair/post-freeze-source-consistency.json).
At closeout, the shared working tree's `src/ppo/train.py` and `src/ppo/config.py`
had changed after that check. Those edits were preserved. All 33 frozen numerical
identities still matched the staged inputs of every one of the 13 final jobs;
see [`working-tree-drift-at-closeout.json`](../../runs/gnn/20261016-route-repair/working-tree-drift-at-closeout.json).
Use the recorded immutable archives for exact reproduction of this experiment.
No final job used the later working-tree edits, and no bundle or evaluation was
restarted because of them.

| Identity | SHA-256 |
|---|---|
| Approved phase plan | `f61715f5a70d9ebea48f51f91b573b541e4cf2fa72d0fa4556ec5b0ade106655` |
| Raw teacher dataset manifest | `a78eed760332da41141f369349ff80c96fd956e95281997bc15083f9334fd816` |
| Native source scenario | `034774b9b128c85999a0f782276d656c0736fdd4bc8c83de0e16c5d3a0bb2f20` |
| Native execution identity | `387c7fc8e09cffc9d3348ce50c653eb29b46b8966fd49eb608035c5e337c3ea6` |

A fresh 64/16 teacher replay under the original eight-rank, global-32 layout
matched all 16 shard stream hashes and raw tensors exactly, including serialized
file bytes. The original immutable dataset remained the training input.
See [`teacher-stream-replay.json`](../../runs/gnn/20261016-route-repair/teacher-stream-replay.json).
Model seeds are 42 and 43. PPO uses the same native per-rank layout for GNN and
MLP, with disjoint training labels beginning at `1000000 + seed * 100000`.
Saved PPO collector endpoints also matched native demand/lead-time RNG states
and retained last-episode demand counters across completed GNN/MLP attempts.
Full PPO trajectory arrays were not retained, so that audit is not full-series
byte replay. Equal actor-update budgets also need not yield equal optimizer-step
counts because the common target-KL rule can stop an update early.
Evaluation always uses CPU, one process and two environments; actual native
demand/lead-time arrays, not just seed labels, establish pairing.

The following files contain the exact executed commands, scheduler requests,
source identities and output paths. Infrastructure details are confined to run
evidence and the cluster skills; portable source and training configurations
have no cluster path or hostname requirement.

| Validation / experiment | Executed command evidence |
|---|---|
| CPU eight-day training, export and reload | [`cpu-edge-smoke.sh`](../../runs/gnn/20261016-route-repair/cpu-edge-smoke.sh) |
| Full route audit, GPU gradients/parity and initial small-fit failure | [`gpu-edge-probe.sh`](../../runs/gnn/20261016-route-repair/gpu-edge-probe.sh) |
| Production profiling and diagnostic fit refinement | [`gpu-profile.sh`](../../runs/gnn/20261016-route-repair/gpu-profile.sh), [`fit-refinement.sh`](../../runs/gnn/20261016-route-repair/fit-refinement.sh) |
| Exact teacher-stream replay | [`teacher-replay.sh`](../../runs/gnn/20261016-route-repair/teacher-replay.sh) |
| Full seed-42 repaired imitation | [`gnn-initial-s42.sh`](../../runs/gnn/20261016-route-repair/gnn-initial-s42.sh) |
| Priority initialization | [`gnn-priority-s42.sh`](../../runs/gnn/20261016-route-repair/gnn-priority-s42.sh) |
| Training-only calibration | [`head-calibration-gloo-s42.sh`](../../runs/gnn/20261016-route-repair/head-calibration-gloo-s42.sh) |
| Conditional calibrated-parent PPO | [`gnn-calibrated-ppo-s42.sh`](../../runs/gnn/20261016-route-repair/gnn-calibrated-ppo-s42.sh) |
| Matched low-rate refinement | [`refinement-s43.sh`](../../runs/gnn/20261016-route-repair/refinement-s43.sh) |
| Priority-parent PPO, both seeds | [`gnn-priority-calibrated-ppo-s42.sh`](../../runs/gnn/20261016-route-repair/gnn-priority-calibrated-ppo-s42.sh), [`gnn-priority-calibrated-ppo-s43.sh`](../../runs/gnn/20261016-route-repair/gnn-priority-calibrated-ppo-s43.sh) |
| Frozen fresh-process and relocated reload | [`frozen-portable-reload.sh`](../../runs/gnn/20261016-route-repair/frozen-portable-reload.sh) |
| Native final reference and GNN finalists | [`final-reference.sh`](../../runs/gnn/20261016-route-repair/final-reference.sh), [`final-gnn-s42.sh`](../../runs/gnn/20261016-route-repair/final-gnn-s42.sh), [`final-gnn-s43.sh`](../../runs/gnn/20261016-route-repair/final-gnn-s43.sh) |
| Final paired parent and MLP comparisons | [`final-paired-comparisons.sh`](../../runs/gnn/20261016-route-repair/final-paired-comparisons.sh) |
| Complete job/seed/source/config record | [`jobs.json`](../../runs/gnn/20261016-route-repair/jobs.json) and adjacent `*-source-manifest.json` / `*.sbatch` files |

Portable entry points used by those scripts include:

```bash
uv run --frozen python -m gnn.check --scenario retail_10n_2000sku_v1 --device cpu --actor-normalization semantic_v2 --message-aggregation edge_gated_mean --output runs/gnn/check
uv run --frozen python src/imitation/train.py --config configs/training/gnn_repair_smoke.yaml --prepare-data --record-streams --output runs/gnn/smoke-data
uv run --frozen python src/imitation/train.py --config configs/training/gnn_repair_smoke.yaml --dataset runs/gnn/smoke-data --output runs/gnn/smoke-imitation
uv run --frozen python -m torch.distributed.run --standalone --nproc-per-node=8 src/imitation/train.py --config configs/training/gnn_repair_imitation.yaml --device cuda --world-size 8 --seed 42 --dataset "$TEACHER_DATA" --output "$RUN_OUTPUT"
```

Use fresh output directories. The last command requires the verified 425-day,
eight-rank teacher dataset. CPU smoke uses eight days and two environments;
it is deliberately a different correctness context and supplies no final metric.
The corresponding `mlp_repair_*` configurations retain MLP preprocessing.
PPO uses `gnn_repair_ppo.yaml`: actor Adam 3e-5, critic Adam 3e-4, gamma 0.999,
GAE lambda 0.95, clip 0.1, target KL 0.02, four optimization epochs per rollout,
reward divisor 100 and entropy coefficient 0.001. Its 819,200 actor transitions
exclude two critic-only warmup rollouts; collection includes 827,392 transitions.
The 425-day episode horizon is independent of the 128-step rollout length.

Focused Ruff checks and formatting checks passed for `src/gnn`,
`src/imitation/train.py`, `src/imitation/training.py`, and `src/ppo/select.py`.
The cached native selector accepted completed evaluations and rejected deliberate
bundle-hash and protocol mutations. Reserved confirmation labels are rejected by
selection. Historical MLP loading remains on its original code path.


## Manager and judge handoff

Submit **only** the five native values from
[`runs/gnn/20261016-route-repair/final-metrics.json`](../../runs/gnn/20261016-route-repair/results.csv).
The absolute path is
`/home/coder/inventory-lab-examples/runs/gnn/20261016-route-repair/final-metrics.json`.
Its [manifest](../../runs/gnn/20261016-route-repair/README.md)
identifies canonical model seed 42, frozen update 200, the bundle hash, target
`retail_10n_2000sku_v1`, 32 episodes 280001–280032, 60 warmup plus 365 measured
days without reset, CPU/one process/two environments, native source evaluation,
verification hashes and the unchanged Inventory Lab revision.

```json
{
  "mean_total_cost": 18086472.6875,
  "mean_fill_rate_percentage": 97.23749533295631,
  "mean_service_level_percentage": 97.47452158480883,
  "total_cost_std": 141287.15710382114,
  "cvar_95_total_cost": 18324123.0
}
```

The [best bundle](../../runs/gnn/20261016-route-repair/frozen/gnn-s42.pt) is portable
and passed fresh-process relocated reload. Seed 43 remains separately preserved
in the [full final results](../../runs/gnn/20261016-route-repair/results.csv)
and [its frozen bundle](../../runs/gnn/20261016-route-repair/frozen/gnn-s43.pt).
The [manager handoff](../../runs/gnn/20261016-route-repair/manager-handoff.md)
and [machine-readable handoff](../../runs/gnn/20261016-route-repair/README.md)
include completion time, the report hash and final resource accounting.
The final metric catalog was re-read from Arena after the upgrade; its five keys,
bounds and formats are preserved in
[`arena-metric-catalog-handoff-check.json`](../../runs/gnn/20261016-route-repair/arena-metric-catalog-handoff-check.json).
The publication helper verified the source context, exact streams, native
counter checks, bundle identity, reload evidence and catalog before writing
these values. Report table rounding never changes this file.

Implementation and bounded evaluation are complete. The registered two-seed
operational goal is met on this confirmation, with the limitations documented
above. Smoke/reload results, the former cost 116715.2734375 and fill 30.032%,
development metrics, exposed historical confirmation and old small-scenario
results are **ineligible**. There is no cross-scenario leaderboard comparability
claim. Arena lifecycle changes and metric submission remain manager-owned.

Exact reporting commands run after the native comparison job completed:

```bash
uv run --frozen python runs/gnn/20261016-route-repair/collect_final.py
uv run --frozen python runs/gnn/20261016-route-repair/finalize.py
uv run --frozen python runs/gnn/20261016-route-repair/render_final_tables.py
uv run --frozen --with matplotlib==3.10.8 python runs/gnn/20261016-route-repair/plot_final.py
uv run --frozen python runs/gnn/20261016-route-repair/accounting.py
uv run --frozen python runs/gnn/20261016-route-repair/update_ledger.py
uv run --frozen python runs/gnn/20261016-route-repair/write_handoff.py
```

The final-result collector and metric publisher reject overwriting completed
final JSON evidence. The
figure uses an isolated plotting dependency without changing the project lock.
The complete native records remain under each final arm's `evaluation/` path;
all failed attempts, original bundles and prior evidence are preserved.

## Root-cause review against the current PPO result — 2026-10-21

The repaired GNN also uses PPO. The relevant comparison is GNN-PPO against the
newer MLP-PPO recipe in [`../ppo/README.md`](../ppo/README.md). The original scale
failure had demonstrated representation defects. The remaining gap to newer PPO
is confounded by training, observation, distribution, critic, and evaluation
changes; architecture alone has not been isolated.

This review inspected local source, configurations, saved diagnostics, final
records, and the newer PPO's completed-run audit. A local `uv run --frozen python`
calculation independently recomputed optimizer budgets, benchmark ratios, and
paired GNN seed cost decomposition. Inputs and SHA-256 hashes are retained in
[`audit.json`](../../runs/gnn/20261021-root-cause-review/audit.json). No new training
or simulation was performed; original results above are preserved.

| Frozen policy | Cost reduction vs its native reference | Fill | Service | Evaluation |
|---|---:|---:|---:|---|
| Repaired GNN-PPO, seed 42 | 14.1205% | 97.2375% | 97.4745% | 32 episodes, 60 + 365 days, CPU / two environments |
| Repaired GNN-PPO, seed 43 | 2.8179% | 95.2068% | 95.3066% | Same paired GNN protocol |
| New MLP-PPO reproduction, iteration 404 | 23.8033% | 98.9531% | 98.7036% | 1,000 episodes, 180 + 365 days, GPU / groups of 32 |

These are separately verified results, not a paired GNN-versus-new-PPO effect
estimate. Labels, warmup, grouping, and device differ. The GNN's own matched
historical MLP-PPO controls cost 19.081M / 19.047M and fail the demanded-pair gate.
GNN seed 42 beats its control by 5.21%; seed 43 costs 7.46% more than its control,
while preserving that gate. The newer PPO has no zero-fill episode/pairs in its
reported final evaluation and should not be confused with those rejected controls.

### 1. Optimization work is the largest verified recipe mismatch

Both trainers collect 32 × 128 × 2,000 = 8,192,000 SKU transitions per rollout
and nominally make four passes, but differ substantially in parameter updates:

| Setting | Repaired GNN-PPO | New MLP-PPO |
|---|---:|---:|
| Global SKU transitions per minibatch | 2,048,000 | 8,192 |
| Maximum optimizer steps per rollout | 16 | 4,000 |
| Critic optimizer steps before actor training | 32 | 8,000 |
| Actor-training rollouts | 200 | 402 |
| Actor optimizer steps | At most 3,200 | 1,576,141 executed |
| Actor / critic learning rate | 3e-5 / 3e-4 | 3e-5 / 3e-4 |

Eight synchronized GNN ranks do not multiply sequential optimizer steps by eight.
The historical trainer shuffles complete environment/time rows with all 2,000
SKUs; the newer trainer independently shuffles SKU transitions. New PPO executes
at least 492.5 times as many actor optimizer steps and uses about twice the actor
rollout data. This is not a 492.5-fold difference in sample exposure or FLOPs:
the GNN averages 250 times as many samples into each update.

At unchanged learning rates these are very different optimization schedules.
Limited actor adaptation and critic fitting are strong hypotheses, particularly
with only 32 critic warmup steps. They are not proven causal effects. Serious
GNN training curves were not available locally to measure actual KL stops or
critic fit; GNN step ceilings are derived from its registered recipe and trainer.
No minibatch-only ablation was run. See [`train.py`](../ppo/train.py),
[`techblog/learner.py`](../ppo/techblog/learner.py), and the
[new PPO audit](../../runs/baseline-ppo/20261017-techblog-reproduction/training-audit.json).

### 2. Historical representation defects were real, and were repaired

Position-specific centering mapped static route attributes to zero. A shared
GNN decoder received identical inputs for routes requiring different teacher
actions: 16,908 contradictory instances in 32 validation rows. A flat MLP retains
position-specific output weights, so this normalization does not impose the same
indistinguishability on its route decisions.

Shared semantic normalization alone still left 8,683 contradictory instances
over 6,800 rows: unweighted neighbor means erased downstream priority distinctions.
Route-conditioned messages removed all observed exact conflicts in that finite
audit. See [`model.py`](model.py) and
[`representation-findings.json`](../../runs/gnn/20261016-route-repair/representation-findings.json).
These defects establish an inability to reproduce some original teacher decisions.
They do not explain the repaired model's entire remaining gap; zero observed
exact aliases is also not proof of complete representational adequacy.

### 3. Parent calibration and seed sensitivity remain consequential

After repair, initial GNN parents still lost about 0.59–0.63 service percentage
points on development and failed qualification. Adjusting only two training-fitted
head intercepts made both qualify: direct evidence that residual calibration
error mattered beyond input separability. Priority initialization improved route
F1 but did not qualify either parent alone.

Final priority-calibrated parents have similar aggregate fidelity, yet PPO
outcomes diverge. On identical final streams, seed 43 costs 2.380M more than seed
42: lost-sales cost increases 3.093M, offset partly by 0.560M less holding and
0.216M less shipping. The operational failure is weaker replenishment/service,
not principally excess inventory expense. Seed 43 passes the aggregate service
limit by only 0.0158 percentage points. This locates the failure; it does not
establish whether critic error, gate learning, quantity learning, or their
interaction caused it. Two training seeds cannot establish robustness.

### 4. Newer PPO changes more than actor architecture

GNN uses 186 raw features, a width-128 MLP critic, and bounded sigmoid quantities
with fixed latent standard deviation 0.1. New PPO uses 635 features, width-256
actor/critic networks, physical-unit LogNormal quantities, learned spread, and a
different alternate-route quantity parameterization. Its static inputs include
lead-time distribution/support information; the GNN exposes lead-time moments.
Feature count alone does not establish superiority.

Two less obvious numerical differences also matter for experimental comparability.
The historical trainer sums eligible gate entropy per SKU; the newer trainer
averages over twelve routes. At coefficient 0.001, the historical entropy term
is twelve times the newer term for identical eligible probabilities. Historical
KL stopping uses a sampled likelihood-ratio estimate; newer PPO uses analytical
joint distribution KL. See the
[historical distribution](../common/gated_mlp_policy/distribution.py) and
[new learner](../ppo/techblog/learner.py). Their contribution to the gap is untested.

Both policies collapse inbound pipeline to totals, so missing pipeline age cannot
by itself explain the difference. Recorded reload, backend-parity, native-counter,
and within-experiment stream checks provide no positive evidence that serialization
or simulator accounting caused the gap.

### 5. Computational cost limited the investigation

At the measured width-128 training shape, PyG GNN forward/backward costs 186.12 ms
and 37.55 GB versus 6.31 ms and 1.71 GB for historical MLP: 29.5 times model time
and 21.9 times allocated memory. These are model-only measurements, not comparisons
with newer width-256 PPO or full-run speed ratios. Dense model computation dominated;
data loading was about 0.6% of initial imitation time.

The recorded wall-time stop left refined-parent PPO, longer PPO, and further
learning-rate/width/depth variants untried. Seed 42's development cost was still
falling through update 200; seed 43 was nonmonotonic. Neither demonstrates
convergence. The constraint explains untested hypotheses, not whether more compute
would close the gap. See
[`training-expansion-stop.json`](../../runs/gnn/20261016-route-repair/training-expansion-stop.json).

### Recommended next experiment

First reevaluate frozen GNN and newer PPO on identical development streams,
device/grouping, warmup, and measurement days, checking actual demand and lead
tensors. Preserve original confirmation sets as already exposed evidence.
Then test smaller global minibatches and sufficient critic fitting in repaired
GNN while holding parent, action contract, and rollout budget fixed. Record actual
optimizer steps, critic explained variance, KL, entropy, gradient norms, and
service by route and demand cohort. Arbitrary-SKU batching must preserve
SKU-specific graph masks: simply setting minibatch 8,192 fails the current
complete-row divisibility contract.

Finally compare MLP and GNN under common observations, distribution, critic,
entropy/KL convention, parent-qualification rule, and optimization budget across
multiple training seeds. Report both equal-data/update and equal-compute results.
This separates demonstrated historical defects, the likely optimization shortfall,
and any residual architectural effect without assuming GNN should outperform PPO.
