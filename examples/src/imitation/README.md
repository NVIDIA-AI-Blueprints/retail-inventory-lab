# Imitation learning

## Current target campaign: retail_10n_2000sku_v1 (2026-10-16)

Canonical seed 42 completed training, development qualification, teacher-free
reload and frozen 64-episode confirmation. Its final aggregate fidelity gates
passed. Replication seed 43 also completed training, development, exact reload,
and frozen final confirmation with passing fidelity gates. Both scenario-specific
bundles are qualified for manager review. No policy source changes were needed. Historical `baseline` measurements are retained
below and must not be submitted as target results.

| Scenario | Model seed | Final episodes | Mean total cost | Fill (%) | Service (%) | Cost SD | CVaR95 cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| `retail_10n_2000sku_v1` | 42 (canonical) | 64 | 21,146,032.50 | 94.802846 | 95.323766 | 280,414.98 | 21,609,689.375 |
| `retail_10n_2000sku_v1` | 43 (replication) | 64 | 21,098,023.78 | 94.842345 | 95.410941 | 277,102.98 | 21,577,335.750 |

**Judge: use only the [canonical target final-metrics.json](../../runs/baseline-imitation/20261016-retail2000-restart/results.csv).**
It contains exactly the five native metrics from frozen seed 42's 64-episode
confirmation, with 60 warmup plus 365 measured days. Do not submit smoke,
development, replication, or historical baseline values. PPO remains outside this
assignment and has not been dispatched or trained.

Canonical final cost is +0.1787% relative to the paired native reference
(21,108,312.625), with fill −0.0310 and service −0.4486 percentage points.
The paired cost difference is +37,719.875, with approximate 95% interval
[33,575.68, 41,864.07]. This meets the declared imitation tolerances while remaining
slightly more costly and less service-effective than the teacher. All 64 actual
demand and lead-time streams match exactly, and native counters reconcile.

### Hypothesis, parent, and unchanged implementation

The hypothesis is that the existing standalone MLP can reproduce native untuned
`(s,S)` behavior on this 10-node, 16-edge, 2,000-SKU scenario, with 24,000 native
action coordinates. It is an imitation experiment, not a cost-optimization or
architecture-search experiment. The target config preserves the two 128-unit
SiLU hidden layers, quantity standard deviation 0.1, order-bound multiplier 4,
and unsupported-gate floor 0.005. Scenario dimensions produce 186 features per
SKU. The critic remains unchanged by supervised optimization.

The parent is the [completed target reference](../../runs/baseline-s-s/20261016-retail2000-restart/README.md).
[Upstream verification](../../runs/baseline-imitation/20261016-retail2000-restart/upstream-verification.json)
checked all 48 referenced artifact hashes, the source and execution scenario
digests, and Inventory Lab revision `7a3370d0421c7ce1c718e4d61f98e82fd3758d7e`.
The corrected reference final mean cost is 21,108,312.625. Historical baseline
policies and metrics are not target parents or comparable leaderboard values.

No policy, simulator, or installed-package source change has been made by this
campaign. Existing concurrent shared-source changes were inspected and preserved;
execution uses the [frozen source manifest](../../runs/baseline-imitation/20261016-retail2000-restart/README.md)
and its retained archive. The target configs are
[full training](../../configs/training/retail2000_imitation.yaml),
[CPU smoke](../../configs/training/retail2000_imitation_smoke.yaml), and
[eight-rank launch smoke](../../configs/training/retail2000_imitation_launch_smoke.yaml).
The full global minibatch is 2,048,000 SKU samples, or 128 decision rows per rank;
this is a scenario-specific divisibility adaptation of the existing recipe.

### Data, random streams, and frozen evaluation protocol

Teacher labels 60001–60064 provide 64 training episodes; 70001–70016 provide
16 supervised-validation episodes. Every episode spans 425 days. Eight CUDA
ranks share 32 global environments. Each rank separately collects two batches
of four training episodes and one batch of two validation episodes, invoking
the native rollout independently for every batch. Labels are contiguous within
each rank and retain their declared order. Requested teacher actions are captured
before native feasibility processing.

The [dataset audit](../../runs/baseline-imitation/20261016-retail2000-restart/teacher-audit.json)
verified all 16 shard hashes, finite features and nonnegative requests, exact
shapes and groupings, 24 distinct realized demand hashes, 24 distinct realized
lead-time hashes, and 48 distinct named stream seeds. Teacher labels and named
streams are disjoint from both evaluation sets. Both model seeds use this one
fixed dataset. Feature normalization uses only training shards; validation data
is excluded from its population statistics. Each epoch sees 54.4 million training
SKU samples in 27 distributed optimizer steps. The recipe uses AdamW with
learning rate 0.0003, weight decay 0.0001, gradient norm limit 1, and supervised
validation every 25 epochs. Lowest supervised validation loss selects the bundle.

| Purpose | Episode labels | Episodes | Days | Exact runtime grouping |
|---|---|---:|---|---|
| Initial execution smoke | 21690001–21690002 | 2 | 8 measured | CPU, two environments, one rank |
| Development | 21640001–21640032 | 32 | 60 warmup + 365 measured | CPU, consecutive ordered pairs, one rank |
| Final confirmation | 21680001–21680064 | 64 | 60 warmup + 365 measured | CPU, consecutive ordered pairs, one rank |
| Portable reload | 21640001–21640002 | 2 | 60 warmup + 365 measured | Same first development pair |

Evaluation uses one Torch thread, base seed 42, and the upstream
[development](../../configs/evaluation/retail2000_restart_development.yaml) and
[confirmation](../../configs/evaluation/retail2000_restart_confirmation.yaml)
protocols without regrouping or physical resets at the warmup boundary. Actual
native demand and lead-time tensors must compare exactly to the corresponding
reference; shared labels alone are insufficient. The 32-episode development set
is for qualification. Qualified policy/config hashes are frozen before the
64-episode confirmation is read. Old 16-episode example reserves and exposed
GNN final labels are not used for this campaign's confirmation.

### Qualification and execution evidence

The unchanged aggregate fidelity gates require absolute relative mean-cost
difference at most 1%, and fill/service differences no worse than −0.5 percentage
points. Startup requested orders, every demanded node/SKU pair, late-window
service, and teacher-active routes never requested by the candidate are reviewed
separately. A failed gate must be reported without weakening thresholds or adding
a teacher fallback. Only qualified bundles may be published as PPO parents.

The focused baseline checks and initial target CPU train/export/reload passed.
The eight-rank CUDA smoke also passed, with identical selected parameters across
ranks. Its bundle reloaded on CPU and reproduced all nine native trajectory
tensors exactly. These eight-day checks establish execution, not fidelity.
Both full-model reloads repeated the first 425-day development group in fresh
processes with teacher construction and calls forbidden, reproducing all nine
tensors exactly. Native counters and requested-action validity are checked too.

The [failure log](../../runs/baseline-imitation/20261016-retail2000-restart/execution-failures.json)
retains execution issues: an evidence adapter initially confused source and
execution digests; local shared-storage staging needed the authorized remote
account; an eight-rank CPU probe was rejected by the native CUDA-only distributed
runtime; and the campaign timing helper's original filename shadowed Python's
`profile` module. These were corrected in evidence/execution helpers without
changing policy or installed Inventory Lab code. Successful smoke artifacts were
reused after the timing-helper rename.

### Development findings

| Seed | Selected epoch | Validation loss | Cost difference | Fill difference (pp) | Service difference (pp) | Aggregate gate |
|---:|---:|---:|---:|---:|---:|---|
| 42 | 1,950 | 0.0289040 | +0.1824% | −0.0318 | −0.4488 | Pass |
| 43 | 2,000 | 0.0296504 | −0.0583% | +0.0099 | −0.3623 | Pass |

Seed 42's paired mean development cost difference is +38,579.75, with an
approximate paired 95% interval of [32,619.55, 44,539.95]. Actual demand and
lead-time tensors match the reference exactly for all 32 episodes. Initial active
order lines match at 7,610; initial requested units are 94,851.99 versus the
teacher's 95,230.00, and first-60-day units are 4,902,995 versus 4,904,548.
Every teacher-active route is requested at least once.

All 8,000 demanded retailer/SKU pairs were inspected in measurement and late
windows; none has zero fill. Fidelity is uneven: 478 measured pairs and 553 late
pairs lose more than 0.5 fill percentage points. The worst measured fill drop is
2.4590 points, and the worst late drop is 2.6969 points. Aggregate late fill and
service differences are −0.0301 and −0.4459 points. These are disclosed subgroup
limitations, not an assertion of uniform pair-level equivalence. The approved
aggregate service threshold has only a 0.0512-point development margin.

The [development review](../../runs/baseline-imitation/20261016-retail2000-restart/development-review-seed42.json)
and [freeze record](../../runs/baseline-imitation/20261016-retail2000-restart/README.md)
retain the complete evidence, qualified policy hash and limitations. The separate
425-day reload process forbade constructing or calling the teacher and reproduced
all nine trajectory tensors exactly for the first development pair.

Replication seed 43 also matches all 32 development demand/lead-time streams
and repeats all nine tensors exactly in the teacher-free 425-day reload. Initial
active lines match at 7,610, initial units are 95,376.45, and first-60-day units are
4,906,915.5. No teacher-active route is permanently unused and no demanded pair
has zero fill. Of 8,000 pairs, 438 measured and 447 late pairs lose more than 0.5
fill points; worst drops are 2.0075 and 2.4397 points respectively. Late aggregate
fill/service differences are +0.0067/−0.3633 points. Its
[development review](../../runs/baseline-imitation/20261016-retail2000-restart/development-review-seed43.json)
and [freeze record](../../runs/baseline-imitation/20261016-retail2000-restart/README.md)
retain those limitations. Seed 43's lower development cost does not change the
predeclared canonical seed 42.

Held-out teacher-state precision/recall are 99.5918%/99.1136% for seed 42 and
99.5481%/99.2200% for seed 43. Neither produces an unsupported-route false positive
in that dataset. Both seeds use bit-for-bit identical training-only feature mean
and standard deviation tensors; their learned bundle hashes differ.

### Final confirmation and portable PPO handoff

| Seed | Final cost difference | Fill difference (pp) | Service difference (pp) | Late fill/service difference (pp) | Result |
|---:|---:|---:|---:|---|---|
| 42 | +0.1787% | −0.0310 | −0.4486 | −0.0338 / −0.4502 | Qualified |
| 43 | −0.0487% | +0.0085 | −0.3615 | +0.0085 / −0.3617 | Qualified |

Seed 43's paired final cost difference is −10,288.84375, with approximate 95%
interval [−14,785.62, −5,792.06]. Both seeds pass the unchanged aggregate gates.
These intervals describe paired episode differences for this fixed protocol;
they are not a convergence or optimality result.

Final startup active order lines match the teacher at 7,610 for both seeds.
First-60-day requested units are 4,895,342.5 and 4,900,292.5 for seeds 42/43,
versus 4,897,258 for the teacher. Every teacher-active route is requested.
All 8,000 demanded retailer/SKU pairs were reviewed in both saved windows,
with zero zero-fill pairs. However, 467/407 measured pairs for seeds 42/43 lose
more than 0.5 fill points, with worst measured drops of 2.4259/2.0401 points.
In the late window, 465/399 pairs lose more than 0.5 points, and the worst drops
are 2.1500/2.2408 points. Worst late pair service drops are 1.3750/1.3625 points.
Aggregate qualification therefore does not establish uniform pair-level fidelity.
See the [seed-42 final review](../../runs/baseline-imitation/20261016-retail2000-restart/results.csv)
and [seed-43 final review](../../runs/baseline-imitation/20261016-retail2000-restart/results.csv).

| Seed | Frozen portable bundle | Selected epoch | SHA256 |
|---:|---|---:|---|
| 42 | [policy.pt](../../runs/baseline-imitation/20261016-retail2000-restart/bundles/seed42/policy.pt) | 1,950 | `c26586ab88fc943feb104942e54e20e1582a054c59e69792b83192ed1a34ffa4` |
| 43 | [policy.pt](../../runs/baseline-imitation/20261016-retail2000-restart/bundles/seed43/policy.pt) | 2,000 | `593d0e8bb60f97915b58bf97321fa0b189f4f0401796d8e438fb5b7222b058ec` |

Each bundle stores its graph, architecture, training-only normalization, masks,
bounds, actor/critic state, scenario identity and training metadata. No teacher
or dataset is required for deployment. The critic is the corresponding seed's
unchanged initialization. The adjacent training config and resolved metadata
record the seed/device/world-size CLI overrides explicitly.

The [completed handoff](../../runs/baseline-imitation/20261016-retail2000-restart/README.md)
contains native evaluation paths, protocol/grouping, source and artifact hashes,
qualified per-seed parent paths, limitations, and canonical judge instructions.
Both candidates were frozen after development and before their own confirmation;
no confirmation result changed a model, config, threshold or seed selection.
PPO remains **DRAFT**: this assignment did not dispatch, train, or modify PPO.
Manager review and verification of the completed target handoff are the next step.

### Budget, resources, and reproducibility

The explicit user override permits at most eight imitation GPUs concurrently in
addition to GNN's eight. Imitation jobs and eight-GPU model seeds are serialized;
GNN work is neither cancelled nor modified. This supersedes the older project-wide
eight-GPU limit. See the [resource override](../../runs/baseline-imitation/20261016-retail2000-restart/resource-override.json).

The [finite budget](../../runs/baseline-imitation/20261016-retail2000-restart/full-budget.json)
was declared after a production-minibatch probe measured 7.8 ms per optimizer
update and 1.83 GB peak allocated GPU memory. Full data plus normalization was
estimated to fit below 29 GB per GPU. Limits are 15 minutes for collection and
30 minutes per seed on eight H100 GPUs, 32 CPUs and 192 GiB host memory: at most
10 GPU-hours for those serious runs. Each CPU evaluation phase is capped at
45 minutes, with eight CPUs, 192 GiB memory, and zero GPUs. The independent CPU
dataset audit is capped at 20 minutes, eight CPUs and 64 GiB.

Actual collection took 101.53 seconds; observed GPU memory peaked at 15,631 MiB.
The full dataset audit took 118.52 seconds. Canonical training took 623.59 seconds including dataset load and export
(591.56 seconds in the training loop); its observed device-memory peak was
27,567 MiB. Seed 43 training took 629.08 seconds including load/export
(596.85 seconds in the loop), with the same observed device-memory peak. Both
training runs report 8,482,256,896 peak Torch-allocated bytes after normalization;
that counter excludes normalization. Device samples cover the whole process but
can miss transient peaks.
Development evaluation took 201.55/210.38 seconds for seeds 42/43; confirmation
took 401.47/399.05 seconds. These command timings exclude the separately
run comparison and reload checks. The [scheduler accounting](../../runs/baseline-imitation/20261016-retail2000-restart/resource-accounting.json)
records 3.3911 GPU-hours including probes, a maximum of eight simultaneous
imitation GPUs, and each job’s actual elapsed time and resource request. Exact submitted commands, immutable working
snapshots, resource requests, logs and job IDs are retained in the
[campaign evidence](../../runs/baseline-imitation/20261016-retail2000-restart/)
and [job ledger](../../runs/baseline-imitation/20261016-retail2000-restart/README.md).
The [execution status](../../runs/baseline-imitation/20261016-retail2000-restart/execution-status.json)
tracks the current phase. A copy of the [prior report](../../runs/baseline-imitation/20261016-retail2000-restart/README.before-resume.md)
was retained before edits.

Final reporting uses native `summary["total_cost"]["mean"]`, native
`summary["total_cost"]["std"]`, and `summary["cvar_95"]["value"]`. Fill and service
are native summary means multiplied by 100. No custom SD or tail estimator is
substituted. Sixty-four confirmation episodes
provide limited precision, particularly for a tail statistic supported by about
four upper-tail episodes. No claim of optimality or out-of-scenario generalization
is implied, and target costs cannot be compared directly with baseline costs.

## Historical baseline results and original report (retained)

For the reusable workflow, configuration inputs, and adaptation to other scenarios,
see the [imitation example plan](../../plans/baseline-imitation.md).
The results table below summarizes current measurements; dated analyses retain
the original reproduction evidence.

This example trains one standalone, clock-free gated MLP for each model seed 42
and 43 using a fixed native teacher dataset. Both eight-rank runs completed the
full 2,000 epochs. Checkpoints were selected by supervised validation loss, then
qualified on development episodes before their hashes were frozen for final
confirmation. Seed 42 is the predeclared canonical result; seed 43 is replication.

Both seeds **passed final closed-loop fidelity** on the same 1,000 native episodes.

## Results by scenario

| Scenario | Training seed | Evaluation episodes | Mean cost | Fill (%) | Service (%) |
|---|---|---:|---:|---:|---:|
| `baseline` | 42 (canonical) | 1,000 | 1,585,270.21 | 91.8322 | 90.5370 |
| `baseline` | 43 | 1,000 | 1,586,241.61 | 91.8151 | 90.4636 |

Training config: [baseline_imitation.yaml](../../configs/training/baseline_imitation.yaml).
Source: the corrected `82756d3` full rerun, documented in the
[verification report](../../runs/refactor-full-verification-82756d3/README.md) and
[metric comparisons](../../runs/refactor-full-verification-82756d3/evaluation-comparison.json).
Seed 42 is canonical; seed 43 is replication. The report distinguishes runtime
differences from refactor effects; these rows supersede the older headline metrics.
The detailed reproduction analyses below retain their original measurements.

The `baseline` rows use [baseline_confirmation.yaml](../../configs/evaluation/baseline_confirmation.yaml):
episode labels 80001–81000, **60 warmup + 365 measured days** (425 total),
CPU evaluation with two environments. Cost is mean total cost per measured episode;
fill and service are means of Inventory Lab's per-episode percentages.

Add one row per scenario and training seed as full evaluations complete. Record the
scenario, policy/training config, evaluation protocol, and evidence for each new
scenario; do not mix smoke results with these confirmation results. Different
scenario costs are not directly comparable.

## Hypothesis and change from the parent

The hypothesis is that the fixed supervised recipe can reproduce the native
untuned (s,S) policy in closed-loop inventory operation: mean cost within 1% of
the teacher and mean fill/service no more than 0.5 percentage points lower for
each seed. High gate accuracy alone is insufficient; startup supplier ordering,
every demanded retailer/SKU, and the last 125 periods are also reviewed.

The parent is the completed [native baseline](../s-s/README.md), located
by its explicit [handoff](../../runs/baseline-s-s/20261015-reference/handoff.json).
The only policy change is replacing its runtime reorder calculation with a learned
mapping from observable per-SKU features to requested quantities. The simulator,
scenario, initial state, demand, lead times, physical feasibility, and native KPI
definitions are unchanged. This experiment performs no reinforcement learning,
(s,S) tuning, startup oversampling, or final-set model selection.

## Run it

Install the normally importable shared package with `uv sync --frozen`. Entry
points use the native scenario reader and explicit relative paths. Native APIs
lack schemas for this gated architecture and supervised training stage, so
[config.py](config.py) supplies small
Pydantic models for those settings and composes native `RuntimeConfig`.
Native runtime resolution owns rank/device setup. Teacher data is collected by
`inventory_lab.sim.run_rollout`, called separately for each independently seeded
teacher batch; the policy callback records features and requests.
The imitation implementation lives in [training.py](training.py).
Unknown fields and invalid numerical settings are rejected.

Prepare a dataset explicitly, then train from it. The following are the serious
reproduction commands on a machine with eight GPUs; choose new output directories:

```bash
uv run --frozen torchrun --standalone --nproc-per-node=8 src/imitation/train.py --config configs/training/baseline_imitation.yaml --device cuda --world-size 8 --prepare-data --output runs/baseline-imitation/teacher-data
uv run --frozen torchrun --standalone --nproc-per-node=8 src/imitation/train.py --config configs/training/baseline_imitation.yaml --device cuda --world-size 8 --seed 42 --dataset runs/baseline-imitation/teacher-data --output runs/baseline-imitation/seed42
uv run --frozen torchrun --standalone --nproc-per-node=8 src/imitation/train.py --config configs/training/baseline_imitation.yaml --device cuda --world-size 8 --seed 43 --dataset runs/baseline-imitation/teacher-data --output runs/baseline-imitation/seed43
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/baseline-imitation/seed42/policy.pt --evaluation configs/evaluation/baseline_validation.yaml --output runs/baseline-imitation/seed42-development --device cpu --num-envs 2
```

Repeat evaluation for seed 43. Only after development qualification and freezing
bundle hashes, use `configs/evaluation/baseline_confirmation.yaml` for final
confirmation. This example's exact completed commands and effective overrides are
preserved in the run evidence. The original reproduction used an installed wheel; the corrected full rerun
used the committed source installed in the pinned runtime. See the linked
verification report for the exact source and execution context.

For a tiny one-process CPU check, the retained
[smoke configuration](../../configs/training/baseline_imitation_smoke.yaml)
uses two training and two validation episodes, eight periods, two epochs, and a
40-SKU minibatch:

```bash
uv run --frozen python src/imitation/check.py --output runs/baseline-imitation/check
uv run --frozen python src/imitation/train.py --config configs/training/baseline_imitation_smoke.yaml --prepare-data --output runs/baseline-imitation/smoke-data
uv run --frozen python src/imitation/train.py --config configs/training/baseline_imitation_smoke.yaml --dataset runs/baseline-imitation/smoke-data --seed 42 --output runs/baseline-imitation/smoke-trained
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/baseline-imitation/smoke-trained/policy.pt --evaluation configs/evaluation/baseline_smoke.yaml --output runs/baseline-imitation/smoke-evaluation
```

Smoke demonstrates execution and reload, not policy quality. `--catalog` defaults
to `configs/scenarios`. Training defaults remain portable (`runtime.device: cpu`,
`runtime.world_size: 1`); serious reproduction explicitly overrides both. Data grouping
is part of the reproducibility contract: train with the same world size and
collection settings as the supplied dataset. Training never silently regenerates
teacher data. Existing run output directories are rejected.

## Observation, graph, action, and bundle contracts

The unchanged graph has five nodes, seven routes, ten SKUs, and 37 eligible
edge/SKU requests. Each SKU observes 84 native features covering on-hand inventory,
aggregate inbound quantities, demand forecasts, holding/lost-sales costs, route
lead-time forecasts, fixed/variable/shipping costs, endpoints, priority, and
eligibility. Infinite supplier inventory is masked. Quantity and demand features
are divided by 128. There is no clock, future realized demand or lead time,
arrival-date feature, other-SKU state, or hand-coded SKU exception.

Population feature means and standard deviations are pooled over all 272,000
training SKU samples across ranks. Constant standard deviations are replaced by
one; normalization is then frozen. Validation features never fit preprocessing.
The actor has two 128-unit SiLU hidden layers shared across SKUs. A separate critic
has the same hidden sizes and remains untrained during imitation.

Each eligible route has a Bernoulli gate and a Normal quantity latent with
standard deviation 0.1. A closed gate requests exactly zero; an open gate requests
`Qmax * sigmoid(latent)`. `Qmax = 4 * max(1, S)` uses the public native order-up-to
calculation at construction and is shared across routes into a destination/SKU.
The primary-route support map is native. Unsupported routes retain the quantity
prior `max(1, 0.25 * destination demand)` plus a zero-initialized residual head,
and use gate probability `0.005 + 0.99 * sigmoid(logit)`.

Deployment thresholds gates at 0.5 and uses latent means, without extra rounding,
feasibility clipping, or teacher calls. The requested action tensor is
`[batch, 37]`; the native simulator determines accepted shipments. The shared
[gated policy package](../common/gated_mlp_policy/model.py) is the sole learned
policy implementation for imitation and the later PPO example. It also implements
one joint route log likelihood per SKU, including the sigmoid Jacobian only for
open gates and masking ineligible routes.

`policy.pt` contains architecture, complete graph/action ordering, feature order,
frozen normalization, bounds, priors, actor/critic weights, scenario identity,
training configuration, selected epoch, and dataset hashes. Loading checks both
graph and scenario contents. The bundle needs neither teacher data nor a training
process. Training optimizer/RNG snapshots are separate artifacts; this example
does not offer an untested resume interface.

## Fixed data and training recipe

Teacher requests were captured before native feasibility processing. Training
labels are 60001–60064 and validation labels 70001–70016, with all 425 periods
included and no startup oversampling. The executed collection topology reproduces
the original recipe: eight ranks, four environments per rank, two four-episode
training groups per rank, and one two-episode validation group per rank.

The dataset contains 27,200 training decision rows and 6,800 validation decision
rows, each with ten SKUs. All sixteen tensor shards were generated once, hashed,
validated, and reused by both model seeds. This is training-seed replication, not
a replication with independently regenerated data. See the
[dataset audit](../../runs/baseline-imitation/20261015-reproduction/dataset-validation.json).

Training used AdamW with learning rate 0.0003, weight decay 0.0001, default
`betas=(0.9, 0.999)`, epsilon `1e-8`, and actor gradient norm limit 1.0. The global
minibatch is 10,240 SKU samples: 128 decision rows per rank. Each epoch has 26 full
minibatches and a final 5,760-SKU global minibatch, totaling 27 optimizer steps per
rank. The full budget is 54,000 optimizer steps per rank. Validation occurs every
25 epochs, producing 80 selection candidates.

Loss is eligible-route gate BCE plus positive-only latent squared error divided
by `2 * 0.1^2`. Each term uses its own globally pooled count; local sums are scaled
to compensate for DDP gradient averaging. Model initialization uses seed 42 or 43
before construction, and the shuffle generator uses `seed + 800000 + rank`, as in
the executed reference recipe. Arithmetic is FP32 with TF32 disabled. Critic
parameters are disjoint, excluded from the optimizer, and verified unchanged.

The fixed Inventory Lab revision is
`7a3370d0421c7ce1c718e4d61f98e82fd3758d7e`. Training used Python 3.13.16 and
Torch 2.14.1+cu130. Both eight-GPU runs completed successfully; training-loop times
were 228.22 seconds for seed 42 and 223.45 seconds for seed 43. Device/runtime
identity, allocation evidence, source snapshots, and image hashes are retained
under the attempt directory, separate from the portable implementation.

| Selected-model diagnostic | Seed 42 | Seed 43 |
|---|---:|---:|
| Selected epoch | 1950 | 1850 |
| Validation loss | 0.00216528 | 0.00193501 |
| Gate BCE | 0.00168739 | 0.00163135 |
| Positive quantity loss | 0.000477895 | 0.000303665 |
| Positive quantity log RMSE | 0.00253986 | 0.00202757 |
| Gate precision | 99.9521% | 99.9521% |
| Gate recall | 99.9102% | 99.9252% |
| Unsupported-route false positives | 0 | 0 |

The [training audit](../../runs/baseline-imitation/20261015-reproduction/training-audit.json)
independently verifies minimum-validation-loss selection, train-only population
normalization, finite optimizer states, and the unchanged zero unsupported
quantity residual. Each training completion also verifies rank parameter equality
and unchanged critic weights.

## Historical reproduction metrics

| Policy | Mean cost | Fill % | Service % | Population cost SD | CVaR95 |
|---|---:|---:|---:|---:|---:|
| Native (s,S) | 1,586,309.51 | 91.8119 | 90.7080 | 16,868.24 | 1,621,166.29 |
| Imitation 42 (canonical) | 1,585,267.25 | 91.8323 | 90.5370 | 16,963.68 | 1,620,491.39 |
| Imitation 43 | 1,586,246.44 | 91.8150 | 90.4636 | 16,735.21 | 1,622,070.91 |

These are retained measurements from the original reproduction, before the
corrected rerun summarized above.

## Historical closed-loop fidelity and paired comparisons

Evaluation uses CPU, two environments, world size one, and 425 periods: 60 warmup
plus 365 measured periods without resetting physical state at the boundary.
Development uses labels 40001–40032. Final confirmation uses 80001–81000, the exact
reference episode grouping and native stream identity. Actual demand and lead-time
tensors are compared for equality; matching label lists alone is insufficient.

Development results qualified both seeds:

| Policy | Mean cost | Relative cost difference | Fill % | Service % |
|---|---:|---:|---:|---:|
| Native (s,S) | 1,581,429.36 | — | 91.8939 | 90.7543 |
| Imitation 42 | 1,579,365.09 | -0.1305% | 91.9466 | 90.5869 |
| Imitation 43 | 1,580,380.68 | -0.0663% | 91.9205 | 90.5287 |

Development subgroup exceptions were retained rather than hidden: the worst
service difference was -0.548 percentage points for seed 42 and -1.05 points for
seed 43, the latter in the last 125 periods at node 4 / SKU 1001. These did not
indicate permanent starvation: every teacher-active route was requested, and
startup gates matched the teacher. The predeclared aggregate thresholds passed.
The immutable [selection manifest](../../runs/baseline-imitation/20261015-reproduction/frozen-selection.json)
records this review and both policy hashes before final-set access.

At the initial decision, both policies issue 22 positive requested action lines,
including all eleven positive supplier lines. Total initial requested units are
4,649.30 / 4,649.00 for seeds 42 / 43 versus the teacher's 4,648.00. The standalone
[deployment check](../../runs/baseline-imitation/20261015-reproduction/deployment-check.json)
disables teacher methods before loading and calling both bundles; both still
produce valid supplier and downstream requests.

| Final paired comparison | Seed 42 | Seed 43 |
|---|---:|---:|
| Relative cost difference % | -0.065703 | -0.003976 |
| Mean cost difference | -1,042.253500 | -63.068750 |
| Fill difference, percentage points | 0.020422 | 0.003110 |
| Service difference, percentage points | -0.171055 | -0.244479 |

Seed 42 paired mean-cost difference interval: **[-1,486.77, -597.73]**.

Seed 43 paired mean-cost difference interval: **[-476.92, 350.78]**.

Seed 42's small cost difference is distinguishable from zero under this approximate
interval, while seed 43's interval includes zero. These are teacher-approximation
results with slightly lower service, not evidence of a new optimized policy.

Every demanded pair was reviewed over the full measured window and the final 125
periods. Final service differences in percentage points are shown below; complete
fill/service values and deltas are in each final directory's
`paired-pair-windows.csv`.

| Node / SKU | Seed 42 measured | Seed 42 late | Seed 43 measured | Seed 43 late |
|---|---:|---:|---:|---:|
| 3 / 1001 | -0.5279 | -0.5264 | -0.5000 | -0.4728 |
| 3 / 1002 | -0.1923 | -0.1872 | -0.3304 | -0.3176 |
| 3 / 1003 | -0.4962 | -0.5064 | -0.4477 | -0.5016 |
| 3 / 1005 | -0.1016 | -0.0896 | -0.2167 | -0.2184 |
| 3 / 1007 | -0.2652 | -0.2856 | -0.3655 | -0.3168 |
| 4 / 1001 | -0.3364 | -0.2800 | -0.7710 | -0.7632 |
| 4 / 1003 | -0.3192 | -0.2800 | -0.7474 | -0.6776 |
| 4 / 1004 | -0.4644 | -0.4864 | -0.5063 | -0.4928 |
| 4 / 1008 | -0.3348 | -0.3336 | -0.2786 | -0.3144 |
| 4 / 1009 | -0.1403 | -0.1320 | -0.2803 | -0.2912 |
| 4 / 1010 | -0.2427 | -0.2064 | -0.4458 | -0.4344 |

The worst final pair fill changes across both windows are -0.0547 and -0.0986
percentage points for seeds 42 and 43. The worst pair service changes are -0.5279
and -0.7710 points. Thus aggregate acceptance does not imply every pair meets a
0.5-point service bound. Late-window changes are similar to full-window changes,
with no missing demanded pairs, permanently closed teacher-active route, or
observed startup starvation. These subgroup exceptions remain relevant for PPO.

| Native final mean | Teacher | Seed 42 | Seed 43 |
|---|---:|---:|---:|
| Holding cost | 358,283.54 | 358,530.89 | 358,392.14 |
| Lost-sales cost | 451,304.50 | 450,179.89 | 451,133.56 |
| Fixed ordering cost | 232,840.02 | 232,574.96 | 232,826.74 |
| Variable ordering cost | 202,403.35 | 202,440.56 | 202,408.87 |
| Shipping cost | 341,478.14 | 341,540.97 | 341,485.16 |
| Requested units | 210,161.92 | 210,231.03 | 210,122.98 |
| Accepted units | 202,403.35 | 202,440.56 | 202,408.87 |

Seed 42's small cost reduction mainly reflects a lower lost-sales penalty,
partly offset by slightly higher holding cost; it is not attributed simply to
fewer orders. Native float32 component sums can differ slightly from the
separately accumulated total. Both full final validations reconcile native
counters with saved trajectories and verify exact demand/lead-time equality with
the reference. End-to-end evaluation/export times were 221.78 and 219.06 seconds.


Cost standard deviation in `metrics.json` uses population `ddof=0`; the native
summary separately retains its sample `ddof=1` statistic. CVaR95 is the mean of the
largest 50 of 1,000 native episode costs. Paired cost intervals use episode-level
cost differences and `mean ± 1.96 * sample_std / sqrt(1000)`; they are approximate
95% intervals. Native aggregate service includes the nine retailer/SKU slots
without demand, while subgroup diagnostics explicitly cover all eleven demanded
pairs. Requested orders and accepted shipments remain distinct native artifacts.

## Validation, evidence, and handoff

Generated evidence is not included in a clean checkout. Dated links below refer to
the measured run retained with this report; reproduce it using the stable source
and configurations above.

The canonical attempt is
[20261015-reproduction](../../runs/baseline-imitation/20261015-reproduction/).
Focused checks cover feature shape and visibility, arrival-date invariance,
action mapping, disjoint actor/critic parameters, gated density/Jacobian,
zero closed-gate quantity gradients, native collector equivalence, and bundle
reload. The tiny CPU smoke and full-shape eight-rank smoke both passed before
serious training.

Both trained bundles were loaded by fresh processes in a clean relocated
source/environment without teacher data or archive access. All nine smoke
trajectory tensors matched exactly:
[seed 42](../../runs/baseline-imitation/20261015-reproduction/seed42-relocation-check.json),
[seed 43](../../runs/baseline-imitation/20261015-reproduction/seed43-relocation-check.json).
The shared evaluator now honors ordinary device/environment settings, derives
verification group limits from recorded runtime, and tolerates non-VCS package
installs without `direct_url.json`. Canonical CPU/two-environment baseline smoke
and full-horizon repeat remain exactly tensor-identical after those changes.

Each final output retains native episode and node/SKU Parquet records, all nine
raw trajectory tensors and schema, original-dtype native KPI/counter tensors,
22,000 demanded-pair/window rows, execution identity, source/config hashes,
completion status, canonical metrics, and explicit native-output handoff.
To verify and compare an evaluation independently:

```bash
uv run --frozen python -m common.verify runs/baseline-imitation/20261015-reproduction/seed42-final --output runs/baseline-imitation/seed42-verification.json
uv run --frozen python -m common.comparison runs/baseline-s-s/20261015-reference/final runs/baseline-imitation/20261015-reproduction/seed42-final
```

The [canonical metrics](../../runs/baseline-imitation/20261015-reproduction/metrics.json)
contain exactly the five required keys from seed 42's final evaluation. The
[PPO handoff](../../runs/baseline-imitation/20261015-reproduction/handoff.json)
lists both portable policy paths and SHA-256 hashes, shared dataset identity,
selected epochs, development/final evaluations, and qualification status. PPO
must load the corresponding seed's explicit imitation parent and reuse this
shared implementation; it must not regenerate teacher data or silently retrain
imitation.

## Failures, limitations, and next decision

Operational failures and diagnostic logs from the original reproduction are
retained in its linked run evidence.

Imitation approximates the teacher and can change order timing and service even
with excellent supervised accuracy. Small negative cost differences are not a
claim that imitation optimizes or improves the teacher. Neither seed demonstrates
optimality, generalization to other scenarios, or superiority to tuned (s,S).

Both seeds are fidelity-qualified parents for the [PPO experiment](../ppo/README.md),
which now reports its own subsequent training and evaluation. Use the explicit
handoff and each seed's corresponding bundle.

## Native API refactor verification (2026-10-15)

The updated entry points passed 8-day CPU smoke validation on the baseline,
18-node/100-SKU and 10-node/2,000-SKU scenarios, including policy reload and
matched native evaluation. The baseline imitation and PPO smoke policy tensors
match their pre-refactor versions exactly. Runtime/configuration, teacher
collection, distributed sums, evaluation summaries and manifest construction
now use native APIs where applicable. Evaluation cost SD follows the native
sample definition; earlier result tables retain their recorded population SD.
These checks do not replace the historical serious runs or validate GPU/DDP
execution. Commands, configurations, comparisons and limitations are recorded
in the generated [refactor evidence](../../runs/native-api-refactor/README.md).

## Readability cleanup verification (2026-10-15)

The formatted and reorganized code passed local eight-day CPU smoke checks.
Teacher data, trained policy tensors, evaluation metrics/trajectories and paired
comparison reports match the pre-cleanup outputs exactly. Invalid evidence also
fails under `python -O`. No Arena or GPU execution was used. Exact commands,
outputs and limitations are in the generated
[cleanup evidence](../../runs/readability-cleanup/README.md).

## Full refactor verification and reproducibility

The [full rerun report](../../runs/refactor-full-verification-82756d3/README.md)
covers both seeds, 2,000 imitation epochs, 400 PPO updates, and 1,000 confirmation
episodes per policy. It found and corrected a teacher-batch seeding regression:
each batch must retain its independently derived native random streams. The earlier
eight-day checks did not establish this full-dataset property.

After correction, both imitation models match the archived weights exactly.
Seed 42 PPO also matches the archive; seed 43's late drift is reproduced by the
archived code under the same runtime. All saved checkpoints match in the matched
old/new seed-43 controls. A matched old/new evaluation also has identical episode
records and trajectories. Historical local and cluster results are not universally
bitwise identical; match runtime and batching when testing exact reproducibility.

Current summaries use native sample cost SD and native CVaR. The historical
population SD and custom tail summaries earlier in this report are retained as
recorded evidence, not formulas for new evaluations. Performance on other scenarios remains unmeasured
until a full run is added to the results table.
