# PPO training

## Active assignment: clean tech-blog reproduction (2026-10-17)

User explicitly authorized restarting PPO to reproduce the uploaded tech-blog
results with clean code, and up to eight GPUs dedicated to this experiment.
This assignment supersedes all earlier PPO scope and no-retraining restrictions
below. Preserve historical source, configurations, reports and run evidence.
Other experiments remain separate; do not add dependencies on GNN jobs.

### Objective and authoritative inputs

Reproduce the tech-blog PPO recipe and reported performance on
retail_10n_2000sku_v1, rather than continue the imitation-anchor repair or conduct
a new hyperparameter search. Sources are repository-root tech-blog.tgz and
ppo-selected-results.tar. Inspect/extract safely; never execute archive setup
blindly. The selected uploaded policy is scheduled-390, SHA-256
6a630544a68bb6b7db94b37ab205108937d15857520aa3fa7b42aadf38f383ee.
Its comparison records report 24.5568% lower cost versus native baseline,
mean cost 15873802.263, fill 99.09737191200256%, service 98.78854553699493%.
These are reference claims, not new-run metrics.

### Implementation and fidelity

Use inventory-policy-development and python-development skills. Implement clean,
minimal, portable code under src/ppo and ordinary configurations under configs.
Keep scheduler/site logic in skills and generated run artifacts. Preserve shared
APIs used by other experiments. Archive prior report/source before replacing.
Use public Inventory Lab APIs, uv environment, and no installed-package edits.

First inventory uploaded dependencies, original imitation initialization,
scenario hashes, observation/action laws and evaluator semantics. The final PPO
weights are only a replay target, never initialization for new training. Inspect
whether bundled immutable reference weights reconstruct the exact parent; prove
identity before use. If original initialization is genuinely missing, report the
specific minimal missing artifact rather than silently use our different parent.

Match the uploaded 8192 global SKU-transition minibatch with independently
shuffled SKU transitions, 32 environments, 128-step rollout, four epochs,
actor/critic LR 3e-5/3e-4, gamma .999, lambda .95, clip .1, joint KL stop .02,
reward scale 100, critic warmup, learned bounded sigma, LogNormal quantity law,
alternate-route priors/reference residual, deterministic decoder, and original
feature/normalization contract. Read actual source/config for all details.
Do not retain our sigmoid quantity law, fixed sigma, 2048000 minibatch, or
imitation-anchor penalty. No redesign beyond behavior-preserving cleanup.

Establish matched original/clean feature, distribution, likelihood, gradient,
optimizer-update, reset/bootstrap and exported-policy replay checks before
serious training. Expose any actual correctness issue rather than concealing it.
Eight GPUs are a concurrency allowance, not a requirement for eight-rank DDP.
Do not inflate global batches or reduce optimizer steps to improve throughput.
Use one-GPU reference execution first; parallelize only with demonstrated recipe
fidelity. Target the recorded work budget (404 iterations with warmup accounting
verified against source), not four wall-clock hours on different hardware.
Retain original validation/selection landmarks by recorded work count where
available; declare unavoidable hardware/timing deviations before final testing.

### Evaluation, stopping and deliverables

Use 180 warmup + 365 measured days with physical state carried across the boundary,
1000 matched trajectories, recorded ordered groups of 32 plus final eight,
original selection/test labels and native metrics. Treat original test streams
as reproduction data, not a newly unseen holdout. Freeze new candidate selection
before replaying test data; never tune to test results. Compare pristine
imitation, native baseline and new PPO under the same protocol and actual demand/
lead streams. Reproduce uploaded-policy results separately from retraining.
Record marginal paired uncertainty, cost components, demanded-pair and slow-SKU
service outcomes, and relocated bundle reload evidence. Apply the source's final
acceptance criteria and report achieved gap to the tech-blog point estimates;
do not label approximate cross-hardware replication bitwise reproduction.

Start with bounded smoke/profiling; prospectively record a finite resource plan
based on measured throughput for one faithful final learner, its comparators,
and evaluation. No open-ended tuning or repeated budget resets. Use up to eight
GPUs independently for PPO within the overall authorized site concurrency limit;
respect existing jobs and do not cancel others. Name jobs ppo-techblog-*.

Write the complete report to src/ppo/README.md and evidence beneath
runs/baseline-ppo in a fresh techblog-reproduction directory. Include source and
bundle hashes, exact commands/configs/seeds, parity results, optimizer counts,
resource use, failures, limitations, and clear imported/replayed/retrained result
separation. Read Arena's metric catalog at handoff and provide a clearly named
final-metrics.json for the new frozen policy only. Never reuse historical metrics
as the new experiment outcome.

---

## Historical assignments (superseded)


## Active assignment: repair PPO zero fill (2026-10-16)

This assignment supersedes the earlier ordered-rerun scope for **standalone PPO
only**. The user authorized direct experiments, followed by this Arena
redispatch after a supported solution was found. GNN and cuOpt remain separate.
Use the existing PPO experiment and report; preserve historical results.

### Frozen repair and direct evidence

Original late PPO checkpoints shut supplier replenishment gates for slow-demand
SKUs. Stores continued requesting stock, but depleted DCs received no supply.
Aggregate cost/service concealed the failures. The direct investigation rejected
36 decoder/sampling evaluations, then evaluated three declared training anchor
coefficients, two model seeds and three checkpoints: all 18 training-grid cells.
See [direct evidence](../runs/baseline-ppo/20261016-service-repair/README.md),
[grid audit](../runs/baseline-ppo/20261016-service-repair/anchor-analysis/summary.json)
and [frozen selection](../runs/baseline-ppo/20261016-service-repair/selection.json).

The selected recipe adds a **training-only imitation KL anchor, coefficient 0.1**,
for eligible, teacher-supported routes of SKUs whose initial maximum retailer
forecast is at most 1.25 units/day. This protects 600 SKUs and 3,600 routes in this
scenario. Gate and quantity distributions are anchored to the frozen matching
imitation parent on the current observations. Critic warmup has no anchor loss.
The deployed policy is the ordinary deterministic PPO network; it requires no
teacher, rule fallback, changed threshold, or stochastic decoder.

Use `configs/training/retail2000_ppo_anchor_0p1.yaml`, seeds 42 and 43, selected
update **400 for both seeds**, and the unchanged exported bundles in
`runs/baseline-ppo/20261016-service-repair/selected/seed{42,43}/policy.pt`.
The selection manifest is authoritative for hashes and shared copies. Do not
retrain, choose a different checkpoint, change coefficients or reinterpret the
fresh evaluation as a new selection set.

| Frozen model seed | SHA-256 |
|---|---|
| 42 | `03bc2b9a590fe7c7582e9f62bf09deebcdcd7e1722d742282d0fee242965f0c4` |
| 43 | `305f7a396661b9b1740ad192b125c5645fe5c34bfbf22a7813197c9eb3f0a3d6` |

Training retained 32 global environments, 425-day episodes, 128-step rollouts,
four optimization epochs, global minibatches of 2,048,000 SKU transitions,
two critic warmup rollouts, and 400 actor updates. Four GPU ranks were used for
all six runs, including coefficient-zero controls. This differs from the original
eight-rank run; the matched controls also developed zero-fill pairs. Neither
training beyond 400 updates nor global convergence has been established. This is
a soft regularizer with a static initial-forecast mask, not a hard service
guarantee outside the tested scenario, seeds or training length.

On the 32 original development episodes, the selected policies reduced native
cost versus `(s,S)` by 8.851%/8.761% for seeds 42/43. Minimum late pair fill was
93.500%/93.488%, with no zero pair means or pair losses greater than five
percentage points. Costs were 2.681%/2.570% below the corresponding original
selected update-300 policies; paired episode and rollout-group intervals both
support those development savings. The stricter service rules selected the same
coefficient/update for both seeds. Selection considered all declared cells.

After freezing these bundles, both passed the unchanged criteria on 32 fresh
validation episodes, labels 31640001–31640032. Native mean cost was
19,238,535.00 / 19,250,336.75 CU, versus 21,093,572.75 CU for `(s,S)`:
**8.794% / 8.738% savings**. Fill was 96.396% / 96.359%; service was
96.801% / 96.741%; minimum late pair fill was 93.370% / 93.292%.
Both windows had zero zero-fill pair means, no pair below 90% and no pair losing
more than five percentage points. Episode and rollout-group cost intervals both
support savings. See the [independent fresh audit](../runs/baseline-ppo/20261016-service-repair/fresh-validation-audit/summary.json).
These are validation results; the final confirmation set remains untouched.

Independent relocated-source/private-environment reload checks reproduced all
nine native trajectories, 39 episode columns, 33 KPI tensors and their relevant
hashes for both selected bundles on two original development episodes. These are
execution checks, not extra policy-quality evidence. All six training artifact
audits passed finite-state, frozen-parent, export and within-run four-rank checks.
Cross-run GPU warmup was **not bitwise identical**: small discrete order differences
remain, with an unproven source. Preserve the strict audit failure and numerical
supplement. Do not describe matched GPU runs as identical trajectories.

### Confirmation to perform in Arena

Use `configs/evaluation/retail2000_ppo_repair_confirmation.yaml`: the previously
reserved **64 labels 31680001–31680064**, 60 warmup plus 365 measured days, CPU,
one rank, two environments per ordered group and one Torch thread. These labels
have not been used for direct experiments. Earlier labels 21680001–21680064 are
exposed historical evidence and must not substitute for this confirmation.

Evaluate seven frozen policies on identical actual demand and lead-time streams:
native untuned `(s,S)`; selected repaired PPO seeds 42/43; the exact original
imitation parents for seeds 42/43; and original selected PPO update 300 for both
seeds. Use the exact comparator paths and SHA-256 values already pinned in
[the handoff manifest](../runs/baseline-ppo/20261016-service-repair/handoff.json). Reuse weights, not old episode
metrics. Preserve native cost components, episodes, service windows and pair data.

The repair must pass these unchanged criteria **for each model seed** against the
native `(s,S)` reference. Cost qualification uses the full 365-day measurement
window; aggregate and pair service criteria apply separately to both the full
365 days and the last 125 days:

- Native mean cost at least 5% lower over the full measurement window.
- Aggregate fill and service losses no greater than 0.5 percentage points.
- Minimum episode-averaged retailer/SKU fill at least 90%, covering all 8,000
  demanded pairs; zero mean-fill pairs must be absent.
- No pair's mean fill decreases more than five percentage points versus `(s,S)`.

For uncertainty, report the paired episode-based approximate 95% cost-difference
interval and a Student-t interval over the 32 two-episode rollout groups. These
are evidence for savings claims, separate from the unchanged qualification
thresholds above; describe savings as statistically supported only when both
intervals are below zero. Use this rule for comparisons with `(s,S)`, the parent
and original PPO.

Report individual episode/pair zeros and demand coverage separately; a mean-pair
criterion is not a guarantee for every individual episode. Compare cost and all
service diagnostics against the corresponding imitation parent and original
PPO update 300 as well. Claim supported savings over original PPO only if both
its episode and rollout-group intervals support them; otherwise report the cost/service tradeoff explicitly.
No pooled seed average can conceal a failing model seed.

Freeze the qualification rule in a reusable, documented PPO check/selection
interface. The historical `select.py` check of merely positive worst-pair fill
is insufficient for this scenario. Keep historical behavior available explicitly,
and ensure the repair path uses the stronger declared thresholds in both windows.
Do not run a new search or select a different bundle while making this interface
usable. Test rejection of zero-fill, sub-90% pair fill and excessive pair loss,
including cases whose aggregate service is acceptable.

### Evidence, resources and reporting

Use native Inventory Lab APIs and unchanged simulator/metrics. Verify exact
bundle/scenario/config hashes, protocol, execution identity, actual exogenous
streams and native counter reconciliation before accepting comparisons. Retain
export/reload proof and fail clearly on incomplete episodes or incompatible
runtime/batching. All code/config changes must remain portable; operational
cluster paths and launchers belong in run evidence.

The direct phase already completed training; confirmation is CPU evaluation.
Start from measured direct-phase memory usage and follow local execution skills.
Limit concurrency to four CPU evaluation jobs, initially two allocated cores,
64 GiB and 30 minutes each; cap this assignment at 32 allocated CPU core-hours and
four active wall-hours. Probe a small execution only on development labels if
needed. Preserve failed jobs and retry only an understood infrastructure failure.
Do not change another experiment's allocation or use GPUs for new training.

Update `src/ppo/README.md` with the mechanism, implementation, failed alternatives,
full development grid, fresh validation, untouched confirmation results for both
seeds, costs/components, pair/tail service, uncertainty, exact commands and bundle
hashes. Preserve the old results as historical, clearly distinguishing evaluation
sets. Link the direct GPU warmup caveat and exact CPU reload proof separately.

Before finishing, query Arena's configured metric keys. Publish the canonical
seed-42 **fresh confirmation** native mean cost, fill/service percentages, native
cost SD and CVaR; retain seed 43 as a required replication in the report. A failed
qualification is a research failure to report, not permission to tune on final
streams or silently promote another policy. Return a complete, evidence-backed
report through the existing Arena experiment.


## Historical baseline reproduction

The following reusable baseline recipe and earlier campaign details are retained
for context. The active service-repair assignment above governs this redispatch.

## Purpose

Fine-tune a separately trained imitation policy through native simulator
interaction. This example demonstrates per-SKU PPO, explicit episode-boundary
bootstrapping, checkpoint selection on development episodes, and evaluation against
both the native `(s,S)` reference and the exact imitation parent.

The current training entry point requires a compatible imitation checkpoint. It
does not generate teacher data, train imitation implicitly, or offer scratch PPO.
Follow the [imitation plan](baseline-imitation.md) first. Measured outcomes belong
in the [strategy README](../src/ppo/README.md), one row per scenario and seed.

## Inputs and configuration

Run from the repository root after `uv sync --frozen`. Use fresh output directories.

| Input | Baseline example | Reader or consumer |
|---|---|---|
| Scenario catalog | `configs/scenarios/catalog.yaml` | Native `load_scenario_components` |
| Training configuration | `configs/training/baseline_ppo.yaml` | `PPOConfig.read` in `src/ppo/config.py` |
| Small execution check | `configs/training/baseline_ppo_smoke.yaml` | Same training reader |
| Imitation parent | Explicit `--checkpoint .../policy.pt` | Shared bundle loader and scenario validation |
| Development evaluation | `configs/evaluation/baseline_validation.yaml` | `select.py` and native `EvaluationProtocol` |
| Confirmation evaluation | `configs/evaluation/baseline_confirmation.yaml` | `evaluate.py` and native `EvaluationProtocol` |

`PPOConfig` composes Inventory Lab's runtime, training protocol, and optimizer
schemas with a separate critic optimizer, critic warmup, and reward scaling.
Training YAML selects the scenario, seed, and episode horizon. CLI overrides select
seed, device, world size, and catalog. The parent must match the scenario and model
seed. Evaluation takes `--scenario`; selection reads the training scenario from
run metadata. All stages must use the same scenario catalog.

## Baseline recipe and numerical contract

The full baseline recipe is a reproduction configuration, not a universal budget
or a guarantee of improvement on other scenarios:

| Setting | Baseline value |
|---|---|
| Model seeds | 42 (canonical), 43 (replication) |
| Training episode horizon | 425 days |
| Global environments / reproduced rank count | 32 / 8 |
| Critic-only warmup | Two rollouts |
| Actor-training budget | 400 updates; 1,638,400 global network transitions |
| Rollout length / optimization epochs | 128 days / 4 |
| Global minibatch | 10,240 SKU transitions |
| Actor / critic Adam learning rate | 0.00003 / 0.0003 |
| Discount / GAE lambda | 0.999 / 0.95 |
| Ratio clip / value coefficient / gate entropy coefficient | 0.1 / 0.5 / 0.001 |
| Gradient norm limit / KL stop | 0.5 / 0.02 |
| Reward divisor / checkpoint interval | 100 / 20 actor updates |

The YAML defaults to CPU/one rank; the recorded full reproduction explicitly uses
eight GPUs. The smoke recipe uses eight-day episodes, two actor updates and two
critic warmup rollouts. Evaluation uses 60 warmup plus 365 measured days, with no
physical reset between those windows.

Reuse the shared gated actor and separate critic. Freeze preprocessing and action
geometry from imitation. Compute the joint gated log probability once per SKU,
mask ineligible routes, and retain zero quantity gradients for closed gates.
Normalize advantages by globally pooled RMS without mean centering. Preserve
per-SKU reward reductions and reconcile them against native total cost.

At an administrative episode cutoff, bootstrap from the final **pre-reset**
observation and stop GAE recursion across the reset. Bootstrap ordinary rollout
boundaries too. Training includes startup costs. Inventory Lab owns transitions,
feasibility, demand, lead times, and KPIs; the local transition adapter exposes the
per-SKU costs and final observations needed by this recipe.

## Workflow

Start with the imitation plan's eight-day smoke parent, then check PPO and reload
its output. This establishes execution, not policy quality:

```bash
uv run --frozen python src/ppo/check.py --checkpoint runs/imitation-smoke/policy.pt --output runs/ppo-check
uv run --frozen python src/ppo/train.py --config configs/training/baseline_ppo_smoke.yaml --checkpoint runs/imitation-smoke/policy.pt --output runs/ppo-smoke
uv run --frozen python src/ppo/evaluate.py --checkpoint runs/ppo-smoke/policy.pt --scenario baseline --evaluation configs/evaluation/baseline_smoke.yaml --output runs/ppo-smoke-evaluation
```

For the full baseline run, use the fidelity-qualified, seed-matched imitation
parent and reference development evaluation from the imitation workflow. Check
an intended distributed launch shape and episode reset before the full budget.

```bash
uv run --frozen torchrun --standalone --nproc-per-node=8 src/ppo/train.py --config configs/training/baseline_ppo.yaml --checkpoint runs/imitation42/policy.pt --device cuda --world-size 8 --seed 42 --output runs/ppo42
uv run --frozen python src/ppo/select.py --training runs/ppo42 --reference runs/reference-development --evaluation configs/evaluation/baseline_validation.yaml --output runs/ppo42-selection
```

Selection evaluates every scheduled checkpoint on development episodes and chooses
the lowest-cost qualified one. The current selector requires aggregate and
late-window fill/service deltas of at least −0.5 percentage points against the
reference, plus positive worst-pair fill. It fails if no checkpoint qualifies.
Inspect subgroup exceptions separately; aggregate qualification is not a guarantee
of acceptable service at every retailer/SKU. Record the selection manifest and
bundle hash before confirmation. Repeat with seed 43 and its corresponding parent.

Evaluate the selected bundle, not an unselected final training checkpoint. Reuse
the final reference and corresponding parent evaluation from the imitation plan:

```bash
uv run --frozen python src/ppo/evaluate.py --checkpoint runs/ppo42-selection/policy.pt --scenario baseline --evaluation configs/evaluation/baseline_confirmation.yaml --output runs/ppo42-final
uv run --frozen python -m common.comparison runs/reference-final runs/ppo42-final --output runs/ppo42-final/vs-reference
uv run --frozen python -m common.comparison runs/imitation42-final runs/ppo42-final --output runs/ppo42-final/vs-parent
uv run --frozen python -m common.verify runs/ppo42-final --output runs/ppo42-verification.json
```

The baseline experiment assesses at least 5% lower cost than untuned `(s,S)`, a
paired approximate 95% cost-difference interval below zero, and preserved aggregate
and late-window service. These are research criteria, not software correctness
requirements or promised results. Report failures honestly without tuning on the
confirmation set. Selection uses labels 40001–40032; confirmation uses 80001–81000.

## Outputs and validation

Retain configuration/runtime metadata, training curves, completion records,
scheduled policy bundles, the selection manifest, and native evaluation evidence.
The selected `policy.pt` is the deployable artifact. Rank snapshots contain
optimizer/RNG/native-state diagnostics; the current CLI does not implement resume.

Check GAE/reset behavior, likelihood and gradients, native reward reconciliation,
finite training state, distributed parameter agreement, and fresh-process bundle
reload. Paired comparisons require identical actual demand/lead-time streams and
evaluation context, not merely matching seed labels. Use native sample SD and
CVaR definitions; do not reproduce historical custom summary formulas.

Exact weights or trajectories require matched runtime and batching. In the full
refactor verification, one seed differed from the historical archive while an
archived-code rerun matched the corrected code exactly. Use matched old/new
controls before attributing runtime drift to an algorithm change. Similar economic
metrics alone do not prove identical policy behavior.

## Adapting to another scenario

Train and qualify a new imitation parent for the target scenario, then copy the
PPO config and select that scenario, seed, horizon, and explicit training budget.
Set a global environment count and SKU minibatch compatible with the graph and
rank count. Keep rollout length, episode days, optimizer steps, and total network
transitions distinct. Unsupported optimizer/normalization settings are rejected
by the recipe's validator rather than silently ignored.

Create matching reference, development, parent, and confirmation evaluations.
The selector's service thresholds are currently fixed in code; changing them
requires an explicit documented code change. Declare any new evaluation criteria
before confirmation, and keep held-out streams separate from training and
selection. Pass the scenario to evaluation and the same catalog to all stages.

Add completed scenario/seed results to the README table with configs, evaluation
days, episode counts, runtime, and evidence. Assess cost components and service
changes without assuming the baseline mechanism transfers to the new network.
