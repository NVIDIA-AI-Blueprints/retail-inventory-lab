# Inventory Lab guided lab

These examples explore how to keep stores supplied without paying too much to
hold and move stock. Each policy decides daily shipment quantities; the
simulator applies available stock and dispatch limits, advances shipments, and
measures costs and customer demand served.

Goods move through suppliers → distribution centers → stores. Multiple stages
make the network **multi-echelon**; tracking many distinct products makes it
**multi-SKU** (stock-keeping unit). Start with the
[inventory concepts guide](../docs/lab/getting-started.md#inventory-concepts)
for lead times, lost sales, capacity, and `(s, S)` reorder rules.

These research workflows use the sole packaged scenario,
`constrained_economic_sku_classes`:
10 nodes, 2,000 SKUs, 24,000 replenishment actions, six shared dispatch pools,
a seven-day capacity calendar, and three SKU economic classes. The complete
bundle ships inside Inventory Lab; onboarding requires no generation or overlay.
See the [scenario assumptions](../inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes/README.md).
Its name means shared shipment limits (`constrained`) and different holding
and shortage costs by product class (`economic_sku_classes`); see the
[plain-language scenario introduction](../inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes/README.md#the-problem-in-plain-language).

By the end of this lab, you will have run a baseline policy, read its cost and
service results, and checked that you can reproduce them. The optional learning
steps teach you to copy that policy with a neural network, refine it with
reinforcement learning, and test one controlled change.

| Route | Activities | What you finish with |
| --- | --- | --- |
| Core lab, CPU | [1–2: first run](#first-run), [3–4: inspect and replay](#read-the-results) | A baseline scorecard and verified replay. No training or solver required. |
| Learning extension, CPU | [5–7: train, reload, and compare](#train-and-reload-a-policy) | Evaluated imitation and PPO checkpoints. |
| Experiment exercise, CPU | [8: make one change](#make-one-change) | A matched comparison of two training budgets. |
| Research follow-up | [9: wrap up](#wrap-up) | A question and evaluation plan for a larger experiment. |

Work through the activities in order. Each **Checkpoint** tells you what to
verify before moving on; **Think about it** questions turn the outputs into an
experiment. Stop after activity 4 if you only want to learn evaluation.
The [workflow reference](#supported-workflows) and [recorded experiments](#recorded-research-experiments)
remain available below the walkthrough.

## First run

### 1. Prepare your workspace

Use a checkout of this repository, Python 3.13, and `uv`. Start from the
repository root:

```bash
cd examples
uv python install 3.13
uv sync --frozen
mkdir -p runs/lab
```

Stay in `examples/` for every command below. Arena is optional; these scripts
run directly. The lab uses CPU smoke recipes with all 2,000 SKUs. Training
needs more memory and time than the baseline; GNN and GPU solver work are
separate extensions.

**Checkpoint:** `uv sync` finishes successfully. Use the fresh `runs/lab/`
namespace for this walkthrough. Evaluation and training commands preserve
existing outputs by refusing to overwrite them; if you repeat the lab, choose
a new parent such as `runs/lab-2/` in every command, including comparison paths.

### 2. Run the baseline policy

The native `(s, S)` policy requests replenishment when stock plus inbound goods
falls to its reorder point, using primary routes. The simulator decides which
requests can actually ship under stock and capacity constraints.

```bash
uv run --frozen python src/s-s/evaluate.py \
  --evaluation configs/evaluation/smoke.yaml \
  --output runs/lab/ss
```

The smoke protocol runs two CPU episodes with seven warmup days and fourteen
measured days, covering two complete capacity cycles after warmup. You should
see a JSON scorecard printed at the end. The command also saves evidence for
later inspection and comparison.

**Checkpoint:** the command exits successfully and `runs/lab/ss/` contains
`metrics.json`, `completion.json`, and `handoff.json`. This confirms that the
policy and simulator run together; it does not establish policy quality.
Generated lab outputs remain ignored by Git.

## Read the Results

### 3. Read a scorecard before changing anything

Inspect the baseline's metrics and completion checks:

```bash
uv run --frozen python -m json.tool runs/lab/ss/metrics.json
uv run --frozen python -m json.tool runs/lab/ss/completion.json
```

`metrics.json` is the compact scorecard; `completion.json` records completion
checks. `provenance.json` records inputs and software identity. `handoff.json`
points to native results below the output directory, including `summary.json`
for aggregate statistics and `episodes.parquet` for individual episodes.

| Field in `metrics.json` | Plain-language interpretation | Direction |
| --- | --- | --- |
| `mean_total_cost` | Average cost per episode over the measured days: holding, ordering, shipping, and lost-sale penalties. Costs use synthetic currency units (CU). | Lower |
| `mean_fill_rate_percentage` | Percentage of demanded units that stores supplied, averaged across episodes. | Higher |
| `mean_service_level_percentage` | Percentage of store/product/day combinations without any unfilled demand, averaged across episodes. Zero-demand combinations count as fully served. | Higher |
| `total_cost_std` | Standard deviation of episode total cost: how much outcomes vary across simulated futures. | Lower variability |
| `cvar_95_total_cost` | Average cost in the most expensive 5% of simulated outcomes, with fractional weighting at the boundary. This measures costly tail outcomes. | Lower |

Fill rate and service level answer different questions. If a store supplies
9 of 10 units demanded for one product on one day, that event has 90% fill but
still has a stockout. Good service can also cost more, so inspect cost and
service together rather than selecting a policy from one percentage alone.

The smoke run's two episodes check execution, not the reliability of an average
or tail-risk estimate. For comparisons, use the same scenario, objective,
evaluation protocol, and execution grouping, with separate development and
confirmation seeds. A 14-day measured cost is not comparable to a 365-day cost.
See [evaluation and reproducibility](../docs/lab/evaluation.md) for the full
contract and the [comparison commands](#optional-diagnostics) below for tools.

**Checkpoint:** identify the baseline's mean total cost, fill rate, and service
level. `completion.json` should report `exit_status: 0`. Record these values in
your own notes; there is no target score to match across software versions.

**Think about it:** why can fill rate be high while service level is lower?
Which cost terms might rise if you try to prevent every shortage? Why are two
episodes insufficient to make a reliable claim about rare expensive outcomes?

### 4. Verify an exact baseline replay

Run the same policy and protocol again, writing to a different directory:

```bash
uv run --frozen python src/s-s/evaluate.py \
  --evaluation configs/evaluation/smoke.yaml \
  --output runs/lab/ss-replay
uv run --frozen python -m common.verify runs/lab/ss runs/lab/ss-replay \
  --identical --output runs/lab/ss-replay-check.json
```

**Checkpoint:** verification exits successfully and writes a report. It checks
saved counters against trajectories and requires the replay's saved trajectory
tensors to match. This is stronger than observing equal rounded scorecards.
Keep the same device, number of environments, software, and protocol; seed
labels alone do not guarantee matching random streams after those settings change.

You can stop here with a working evaluation/replay workflow. Continue to build
and evaluate learned policies; the baseline results remain your reference.

## Train and reload a policy

### 5. Generate demonstrations for imitation learning

The teacher is the native `(s, S)` policy from the first run. Collect a small
training/validation dataset with the supplied smoke configuration:

```bash
uv run --frozen python src/imitation/train.py \
  --config configs/training/imitation_smoke.yaml --prepare-data \
  --output runs/lab/teacher
```

**Checkpoint:** `runs/lab/teacher/dataset.json` and the training/validation
shards exist. This step collects demonstrations; it has not trained a model.
Keep this dataset for the one-change exercise so that only training budget varies.

### 6. Train, reload, and compare an imitation policy

Fit a multilayer perceptron (MLP) to the teacher's requested shipments, then
load its saved checkpoint in a separate evaluation process:

```bash
uv run --frozen python src/imitation/train.py \
  --config configs/training/imitation_smoke.yaml --dataset runs/lab/teacher \
  --output runs/lab/imitation
uv run --frozen python src/imitation/evaluate.py \
  --checkpoint runs/lab/imitation/policy.pt \
  --evaluation configs/evaluation/smoke.yaml --output runs/lab/imitation-eval
uv run --frozen python -m common.verify runs/lab/ss runs/lab/imitation-eval \
  --output runs/lab/imitation-check.json
uv run --frozen python -m common.comparison runs/lab/ss runs/lab/imitation-eval \
  --output runs/lab/imitation-comparison
```

**Checkpoint:** training writes `policy.pt` and `completed.json`; evaluation
writes a scorecard. Verification must succeed before interpreting
`runs/lab/imitation-comparison/comparison.json`. Here, verification checks
matching demand and lead-time streams, while allowing the policies' actions to
differ; do not pass `--identical` for different policies.

In the comparison report, `paired_cost_difference_mean` is candidate minus
reference cost: negative favors the candidate. `fill_delta_pp` and
`service_delta_pp` are changes in percentage points, so positive means better
service. The approximate confidence interval from two smoke episodes is a
mechanics demonstration, not enough evidence to select a policy.

**Think about it:** does a model trained to imitate a policy necessarily beat
that policy? If prediction loss improves, must native inventory cost improve?
Use the evaluation scorecard, rather than training loss alone, to answer.

### 7. Refine the learned policy with PPO

Proximal Policy Optimization (PPO) starts from the imitation checkpoint and
updates the policy using simulator rewards. Reward is negative cost. The smoke
recipe makes only a small number of updates; it is not a search for a good policy.

```bash
uv run --frozen python src/ppo/train.py \
  --config configs/training/ppo_smoke.yaml \
  --checkpoint runs/lab/imitation/policy.pt --output runs/lab/ppo
uv run --frozen python src/ppo/evaluate.py \
  --checkpoint runs/lab/ppo/policy.pt \
  --evaluation configs/evaluation/smoke.yaml --output runs/lab/ppo-eval
uv run --frozen python -m common.verify runs/lab/imitation-eval runs/lab/ppo-eval \
  --output runs/lab/ppo-check.json
uv run --frozen python -m common.comparison runs/lab/imitation-eval runs/lab/ppo-eval \
  --output runs/lab/ppo-comparison
```

**Checkpoint:** `runs/lab/ppo/policy.pt` reloads successfully, and verification
and comparison complete. In this comparison the reference is imitation, not
the original baseline. Record whether cost, fill rate, and service level moved
in the same direction. An unchanged or worse score is a valid observation.

**Think about it:** can lower cost come from accepting more lost sales? What
would you inspect before calling that change an improvement?

Training smoke configurations use short eight-day rollouts and two optimizer
updates/epochs as appropriate. They retain all 2,000 SKUs; they are larger than
small unit-test fixtures.

### Budgets for longer runs

Non-smoke recipes use 91-day episodes, two CPU environments, eight training/two
validation episodes and 20 imitation epochs. PPO uses 28-step rollouts and 20
updates after two critic warmups. Both use 8,000-SKU minibatches. Pair non-smoke
PPO with a matching imitation checkpoint; their episode horizons must match.
One-epoch CPU validation peaked at about 6.3 GiB. Allow more time for GNN training
and reassess memory when increasing datasets. Use the annual `development.yaml`
and `confirmation.yaml` protocols for policy comparisons.

## Make one change

### 8. Test whether more imitation training changes the outcome

Predict the result before running: will four imitation epochs instead of two
produce lower native cost, better service, both, or neither?

Copy the configuration into your lab outputs:

```bash
cp configs/training/imitation_smoke.yaml runs/lab/imitation-four-epochs.yaml
```

In that copy, change only `imitation.epochs` from `2` to `4`. Keep the scenario,
seed, model, runtime, and dataset unchanged. Reuse the dataset from activity 5,
then evaluate with the same smoke protocol:

```bash
uv run --frozen python src/imitation/train.py \
  --config runs/lab/imitation-four-epochs.yaml --dataset runs/lab/teacher \
  --output runs/lab/imitation-four-epochs
uv run --frozen python src/imitation/evaluate.py \
  --checkpoint runs/lab/imitation-four-epochs/policy.pt \
  --evaluation configs/evaluation/smoke.yaml \
  --output runs/lab/imitation-four-epochs-eval
uv run --frozen python -m common.verify \
  runs/lab/imitation-eval runs/lab/imitation-four-epochs-eval \
  --output runs/lab/four-epochs-check.json
uv run --frozen python -m common.comparison \
  runs/lab/imitation-eval runs/lab/imitation-four-epochs-eval \
  --output runs/lab/four-epochs-comparison
```

**Checkpoint:** the new training run's `completed.json` records four epochs.
Both policies evaluate against the same random streams. Compare the new report
with your prediction, and retain an unchanged or worse result honestly. The
trainer selects a checkpoint during training, so more epochs can still select
the same policy. Reusing the smoke evaluation for this exercise makes it
exploratory; these outcomes are not held-out confirmation evidence.

## Wrap up

### 9. Turn an observation into a research question

Write a short lab note with the configuration you changed, the reference and
candidate paths, cost and service differences, and whether the result matched
your prediction. Separate what you observed from what you have not established.

For a larger experiment, state a hypothesis and compute budget, choose an
appropriate development protocol, and evaluate both reference and candidate
under it. Use development seeds for tuning and reserve confirmation seeds until
selection is complete. Keep scenario, objective, runtime, measurement window,
and rollout grouping matched. See [evaluation](../docs/lab/evaluation.md) before
scaling up; the smoke lab makes no policy-quality or speedup claim.

Choose a next direction from the [workflow reference](#supported-workflows):
try graph features with GNN imitation/PPO, explore the separately provisioned
cuOpt solver, or study the [recorded research experiments](#recorded-research-experiments).
For an agent-led experiment, follow [Arena's experiment guide](../docs/arena/experiments.md).

## Supported workflows

This is the maintained list of example entry points. The packaged scenario
catalog contains only `constrained_economic_sku_classes`. Custom workspace
bundles and generated economic variants are separate research inputs.

| Approach | What you learn |
| --- | --- |
| [(s,S)](src/s-s/README.md) | Run a forecast- and cost-based reorder rule as a baseline, without training. It uses primary routes only. |
| [MLP imitation](src/imitation/README.md) | Train a multilayer perceptron (a feed-forward neural network) to copy the baseline's requested shipments, then save and reload it. |
| [MLP PPO](src/ppo/README.md) | Start from imitation weights and use Proximal Policy Optimization, a reinforcement-learning method, to update decisions from simulated rewards. Rewards are negative cost. |
| [GNN imitation/PPO](src/gnn/README.md) | Use a graph neural network to combine information along shipment routes, with the same imitation and PPO training paths. |
| [cuOpt LP](src/cuopt-lp/README.md) | Formulate replenishment as a deterministic linear program that coordinates products under shared constraints. It uses a separate GPU solver; simulation still measures outcomes under uncertainty. |

| Workflow | Entry points under `src/` | Configs under `configs/` | Outputs |
| --- | --- | --- | --- |
| [(s,S)](src/s-s/README.md) | `s-s/evaluate.py` | `policies/baseline_ss.yaml`, `evaluation/smoke.yaml` | Native evaluation and comparison evidence |
| [MLP imitation](src/imitation/README.md) | `imitation/train.py`, `imitation/evaluate.py` | `training/imitation{,_smoke}.yaml` | Teacher shards, `policy.pt`, evaluation |
| [MLP PPO](src/ppo/README.md) | `ppo/train.py`, `ppo/evaluate.py` | `training/ppo{,_smoke}.yaml` | Updated `policy.pt`, training curve, evaluation |
| [GNN imitation/PPO](src/gnn/README.md) | Shared imitation and PPO entry points | `training/gnn_imitation{,_smoke}.yaml`, `training/gnn_ppo{,_smoke}.yaml` | Teacher shards, `policy.pt`, evaluation |
| [cuOpt LP](src/cuopt-lp/README.md) | `cuopt-lp/evaluate.py` | `policies/cuopt_lp.yaml`; alternative `cuopt_lp_barrier.yaml` | Portable JSON bundle, evaluation, solver diagnostics |

Imitation and PPO evaluation commands share one implementation and accept both
MLP and GNN bundles. Their existing command paths and flags remain supported.

All evaluation commands accept an explicit protocol. `smoke.yaml` checks
execution; `development.yaml`, `confirmation.yaml`, and
`constrained_economic_sku_classes.yaml` provide longer research evaluations.
The learning workflows require a teacher dataset before imitation and an
imitation checkpoint before PPO. cuOpt requires the optional numerical extra
and a separately provisioned GPU solver interpreter; see its workflow guide.

The simulator enforces shared capacity for every policy. Per-SKU learning models
currently omit shared-pool state and calendar phase from their features; running
on this bundle does not make them capacity-aware or demonstrate optimal allocation.
Solver dependencies are optional and are unnecessary for the first run.

## Library integrations

The examples reuse training and optimization libraries for their core algorithms:

| Capability | Library API | Example-owned code |
| --- | --- | --- |
| PPO rollouts | TorchRL `Collector`, `TensorDictModule`, `ProbabilisticActor` | Native per-SKU environment view and gated action decoder |
| PPO updates | TorchRL `ClipPPOLoss` and `generalized_advantage_estimate` | Joint per-SKU action distribution, gate entropy, distributed advantage RMS and imitation anchor |
| Graph aggregation | PyG `MessagePassing(aggr="mean")` | Directed inventory graph features and policy architecture |
| LP optimization | cuOpt `DataModel` and `solver.Solve` | Inventory LP formulation and solution acceptance checks |
| Imitation | PyTorch losses, AdamW and distributed training | Native teacher requests and trajectory-level dataset splits |

TorchRL and PyG are installed by `uv sync --frozen`. Both MLP and GNN PPO use
the same TorchRL training path. The optional `cuopt` extra supplies SciPy for
sparse model construction and CPU reference checks; the cuOpt GPU solver is
installed in its separate `solver-runtime` project. See the [solver guide](src/cuopt-lp/README.md) for
installation commands.

## Optional diagnostics

Workflow READMEs list the retained correctness, calibration, profiling, replay,
and numerical tools. They consume current bundles and evaluation artifacts;
they are not additional policy workflows. From `examples/`, compare or verify
two lab evaluations that used the same protocol, environment grouping, and streams:

```bash
uv run --frozen python -m common.verify runs/lab/ss runs/lab/ppo-eval --output runs/lab/verify.json
uv run --frozen python -m common.comparison runs/lab/ss runs/lab/ppo-eval --output runs/lab/comparison
```

CPU CI runs the packaged scenario and both MLP/GNN smoke chains. GPU solver and
performance diagnostics remain explicit manual runs. Smoke results make no
policy-quality or speedup claim.

## Custom scenarios

Evaluation entry points default to the packaged scenario. Training configurations
name it explicitly. For a custom scenario, create a catalog directory with a
`catalog.yaml` containing `schema_version: 1` and a `scenarios` mapping from an ID
to its bundle's relative directory. Pass `--catalog /path/to/catalog` and
`--scenario my-scenario` to evaluation; for training, pass the catalog and set
`scenario: my-scenario` in the training configuration. The Python API also accepts
`ScenarioReference(path=...)` with an explicit `workspace_root`; see
[scenario authoring](../docs/lab/scenarios.md). Runtime, policy, training and
evaluation inputs remain separate from simulator truth.

To explore alternate cost structures, follow the optional
[economic variant generator](../docs/lab/constrained-retail-benchmark.md).
It derives standalone bundles from the packaged scenario and preserves its
physical constraints.

## Recorded research experiments

These four experiments preserve the historical Arena lineage and metrics while providing runnable selected policies. They complement the workflows above; their historical measurements do not describe the existing MLP/GNN or deterministic LP examples.

| Experiment | What it explores | Plan | Runnable scope |
| --- | --- | --- | --- |
| [Native baseline (s,S)](src/baseline-ss-policy/README.md) | Starting performance of the native reorder rule. | [Plan](plans/baseline-ss-policy.md) | Native evaluation/reload |
| [Tuned (s,S) thresholds](src/tuned-ss-thresholds/README.md) | Adjusting reorder levels while retaining primary routing. | [Plan](plans/tuned-ss-thresholds.md) | Frozen thresholds, bounded candidate search, evaluation/reload |
| [cuOpt multi-echelon optimization](src/cuopt-multiechelon-optimization/README.md) | Coordinating stock and route decisions across supply-chain stages with an optimization model. | [Plan](plans/cuopt-multiechelon-optimization.md) | Selected a1-15 formulation, evaluation/reload; optional GPU solver |
| [PPO cohort/refill refinement](src/ppo-graph-cuopt-refinement/README.md) | Learning shipment controls for product groups, followed by a fixed refill allocator. This selected policy uses an MLP, despite the historical graph/cuOpt name. | [Plan](plans/ppo-graph-cuopt-refinement.md) | Selected cohort/refill actor, PPO continuation, evaluation/reload |

The historical cuOpt entry reports validation-only early closure. The PPO result missed its 5% improvement target. Reports distinguish recorded lifecycle status from research success criteria and identify unmatched comparisons.

To view the four entries, use an already configured Arena installation, change into `examples/`, and run `inventory-arena start` (or `inventory-arena run` in the foreground). Open the Dashboard URL reported by `inventory-arena status`. The checked-in `.arena/experiments/` records include curated final conversations with portable paths. Private run logs are omitted, so these historical messages do not link to run details. New local runtime state is ignored. Do not initialize another project over this populated directory.

Each selected policy is ready to evaluate in `runs/<slug>/policy-bundle/`, with regular files and all inference assets. Its latest official evaluation receipts and settings are retained under `policy-bundle/eval/<request-id>/`. Receipts preserve their original hashes and artifact references; bulky native result tables and archived evaluator copies are omitted. The Dashboard metrics come from these receipts. Reports under `src/` retain the original historical measurements, which can differ from the later evaluations. To run a new official evaluation, move the experiment to Evaluate in the Dashboard; shared settings live in `evaluation/run.sh`. The move clears the experiment's recorded metrics. A valid result goes to the judge, and the experiment returns to the leaderboard only when it finishes in Success again; a failed evaluation returns it to a developer agent.

Selected policy assets and compact historical evidence are under each experiment's `assets/`. Large trial archives are omitted. No external archive is needed for the documented bounded commands. Full campaigns are optional and may produce different results under the current runtime; use new output paths. Re-evaluating a recorded experiment replaces its historical leaderboard metrics, so leave experiments whose metrics you want to keep where they are.
