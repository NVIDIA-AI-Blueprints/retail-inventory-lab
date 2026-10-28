# Imitation learning

> Active Arena assignment (2026-10-16): [ordered 10-node/2,000-SKU rerun](retail2000-example-rerun.md).
> Its scenario, stage dependencies, minimal-change scope, and eight-GPU total
> concurrency limit override historical baseline reproduction settings below.

## Purpose

Train a standalone gated MLP to imitate Inventory Lab's native untuned `(s,S)`
policy. This example demonstrates supervised initialization, train-only feature
normalization, portable policy export, and evaluation in the simulator. Its
output can initialize the [PPO example](baseline-ppo.md).

Imitation optimizes agreement with teacher requests, not inventory cost directly.
Good supervised accuracy does not guarantee equivalent inventory performance.
Evaluate both. Measured outcomes belong in the
[strategy README](../src/imitation/README.md), with one result row per scenario
and model seed.

## Inputs and configuration

Run from the repository root after `uv sync --frozen`. Use fresh output directories.

| Input | Baseline example | Reader or consumer |
|---|---|---|
| Scenario catalog | `configs/scenarios/catalog.yaml` | Native `load_scenario_components` |
| Training configuration | `configs/training/baseline_imitation.yaml` | `ImitationConfig.read` in `src/imitation/config.py` |
| Small execution check | `configs/training/baseline_imitation_smoke.yaml` | Same training reader |
| Development evaluation | `configs/evaluation/baseline_validation.yaml` | Native `EvaluationProtocol` through `common.evaluation.read_protocol` |
| Confirmation evaluation | `configs/evaluation/baseline_confirmation.yaml` | Same evaluation reader |
| Reference policy | `configs/policies/baseline_ss.yaml` | Native `BaselineSSPolicyConfig` in the reference evaluator |

Training YAML selects `scenario`, `seed`, `horizon`, `runtime`, `model`, and
`imitation` settings. `RuntimeConfig` comes from Inventory Lab; the model and
supervised settings are local validated schemas. The training CLI overrides seed,
device, world size, and catalog location. Evaluation takes `--scenario` explicitly;
it does not infer the scenario from the training YAML.

The teacher collector constructs the native default `BaselineSSPolicy` directly;
it does not accept a teacher-policy YAML argument. The baseline reference config
matches that teacher. Changing teacher policy parameters requires extending the
collector and recording that change, not merely changing the reference YAML.

The baseline full recipe uses 425-day episodes, 64 training and 16 validation
episodes, 2,000 epochs, and model seeds 42 and 43. It was reproduced with 32 global
environments across eight GPU ranks. YAML defaults are CPU/one rank; hardware
selection is configurable. The smoke recipe uses eight-day episodes and two epochs.
Full evaluation uses 60 warmup plus 365 measured days without a physical reset.
These are baseline reproduction settings, not universal budgets for other scenarios.

## Policy and data contract

The shared [gated policy](../src/common/gated_mlp_policy/model.py) processes native
observable features separately per SKU. It uses order gates and bounded positive
quantities; deterministic deployment thresholds the gates and uses quantity means.
The baseline has 84 features per SKU, two 128-unit SiLU hidden layers, quantity
standard deviation 0.1, and bounds derived from native order-up-to levels.
Graph dimensions are scenario-dependent. The separate critic is untrained here.

Collect teacher **requested actions before feasibility processing**, not accepted
shipments or arrivals. Fit population feature statistics on training data only,
then freeze them. Deployment must not call the teacher or require the dataset.
Inventory Lab owns physical transitions, shipment feasibility, randomness, and KPIs.

Teacher training labels begin at 60001 and validation labels at 70001; the full
baseline uses 60001–60064 and 70001–70016. Each batch is a separate native rollout
with independently derived named random streams. Preserve ordered labels, batch
size, rank partitioning, device class, and runtime for exact replay. A single
multi-cycle rollout over all labels is not an equivalent replacement. Generate
one fixed dataset for both model seeds; dataset collection and training must use
matching horizon, global environment count, and world size.

## Workflow

First run the focused checks and a small CPU train/export/reload flow. These
commands simulate eight days per episode and demonstrate execution, not fidelity:

```bash
uv run --frozen python src/imitation/check.py --output runs/imitation-check
uv run --frozen python src/imitation/train.py --config configs/training/baseline_imitation_smoke.yaml --prepare-data --output runs/imitation-smoke-data
uv run --frozen python src/imitation/train.py --config configs/training/baseline_imitation_smoke.yaml --dataset runs/imitation-smoke-data --output runs/imitation-smoke
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/imitation-smoke/policy.pt --evaluation configs/evaluation/baseline_smoke.yaml --scenario baseline --output runs/imitation-smoke-evaluation
```

For the full baseline reproduction, collect data and train with the same eight-rank
layout. Check the intended distributed shape before committing to the full budget.
The loss combines eligible-route gate BCE and positive-request latent quantity
error. AdamW, normalization, minibatch size, and validation cadence are specified
in the training YAML. Select the checkpoint by supervised validation loss.

```bash
uv run --frozen python src/s-s/evaluate.py --scenario baseline --evaluation configs/evaluation/baseline_validation.yaml --output runs/reference-development
uv run --frozen torchrun --standalone --nproc-per-node=8 src/imitation/train.py --config configs/training/baseline_imitation.yaml --device cuda --world-size 8 --prepare-data --output runs/teacher-full
uv run --frozen torchrun --standalone --nproc-per-node=8 src/imitation/train.py --config configs/training/baseline_imitation.yaml --device cuda --world-size 8 --seed 42 --dataset runs/teacher-full --output runs/imitation42
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/imitation42/policy.pt --scenario baseline --evaluation configs/evaluation/baseline_validation.yaml --output runs/imitation42-development
uv run --frozen python -m common.comparison runs/reference-development runs/imitation42-development
```

Review the comparison before proceeding. The baseline fidelity criteria are mean
cost within 1% of the reference and fill/service no more than 0.5 percentage points
lower. Also inspect startup ordering, every demanded retailer/SKU, and late-window
service. These are assessment criteria, not promised outcomes; the comparison CLI
writes a report rather than enforcing a manual decision to proceed. Diagnose a
failure without tuning on confirmation episodes or adding a teacher fallback.

Repeat training and development evaluation for seed 43 using the same dataset and
separate output paths. Freeze qualified bundles and record their hashes before
confirmation. Then run, for each seed:

```bash
uv run --frozen python src/s-s/evaluate.py --scenario baseline --evaluation configs/evaluation/baseline_confirmation.yaml --output runs/reference-final
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/imitation42/policy.pt --scenario baseline --evaluation configs/evaluation/baseline_confirmation.yaml --output runs/imitation42-final
uv run --frozen python -m common.comparison runs/reference-final runs/imitation42-final
uv run --frozen python -m common.verify runs/imitation42-final --output runs/imitation42-verification.json
```

Create the final reference once and reuse it for both seeds. Confirmation labels
80001–81000 are excluded from model selection; development uses 40001–40032.

## Outputs and validation

Retain the dataset manifest and shard hashes, training metadata and curves,
`policy.pt`, completion records, and evaluation artifacts. A fresh process must
reload the bundle and evaluate it without the dataset or training process. Provide
PPO the corresponding seed's explicit qualified `policy.pt`, scenario identity,
and recorded hash. Training snapshots are diagnostic artifacts; no resume CLI is
implemented.

Use native mean cost, sample standard deviation, fill, service, and CVaR summaries.
Check actual demand and lead-time tensors for paired comparisons. Report measured
outcomes, failures, subgroup exceptions, and both seeds separately. Historical
custom SD/CVaR formulas are not interchangeable with current native summaries.
Exact tensor replay is a stronger claim than similar metrics: match runtime and
batching, and use old/new controls when diagnosing refactor differences.

## Adapting to another scenario

Copy the training config, select a catalog scenario, and explicitly choose episode
days, dataset size, model settings, and training budget. Generate a new dataset and
model for that scenario; an existing bundle is tied to its graph and scenario.
Keep train, validation, development, and confirmation streams separate. Check that
episode counts and SKU minibatches divide the chosen environment/rank layout.
Review whether the teacher and action bounds are suitable for the new problem.

Choose matching evaluation protocols and a native reference, and pass the same
scenario/catalog to every evaluator. Declare performance criteria before observing
confirmation results. Start with a small execution check, then run the intended
budget. Add measured scenario/seed rows, configs, protocol, runtime, and evidence
to the README; do not infer new-scenario quality from the baseline results.
