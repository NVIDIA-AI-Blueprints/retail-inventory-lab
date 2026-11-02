# Inventory Lab policy examples

These examples use Inventory Lab's multi-echelon simulator to compare inventory
policies under uncertain demand and shipment delays. Start with a native
`(s, S)` reference, learn from its requested actions, then improve policies
through PPO, graph models, or cuOpt optimization. The simulator owns physical
shipments, costs, and service metrics; the examples own policy choices, training,
evaluation protocols, and result bundles.

Three checked-in [scenario bundles](configs/scenarios/) are available:

| Scenario | Supply chain | Use |
| --- | --- | --- |
| `baseline` | 1 supplier → 2 warehouses → 2 stores, with a warehouse transfer; 10 SKUs | Fast CPU checks |
| `retail_18n_100sku_v1` | 4 suppliers → 2 DCs → 4 warehouses → 8 stores; 100 SKUs | Four-echelon policy experiments |
| `retail_10n_2000sku_v1` | 4 suppliers → 2 DCs → 4 stores; 2,000 SKUs | Main experiment campaign |

The main campaign models the following network. Each supplier serves both DCs
for its assigned SKUs; each DC can serve all four stores. Solid arrows show
primary sourcing and dashed arrows show alternate sourcing. Demand occurs at
stores, and shipments incur uncertain lead times and route-specific costs.

```mermaid
flowchart LR
    subgraph Suppliers
        S0["Supplier 0<br/>SKUs 1–1,000"]
        S1["Supplier 1<br/>SKUs 1–1,000"]
        S2["Supplier 2<br/>SKUs 1,001–2,000"]
        S3["Supplier 3<br/>SKUs 1,001–2,000"]
    end
    subgraph Distribution
        D0["DC 0<br/>Region A"]
        D1["DC 1<br/>Region B"]
    end
    subgraph Stores
        R0["Store 0<br/>Region A"]
        R1["Store 1<br/>Region A"]
        R2["Store 2<br/>Region B"]
        R3["Store 3<br/>Region B"]
    end
    S0 --> D0
    S0 --> D1
    S1 -.-> D0
    S1 -.-> D1
    S2 --> D0
    S2 --> D1
    S3 -.-> D0
    S3 -.-> D1
    D0 --> R0
    D0 --> R1
    D0 -.-> R2
    D0 -.-> R3
    D1 -.-> R0
    D1 -.-> R1
    D1 --> R2
    D1 --> R3
```

## Experiments and expected results

Each experiment has a [plan](plans/), a report under `src/`, and a record in
the [Arena registry](.arena/experiments/). A successful run writes a policy or
evaluation bundle under `runs/` with native cost, fill-rate, and service
metrics. The table shows the intended outcome and the archived result for the
10-node, 2,000-SKU scenario. Cost is in synthetic currency units (CU); the
figures come from different confirmation protocols, so use each report's paired
comparison before drawing conclusions between policies.

| Experiment | Expected outcome | Archived mean cost; fill; service |
| --- | --- | --- |
| [Untuned `(s, S)`](src/s-s/README.md) | Reproducible, untrained reference for comparisons. | 21.11M CU; 94.83%; 95.77% |
| [Imitation learning](src/imitation/README.md) | Reloadable policy that tracks the native reference within fidelity gates. | 21.15M CU; 94.80%; 95.32% |
| [PPO training](src/ppo/README.md) | Refine an imitation parent and reduce cost while meeting service gates. | 16.03M CU; 98.95%; 98.70% |
| [cuOpt rolling-horizon LP](src/cuopt-lp/README.md) | Optimize daily sourcing and replenishment against the native simulator. | 16.07M CU; 99.74%; 99.67% |
| [cuGraph GNN](src/gnn/README.md) | Learn route-aware decisions that improve on the untuned reference. | 18.09M CU; 97.24%; 97.47% |
| [GNN-PPO refinement](src/gnn-ppo-challenger/README.md) | Distill and refine a PPO teacher, then beat its matched cost. | 15.51M CU; 99.55%; 99.29% |
| [Tuned `(s, S)`](src/s-s-service-97/README.md) | Meet at least 97% service with lower cost than the untuned reference. | 16.12M CU; 99.76%; 99.68% |
| [Hybrid retailer rules and upstream PPO](src/hybrid-retailer-ss-upstream-ppo/README.md) | Keep retailer rules fixed and improve upstream ordering over the tuned parent. | 15.68M CU; 99.81%; 99.77% |

The [imitation](plans/baseline-imitation.md) and [PPO](plans/baseline-ppo.md)
plans provide reusable training workflows. Reports give seeds, episode counts,
uncertainty, qualification gates, and bundle paths. The archived results show
what was measured for these configurations, not a guarantee for a new run.

## Setup and CPU smoke

From the repository root, enter `examples/`. Use Python 3.13 and the locked
environment, which installs the Inventory Lab package from this checkout:

```bash
cd examples
uv sync --frozen
uv run --frozen python src/s-s/evaluate.py --evaluation configs/evaluation/baseline_smoke.yaml --output runs/baseline-smoke
uv run --frozen python src/imitation/train.py --config configs/training/baseline_imitation_smoke.yaml --prepare-data --output runs/teacher-data
uv run --frozen python src/imitation/train.py --config configs/training/baseline_imitation_smoke.yaml --dataset runs/teacher-data --seed 42 --output runs/imitation
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/imitation/policy.pt --evaluation configs/evaluation/baseline_smoke.yaml --output runs/imitation-evaluation
uv run --frozen python src/ppo/train.py --config configs/training/baseline_ppo_smoke.yaml --checkpoint runs/imitation/policy.pt --seed 42 --output runs/ppo
uv run --frozen python src/ppo/evaluate.py --checkpoint runs/ppo/policy.pt --evaluation configs/evaluation/baseline_smoke.yaml --output runs/ppo-evaluation
```

Run commands from `examples/` and choose unused output directories.
These commands work from source and checked-in configs alone. This directory includes
a curated `runs/` snapshot of deployment bundles and archival evidence; new generated
outputs remain ignored. See [the archive guide](runs/README.md) for results,
bundle locations, and limitations. These artifacts are not required to run from
scratch. Expect `policy.pt` from each training stage and `summary.json`,
`episodes.parquet`, and `manifest.json` from each evaluation. These smoke
commands use the small `baseline` scenario and eight simulated days per episode;
their metrics will not match the retail campaign table. A smoke policy is only an
execution check, not a fidelity-qualified parent for serious PPO.

## Full baseline reproduction

Keep `uv.lock` unchanged. The archived measurements used Inventory Lab revision
`7a3370d0421c7ce1c718e4d61f98e82fd3758d7e`; this integrated project installs
the current checkout, so exact historical reproduction requires that revision.
The measured run used eight training ranks and CPU evaluation
with two environments and world size one. Full training uses 425-day episodes;
evaluation uses 60 warmup plus 365 measured days. These settings reproduce the
baseline experiment rather than prescribing a budget for every scenario.
General evaluation also supports other device/environment settings, but changing
grouping changes the random streams.

```bash
uv run --frozen python src/s-s/evaluate.py --evaluation configs/evaluation/baseline_validation.yaml --output runs/reference-development --device cpu --num-envs 2
uv run --frozen torchrun --standalone --nproc-per-node=8 src/imitation/train.py --config configs/training/baseline_imitation.yaml --device cuda --world-size 8 --prepare-data --output runs/teacher-full
uv run --frozen torchrun --standalone --nproc-per-node=8 src/imitation/train.py --config configs/training/baseline_imitation.yaml --device cuda --world-size 8 --seed 42 --dataset runs/teacher-full --output runs/imitation42
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/imitation42/policy.pt --evaluation configs/evaluation/baseline_validation.yaml --output runs/imitation42-development
uv run --frozen python -m common.comparison runs/reference-development runs/imitation42-development
```

Repeat imitation training/evaluation with seed 43 and the same dataset. The
baseline fidelity criteria require cost within 1% of the native reference,
fill/service loss at most 0.5 percentage
points, and startup/subgroup review before freezing the parents. Evaluate frozen
imitation bundles on the final protocol for later parent comparisons:

```bash
uv run --frozen python src/s-s/evaluate.py --evaluation configs/evaluation/baseline_confirmation.yaml --output runs/reference-final --device cpu --num-envs 2
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/imitation42/policy.pt --evaluation configs/evaluation/baseline_confirmation.yaml --output runs/imitation42-final
```

Repeat the parent evaluation for seed 43 using its own checkpoint and output path.

```bash
uv run --frozen torchrun --standalone --nproc-per-node=8 src/ppo/train.py --config configs/training/baseline_ppo.yaml --checkpoint runs/imitation42/policy.pt --device cuda --world-size 8 --seed 42 --output runs/ppo42
uv run --frozen python src/ppo/select.py --training runs/ppo42 --reference runs/reference-development --evaluation configs/evaluation/baseline_validation.yaml --output runs/ppo42-selection
uv run --frozen python src/ppo/evaluate.py --checkpoint runs/ppo42-selection/policy.pt --evaluation configs/evaluation/baseline_confirmation.yaml --output runs/ppo42-final --device cpu --num-envs 2
uv run --frozen python -m common.comparison runs/reference-final runs/ppo42-final --output runs/ppo42-final/vs-baseline
```

Repeat PPO with seed 43's corresponding parent. Compare each final PPO evaluation
against its exact imitation parent as well as the native reference, using distinct
comparison output directories. Selection evaluates all 20 scheduled checkpoints,
checks aggregate and late-window service, and freezes the lowest-cost qualified
bundle before final evaluation. Never tune or select on final results.

## Shared contracts and measured results

The installed `common` package contains one learned-policy
implementation, evaluator, verifier, and comparison utility. The per-SKU
transition adapter lives with PPO. Experiment-specific configuration, objectives, and training live beside
the entry points in `src/imitation/` and `src/ppo/`. Runtime and
PPO settings compose native Inventory Lab models; teacher collection, distributed
reductions, evaluation aggregates, and manifest construction use native APIs.
There are no archive imports or execution-environment dependencies in policy code.
Physical transitions, feasible accepted shipments, and KPIs belong to Inventory
Lab. Requested actions are retained separately from accepted shipments. Bundles
contain graph/action identity, architecture, frozen preprocessing, weights, and
provenance; training-state snapshots are separate and no resume CLI is promised.

Current scenario result tables are maintained in the strategy READMEs:

- [(s,S) reference](src/s-s/README.md#results-by-scenario).
- [Imitation learning](src/imitation/README.md#results-by-scenario).
- [PPO training](src/ppo/README.md#results-by-scenario).

The learned-policy tables use the corrected full rerun. Older detailed tables are
labeled historical. Current evaluations use Inventory Lab's sample SD and native
CVaR; those definitions differ from the original custom summaries. See the
[full verification report](runs/refactor-full-verification-82756d3/README.md) for
the teacher-batch fix and matched-runtime old/new controls. For exact replay,
preserve independently seeded teacher batches, rank partitioning, device class,
and runtime in addition to episode labels.

The detailed reports contain seeds, commands, cost components, uncertainty,
subgroup exceptions, and validation evidence. The curated snapshot includes
machine-readable [native reference](runs/baseline-s-s/20261016-retail2000-restart/results.csv),
[imitation](runs/baseline-imitation/20261016-retail2000-restart/results.csv), and
[PPO](runs/baseline-ppo/20261017-techblog-reproduction/results.csv) results.
The commands above generate new artifacts with explicit paths. Native seed labels
alone do not guarantee pairing: the verifier compares actual demand and lead-time
tensors and runtime grouping. Smoke results do not establish policy quality.
Observed results apply to this scenario/protocol; they do not prove convergence,
optimality, broader generalization, or superiority to optimized (s,S).

## Code checks

Run the formatter and lint checks from `examples/`:

```bash
uv run --frozen ruff format --check src
uv run --frozen ruff check src
```

Use `uv run ruff format src` to format edits. Keep numerical operations explicit,
use descriptive names for evidence and tensor dimensions, and raise informative
exceptions for invalid runtime inputs. The experiment READMEs contain local
smoke commands.
