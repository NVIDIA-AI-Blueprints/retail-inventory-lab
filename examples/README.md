# Inventory Lab examples

These research workflows use the sole packaged scenario,
`constrained_economic_sku_classes`:
10 nodes, 2,000 SKUs, 24,000 replenishment actions, six shared dispatch pools,
a seven-day capacity calendar, and three SKU economic classes. The complete
bundle ships inside Inventory Lab; onboarding requires no generation or overlay.
See the [scenario assumptions](../inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes/README.md).

## First run

From the repository root:

```bash
cd examples
uv sync --frozen
uv run --frozen python src/s-s/evaluate.py --evaluation configs/evaluation/smoke.yaml --output runs/ss-smoke
```

The smoke protocol runs two CPU episodes with seven warmup days and fourteen
measured days, covering two complete capacity cycles after warmup. It checks
execution and artifact generation; it does not establish policy quality.
`runs/` is generated locally and ignored by Git.

## Train and reload a policy

Run these commands from `examples/`, after installation:

```bash
uv run --frozen python src/imitation/train.py --config configs/training/imitation_smoke.yaml --prepare-data --output runs/teacher-smoke
uv run --frozen python src/imitation/train.py --config configs/training/imitation_smoke.yaml --dataset runs/teacher-smoke --output runs/imitation-smoke
uv run --frozen python src/imitation/evaluate.py --checkpoint runs/imitation-smoke/policy.pt --evaluation configs/evaluation/smoke.yaml --output runs/imitation-eval
uv run --frozen python src/ppo/train.py --config configs/training/ppo_smoke.yaml --checkpoint runs/imitation-smoke/policy.pt --output runs/ppo-smoke
uv run --frozen python src/ppo/evaluate.py --checkpoint runs/ppo-smoke/policy.pt --evaluation configs/evaluation/smoke.yaml --output runs/ppo-eval
```

Training smoke configurations use short eight-day rollouts and two optimizer
updates/epochs as appropriate. They retain all 2,000 SKUs; they are larger than
small unit-test fixtures.

Non-smoke recipes use 91-day episodes, two CPU environments, eight training/two
validation episodes and 20 imitation epochs. PPO uses 28-step rollouts and 20
updates after two critic warmups. Both use 8,000-SKU minibatches. Pair non-smoke
PPO with a matching imitation checkpoint; their episode horizons must match.
One-epoch CPU validation peaked at about 6.3 GiB. Allow more time for GNN training
and reassess memory when increasing datasets. Use the annual `development.yaml`
and `confirmation.yaml` protocols for policy comparisons.

## Workflows

| Workflow | Purpose |
| --- | --- |
| [(s,S)](src/s-s/README.md) | Native heuristic and evaluation artifacts |
| [Imitation](src/imitation/README.md) | Learn from native heuristic requests |
| [PPO](src/ppo/README.md) | Improve an explicitly supplied imitation checkpoint |
| [GNN](src/gnn/README.md) | Alternative per-SKU graph policy |
| [cuOpt LP](src/cuopt-lp/README.md) | Optional deterministic optimization policy |
| [cuOpt stochastic LP](src/cuopt-stochastic-lp/README.md) | Optional sampled optimization policy |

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
| LP optimization | cuOpt `DataModel` and `solver.Solve` | Inventory LP formulation, scenario sampling and solution acceptance checks |
| Imitation | PyTorch losses, Adam and distributed training | Native teacher requests and trajectory-level dataset splits |

TorchRL and PyG are installed by `uv sync --frozen`. Both MLP and GNN PPO use
the same TorchRL training path. The optional `cuopt` extra supplies SciPy for
sparse model construction and CPU reference checks; the cuOpt GPU solver is
installed in its separate `solver-runtime` project. See the solver READMEs for
installation commands.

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
