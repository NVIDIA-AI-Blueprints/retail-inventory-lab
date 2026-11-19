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
`runs/.gitkeep` preserves the output directory; generated runs remain ignored by Git.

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

## Supported workflows

This is the maintained list of example entry points. The packaged scenario
catalog contains only `constrained_economic_sku_classes`. Custom workspace
bundles and generated economic variants are separate research inputs.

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
two evaluations that used the same protocol, environment grouping, and streams:

```bash
uv run --frozen python -m common.verify runs/ss-smoke runs/ppo-eval --output runs/verify.json
uv run --frozen python -m common.comparison runs/ss-smoke runs/ppo-eval --output runs/comparison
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

Arena's shared evaluation files are in `evaluation/`: `run.sh`,
`evaluate_inventory_lab.py`, `evaluation_contract.py`, and `protocol.yaml`.
Settings are constants in `run.sh`: scenario
`constrained_economic_sku_classes`, a 545-day horizon, CUDA, 32 environments,
and policy seed 42. The protocol copies the 1,000 reserved seeds from
`configs/evaluation/research_confirmation.yaml`, with 180 warmup days and
365 measurement days. All experiments use those same settings; standalone
workflow commands above retain their own protocols.

Developers must run their own native development evaluation: smoke checks and
a matched parent or heuristic-baseline comparison at an appropriate budget.
Use separate development seeds and label bounded checks. After the developer
hands off a frozen bundle and report, the judge dispatches official evaluation
as managed code outside the developer job. Only its official receipt supplies
final Arena metrics.

To dispatch that stage, use `dispatch_experiment` with `subagent="evaluator"`,
the experiment ID, and `inputs: {"policy_bundle": "<project-relative-bundle>"}`;
omit `prompt` and `thread_id`. Add `catalog` only for a custom catalog.
Scenario, protocol, and runtime settings
are shared project inputs rather than per-experiment arguments. Upgrade and
restart an older running Arena before using this dispatch contract. Adding the
evaluation folder does not rerun or replace the historical results below.

These four experiments preserve the historical Arena lineage and metrics while providing runnable selected policies. They complement the workflows above; their historical measurements do not describe the existing MLP/GNN or deterministic LP examples.

| Experiment | Plan | Runnable scope |
|---|---|---|
| [Native baseline (s,S)](src/baseline-ss-policy/README.md) | [Plan](plans/baseline-ss-policy.md) | Native evaluation/reload |
| [Tuned (s,S) thresholds](src/tuned-ss-thresholds/README.md) | [Plan](plans/tuned-ss-thresholds.md) | Frozen thresholds, bounded candidate search, evaluation/reload |
| [cuOpt multi-echelon optimization](src/cuopt-multiechelon-optimization/README.md) | [Plan](plans/cuopt-multiechelon-optimization.md) | Selected a1-15 formulation, evaluation/reload; optional GPU solver |
| [PPO cohort/refill refinement](src/ppo-graph-cuopt-refinement/README.md) | [Plan](plans/ppo-graph-cuopt-refinement.md) | Selected cohort/refill actor, PPO continuation, evaluation/reload |

The historical cuOpt entry reports validation-only early closure. The PPO result missed its 5% improvement target. Reports distinguish recorded lifecycle status from research success criteria and identify unmatched comparisons.

To view the four entries, use an already configured Arena installation, change into `examples/`, and run `inventory-arena start` (or `inventory-arena run` in the foreground). Open the Dashboard URL reported by `inventory-arena status`. The checked-in `.arena/experiments/` records use relative plan/report paths and contain no worker conversations or judge history. New local runtime state is ignored. Do not initialize another project over this populated directory.

Selected policy assets and compact historical evidence are under each experiment's `assets/`. Large trial archives are omitted. No external archive is needed for the documented bounded commands. Full campaigns are optional and may produce different results under the current runtime; use new output paths and preserve historical leaderboard metrics.
