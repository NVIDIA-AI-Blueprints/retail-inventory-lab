# Inventory Lab policy examples

Learn a three-stage workflow using Inventory Lab's native simulator, scenario
readers, and economic/service metrics:

1. [Native untuned (s,S)](src/s-s/README.md): establish the reference and retain paired evaluation streams.
2. [Imitation learning](src/imitation/README.md): train and export a standalone gated policy from native requested actions.
3. [PPO training](src/ppo/README.md): load that explicit imitation parent, optimize through native interaction, and select on development episodes.

Reusable example plans: [imitation learning](plans/baseline-imitation.md) and
[PPO training](plans/baseline-ppo.md). They explain configuration, validation,
artifact handoffs, and adaptation to other scenarios.

The [Arena registry](.arena/experiments/) preserves the exported experiment
records and their associated subagent and judge history.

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
bundle locations, and limitations. These artifacts are not required to run from scratch. A smoke policy is only an
execution check, not a fidelity-qualified parent for serious PPO. These smoke
commands use eight simulated days per episode.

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
subgroup exceptions, and validation evidence. Historical machine-readable handoffs:

- [Native reference](runs/baseline-s-s/20261015-reference/handoff.json).
- [Both qualified imitation parents](runs/baseline-imitation/20261015-reproduction/handoff.json).
- [Selected PPO bundles and comparisons](runs/baseline-ppo/20261015-reproduction/handoff.json).

These dated files are generated evidence and may be absent in a clean checkout.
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
