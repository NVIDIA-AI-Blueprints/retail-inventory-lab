# inventory-lab

GPU-native tensorized simulator for multi-echelon inventory control.

## Overview

This repository builds a batched PyTorch-on-CUDA simulator for multi-echelon,
multi-SKU inventory networks and uses it as the source of truth for baseline
policy evaluation, RL training, and experiment orchestration.

## Setup

```bash
conda env create -f environment.yaml
conda activate inventory-lab
pip install -e ".[dev]"
```

## Architecture

- **Core simulator** — batched PyTorch CUDA dynamics (`src/inventory_lab/sim/`)
- **Config layer** — validated Pydantic models (`src/inventory_lab/config/`)
- **Graph compiler** — CSV-to-tensor compilation (`src/inventory_lab/graph/`)
- **Baseline policies** — configurable (s,S) policy (`src/inventory_lab/policies/`)
- **Evaluation** — Monte Carlo KPI aggregation (`src/inventory_lab/evaluation/`)
- **RL integration** — vectorized environment + PPO (`src/inventory_lab/envs/`, `src/inventory_lab/training/`)

## Verify Simulator With Dashboard

Use `verify_sim_with_dashboard.py` to run `(s,S)` rollouts, save dashboard artifacts,
and optionally launch the dashboard against that run directory.

By default, dashboard launch is split into a separate OS process after artifacts are
written and validated. This lets the simulation process exit and release its resources
(including GPU memory) independently of the web UI process.

```bash
# Quick developer run (small rollout + dashboard launch)
python verify_sim_with_dashboard.py \
  --output-dir artifacts/eval_runs \
  --quick \
  --store-trajectories
```

```bash
# Full config run, artifact generation only (no dashboard launch)
python verify_sim_with_dashboard.py \
  --experiment configs/experiments/paper_reproduction.yaml \
  --output-dir artifacts/eval_runs \
  --no-launch
```

```bash
# Launch dashboard only from an existing run directory
python -m inventory_lab.dashboard.app \
  "artifacts/eval_runs/<experiment_name>/<timestamp>" \
  --port 8050
```

## Running Tests

```bash
python -m pytest                          # all tests
python -m pytest -m smoke                 # smoke tests only
python -m pytest -m "not gpu"             # CPU-only tests
python -m pytest -m "not slow"            # fast tests only
```

## Documentation

| Document | Purpose |
|----------|---------|
| `CLAUDE.md` | Governing rules, simulator contract, MDP standard |
| `PLAN.md` | Phased development plan with acceptance criteria |
| `docs/math_appendix.md` | Formal MDP notation and transition equations |
| `docs/config_schema.md` | Config design rules and schema guidance |
| `docs/data_contract.md` | Data source authority, node/SKU mappings, supplier model |
| `docs/simulator_tests.md` | Testing strategy and milestone acceptance |
| `docs/training_rules.md` | RL integration rules and PPO scope |
| `docs/agents.md` | Agent orchestration scope and boundaries |
| `configs/networks/COMPILED_GRAPH_SPEC.md` | Compiled graph CSV contract |

## License

Proprietary
