# inventory-lab

GPU-native tensorized simulator for multi-echelon inventory control.

## Overview

This repository builds a batched PyTorch-on-CUDA simulator for multi-echelon,
multi-SKU inventory networks. It serves as the source of truth for baseline
policy evaluation, reinforcement learning training, hyperparameter sweeps,
experiment orchestration, and offline algorithmic discovery.

The project follows the workflow pattern of Isaac Lab — keeping state, stepping,
observation construction, cost computation, and policy interaction tightly
coupled to the GPU. The inventory simulator itself is custom PyTorch-on-CUDA;
Isaac Sim is not a runtime dependency.

## Setup

```bash
uv python install 3.11
uv sync --extra dev
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
```

`uv.lock` is the canonical environment lockfile. On Linux x86_64, uv installs
PyTorch from the CUDA 12.4 PyTorch wheel index configured in `pyproject.toml`;
the NVIDIA driver and GPU visibility still come from the host or container. Add
optional tooling as needed, for example `uv sync --extra dev --extra jupyter` or
`uv sync --extra dev --extra analysis`.

## Architecture

```
src/inventory_lab/
├── config/       # Pydantic models for all config sections
├── graph/        # CSV-to-tensor graph compiler
├── sim/          # Batched GPU simulator (state, transition, costs, KPIs, demand, lead times)
├── policies/     # (s,S) baseline policy and centralized MLP policy
├── envs/         # Gymnasium-compatible vectorized environment, observations, actions
├── training/     # PPO training loop and rollout buffer
├── evaluation/   # Monte Carlo evaluation, KPI reporting, experiment manifests
├── tracking/     # Dual TensorBoard + MLflow experiment tracking
├── tuning/       # Ray Tune hyperparameter sweeps (ASHA, PBT)
├── dashboard/    # Interactive Dash/Plotly KPI dashboard
├── researcher_ui/ # Read-only discovery/evaluation artifact browser
├── cli.py        # Typer CLI entry point
└── run.py        # Experiment runner
```

## Simulator ↔ RL step loop

The Gymnasium wrapper (`InventoryVecEnv`) is intentionally thin: all transition,
reward, and stochastic semantics live in `sim/`. The full GPU-resident state
`SimState` (inventory, pipeline, time, accumulators) never leaves the device —
the agent only sees a flat observation tensor `o_t` derived from it.

**Dimension symbols** (used throughout this section, the simulator code, and
`docs/math_appendix.md`):

| Symbol | Meaning |
|--------|---------|
| `B` | batch size — number of parallel environments stepped together |
| `T` | episode length (periods) |
| `N` | number of nodes (suppliers + warehouses + retailers) |
| `E` | number of directed edges in the network |
| `K` | number of SKUs |
| `N_ret` | number of retailer (demand-bearing) nodes |
| `L_max` | maximum lead time, in periods (pipeline depth) |
| `\|F\|` | number of eligible *(edge, SKU)* action pairs — the action dimension |

Per-step contract (matches Gymnasium's 5-tuple, batched over `B` envs):

1. `o_t = build_obs(SimState_t)` — feature vector returned by `reset()` / previous `step()`.
2. `a_t ~ policy(o_t)` — continuous shipment quantities, shape `(B, |F|)`.
3. `env.step(a_t)`:
   - `decode_actions` enforces non-negativity (softplus / clamp).
   - `sim.transition.step` runs the canonical **10-step transition** (`docs/math_appendix.md` A.5)
     in-place on `SimState`: receive arrivals → realize on-hand → controller action →
     proportional rationing → deduct shipments → age pipeline + insert new shipments at
     lead-time bucket → sample demand → fulfillment / lost sales → 5-component cost →
     advance time, set `done`.
   - Reward is `r_t = -total_cost_t`, shape `(B,)`.
   - Done envs are auto-reset; `info["final_obs"]` carries their terminal observation
     and `info["kpis"]` carries episode-level KPIs.
4. Returns `(o_{t+1}, r_t, terminated, truncated, info)`.

### Architecture diagram

```mermaid
flowchart LR
    subgraph CPU["CPU / orchestration"]
        CFG["YAML configs<br/>(network, demand, lead times,<br/>costs, policy, training)"]
        RUN["run.py / cli.py"]
        TRACK["Tracker<br/>(TensorBoard + MLflow)"]
    end

    subgraph GPU["GPU (CUDA tensors, batched over B envs)"]
        direction LR
        POLICY["Policy<br/>MLP / (s,S)"]
        WRAP["InventoryVecEnv<br/>(Gymnasium wrapper)<br/>build_obs · decode_actions"]
        subgraph SIM["sim/ — source of truth"]
            STATE[("SimState<br/>inventory (B,N,K)<br/>pipeline (B,E,K,L_max)<br/>time, accumulators")]
            STEP["transition.step<br/>10-step kernel"]
            DEMAND["DemandSampler"]
            LEAD["LeadTimeModule"]
            COST["CostModule<br/>(5 components)"]
        end
        BUF["RolloutBuffer<br/>(o, a, logp, V, r, done)"]
    end

    CFG --> RUN
    RUN -->|build| WRAP
    RUN -->|build| POLICY

    WRAP -- "o_t" --> POLICY
    POLICY -- "a_t" --> WRAP
    WRAP -- "actions" --> STEP
    STEP <--> STATE
    DEMAND --> STEP
    LEAD --> STEP
    COST --> STEP
    STEP -- "r_t = -cost_t,<br/>terminated, info" --> WRAP
    WRAP -- "(o_t, a_t, r_t, o_{t+1}, done)" --> BUF

    BUF -->|PPO update| POLICY
    BUF -->|metrics| TRACK
    WRAP -.->|cost_components, KPIs| TRACK
```

Solid arrows are per-step hot-path tensor flow on GPU; dashed arrows are
out-of-band logging. Nothing in the hot path crosses the GPU↔CPU boundary
(no `.cpu()` / `.numpy()` / `.item()` during rollout generation).

## CLI

All commands are available via the `inventory-lab` console script:

```bash
# Validate an experiment config (catches errors before GPU allocation)
uv run inventory-lab validate configs/experiments/baseline_experiment.yaml

# Validate multi-node DDP launch prerequisites
uv run torchrun --standalone --nproc_per_node=G -m inventory_lab.cli validate-multinode \
  configs/experiments/ts1_experiment.yaml \
  --output-dir /shared/checkpoint-log-dir

# Run (s,S) baseline Monte Carlo evaluation
uv run inventory-lab baseline configs/experiments/baseline_experiment.yaml

# Train a centralized MLP policy with PPO
uv run inventory-lab train configs/experiments/baseline_experiment.yaml

# Train with single-node DDP across G GPUs
uv run torchrun --standalone --nproc_per_node=G -m inventory_lab.cli train \
  configs/experiments/ts1_experiment.yaml

# Resume training from a checkpoint file or run directory
uv run inventory-lab train configs/experiments/ts1_experiment.yaml \
  --resume-from runs/my_run

# Evaluate a trained checkpoint (writes dashboard artifacts when -o is set)
uv run inventory-lab evaluate configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/my_run/checkpoint_000050.pt \
  --output-dir artifacts/eval_runs

# Evaluate an MLflow-registered policy
uv run inventory-lab evaluate configs/experiments/baseline_experiment.yaml \
  --model-uri models:/inventory-lab-policy/Staging \
  --output-dir artifacts/eval_runs

# Register a logged policy artifact in the MLflow Model Registry
uv run inventory-lab register-policy <mlflow_run_id> --name inventory-lab-policy

# Launch the interactive KPI dashboard (use the timestamped run folder)
uv run inventory-lab dashboard artifacts/eval_runs/<experiment_metadata_name>/<timestamp> --port 8050

# Browse discovery and evaluation artifacts without mutating runs
uv run inventory-lab artifact-browser artifacts --port 8051

# Run a hyperparameter sweep with Ray Tune
uv run inventory-lab sweep configs/tuning/sweep_ppo.yaml
```

Discovery candidate evaluation uses the Phase 1 deterministic evaluator:

```bash
uv run inventory-lab discover-evaluate \
  configs/discovery/baseline.yaml \
  --candidate path/to/candidate.py \
  --output artifacts/discovery/eval.json

# Built-in smoke candidates are also available.
uv run inventory-lab discover-evaluate \
  configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --gate tiny_invariant_rollout \
  --output artifacts/discovery/no_order_smoke

# Run a resumable discovery loop with controlled local evaluator concurrency.
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --max-candidates 20 \
  --max-workers 2 \
  --resume

# Build a human-review promotion package for a champion candidate.
uv run inventory-lab discover-promote \
  artifacts/discovery/ts1_run \
  candidate_node_id
```

`discover-run` writes `candidate_store.json`, `journal.jsonl`,
`experiment_tree.json`, `automated_review.json`, `run_summary.json`, and
`throughput_summary.json` under the chosen output directory. `discover-promote`
reads those artifacts and writes `champion_review.json` and `champion_pr.md`
under `artifacts/discovery/<run_id>/<candidate_id>/`.

## Running Tests

```bash
uv run python -m pytest -m "not gpu and not slow"  # fast pre-change baseline
uv run python -m pytest -m smoke                   # end-to-end smoke diagnostics
uv run python -m pytest -m gpu                     # GPU-marked diagnostics
uv run python -m pytest -m performance             # throughput-sensitive opt-in checks
uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py
                                             # explicit scaled-network gate if full suite is skipped
uv run python -m pytest -v                         # authoritative closeout gate
```

Tests are device-parametrized: core tests run on both CPU and CUDA when
available. The `device` fixture returns `"cuda:0"` when available, else `"cpu"`.
Use marker and path subsets for fast diagnosis. Once `uv run python -m pytest -v`
passes in the same environment with the required GPU visibility, do not rerun
smoke, GPU, or explicit scaled-network subsets unless you need a fail-fast or
PR-proof command.

## Experiment tracking

Every shipped experiment logs to **both** TensorBoard (live scalars) and
MLflow (system of record) by default via `tracking: configs/tracking/mlflow.yaml`.
Both run side-by-side through `CompositeTracker`; a failure in one
backend cannot break the other.

```bash
# Train (logs to runs/<run_name>/ and mlruns/ by default)
uv run inventory-lab train configs/experiments/baseline_experiment.yaml

# Live scalars
uv run tensorboard --logdir runs                  # http://127.0.0.1:6006

# Historical runs, params, artifacts
uv run mlflow ui --backend-store-uri ./mlruns     # http://127.0.0.1:5000
```

To point at a durable or team-shared backend, set env vars before launching:

```bash
MLFLOW_TRACKING_URI=http://mlflow.example.internal:5000 \
MLFLOW_ARTIFACT_URI=s3://inventory-lab-mlflow/artifacts \
uv run inventory-lab train configs/experiments/baseline_experiment.yaml
```

For the full guide — deployment tiers, model registry, sweep parent/child
runs, and fallback behavior — see [`docs/mlflow-instructions.md`](docs/mlflow-instructions.md).

## Configuration

All behavior is driven by composable YAML configs:

| Directory | Purpose |
|-----------|---------|
| `configs/networks/` | Graph topology (compiled CSVs for nodes, edges, SKUs) |
| `configs/demand/` | Demand process parameters (normal i.i.d.) |
| `configs/lead_times/` | Lead-time distributions (fixed, stochastic) |
| `configs/costs/` | Cost structure (holding, shortage, transport, ordering, spoilage) |
| `configs/policies/` | Baseline (s,S) policy parameters |
| `configs/simulator/` | Simulator execution settings (batch size, horizon, device) |
| `configs/training/` | PPO hyperparameters |
| `configs/evaluation/` | Monte Carlo evaluation settings |
| `configs/discovery/` | Planned discovery configs, search spaces, seed splits, gate budgets |
| `configs/tracking/` | TensorBoard and MLflow tracking config |
| `configs/tuning/` | Ray Tune sweep definitions |
| `configs/experiments/` | Full experiment specifications |

## Key Capabilities

- **Simulator:** 10-step batched GPU transition kernel with proportional
  rationing, lost-sales demand model, and 5-component cost decomposition.
- **Baseline policy:** Configurable (s,S) replenishment policy for simulator
  validation and benchmarking.
- **RL training:** Centralized MLP policy trained with PPO via a
  Gymnasium-compatible vectorized environment.
- **Evaluation:** Monte Carlo rollouts with aggregate KPIs (fill rate, service
  level, inventory turns, working capital, VaR, CVaR) and serialized artifacts
  (`summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`).
- **Algorithmic discovery:** Planned offline `discovery` subsystem for
  evaluator-backed candidate search, reproducible score artifacts, seed
  separation, and human-reviewed promotion.
- **Dashboard:** Interactive Dash/Plotly dashboard with overview, distributions,
  node/SKU drill-down, and trajectory viewer pages.
- **Researcher UI:** Read-only artifact browser for discovery and evaluation
  runs, constrained to explicit artifacts, seed redaction, audit records, and
  reuse of the existing Dash/Plotly KPI dashboard.
- **Experiment tracking:** Dual TensorBoard (live dashboards) + MLflow (system
  of record) via a composable `Tracker` protocol.
- **Hyperparameter sweeps:** Ray Tune integration with ASHA and PBT schedulers,
  YAML-defined search spaces, and per-trial tracking.
- **Reproducibility:** Experiment manifests recording config snapshots, code
  revision, seeds, device info, and tracking run IDs.

## Documentation

| Document | Purpose |
|----------|---------|
| `docs/agent_governance.md` | Canonical governing rules, simulator contract, MDP standard |
| `CLAUDE.md` / `AGENTS.md` | Thin compatibility stubs that point to canonical governance |
| `.claude/commands/` | Claude CLI slash-command wrappers that delegate to shared skills |
| `.cursor/skills/` | Shared workflow skills used across agent surfaces |
| `.githooks/commit-msg` | Commit attribution hook selected by `INVENTORY_LAB_AGENT=claude` or `codex` |
| `PLAN.md` | Phased development plan with acceptance criteria |
| `docs/math_appendix.md` | Formal MDP notation, tensor shapes, transition equations |
| `docs/config_schema.md` | Config design rules and schema guidance |
| `docs/data_contract.md` | Data source authority, node/SKU mappings, supplier model |
| `docs/simulator_tests.md` | Testing strategy and milestone acceptance |
| `docs/training_rules.md` | RL integration rules and PPO scope |
| `docs/future-work.md` | Deferred validation, modeling, performance, and tuning follow-ups |
| `docs/mlflow-instructions.md` | Full MLflow guide: tiers, registry, sweeps, fallback |
| `docs/agents.md` | Agent orchestration scope and boundaries |
| `docs/algorithmic-discovery/discovery-subsystem.md` | Phase 0 discovery subsystem contract |
| `docs/researcher_ui_contract.md` | UI Phase 0 product contract and artifact inventory |
| `docs/overhead-analysis.md` | TS2 memory diagnostic and minibatch-generator fix notes |
| `configs/networks/COMPILED_GRAPH_SPEC.md` | Compiled graph CSV contract |

## License

Proprietary
