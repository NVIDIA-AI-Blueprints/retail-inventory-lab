# inventory-lab

GPU-native simulator and research workflow for multi-echelon, multi-SKU
inventory control.

`inventory-lab` is built around one rule: the simulator is the source of truth.
Policies, Gym wrappers, trainers, evaluators, dashboards, and agents all consume
simulator outputs. They do not redefine transition order, stochastic processes,
feasibility, costs, rewards, or KPIs.

The repository supports three research loops:

- Train neural-network policies with batched GPU rollouts.
- Evaluate arbitrary policies and baselines against simulator-owned business
  metrics.
- Run offline multi-agent algorithmic discovery, where agents propose or repair
  candidates and the evaluator promotes only simulator-backed evidence.

## Quick Setup

This project targets Linux x86_64 with an NVIDIA GPU and a visible host driver.
Python dependencies are managed by `uv`; `uv.lock` is the canonical environment
lockfile. PyTorch is installed from the CUDA 12.4 wheel index configured in
`pyproject.toml`.

```bash
uv python install 3.11
uv sync --extra dev

nvidia-smi -L
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
uv run inventory-lab validate configs/experiments/baseline_experiment.yaml
```

Useful extras:

```bash
uv sync --extra dev --extra jupyter
uv sync --extra dev --extra analysis
```

Fast validation commands:

```bash
uv run python -m pytest -m "not gpu and not slow"
uv run python -m pytest -m smoke
uv run python -m ruff check src/ tests/
```

Use the full suite before claiming closeout evidence:

```bash
uv run python -m pytest -v
```

## Simulator-First Architecture

The core simulator lives in `src/inventory_lab/sim/`. It owns the MDP state,
action realization, stochastic demand and lead times, transition order,
feasibility, cost decomposition, reward, and KPI semantics.

The Gymnasium-compatible environment in `src/inventory_lab/envs/` is
intentionally thin. It builds observations from simulator state, decodes policy
actions into simulator-compatible tensors, calls the simulator transition, and
returns the standard vectorized environment tuple. It is not a second simulator.

Dimension symbols used throughout the code and docs:

| Symbol | Meaning |
| --- | --- |
| `B` | Batch size: parallel environments stepped together |
| `T` | Episode length in periods |
| `N` | Number of nodes |
| `E` | Number of directed edges |
| `K` | Number of SKUs |
| `N_ret` | Number of demand-bearing retailer nodes |
| `L_max` | Maximum lead-time bucket depth |
| `\|F\|` | Eligible `(edge, SKU)` action pairs, which is the policy action dimension |

Every policy that acts in the simulator must emit nonnegative shipment
quantities with shape `(B, |F|)` over the eligible `(edge, SKU)` pairs.

```mermaid
flowchart LR
    subgraph CPU["CPU / Orchestration"]
        CFG["YAML configs<br/>network, demand, lead time,<br/>cost, policy, training, evaluation"]
        CLI["inventory-lab CLI<br/>run.py"]
        TRACK["Tracking and artifacts<br/>TensorBoard, MLflow,<br/>JSON, Parquet, checkpoints"]
        DASH["Dash dashboards<br/>artifact browser"]
        AGENTS["Offline agents<br/>proposal, critique,<br/>repair, promotion drafting"]
    end

    subgraph GPU["GPU Hot Path (CUDA tensors, batched over B)"]
        POLICY["Policy<br/>(s,S), MLP,<br/>decentralized MLP, GNN,<br/>candidate policy"]
        ENV["InventoryVecEnv<br/>thin Gym wrapper<br/>build_obs + decode_actions"]
        subgraph SIM["sim/ source of truth"]
            STATE[("SimState<br/>inventory (B,N,K)<br/>pipeline (B,E,K,L_max)<br/>time and accumulators")]
            STEP["transition.step<br/>canonical 10-step transition"]
            DEMAND["DemandSampler"]
            LEAD["LeadTimeModule"]
            COST["CostModule<br/>5 named components"]
            KPI["KPI accumulation"]
        end
        BUF["RolloutBuffer<br/>training tensors"]
    end

    CFG --> CLI
    CLI --> ENV
    CLI --> POLICY
    ENV -- "observation o_t" --> POLICY
    POLICY -- "action a_t: (B, |F|)" --> ENV
    ENV -- "validated simulator action" --> STEP
    STEP <--> STATE
    DEMAND --> STEP
    LEAD --> STEP
    COST --> STEP
    STEP --> KPI
    STEP -- "reward = -total_cost<br/>done, info" --> ENV
    ENV -- "rollout tensors" --> BUF
    BUF --> POLICY
    CLI --> TRACK
    ENV -. "episode KPIs" .-> TRACK
    TRACK --> DASH
    TRACK --> AGENTS
    AGENTS -. "candidate files/configs only" .-> CLI
```

Solid arrows in the GPU subgraph are rollout-time tensor flow. Logging,
dashboards, and agent workflows are out-of-band and must not introduce
GPU-to-CPU synchronization inside rollout generation.

For the formal simulator contract, see
[`docs/math_appendix.md`](docs/math_appendix.md). For training boundaries, see
[`docs/training_rules.md`](docs/training_rules.md).

## Train Neural Policies

The reference training path is centralized PPO with batched GPU rollouts and an
MLP policy. Discovery work may compare `centralized_mlp`, `decentralized_mlp`,
and `gnn_policy` representations, but these policies still decode to the same
simulator action tensor shape `(B, |F|)`.

```bash
# Validate config before GPU allocation.
uv run inventory-lab validate configs/experiments/baseline_experiment.yaml

# Run PPO training.
uv run inventory-lab train configs/experiments/baseline_experiment.yaml

# Resume from a run directory or checkpoint.
uv run inventory-lab train configs/experiments/ts1_experiment.yaml \
  --resume-from runs/my_run

# Single-node DDP across G GPUs.
uv run torchrun --standalone --nproc_per_node=G -m inventory_lab.cli train \
  configs/experiments/ts1_experiment.yaml
```

Training outputs include checkpoints, manifests, TensorBoard logs, and MLflow
runs. Training metrics are useful diagnostics, but policy claims should be based
on evaluator rollouts and baseline comparisons, not loss curves alone.

## Evaluate Policies

Evaluation uses Monte Carlo rollouts through the simulator. The same evaluator
path can score the configured `(s, S)` baseline, a local checkpoint, or an
MLflow-registered policy.

```bash
# Run the configured (s,S) baseline.
uv run inventory-lab baseline configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/eval_runs

# Evaluate the configured baseline through the generic evaluator.
uv run inventory-lab evaluate configs/experiments/baseline_experiment.yaml \
  --output-dir artifacts/eval_runs

# Evaluate a trained checkpoint.
uv run inventory-lab evaluate configs/experiments/baseline_experiment.yaml \
  --checkpoint runs/my_run/checkpoint_000050.pt \
  --output-dir artifacts/eval_runs

# Evaluate an MLflow model.
uv run inventory-lab evaluate configs/experiments/baseline_experiment.yaml \
  --model-uri models:/inventory-lab-policy/Staging \
  --output-dir artifacts/eval_runs
```

Evaluation artifacts are written under
`<output-dir>/<experiment_name>/<timestamp>/` and are dashboard-ready:

- `summary.json`
- `episodes.parquet`
- `node_sku_kpis.parquet`
- optional `trajectories/*.pt`
- `manifest.json` and resolved config snapshots where supported

Open results:

```bash
uv run inventory-lab dashboard artifacts/eval_runs/<experiment_name>/<timestamp> --port 8050
uv run inventory-lab artifact-browser artifacts --port 8051
```

## Offline Multi-Agent Discovery

Algorithmic discovery is an offline outer loop around the evaluator:

```text
prompt or mutation -> candidate -> evaluator -> artifacts -> selector -> next prompt or mutation
```

Agents may propose candidates, mutate candidate-local code/config, summarize
failures, critique artifacts, and draft promotion material. They may not change
simulator semantics, see hidden promotion seeds, approve champions, or run in the
simulator/training hot path.

```mermaid
flowchart TB
    HUMAN["Researcher<br/>sets objective, configs,<br/>budgets, review criteria"]
    CONFIG["Discovery config<br/>configs/discovery/*.yaml<br/>seed splits, gates, budgets"]

    subgraph AGENT_LOOP["Offline Agent Workflow"]
        STEWARD["Governance steward<br/>constraints and MDP checks"]
        PROPOSER["Candidate proposer<br/>prompt or mutation"]
        CURATOR["Surface curator<br/>allowed imports, mutation scope"]
        ANALYST["Experiment analyst<br/>compare artifacts, plan repairs"]
        REVIEWER["Promotion drafter<br/>human-review package"]
    end

    CAND["Candidate snapshot<br/>policy code/config<br/>CandidatePolicy API"]

    subgraph EVAL["Simulator-Owned Evaluator"]
        STATIC["Static checks<br/>imports, forbidden symbols,<br/>metadata, MDP declaration"]
        GATES["Gate cascade<br/>tiny invariant rollout,<br/>baseline smoke, TS1 search,<br/>validation, TS2 stress"]
        SIM["GPU simulator<br/>source of truth"]
        SCORE["score.json<br/>candidate_record.json<br/>KPI decomposition"]
    end

    STORE["Discovery artifacts<br/>candidate_store.json<br/>journal.jsonl<br/>experiment_tree.json<br/>run_summary.json<br/>throughput_summary.json"]
    PROMO["Promotion package<br/>champion_review.json<br/>champion_pr.md"]

    HUMAN --> CONFIG
    CONFIG --> STEWARD
    STEWARD --> PROPOSER
    PROPOSER --> CURATOR
    CURATOR --> CAND
    CAND --> STATIC
    STATIC --> GATES
    GATES --> SIM
    SIM --> SCORE
    SCORE --> STORE
    STORE --> ANALYST
    ANALYST --> PROPOSER
    STORE --> REVIEWER
    REVIEWER --> PROMO
    PROMO --> HUMAN
```

Runnable discovery commands:

```bash
# Evaluate one candidate.
uv run inventory-lab discover-evaluate \
  configs/discovery/baseline.yaml \
  --candidate path/to/candidate.py \
  --output artifacts/discovery/eval.json

# Use a built-in smoke candidate and an explicit gate.
uv run inventory-lab discover-evaluate \
  configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --gate tiny_invariant_rollout \
  --output artifacts/discovery/no_order_smoke

# Run a resumable discovery loop with local evaluator concurrency.
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --max-candidates 20 \
  --max-workers 2 \
  --resume

# Analyze every retained candidate attempt and append solution memory.
uv run inventory-lab discover-analyze artifacts/discovery/ts1_run

# Record an explicit human accept/reject decision after review.
uv run inventory-lab discover-human-decision \
  artifacts/discovery/ts1_run \
  candidate_node_id \
  --decision accepted \
  --reviewer local_reviewer \
  --rationale "Accepted after reviewing held-out aggregate evidence."

# Build a human-review package for a champion candidate.
uv run inventory-lab discover-promote \
  artifacts/discovery/ts1_run \
  candidate_node_id
```

Discovery outputs include:

- `candidate_store.json`
- `journal.jsonl`
- `experiment_tree.json`
- `automated_review.json`
- `run_summary.json`
- `throughput_summary.json`
- `analysis_summary.json`
- `solution_database.jsonl` and `solution_database_index.json`
- `human_decisions/*.json` when explicit human decisions are recorded
- per-candidate `score.json` and `candidate_record.json`
- per-candidate `analysis_report.json` and `report.md`
- promotion `champion_review.json` and `champion_pr.md`

The first serious ranking target is TS1 (`test_structure_1`). The
`baseline_structure` scenario is a cheap smoke diagnostic; TS2 is a scaled
finalist or stress gate. TS1 representation claims should stay limited until the
baseline calibration and observation-schema readiness notes in
[`docs/future-work.md`](docs/future-work.md) are resolved or explicitly accepted
by human review.

For discovery details, see
[`docs/algorithmic-discovery/discovery-subsystem.md`](docs/algorithmic-discovery/discovery-subsystem.md)
and [`docs/agents.md`](docs/agents.md).

## Researcher Workflow

A typical researcher path through the repo:

1. Set up the GPU environment and validate imports.

   ```bash
   uv sync --extra dev
   nvidia-smi -L
   uv run python -c "import torch; print(torch.cuda.is_available())"
   ```

2. Validate the experiment config.

   ```bash
   uv run inventory-lab validate configs/experiments/baseline_experiment.yaml
   ```

3. Establish a baseline.

   ```bash
   uv run inventory-lab baseline configs/experiments/baseline_experiment.yaml \
     --output-dir artifacts/eval_runs
   ```

4. Train or select a policy.

   ```bash
   uv run inventory-lab train configs/experiments/baseline_experiment.yaml
   ```

5. Evaluate the policy against simulator-owned KPIs.

   ```bash
   uv run inventory-lab evaluate configs/experiments/baseline_experiment.yaml \
     --checkpoint runs/my_run/checkpoint_000050.pt \
     --output-dir artifacts/eval_runs
   ```

6. Inspect artifacts and dashboards.

   ```bash
   uv run inventory-lab dashboard artifacts/eval_runs/<experiment_name>/<timestamp>
   uv run inventory-lab artifact-browser artifacts
   ```

7. Run discovery when looking for new policy families, heuristics, training
   recipes, reward shapers, curricula, or analyzers.

   ```bash
   uv run inventory-lab discover-run configs/discovery/baseline.yaml \
     --output artifacts/discovery/ts1_run \
     --max-candidates 20 \
     --max-workers 2 \
     --resume
   ```

8. Promote only artifact-backed candidates for human review.

   ```bash
   uv run inventory-lab discover-analyze artifacts/discovery/ts1_run
   uv run inventory-lab discover-human-decision \
     artifacts/discovery/ts1_run candidate_node_id \
     --decision accepted \
     --reviewer local_reviewer \
     --rationale "Accepted after reviewing held-out aggregate evidence."
   uv run inventory-lab discover-promote artifacts/discovery/ts1_run candidate_node_id
   ```

When writing up results, cite the resolved config, code revision, seed split,
hardware, baseline comparison, KPI decomposition, runtime/memory, and artifact
paths. Do not use hidden promotion seed IDs in future candidate prompts.

## Repository Map

```text
src/inventory_lab/
├── config/        # Pydantic config models
├── graph/         # CSV-to-tensor graph compiler
├── sim/           # GPU simulator: state, transition, costs, KPIs, demand, lead times
├── envs/          # Thin Gymnasium-compatible vectorized environment
├── policies/      # (s,S), MLP, and candidate-facing policy components
├── training/      # PPO loop, rollout buffer, checkpoints
├── evaluation/    # Monte Carlo evaluation, KPI reporting, manifests
├── discovery/     # Candidate loading, evaluator, runner, artifacts, promotion
├── tracking/      # TensorBoard + MLflow tracking
├── tuning/        # Ray Tune sweeps
├── dashboard/     # Dash/Plotly KPI dashboard
├── researcher_ui/ # Artifact browser and researcher cockpit surfaces
├── cli.py         # Typer CLI
└── run.py         # Execution entry points
```

Config is the reproducible unit of execution:

| Directory | Purpose |
| --- | --- |
| `configs/networks/` | Compiled graph topology and node/edge/SKU metadata |
| `configs/demand/` | Demand process parameters |
| `configs/lead_times/` | Lead-time distributions |
| `configs/costs/` | Holding, shortage, transport, ordering, and spoilage costs |
| `configs/policies/` | Baseline and policy parameters |
| `configs/simulator/` | Batch size, horizon, device, execution settings |
| `configs/training/` | PPO and policy-training settings |
| `configs/evaluation/` | Monte Carlo evaluation settings |
| `configs/discovery/` | Candidate search, gates, budgets, seed splits |
| `configs/tracking/` | TensorBoard and MLflow tracking settings |
| `configs/tuning/` | Ray Tune sweeps |
| `configs/experiments/` | Full experiment specifications |

## Tracking And Artifacts

Training logs to TensorBoard and MLflow by default through the repository's
tracking layer.

```bash
uv run inventory-lab train configs/experiments/baseline_experiment.yaml
uv run tensorboard --logdir runs
uv run mlflow ui --backend-store-uri ./mlruns
```

For team or durable tracking backends:

```bash
MLFLOW_TRACKING_URI=http://mlflow.example.internal:5000 \
MLFLOW_ARTIFACT_URI=s3://inventory-lab-mlflow/artifacts \
uv run inventory-lab train configs/experiments/baseline_experiment.yaml
```

For the full MLflow guide, see
[`docs/mlflow-instructions.md`](docs/mlflow-instructions.md).

## Documentation

| Document | Purpose |
| --- | --- |
| [`docs/agent_governance.md`](docs/agent_governance.md) | Canonical repo rules for agents, simulator boundaries, validation, and discovery |
| [`docs/math_appendix.md`](docs/math_appendix.md) | Formal MDP, tensor shapes, transition order, and cost equations |
| [`docs/training_rules.md`](docs/training_rules.md) | RL integration, PPO scope, observations/actions, GPU rollout rules |
| [`docs/agents.md`](docs/agents.md) | Agent orchestration scope, remote model routing, NAT boundaries |
| [`docs/algorithmic-discovery/discovery-subsystem.md`](docs/algorithmic-discovery/discovery-subsystem.md) | Discovery candidate APIs, evaluator artifacts, seed policy, TS1/TS2 gates, promotion |
| [`docs/researcher_ui_contract.md`](docs/researcher_ui_contract.md) | Researcher cockpit contract, artifact inventory, seed redaction, UI boundaries |
| [`docs/config_schema.md`](docs/config_schema.md) | Config schema and modeling-contract guidance |
| [`docs/data_contract.md`](docs/data_contract.md) | Node/SKU mappings, supplier model, broadcasting rules |
| [`docs/simulator_tests.md`](docs/simulator_tests.md) | Simulator test layers and acceptance guidance |
| [`docs/multi_node.md`](docs/multi_node.md) | Multi-node DDP runbook |
| [`docs/future-work.md`](docs/future-work.md) | Known limitations and deferred validation/modeling/performance work |
| [`docs/README.md`](docs/README.md) | Documentation index |

## License

Proprietary
