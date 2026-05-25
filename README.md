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
- Run NAT-orchestrated multi-agent policy discovery, where agents produce
  schema-valid artifacts and the evaluator promotes only simulator-backed
  evidence.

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

OpenCode is an external CLI used by the planned candidate harness; it is not a
Python package and is not managed by `uv.lock`. Install it separately when you
need live OpenCode-backed candidate implementation:

```bash
# Official install script
curl -fsSL https://opencode.ai/install | bash

# Or with Node.js
npm install -g opencode-ai

# Or with Homebrew on macOS/Linux
brew install anomalyco/tap/opencode

command -v opencode
opencode --version
```

Configure provider credentials through OpenCode's normal auth flow, for example:

```bash
opencode auth login
```

For `inventory-lab`, live harness runs must use
`opencode run --model openai/openai/gpt-5.5 ...` through the repo-owned
harness. Do not use `--dangerously-skip-permissions`; the harness is expected to
run OpenCode in a controlled candidate workspace with allowlisted outputs.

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

## Discovery Agent Roster

Agent model routing is config-first and comes from
`configs/discovery/nat/*.yaml`. The default profiles use the NVIDIA Inference
API with credentials from `inf_key`; NAT traces record model metadata, not
credential values.

| Agent | Default model | Role |
| --- | --- | --- |
| Baseline Steward | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` in the full loop; standalone suggestion uses `nvidia/nvidia/nemotron-3-super-v3` | Reads baseline and discovery artifacts, produces seed-redacted context, and keeps hidden promotion details out of prompts. |
| Hypothesis Agent | `nvidia/nvidia/nemotron-3-super-v3` | Proposes seed-redacted `IdeaRecord` artifacts; it does not patch code or change simulator semantics. |
| Selector Agent | `nvidia/nvidia/nemotron-3-super-v3` | Chooses candidate plans from ideas, score summaries, diversity, near misses, and failure context. |
| Prompt Agent | `nvidia/nvidia/nemotron-3-super-v3` | Writes versioned, seed-redacted prompt artifacts from approved artifact IDs. |
| Coding Task Packet Agent | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` | Converts selected ideas and prompts into `CodingTaskPacket` artifacts for candidate-local implementation. |
| Candidate Implementer | `openai/openai/gpt-5.5` through the repo-owned OpenCode harness, or a human-approved manual path | Implements candidate-local code/config under the allowed mutation surface; it cannot edit simulator, evaluator, graph/config, reward, cost, KPI, seed, or promotion logic. |
| Code Review Agent | `openai/openai/gpt-5.5` | Writes review records and surfaces static/API risks before evaluator execution; it cannot waive hard gates. |
| Evaluation Orchestrator | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` through the steward profile | Records evaluator command intent and gate requests; the simulator-owned evaluator performs scoring. |
| Analysis Agent | `nvidia/nvidia/nemotron-3-super-v3` | Drafts analysis reports from bounded analysis evidence packs that cite score, review, selector, experiment-tree, and solution-memory artifacts by hash. |
| Promotion Drafter | `nvidia/nvidia/nemotron-3-super-v3` | Drafts champion review and PR material from redacted evidence for human review only. |

## Multi-Agent Policy Discovery

Algorithmic discovery is an offline policy-search loop around the evaluator:

```text
prompt or mutation -> candidate -> evaluator -> artifacts -> selector -> next prompt or mutation
```

NeMo Agent Toolkit (NAT) is the required orchestration layer for discovery-agent
workflows. Agents may propose ideas, select hypotheses, write prompts, create
`CodingTaskPacket` artifacts, request local review/evaluation, write analysis
reports, and draft promotion material. Discovery commands that require
agent-authored outputs fail closed when live NAT execution, succeeded traces,
redaction checks, or schema-valid artifacts are missing.

`discover-run` now combines NAT-authored planning and analysis artifacts with a
deterministic search controller. Evaluator and runner executions write
`manifest.json` plus `discovery_gate_catalog.json` so runs can be resumed,
triaged, and rerun from artifacts without chat history.

The simulator, rollout, training, evaluator, and baseline paths remain NAT-free.
Agents may not change simulator semantics, see hidden promotion seed IDs, approve
champions, or run in simulator/training/evaluator hot paths.

The first ranking target is TS1. Omitting `--gate` on `discover-evaluate`
selects the TS1 search gate; TS2 evidence is requested explicitly with
`--gate ts2_scaled_stress` for finalist stress checks.

Conceptually, the workflow cycles through artifact-backed planning, candidate
implementation, simulator-backed evaluation, and analysis. NAT writes and reads
orchestration artifacts; the evaluator owns rollouts, metrics, gates, and final
business-objective evidence.

```mermaid
flowchart LR
    H["Researcher intent<br/>configs, budgets,<br/>review criteria"]
    B["Baseline evidence<br/>seed-redacted context"]
    N["NAT agent workflow<br/>ideas, selection,<br/>prompts, task packets"]
    C["Candidate implementation<br/>candidate-local code/config"]
    E["Simulator-owned evaluator<br/>TS1 gates and<br/>explicit TS2 stress"]
    A["Reproducible artifacts<br/>score, manifest,<br/>gate catalog, journal"]
    S["Analysis and selection<br/>solution memory"]
    P["Promotion package<br/>human review only"]

    H --> B --> N --> C --> E --> A --> S
    S --> N
    S --> P
    P --> H
```

Runnable discovery commands:

The commands are split by purpose. Use the tier whose evidence matches the
claim; smoke evidence is non-ranking wiring evidence, search evidence is not
promotion readiness, and unattended automation cannot accept a champion.

| Tier | Evidence purpose | Expected runtime and hardware | Candidate budget | Hidden boundary |
| --- | --- | --- | --- | --- |
| Discovery smoke | Cheap docs, review, and baseline wiring diagnostics only. | Minutes on CPU or a single visible GPU. | One reviewed built-in candidate and the `baseline_smoke` single gate. | No hidden promotion gates; not ranking evidence. |
| TS1 search | Ranking-eligible TS1 planning and search evidence. | GPU-visible run, typically hours for a full batch. | Configured default is 100 candidates with TS1 search budgets. | Candidate-visible search/validation summaries only; no hidden promotion seeds. |
| Trainable/checkpoint search | Checkpoint-backed neural-policy evidence. | GPU training, commonly multi-hour per candidate for ranking-quality budgets. | Use `trainable.ts1_ranking_training`; smoke checkpoint wiring remains non-ranking. | Training curves and checkpoint hashes are visible; promotion seeds stay hidden. |
| Promotion review | Deterministic held-out package for human review. | Long-running GPU-visible held-out evaluation. | One selected eligible finalist at a time. | Hidden held-out and champion gates remain redacted and human-reviewed. |

Automated repair workflow sequence:

The fenced bash block below is the authoritative sequence consumed by
`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`. It is kept
concrete for unattended repair runs: no placeholders, no pipes, and no shell
chaining. Later tier snippets are operator references, not the automated repair
sequence. Trainable/checkpoint ranking has a separate first-class command so
the expensive `trainable.ts1_ranking_training` checkpoint run is explicit.

```bash
# Check discovery documentation and retired namespace guardrails.
uv run python scripts/check_discovery_docs.py

# Review a trusted built-in candidate before a cheap simulator smoke gate.
uv run inventory-lab discover-review \
  configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --task-packet-id legacy_direct_evaluate \
  --output artifacts/discovery/smoke/reviews/builtin_no_order_review.json

# Run only the cheap baseline smoke gate, not the full cascade.
uv run inventory-lab discover-evaluate \
  configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --gate baseline_smoke \
  --single-gate \
  --output artifacts/discovery/smoke/evaluations/builtin_no_order

# Establish a NAT-free baseline evidence pack for discovery prompts and gates.
uv run inventory-lab discover-baseline \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --gate ts1_search_ranking

# Ask NAT to produce seed-redacted ideas.
uv run inventory-lab discover-suggest \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json \
  --nat-workflow-config configs/discovery/nat/suggest.yaml

# Ask NAT to select ideas and write prompt/task-packet artifacts. --interactive
# is terminal-only; repair automation adapts this to one explicit --idea-id.
uv run inventory-lab discover-plan-candidates \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json \
  --interactive \
  --nat-workflow-config configs/discovery/nat/plan_candidates.yaml

# Capture the single task packet written by the selected idea.
DISCOVERY_TASK_PACKET=$(uv run python -c "import sys; from pathlib import Path; packets=sorted(Path('artifacts/discovery/ts1_run/task_packets').glob('task_*.json')); len(packets) == 1 or sys.exit(f'expected exactly one task packet, found {len(packets)}'); print(packets[0].name)")

# Convert one selected task packet into reviewed candidate-local code.
uv run inventory-lab discover-implement-candidate \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --task-packet "$DISCOVERY_TASK_PACKET" \
  --gate ts1_search_ranking

# Inspect the bounded planning context consumed by NAT.
uv run python -c "import json; from pathlib import Path; p=Path('artifacts/discovery/ts1_run/context/context_pack.json'); d=json.loads(p.read_text()); print(d['context_pack_hash']); print(d['budget_report'])"

# Run the configured discovery loop; it invokes NAT planning/analysis from config.
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --max-candidates 100 \
  --max-workers 1 \
  --resume

# Analyze retained candidates and append solution memory.
uv run inventory-lab discover-analyze artifacts/discovery/ts1_run \
  --all-evaluated \
  --nat-workflow-config configs/discovery/nat/analyze.yaml

# Run finalist stress evidence explicitly when a TS2 claim depends on scaled behavior.
uv run inventory-lab discover-evaluate \
  configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --gate ts2_scaled_stress \
  --output artifacts/discovery/ts1_run/ts2_stress/builtin_no_order

# Run one explicit held-out promotion gate before building promotion material.
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --max-candidates 21 \
  --max-workers 1 \
  --gate held_out_promotion \
  --single-gate \
  --resume

# Refresh analysis and solution memory after the promotion-split evidence.
uv run inventory-lab discover-analyze artifacts/discovery/ts1_run \
  --all-evaluated \
  --nat-workflow-config configs/discovery/nat/analyze.yaml

# Inspect the bounded analysis context consumed by NAT.
uv run python -c "import json; from pathlib import Path; p=Path('artifacts/discovery/ts1_run/analysis_evidence/analysis_evidence_pack.json'); d=json.loads(p.read_text()); print(d['evidence_pack_hash']); print(d['budget_report'])"

# Select the single candidate with typed promotion-review eligibility.
DISCOVERY_CANDIDATE_NODE_ID=$(uv run inventory-lab discover-select-candidate \
  artifacts/discovery/ts1_run \
  --eligibility promotion-reviewed \
  --format id)

# Build a human-review package for a promotion-evaluated candidate.
uv run inventory-lab discover-promote \
  artifacts/discovery/ts1_run \
  "$DISCOVERY_CANDIDATE_NODE_ID" \
  --nat-workflow-config configs/discovery/nat/promote.yaml \
  --allow-blocked

# Optional deterministic rejection for unresolved promotion findings.
uv run inventory-lab discover-human-decision \
  artifacts/discovery/ts1_run \
  "$DISCOVERY_CANDIDATE_NODE_ID" \
  --decision rejected \
  --reviewer local_reviewer \
  --rationale "Rejected until promotion findings are resolved by human review."
```

Discovery smoke tier:

```bash
# Check discovery documentation and retired namespace guardrails.
uv run python scripts/check_discovery_docs.py

# Review a trusted built-in candidate before a cheap simulator smoke gate.
uv run inventory-lab discover-review \
  configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --task-packet-id legacy_direct_evaluate \
  --output artifacts/discovery/smoke/reviews/builtin_no_order_review.json

# Run only the cheap baseline smoke gate, not the full cascade.
uv run inventory-lab discover-evaluate \
  configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --gate baseline_smoke \
  --single-gate \
  --output artifacts/discovery/smoke/evaluations/builtin_no_order
```

TS1 search workflow:

```bash
# Establish a NAT-free baseline evidence pack for discovery prompts and gates.
uv run inventory-lab discover-baseline \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --gate ts1_search_ranking

# Ask NAT to produce seed-redacted ideas.
uv run inventory-lab discover-suggest \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json \
  --nat-workflow-config configs/discovery/nat/suggest.yaml

# Ask NAT to select ideas and write prompt/task-packet artifacts. --interactive
# is terminal-only; UI previews use explicit --idea-id values instead.
uv run inventory-lab discover-plan-candidates \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json \
  --interactive \
  --nat-workflow-config configs/discovery/nat/plan_candidates.yaml

# Convert one selected task packet into reviewed candidate-local code.
DISCOVERY_TASK_PACKET=$(uv run python -c "import sys; from pathlib import Path; packets=sorted(Path('artifacts/discovery/ts1_run/task_packets').glob('task_*.json')); len(packets) == 1 or sys.exit(f'expected exactly one task packet, found {len(packets)}'); print(packets[0].name)")

uv run inventory-lab discover-implement-candidate \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --task-packet "$DISCOVERY_TASK_PACKET" \
  --gate ts1_search_ranking

# Inspect the bounded planning context consumed by NAT.
uv run python -c "import json; from pathlib import Path; p=Path('artifacts/discovery/ts1_run/context/context_pack.json'); d=json.loads(p.read_text()); print(d['context_pack_hash']); print(d['budget_report'])"

# Run the configured discovery loop; it invokes NAT planning/analysis from config.
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --max-candidates 100 \
  --max-workers 1 \
  --resume

# Analyze retained candidates and append solution memory.
uv run inventory-lab discover-analyze artifacts/discovery/ts1_run \
  --all-evaluated \
  --nat-workflow-config configs/discovery/nat/analyze.yaml
```

Run finalist stress evidence explicitly when a TS2 claim depends on scaled
behavior:

```bash
uv run inventory-lab discover-evaluate \
  configs/discovery/baseline.yaml \
  --candidate builtin:no_order \
  --gate ts2_scaled_stress \
  --output artifacts/discovery/ts1_run/ts2_stress/builtin_no_order
```

Trainable/checkpoint search tier:

Use this tier when the candidate claim depends on a trained policy rather than
OpenCode-authored direct policy code. The cheap `trainable_smoke` stage proves
checkpoint wiring only. TS1 ranking claims require the configured
`ts1_ranking_training` stage, checkpoint hashes, training config hashes, and a
normal evaluator score against the configured baselines.

```bash
# Train, select, and evaluate a checkpoint-backed centralized MLP candidate.
uv run inventory-lab discover-trainable-checkpoint \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --training-experiment configs/experiments/ts1_experiment.yaml \
  --stage ts1_ranking_training
```

The workflow derives a trainable-only discovery config, runs the stage gate in
single-gate mode so the ranking checkpoint is trained once, writes
`trainable_checkpoints/<candidate_id>/workflow.json`, creates a reusable
`checkpoint_candidate.py`, and updates `candidate_store.json`,
`experiment_tree.json`, `automated_review.json`, and
`candidate_evidence/candidate_evidence_pack.json`.

Neural candidate implementation and review should use the repo-local skills in
`.cursor/skills/ts1-neural-candidate-implementer/`,
`.cursor/skills/candidate-mechanism-reviewer/`,
`.cursor/skills/discovery-evidence-curator/`, and
`.cursor/skills/gate-runtime-calibrator/`. Trainable checkpoint runs should use
`.cursor/skills/trainable-policy-orchestrator/`. These skills are operational
guardrails for preserving the selected representation, rejecting mechanism
drift, refreshing evidence before the next planning turn, and keeping runtime
diagnostics from suppressing meaningful policies.

Promotion review workflow, long-running:

The production promotion review target uses the hidden promotion seed bundle in
`configs/discovery/baseline.yaml`, baseline and trivial-policy comparisons, KPI
review, analysis artifacts, and redaction checks. Keep it out of the everyday
smoke tier. Reduced fixture configs are for tests only.

```bash

# Run one explicit held-out promotion gate before building promotion material.
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --max-candidates 21 \
  --max-workers 1 \
  --gate held_out_promotion \
  --single-gate \
  --resume

# Refresh analysis and solution memory after the promotion-split evidence.
uv run inventory-lab discover-analyze artifacts/discovery/ts1_run \
  --all-evaluated \
  --nat-workflow-config configs/discovery/nat/analyze.yaml

# Inspect the bounded analysis context consumed by NAT.
uv run python -c "import json; from pathlib import Path; p=Path('artifacts/discovery/ts1_run/analysis_evidence/analysis_evidence_pack.json'); d=json.loads(p.read_text()); print(d['evidence_pack_hash']); print(d['budget_report'])"

# Select the single candidate with typed promotion-review eligibility. This
# shell capture is for terminal use only; UI promotion selection must use the
# resolver-backed selection event rather than captured stdout as truth.
DISCOVERY_CANDIDATE_NODE_ID=$(uv run inventory-lab discover-select-candidate \
  artifacts/discovery/ts1_run \
  --eligibility promotion-reviewed \
  --format id)

# Build a human-review package for a promotion-evaluated candidate. The package
# may be blocked; that is a valid artifact-backed review outcome, not approval.
uv run inventory-lab discover-promote \
  artifacts/discovery/ts1_run \
  "$DISCOVERY_CANDIDATE_NODE_ID" \
  --nat-workflow-config configs/discovery/nat/promote.yaml \
  --allow-blocked

# Optional deterministic rejection for unresolved promotion findings.
uv run inventory-lab discover-human-decision \
  artifacts/discovery/ts1_run \
  "$DISCOVERY_CANDIDATE_NODE_ID" \
  --decision rejected \
  --reviewer local_reviewer \
  --rationale "Rejected until promotion findings are resolved by human review."
```

Do not put accepted human decisions in unattended workflows. Accepted decisions
require deterministic review eligibility, a promotion-review artifact reference,
and explicit human action after reviewing the package; `record_human_decision`
enforces those prerequisites.

Discovery outputs include:

- `baseline/baseline_evidence_pack.json`
- immutable `ideas/*.json` archives and the live `ideas/index.jsonl` catalog
- `selector/*.json`
- `candidate_evidence/candidate_evidence_pack.json`
- `context/context_pack.json`
- `analysis_evidence/analysis_evidence_pack.json`
- `prompts/*.md` and `prompts/*.json`
- `task_packets/*.json`
- `reviews/*.json`
- `nat/traces/*.jsonl`
- `candidate_store.json`
- `journal.jsonl`
- `manifest.json`
- `discovery_gate_catalog.json`
- `search_controller.json`
- `experiment_tree.json`
- `automated_review.json`
- `run_summary.json`
- `throughput_summary.json`
- `analysis_summary.json`
- `solution_database.jsonl` and `solution_database_index.json`
- `human_decisions/*.json` when explicit human decisions are recorded
- per-candidate `score.json`, `candidate_record.json`,
  `evaluation_diagnosis.json`, and `manifest.json`
- per-gate `gates/*.json` when cascade gate artifacts are emitted
- per-candidate `analysis_report.json` and `report.md`
- promotion `champion_review.json` and `champion_pr.md`

For operator inspection, treat append-only archives as provenance and bounded
packs as NAT working context. Inspect `context/context_pack.json` before
candidate planning and `analysis_evidence/analysis_evidence_pack.json` before
analysis. Each pack exposes a hash (`context_pack_hash` or
`evidence_pack_hash`), `budget_report` entries with item, character, byte,
inclusion-reason, and omitted-count accounting, and a `redaction_audit` showing
hidden promotion seeds, hidden stress paths, and per-seed promotion traces are
absent. NAT traces, run summaries, prompts, task packets, and analysis reports
should cite the relevant pack hash instead of rebuilding context from raw
`score.json`, review, candidate-record, or solution-database history.

The first serious ranking target is TS1 (`test_structure_1`). The
`baseline_structure` scenario is a cheap smoke diagnostic; TS2 is a scaled
finalist or stress gate wired as `ts2_scaled_stress` in the default discovery
config. TS1 representation claims should stay limited until the baseline
calibration and observation-schema readiness notes in
[`docs/future-work.md`](docs/future-work.md) are resolved or explicitly accepted
by human review.

For discovery details, see
[`docs/algorithmic-discovery/discovery-subsystem.md`](docs/algorithmic-discovery/discovery-subsystem.md),
[`docs/discovery_operations.md`](docs/discovery_operations.md),
[`docs/agent_roles_and_routing.md`](docs/agent_roles_and_routing.md) for canonical agent policy/routing, and
[`docs/multi-agent-architecture.md`](docs/multi-agent-architecture.md) for the
NAT technical architecture appendix.

## Discovery Loop Console

The Dash artifact browser includes a launch-capable Discovery Loop Console for
the documented discovery workflow tiers:

```bash
uv run inventory-lab artifact-browser artifacts --port 8051
```

The console is downstream of persisted artifacts. It can render previews,
collect explicit approval, launch documented CLI commands, reattach to durable
runner reservations, cancel running batch steps, stop dashboard services, and
show typed output validation. It cannot approve candidates, edit discovery
configs, hide blockers, expose hidden promotion seeds, or establish promotion
readiness without evaluator artifacts and human review.

Console workflow tiers:

| Tier | Console workflow | Artifact authority |
| --- | --- | --- |
| Smoke | Review `builtin:no_order`, then run the `baseline_smoke` single gate. | `reviews/*.json`, `score.json`, `candidate_record.json`, and `resolved_config.json`; non-ranking wiring evidence only. |
| TS1 step-through | Create TS1 baseline evidence, suggest ideas, plan explicit idea selections, implement a selected task packet, and analyze evaluated candidates. | Ranking-eligible `baseline/baseline_evidence_pack.json`, live `ideas/index.jsonl`, `context/context_pack.json`, task packets, OpenCode handoff records, evaluator scores, `analysis_evidence/analysis_evidence_pack.json`, and solution memory. |
| TS1 runner | Run or resume the artifact-backed discovery controller with optional explicit overrides. | `candidate_store.json`, `journal.jsonl`, `experiment_tree.json`, `run_summary.json`, and `throughput_summary.json`; UI launch state is provenance only. |
| TS2 stress | Run `discover-evaluate --gate ts2_scaled_stress --single-gate` for a selected finalist. | TS2 stress `score.json`, `candidate_record.json`, and resolved configs; TS2 evidence is requested explicitly. |
| Promotion review | Run held-out promotion, refresh analysis, resolve one promotion-reviewed candidate, build a package, and record an explicit human decision. | Promotion-split evaluator evidence, baseline/trivial comparisons, `champion_review.json`, `champion_pr.md`, redaction checks, and a manual `human_decisions/*.json` record. |

Preview controls preserve config defaults. Optional CLI flags such as
`--max-candidates`, `--max-workers`, `--resume`, and gate overrides are omitted
unless the user explicitly sets them or the console blueprint requires a safety
flag like `--single-gate` for TS2 and held-out promotion cards.

Approved launches reserve durable state before spawning under
`<artifact_root>/ui_launches/<launch_id>/`. `latest_state.json` is the
reattachable runner state, `events.jsonl` is the append-only event log, and
`process.pid` appears after spawn. Batch launches use two collision checks:
the UI reservation lock for the intended output root, then a pre-spawn freshness
probe for active CLI sentinels, recent journal writes, in-progress experiment
nodes, and journal rewinds. Dashboard launches are service-kind records with
`service_endpoint`, health, and stop state; they do not write an output root or
participate in batch expected-output checks.

Promotion-aware command previews, stdout/stderr tails, promotion packages, and
UI-managed persistence are redacted and hidden-seed leak scanned before display.
The sealed `replay_command` remains in the reservation for exact reruns and is
not rendered as the display command.

Manual UI smoke evidence should be recorded only by an operator who can verify
the actual environment: visible GPU hardware for GPU-sensitive claims plus NAT
credentials, `inf_key`, workflow configs, OpenCode, run traces, model telemetry,
output summaries, and required reviews for NAT/OpenCode-backed steps. When any
external contract is missing, record the missing contract rather than simulated
evidence.

## Researcher Workflow

A typical researcher path through the repo:

1. Read the current phase and governing rules before changing discovery,
   simulator-facing, or agent-facing code.

   ```bash
   sed -n '1,120p' PLAN.md
   sed -n '1,180p' docs/agent_governance.md
   ```

2. Set up the GPU environment and validate imports.

   ```bash
   uv sync --extra dev
   nvidia-smi -L
   uv run python -c "import torch; print(torch.cuda.is_available())"
   ```

3. Validate the experiment config.

   ```bash
   uv run inventory-lab validate configs/experiments/baseline_experiment.yaml
   ```

4. Establish a simulator-owned baseline for training/evaluation work.

   ```bash
   uv run inventory-lab baseline configs/experiments/baseline_experiment.yaml \
     --output-dir artifacts/eval_runs
   ```

5. Train or select a policy.

   ```bash
   uv run inventory-lab train configs/experiments/baseline_experiment.yaml
   ```

6. Evaluate the policy against simulator-owned KPIs.

   ```bash
   uv run inventory-lab evaluate configs/experiments/baseline_experiment.yaml \
     --checkpoint runs/my_run/checkpoint_000050.pt \
     --output-dir artifacts/eval_runs
   ```

7. Inspect artifacts, manifests, gate catalogs, and dashboards.

   ```bash
   uv run inventory-lab dashboard artifacts/eval_runs/<experiment_name>/<timestamp>
   uv run inventory-lab artifact-browser artifacts
   ```

8. For everyday discovery validation, run the smoke tier. This checks the
   discovery docs guardrail and a cheap reviewed built-in candidate gate without
   full TS1 search or hidden promotion budgets.

   ```bash
   uv run python scripts/check_discovery_docs.py

   uv run inventory-lab discover-review configs/discovery/baseline.yaml \
     --candidate builtin:no_order \
     --task-packet-id legacy_direct_evaluate \
     --output artifacts/discovery/smoke/reviews/builtin_no_order_review.json

   uv run inventory-lab discover-evaluate configs/discovery/baseline.yaml \
     --candidate builtin:no_order \
     --gate baseline_smoke \
     --single-gate \
     --output artifacts/discovery/smoke/evaluations/builtin_no_order
   ```

9. Use the TS1 search workflow when you want the configured loop to write
   baseline evidence, NAT planning artifacts, candidate evaluations, analysis
   reports, run manifests, and append-only search controller history.

   ```bash
   uv run inventory-lab discover-baseline configs/discovery/baseline.yaml \
     --output artifacts/discovery/ts1_run \
     --gate ts1_search_ranking

   uv run inventory-lab discover-suggest configs/discovery/baseline.yaml \
     --output artifacts/discovery/ts1_run \
     --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json \
     --nat-workflow-config configs/discovery/nat/suggest.yaml

   # --interactive is terminal-only. UI launch previews use explicit
   # --idea-id selections and must reject terminal interactive mode.
   uv run inventory-lab discover-plan-candidates configs/discovery/baseline.yaml \
     --run-dir artifacts/discovery/ts1_run \
     --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json \
     --interactive \
     --nat-workflow-config configs/discovery/nat/plan_candidates.yaml

   DISCOVERY_TASK_PACKET=$(uv run python -c "import sys; from pathlib import Path; packets=sorted(Path('artifacts/discovery/ts1_run/task_packets').glob('task_*.json')); len(packets) == 1 or sys.exit(f'expected exactly one task packet, found {len(packets)}'); print(packets[0].name)")

   uv run inventory-lab discover-implement-candidate configs/discovery/baseline.yaml \
     --run-dir artifacts/discovery/ts1_run \
     --task-packet "$DISCOVERY_TASK_PACKET" \
     --gate ts1_search_ranking

   uv run inventory-lab discover-run configs/discovery/baseline.yaml \
     --output artifacts/discovery/ts1_run \
     --max-candidates 100 \
     --max-workers 1 \
     --resume

   uv run inventory-lab discover-analyze artifacts/discovery/ts1_run \
     --all-evaluated \
     --nat-workflow-config configs/discovery/nat/analyze.yaml
   ```

   Before resuming or triaging failures, inspect `manifest.json`,
   `search_controller.json`, `run_summary.json`, `throughput_summary.json`, and
   `discovery_gate_catalog.json`. Also inspect `ideas/index.jsonl`,
   `candidate_evidence/candidate_evidence_pack.json`,
   `context/context_pack.json`, and
   `analysis_evidence/analysis_evidence_pack.json` for hash citations,
   budget reports, redaction audits, inclusion reasons, and omitted-count
   summaries before assuming context is missing.

   For trainable/checkpoint search, run `discover-trainable-checkpoint` with
   the ranking-quality `trainable.ts1_ranking_training` budget rather than
   `trainable_smoke` before making TS1 ranking claims.

10. Run TS2 finalist stress evidence explicitly when the claim depends on
    scaled behavior. Omitting `--gate` remains TS1 search ranking.

    ```bash
    uv run inventory-lab discover-evaluate configs/discovery/baseline.yaml \
      --candidate builtin:no_order \
      --gate ts2_scaled_stress \
      --output artifacts/discovery/ts1_run/ts2_stress/builtin_no_order
    ```

11. Treat promotion review as a separate long-running target. Prepare promotion
    material only for artifact-backed candidates after analysis, solution-memory
    updates, held-out evidence, baseline and trivial-policy comparisons, KPI
    guardrail review, reproducibility checks, ablations, and redaction checks.
    Reduced fixture configs are for tests only; production promotion review uses
    the hidden promotion seed bundle in `configs/discovery/baseline.yaml`.

    ```bash
    uv run inventory-lab discover-run configs/discovery/baseline.yaml \
      --output artifacts/discovery/ts1_run \
      --max-candidates 21 \
      --max-workers 1 \
      --gate held_out_promotion \
      --single-gate \
      --resume

    uv run inventory-lab discover-analyze artifacts/discovery/ts1_run \
      --all-evaluated \
      --nat-workflow-config configs/discovery/nat/analyze.yaml

    # Terminal shell capture only; UI promotion selection must come from the
    # resolver-backed selection event, not captured stdout.
    DISCOVERY_CANDIDATE_NODE_ID=$(uv run inventory-lab discover-select-candidate \
      artifacts/discovery/ts1_run \
      --eligibility promotion-reviewed \
      --format id)

    uv run inventory-lab discover-promote artifacts/discovery/ts1_run \
      "$DISCOVERY_CANDIDATE_NODE_ID" \
      --nat-workflow-config configs/discovery/nat/promote.yaml \
      --allow-blocked

    uv run inventory-lab discover-human-decision \
      artifacts/discovery/ts1_run "$DISCOVERY_CANDIDATE_NODE_ID" \
      --decision rejected \
      --reviewer local_reviewer \
      --rationale "Rejected until promotion findings are resolved by human review."
    ```

    Never record accepted decisions from unattended automation. Acceptance
    requires deterministic promotion-review eligibility, a promotion-review
    artifact reference, and an explicit human action after package review.

When writing up results, cite `manifest.json`, `discovery_gate_catalog.json`,
resolved configs, code revision, seed summaries, hardware, baseline and
trivial-policy comparisons, KPI decomposition, runtime/memory, prompts, traces,
reports, validation commands, and artifact paths. Do not use hidden promotion
seed IDs or hidden stress details in future candidate prompts.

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
| [`docs/agent_roles_and_routing.md`](docs/agent_roles_and_routing.md) | Canonical agent policy, remote model routing, and NAT/OpenCode boundaries |
| [`docs/multi-agent-architecture.md`](docs/multi-agent-architecture.md) | NAT technical architecture appendix, diagrams, artifact schemas, and CLI/config integration |
| [`docs/algorithmic-discovery/discovery-subsystem.md`](docs/algorithmic-discovery/discovery-subsystem.md) | Discovery candidate APIs, evaluator artifacts, seed policy, TS1/TS2 gates, promotion |
| [`docs/discovery_operations.md`](docs/discovery_operations.md) | Unattended discovery runs, resumes, failure triage, and promotion handoff |
| [`docs/researcher_ui_contract.md`](docs/researcher_ui_contract.md) | Researcher cockpit contract, artifact inventory, seed redaction, UI boundaries |
| [`docs/config_schema.md`](docs/config_schema.md) | Config schema and modeling-contract guidance |
| [`docs/data_contract.md`](docs/data_contract.md) | Node/SKU mappings, supplier model, broadcasting rules |
| [`docs/simulator_tests.md`](docs/simulator_tests.md) | Simulator test layers and acceptance guidance |
| [`docs/multi_node.md`](docs/multi_node.md) | Multi-node DDP runbook |
| [`docs/future-work.md`](docs/future-work.md) | Known limitations and deferred validation/modeling/performance work |
| [`docs/README.md`](docs/README.md) | Documentation index |

## License

Proprietary
