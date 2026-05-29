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
- Run configured-agent-runtime policy discovery, where agents produce
  schema-valid artifacts and the evaluator promotes only simulator-backed
  evidence. Deep Agents is the production runtime; NAT/OpenCode remain legacy
  compatibility paths for historical replay and tests.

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

Deep Agents is the production agent runtime for discovery commands and the
candidate harness. Runtime packages are managed by `uv.lock`; model credentials
come from the configured environment variables, currently `inf_key` for the
default NVIDIA Inference API profiles. Keep credentials in the environment or a
local `.env` file and do not print their values:

```bash
uv sync --extra dev
uv run python scripts/smoke_deep_agents.py --metadata-only
uv run python scripts/smoke_deep_agents.py --env-file .env --role nano
```

Legacy compatibility note: OpenCode is an external CLI used only by historical
OpenCode-backed candidate harness paths. It is not a production requirement for
Deep Agents discovery commands. Install or authenticate OpenCode separately only
when intentionally replaying legacy compatibility paths; never use
`--dangerously-skip-permissions`.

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

`scripts/train.sh` is the canonical launcher. It reads
`configs/runtime/compute.yaml` and dispatches the right runner based on the
configured compute device:

| `compute.device` | Visible GPUs | Dispatch |
| --- | --- | --- |
| `cpu` | n/a | single-process `inventory-lab train` (CPU) |
| `cuda:N` | n/a | single-process `inventory-lab train` pinned to GPU `N` |
| `cuda` | 1 | single-process `inventory-lab train` on the visible GPU |
| `cuda` | G > 1 | `torchrun --standalone --nproc_per_node=G -m inventory_lab.cli train` |

Under multi-GPU dispatch the launcher additionally requires the experiment's
simulator config basename to contain `multigpu`. Single-GPU simulator configs
size `num_envs` for one rank, so running them under `torchrun
--nproc_per_node=G` would silently shard the per-rank workload to 1/G of the
documented value. The launcher refuses that fallback and points at the
matching `*_multigpu_*_experiment.yaml`. To run on one specific GPU instead,
set `device: cuda:N` in [`configs/runtime/compute.yaml`](configs/runtime/compute.yaml).

```bash
# Validate config before GPU allocation.
uv run inventory-lab validate configs/experiments/baseline_experiment.yaml

# Compute-aware launch (CPU, 1-GPU, or all-GPU DDP based on compute.yaml).
scripts/train.sh configs/experiments/baseline_experiment.yaml

# Multi-GPU run: requires compute.device=cuda and a *_multigpu_*_experiment.yaml.
scripts/train.sh configs/experiments/ts1_multigpu_fast_experiment.yaml

# Forwarded args (e.g. resume) work the same way.
scripts/train.sh configs/experiments/ts1_experiment.yaml --resume-from runs/my_run

# Preview the dispatch without launching anything.
scripts/train.sh --dry-run configs/experiments/ts1_multigpu_fast_experiment.yaml
```

The launcher is a thin dispatcher; the underlying entry points remain the
authoritative commands and can still be invoked directly when you need to
override the dispatcher's choice (e.g. a multi-node `torchrun` per
[`docs/multi_node.md`](docs/multi_node.md), or pinning a non-default
`nproc_per_node`):

```bash
# Manual single-node DDP across G GPUs (used by the launcher under device: cuda
# with G > 1; also useful when you want a specific G).
uv run torchrun --standalone --nproc_per_node=G -m inventory_lab.cli train \
  configs/experiments/ts1_multigpu_fast_experiment.yaml

# Direct single-process invocation (used by the launcher under device: cpu,
# device: cuda:N, or device: cuda with one visible GPU).
uv run inventory-lab train configs/experiments/baseline_experiment.yaml
```

Training outputs include checkpoints, manifests, TensorBoard logs, and MLflow
runs. Training metrics are useful diagnostics, but policy claims should be based
on evaluator rollouts and baseline comparisons, not loss curves alone.

> Discovery's trainable-checkpoint stage (`inventory-lab
> discover-trainable-checkpoint`) owns its own compute-aware launch. With
> `compute.device: cuda`, multiple visible GPUs, and a
> `*_multigpu_*_experiment.yaml`, it launches `torch.distributed.run` for the
> training stage and records `distributed_training` plus the actual rank count
> in evaluator-owned artifacts. Do not wrap discovery commands with
> `scripts/train.sh`; use `--training-experiment` to choose the single-GPU or
> multi-GPU training budget.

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

Agent model routing is config-first. Production profiles come from
`configs/discovery/deep_agents/*.yaml`; legacy NAT/OpenCode compatibility
profiles remain available only for historical replay. The default profiles use
the NVIDIA Inference API with credentials from `inf_key`; traces record model
metadata, not credential values.

| Agent | Default model | Role |
| --- | --- | --- |
| Baseline Steward | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` in the full loop; standalone suggestion uses `nvidia/nvidia/nemotron-3-super-v3` | Reads baseline and discovery artifacts, produces seed-redacted context, and keeps hidden promotion details out of prompts. |
| Hypothesis Agent | `nvidia/nvidia/nemotron-3-super-v3` | Proposes seed-redacted `IdeaRecord` artifacts; it does not patch code or change simulator semantics. |
| Selector Agent | `nvidia/nvidia/nemotron-3-super-v3` | Chooses candidate plans from ideas, score summaries, diversity, near misses, and failure context. |
| Prompt Agent | `nvidia/nvidia/nemotron-3-super-v3` | Writes versioned, seed-redacted prompt artifacts from approved artifact IDs. |
| Coding Task Packet Agent | `nvidia/nvidia/nemotron-3-super-v3` | Converts selected ideas and prompts into `CodingTaskPacket` artifacts for candidate-local implementation. |
| Candidate Implementer | `openai/openai/gpt-5.5` through the repo-owned Deep Agents candidate harness, or a human-approved manual path | Implements candidate-local code/config under the allowed mutation surface; it cannot edit simulator, evaluator, graph/config, reward, cost, KPI, seed, or promotion logic. |
| Code Review Agent | `openai/openai/gpt-5.5` | Writes review records and surfaces static/API risks before evaluator execution; it cannot waive hard gates. |
| Evaluation Orchestrator | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` through the steward profile | Records evaluator command intent and gate requests; the simulator-owned evaluator performs scoring. |
| Analysis Agent | `nvidia/nvidia/nemotron-3-super-v3` | Drafts analysis reports from bounded analysis evidence packs that cite score, review, selector, experiment-tree, and solution-memory artifacts by hash. |
| Promotion Drafter | `nvidia/nvidia/nemotron-3-super-v3` | Drafts champion review and PR material from redacted evidence for human review only. |

## Multi-Agent Policy Discovery

Algorithmic discovery is an offline policy-search loop around the evaluator:

```text
prompt or mutation -> candidate -> evaluator -> artifacts -> selector -> next prompt or mutation
```

Discovery-agent workflows run through the configured agent runtime. Deep Agents
is the production runtime; NAT/OpenCode references are historical compatibility
surfaces unless explicitly labeled legacy. Agents may propose ideas, select
hypotheses, write prompts, create `CodingTaskPacket` artifacts, request local
review/evaluation, write analysis reports, and draft promotion material.
Discovery commands that require agent-authored outputs fail closed when runtime
execution, succeeded traces, redaction checks, or schema-valid artifacts are
missing.

`discover-run` combines Deep Agents-authored planning and analysis artifacts
with a deterministic search controller. Evaluator and runner executions write
`manifest.json` plus `discovery_gate_catalog.json` so runs can be resumed,
triaged, and rerun from artifacts without chat history.

The simulator, rollout, training, evaluator, and baseline paths remain
agent-runtime-free.
Agents may not change simulator semantics, see hidden promotion seed IDs, approve
champions, or run in simulator/training/evaluator hot paths.

The first ranking target is TS1. The revised discovery study target is 10
completed neural-network candidates on TS1, where neural-network candidates are
`centralized_mlp`, `decentralized_mlp`, or `gnn_policy` candidates backed by an
actual NN implementation path such as `agent_candidate`, a trainable
module, or a trained checkpoint. Omitting `--gate` on `discover-evaluate`
selects the TS1 search gate; TS2 evidence is requested explicitly with
`--gate ts2_scaled_stress` for every TS1-passing NN candidate, unless the final
report cites an artifact-backed exclusion reason.

Conceptually, the workflow cycles through artifact-backed planning, candidate
implementation, simulator-backed evaluation, and analysis. The configured
agent runtime writes and reads orchestration artifacts; the evaluator owns
rollouts, metrics, gates, and final business-objective evidence.

```mermaid
flowchart LR
    H["Researcher intent<br/>configs, budgets,<br/>review criteria"]
    B["Baseline evidence<br/>seed-redacted context"]
    N["Deep Agents workflow<br/>ideas, selection,<br/>prompts, task packets"]
    C["Candidate implementation<br/>candidate-local code/config"]
    E["Simulator-owned evaluator<br/>TS1 gates and<br/>TS2 pass-through"]
    A["Reproducible artifacts<br/>score, manifest,<br/>gate catalog, journal"]
    S["Analysis and selection<br/>solution memory"]
    P["Promotion package<br/>human review only"]

    H --> B --> N --> C --> E --> A --> S
    S --> N
    S --> P
    P --> H
```

The runnable end-to-end workflow lives in [`## Discovery Workflow`](#discovery-workflow)
below. Evidence tiers describe what kind of evidence each part of that workflow
produces and which claims it can back:

| Tier | Evidence purpose | Expected runtime and hardware | Candidate budget | Hidden boundary |
| --- | --- | --- | --- | --- |
| Discovery smoke | Cheap docs, review, and baseline wiring diagnostics only. | Minutes on CPU or a single visible GPU. | One reviewed built-in candidate and the `baseline_smoke` single gate. | No hidden promotion gates; not ranking evidence. |
| TS1 10-NN study | Ranking-eligible TS1 planning, full TS1 training/evaluation, and baseline/trivial comparisons for 10 completed NN candidates. | GPU-visible run, typically hours per complete study batch. | 10 completed NN candidates; persisted resolver artifacts enforce this count rather than `discover-run --max-candidates` alone. | Candidate-visible search/validation summaries only; no hidden promotion seeds. |
| Trainable/checkpoint search | Checkpoint-backed neural-policy evidence. | GPU training, commonly multi-hour per candidate for ranking-quality budgets. | Use `trainable.ts1_ranking_training`; smoke checkpoint wiring remains non-ranking. | Training curves and checkpoint hashes are visible; promotion seeds stay hidden. |
| TS2 pass-through | Scaled stress evidence for every TS1-passing NN candidate, or a typed artifact-backed exclusion. | TS2 runs are explicitly requested and may require single-GPU smoke or multi-GPU budgets. | Candidate set is resolved from TS1 score and candidate-record artifacts by `discover-ts2-pass-through`; one-candidate selector output is compatibility-only. | Hidden promotion seeds remain redacted; TS2 stress details stay out of candidate prompts. |
| Final report and promotion review | Durable findings report first; optional deterministic held-out package for human review after enough evidence exists. | Report generation is artifact-bound; promotion is long-running and GPU-visible. | Winner, no-winner, no-TS1-passer, and no-TS2-passer outcomes are valid when evidence is complete. | Hidden held-out and champion gates remain redacted and human-reviewed. |

The fenced bash block consumed by
`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md` lives under
[Runnable discovery workflow](#runnable-discovery-workflow) inside
[Discovery Workflow](#discovery-workflow). It is kept literal for unattended
repair runs: no placeholders, no pipes, and no shell chaining.

For discovery details, see
[`docs/algorithmic-discovery/discovery-subsystem.md`](docs/algorithmic-discovery/discovery-subsystem.md),
[`docs/discovery_operations.md`](docs/discovery_operations.md),
[`docs/agent_roles_and_routing.md`](docs/agent_roles_and_routing.md) for
canonical agent policy/routing, and
[`docs/multi-agent-architecture.md`](docs/multi-agent-architecture.md) for the
Deep Agents architecture and legacy compatibility appendix.

## Discovery Workflow

The workflow trains and evaluates 10 completed NN candidates on TS1, evaluates
every TS1-passing NN candidate on TS2 or records an artifact-backed exclusion,
and writes a final findings report from persisted artifacts. The report must
state whether any candidate outperformed the configured `(s, S)` baseline, but
`(s,S)` outperformance is a reported research metric rather than the binary
skill success condition. A no-winner, no-TS1-passer, or no-TS2-passer result is
a completed workflow outcome when the report cites complete artifact evidence.

### Contract diagnostic preflight

The lightweight preflight command is:

```bash
uv run inventory-lab discover-contract-check \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/contract_checks/ts1_contract_preflight.json
```

Its full contract and owner map are defined in
[`docs/algorithmic-discovery/discovery-subsystem.md`](docs/algorithmic-discovery/discovery-subsystem.md#contract-diagnostic-preflight).
The command takes one required `<discovery-yaml>` argument, optional
`--run-dir <path>` and `--output <path>` arguments, and `--format human|json`
for stdout. Without `--run-dir`, the default is an offline check of README workflow parsing.
The static pass also covers validated discovery config target fields,
prompt/task-packet contracts, runtime-neutral candidate workspace constants, TS2
pass-through artifact contracts, and final-report blocked inputs. `--output`
writes the JSON diagnostic report; the runnable workflow writes
`artifacts/discovery/contract_checks/ts1_contract_preflight.json` before any
candidate generation or evaluator work. Stdout defaults to a short human
summary unless `--format json` is selected.

The command is a preflight and diagnostic aid only. It does not replace the
README sequence, evaluator evidence, TS2 pass-through, promotion review, or
artifact-backed final findings, and it does not generate candidates, invoke
agent runtimes or candidate harnesses, run evaluator workloads, run TS1 or TS2,
select candidates, or generate the final report.

Exit-code semantics are stable: `0` means the command ran and found no `error`
or `fatal` contract diagnostics, `1` means contract diagnostics were found, `2`
means invalid invocation or unreadable required input, and `3` means the
preflight itself failed before producing a valid report. Diagnostic records
always include `code`, `severity`, `classification_impact`,
`missing_or_invalid_field`, `producer`, `consumer`, `owning_contract`,
`path_or_command`, and `redacted_remediation_hint`; hints must not expose hidden
seed IDs, hidden stress details, credentials, or unredacted generated telemetry.

### Targeted workflow validation

Use the deterministic generated-candidate slice below when repeated blocks point
at Deep Agents candidate-harness implementation, generated-candidate handoff,
static/interface validation, runtime hot-path timing, or contract-check
diagnostics:

```bash
uv run python -m pytest tests/regression/test_discovery_candidate_harness.py::test_deep_agents_neural_candidate_reaches_runtime_hot_path_gate -q
```

This is fixture-backed; it does not run live model generation, TS2 stress,
champion bakeoff, promotion review, or long discovery. The passing path loads a
TS1 neural candidate with `ts1_neural_implementation_contract` and
`candidate_metadata_template` metadata, validates `candidate_harness_run_record`
and `candidate_workspace_summary`, then reaches `runtime_hot_path_gate.json`
through the evaluator-owned `runtime_gpu_hot_path` gate. Rejected-path
`repair_context` records name `candidate_to_baseline_ratio`,
`max_act_time_ratio`, `device`,
`timing_source`, `gpu_synchronization_evidence`, `candidate_source_path`, and
`owning_contract` without exposing hidden seeds, hidden stress details,
credentials, repo-local skill bodies, or generated artifact dumps.

Triage order is: run `discover-contract-check`, inspect the candidate-harness
run record and workspace summary, inspect pre-handoff static validation, then
use `runtime_hot_path_gate.json` and `evaluation_diagnosis.json`. The
no-direct-skill-access boundary still applies: Deep Agents receives only owned
prompt, task-packet, schema, and evidence-pack artifacts, never repo-maintainer
runbook paths or bodies. Forbidden non-fixes include widening allowlists,
weakening validators, hard-coding runtime ratios, patching generated candidate
artifacts in place, adding CPU rollout fallbacks, exposing hidden seeds or
credentials, or treating CPU timing diagnostics as CUDA evidence.

### Runnable discovery workflow

The fenced bash block below is the authoritative command sequence consumed by
[`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`](.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md).
It is kept literal for unattended repair runs: no placeholders, no pipes, and
no shell chaining.

```bash
# Discovery smoke tier - validate docs, review, and baseline wiring
# before any expensive run.

# Check discovery documentation and retired namespace guardrails.
uv run python scripts/check_discovery_docs.py

# Run the offline contract preflight before any command creates or evaluates
# candidates. Hard diagnostics stop the workflow before long discovery work.
uv run inventory-lab discover-contract-check \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/contract_checks/ts1_contract_preflight.json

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

# Establish an agent-runtime-free baseline evidence pack for discovery prompts and gates.
uv run inventory-lab discover-baseline \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --gate ts1_search_ranking

# Ask the configured Deep Agents runtime to produce seed-redacted ideas.
uv run inventory-lab discover-suggest \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json \
  --agent-workflow-config configs/discovery/deep_agents/suggest.yaml

# Ask Deep Agents to select ideas and write prompt/task-packet artifacts.
# --interactive is terminal-only; repair automation adapts this to one explicit
# --idea-id.
uv run inventory-lab discover-plan-candidates \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json \
  --interactive \
  --agent-workflow-config configs/discovery/deep_agents/plan_candidates.yaml

# Capture the single task packet written by the selected idea.
DISCOVERY_TASK_PACKET=$(uv run python -c "import sys; from pathlib import Path; packets=sorted(Path('artifacts/discovery/ts1_run/task_packets').glob('task_*.json')); len(packets) == 1 or sys.exit(f'expected exactly one task packet, found {len(packets)}'); print(packets[0].name)")

# Convert one selected task packet into reviewed candidate-local code.
uv run inventory-lab discover-implement-candidate \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --task-packet "$DISCOVERY_TASK_PACKET" \
  --gate ts1_search_ranking

# Train one checkpoint-backed centralized MLP candidate at the ranking-eligible
# TS1 stage and register its evaluator-owned checkpoint evidence.
uv run inventory-lab discover-trainable-checkpoint \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --training-experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --stage ts1_ranking_training

# Inspect the bounded planning context consumed by the agent runtime.
uv run python -c "import json; from pathlib import Path; p=Path('artifacts/discovery/ts1_run/context/context_pack.json'); d=json.loads(p.read_text()); print(d['context_pack_hash']); print(d['budget_report'])"

# Run the configured Deep Agents discovery loop.
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --max-candidates 10 \
  --max-workers 1 \
  --resume

# Analyze retained candidates and append solution memory.
uv run inventory-lab discover-analyze artifacts/discovery/ts1_run \
  --all-evaluated \
  --agent-workflow-config configs/discovery/deep_agents/analyze.yaml

# TS2 pass-through - collect scaled-stress evidence for every TS1
# passing NN candidate, or record artifact-backed exclusions.
uv run inventory-lab discover-ts2-pass-through \
  configs/discovery/baseline.yaml \
  artifacts/discovery/ts1_run \
  --output artifacts/discovery/ts1_run/ts2_stress

# Final findings report contract and optional promotion status evidence.
# The final report is generated from persisted artifacts and records winner,
# no-winner, no-passer, or blocked classifications without requiring baseline
# outperformance as a generation precondition.

# Compatibility selector for downstream one-candidate review surfaces only.
# TS2 pass-through evidence is produced by discover-ts2-pass-through above.
DISCOVERY_FINALIST_CANDIDATE_REF=$(uv run inventory-lab discover-select-candidate \
  artifacts/discovery/ts1_run \
  --eligibility ts2-finalist \
  --format candidate-ref)

# Run explicit held-out promotion evidence only as optional promotion-status
# input for the final report; promotion remains human-reviewed.
uv run inventory-lab discover-run configs/discovery/baseline.yaml \
  --output artifacts/discovery/ts1_run \
  --max-candidates 10 \
  --max-workers 1 \
  --gate held_out_promotion \
  --single-gate \
  --resume

# Refresh analysis and solution memory after the promotion-split evidence.
uv run inventory-lab discover-analyze artifacts/discovery/ts1_run \
  --all-evaluated \
  --agent-workflow-config configs/discovery/deep_agents/analyze.yaml

# Inspect the bounded analysis context consumed by the agent runtime.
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
  --agent-workflow-config configs/discovery/deep_agents/promote.yaml \
  --allow-blocked

# Generate the durable artifact-backed final report.
uv run inventory-lab discover-final-report \
  configs/discovery/baseline.yaml \
  artifacts/discovery/ts1_run \
  --output artifacts/discovery/ts1_run/final_report
```

### Trainable checkpoint tier

The runnable workflow includes the ranking-eligible trainable checkpoint command
because unattended discovery must be able to train and register a
checkpoint-backed neural candidate. Use this tier description when operating the
trainable stage directly or triaging its artifacts. The cheap `trainable_smoke`
stage proves checkpoint wiring only. TS1 ranking claims require the configured
`ts1_ranking_training` stage, checkpoint hashes, training config hashes, and a
normal evaluator score against the configured baselines. The same command is:

```bash
uv run inventory-lab discover-trainable-checkpoint \
  configs/discovery/baseline.yaml \
  --run-dir artifacts/discovery/ts1_run \
  --training-experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
  --stage ts1_ranking_training
```

The workflow derives a trainable-only discovery config, runs the stage gate in
single-gate mode so the ranking checkpoint is trained once, writes
`trainable_checkpoints/<candidate_id>/workflow.json`, creates a reusable
`checkpoint_candidate.py`, and updates `candidate_store.json`,
`experiment_tree.json`, `automated_review.json`, and
`candidate_evidence/candidate_evidence_pack.json`.

### Discovery outputs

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
- `deep_agents/traces/*.jsonl`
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
- TS2 pass-through `ts2_stress/ts2_pass_through_manifest.json`,
  `ts2_stress/ts2_pass_through_resolution.json`, and per-candidate
  `ts2_pass_through_result.json` records
- per-candidate `analysis_report.json` and `report.md`
- `final_report/final_findings_report.json` and
  `final_report/final_findings_report.md`
- promotion `champion_review.json` and `champion_pr.md` when optional
  promotion review is attempted

For operator inspection, treat append-only archives as provenance and bounded
packs as agent-runtime working context. Inspect `context/context_pack.json` before
candidate planning and `analysis_evidence/analysis_evidence_pack.json` before
analysis. Each pack exposes a hash (`context_pack_hash` or
`evidence_pack_hash`), `budget_report` entries with item, character, byte,
inclusion-reason, and omitted-count accounting, and a `redaction_audit` showing
hidden promotion seeds, hidden stress paths, and per-seed promotion traces are
absent. Agent traces, run summaries, prompts, task packets, and analysis reports
should cite the relevant pack hash instead of rebuilding context from raw
`score.json`, review, candidate-record, or solution-database history.

The first serious ranking target is TS1 (`test_structure_1`). The
`baseline_structure` scenario is a cheap smoke diagnostic; TS2 is a scaled
pass-through stress gate wired as `ts2_scaled_stress` in the default discovery
config. The TS1 baseline-calibration and observation-schema readiness notes in
[`docs/future-work.md`](docs/future-work.md) are human accepted for
representation-ranking discovery claims; they remain future-work items, not
active blockers.

### Writing up results

The final findings report is the workflow closeout artifact. It must cite
`manifest.json`, `discovery_gate_catalog.json`, resolved configs, code revision,
seed summaries, hardware, baseline and trivial-policy comparisons, KPI
decomposition, runtime/memory, prompts, traces, reports, validation commands,
artifact paths, and hashes where available. It must classify the run as
`winner_found`, `completed_no_winner`, `completed_no_ts1_passers`,
`completed_no_ts2_passers`, `blocked_environment`, or
`blocked_artifact_contract`. `(s,S)` outperformance is reported for every
candidate with comparison evidence, but absence of outperformance is not a
skill failure when the report is complete. Do not use hidden promotion seed IDs
or hidden stress details in future candidate prompts.

Unattended repair runs persist their parent journal under
`artifacts/discovery/repair_workflows/`, outside the run directory that is wiped
between attempts. Their success report must include git provenance, candidate
count, TS1 status, TS2 status, final report path, result classification, and
redaction status. If the optional one-candidate promotion-review selector has
no eligible candidate, repair automation continues to
`discover-final-report`; valid `completed_no_winner`,
`completed_no_ts1_passers`, and `completed_no_ts2_passers` classifications do
not invoke `terminal-error-fix`.

### Live 10-NN Operator Expectations

Before starting a live 10-NN run, verify the actual execution contracts:

The production Deep Agents smoke commands verify runtime packages, model
credentials, structured-output behavior, and the candidate-harness workspace
boundary. They report only non-secret metadata and fail closed when credentials,
runtime packages, model responses, traces, or candidate workspace outputs are
invalid. The Deep Agents candidate-harness smoke is
`scripts/run_live_deep_agents_candidate_harness_smoke.py`.

```bash
uv sync --extra dev
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
uv run python -c "import yaml; print(yaml.safe_load(open('configs/runtime/compute.yaml'))['device'])"
nvidia-smi -L
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
uv run python scripts/smoke_deep_agents.py --env-file .env
uv run python scripts/run_live_deep_agents_candidate_harness_smoke.py --env-file .env
```

Legacy compatibility-only checks remain available for historical NAT/OpenCode
artifact replay, not production operation: `scripts/smoke_llm.py`,
`scripts/run_live_opencode_smoke.py`, `scripts/run_live_nat_opencode_smoke.py`,
`command -v opencode`, and `opencode --version`.

`configs/runtime/compute.yaml` is the device contract. With `device: cuda` or
`cuda:N`, GPU-sensitive claims require visible CUDA execution evidence. The
normal TS1 10-NN study and ranking trainable checkpoint tier are GPU-visible
and commonly run for hours; the configured `ts1_ranking_training` stage allows
up to 7200 seconds per candidate. The default TS2 pass-through gate uses the
single-GPU `ts2_smoke_experiment.yaml` target, while the documented TS2
multi-GPU fast and scaleout experiments target 8 H100-class GPUs and much
longer runtime budgets.

Use `artifacts/discovery/ts1_run/` as the runnable workflow root unless the
operator chooses a different explicit run directory. Preserve the parent repair
journal under `artifacts/discovery/repair_workflows/`, inspect
`candidate_store.json`, `run_summary.json`, `throughput_summary.json`,
`ts2_stress/ts2_pass_through_manifest.json`, and finish with
`final_report/final_findings_report.json`. A `winner_found` classification is a
positive research result; `completed_no_winner`, `completed_no_ts1_passers`,
and `completed_no_ts2_passers` are valid completed outcomes when citations and
redaction checks pass. `blocked_environment` means an external contract such as
GPU visibility, `inf_key`, the configured Deep Agents runtime, the Deep Agents
candidate harness, or runtime budget is missing.
`blocked_artifact_contract` means a required producer/consumer artifact,
citation, hash, TS1/TS2 status, or redaction check is invalid and must be fixed
before claiming workflow success.

## Discovery Loop Console

The Dash artifact browser includes a launch-capable Discovery Loop Console for
the [`## Discovery Workflow`](#discovery-workflow) tiers:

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
| TS1 10-NN step-through | Create TS1 baseline evidence, suggest ideas, plan explicit idea selections, implement selected task packets, train NN candidates, and analyze evaluated candidates. | Ranking-eligible `baseline/baseline_evidence_pack.json`, live `ideas/index.jsonl`, `context/context_pack.json`, task packets, candidate-harness/trainable handoff records, evaluator scores, `analysis_evidence/analysis_evidence_pack.json`, solution memory, and exact 10-NN artifact-resolver evidence. |
| TS1 runner | Run or resume the artifact-backed discovery controller with optional explicit overrides. | `candidate_store.json`, `journal.jsonl`, `experiment_tree.json`, `run_summary.json`, and `throughput_summary.json`; UI launch state is provenance only and does not define the 10-NN count. |
| TS2 pass-through | Run `discover-ts2-pass-through` to evaluate every TS1-passing NN candidate with `ts2_scaled_stress` or record a typed exclusion. | TS2 stress `score.json`, `candidate_record.json`, per-candidate pass-through result records, the aggregate manifest, and resolved configs; TS2 evidence is requested explicitly. |
| Final report and promotion review | Generate the final findings report, then optionally run held-out promotion, refresh analysis, resolve one promotion-reviewed candidate, build a package, and record an explicit human decision. | Final report classification, TS1/TS2 evidence, configured-baseline/trivial comparisons, KPI movement, redaction checks, promotion-split evaluator evidence when attempted, `champion_review.json`, `champion_pr.md`, and manual `human_decisions/*.json` records. |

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
the actual environment: visible GPU hardware for GPU-sensitive claims plus
`inf_key`, Deep Agents workflow configs, run traces, model telemetry, candidate
workspace summaries, and required reviews for generated-candidate steps. Legacy
NAT/OpenCode evidence belongs only to historical compatibility checks. When any
external contract is missing, record the missing contract rather than simulated
evidence.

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
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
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
| [`docs/agent_roles_and_routing.md`](docs/agent_roles_and_routing.md) | Canonical agent policy, remote model routing, Deep Agents production boundaries, and historical compatibility notes |
| [`docs/multi-agent-architecture.md`](docs/multi-agent-architecture.md) | Deep Agents architecture, legacy compatibility appendix, diagrams, artifact schemas, and CLI/config integration |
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
