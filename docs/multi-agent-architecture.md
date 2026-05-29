# Multi-Agent Architecture

This document is the technical appendix for `inventory-lab` discovery agent
workflow shape. Deep Agents is the production agent runtime for offline
discovery orchestration, and the runtime-neutral candidate harness is the
candidate-coding boundary. The simulator-owned evaluator remains the only
authority for rollouts, scores, costs, rewards, KPIs, seed splits, and
promotion evidence.

Normative agent policy, model routing, and fail-closed rules live in
`docs/agent_roles_and_routing.md` and `docs/agent_governance.md`. The runnable
discovery command sequence lives in `README.md` under "Discovery Workflow".
`PLAN.md` tracks development status.

Historical compatibility note: NAT workflow configs and OpenCode artifacts may
still appear in old runs and compatibility tests. They are legacy surfaces, not
the production architecture for new candidate generation.

Repo anchors:

- `README.md` "Discovery Workflow" is the operator-facing runnable command
  sequence and is consumed verbatim by
  `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`.
- `docs/agent_roles_and_routing.md` is the canonical roster of runtime
  discovery agents.
- `docs/algorithmic-discovery/discovery-subsystem.md` is the canonical
  discovery subsystem contract.
- `docs/agent_governance.md` is the canonical agent governance entrypoint.
- Seed split configs remain under `configs/discovery/seeds/`.

## Production Runtime Architecture

The production architecture uses:

- Deep Agents workflow configs under `configs/discovery/deep_agents/`;
- `AgentRuntimeConfig` and `AgentWorkflowConfig` for runtime selection, backend
  routing, permission policy, context budgets, trace paths, and fail-closed
  behavior;
- local `AgentTraceRecord` artifacts for every agent step;
- bounded `DiscoveryEvidencePack` and `DiscoveryContextPack` inputs instead of
  raw archive fan-in;
- the runtime-neutral candidate workspace contract in
  `src/inventory_lab/discovery/candidate_workspace_contract.py`;
- `DeepAgentsCandidateHarness` for production candidate implementation;
- simulator-owned evaluator commands for scoring and KPI evidence.

Deep Agents may propose ideas, select hypothesis cards, build prompts, create
coding task packets, prepare candidate-harness manifests, draft review records,
record evaluator command intent, write analysis reports, and draft promotion
material. It must not run in simulator, rollout, training, baseline, or
evaluator hot paths, and it never issues evaluator scores.

Deep Agents safety constraints:

- Filesystem permissions are explicit and deny-by-default.
- Filesystem permissions apply only to built-in filesystem tools; every
  repo-owned custom tool enforces redaction, artifact, path, permission,
  mutation, and seed-visibility policy internally.
- Shell, MCP, web, and network tools are not production discovery or
  candidate-coding tools.
- Candidate coding uses a controlled candidate workspace and repo-owned
  candidate harness. The agent runtime is not a simulator, evaluator, baseline,
  seed, reward, cost, KPI, graph/config, rollout, or promotion authority.

```mermaid
flowchart TD
  H[Human researcher] --> CLI[Discovery CLI]
  H --> UI[Researcher UI / artifact browser / Discovery Loop Console]
  CLI --> Store[(Local JSON/JSONL artifacts under artifacts/discovery/&lt;run_id&gt;/)]
  UI --> Store

  CLI --> PRE[discover-contract-check<br/>offline preflight, no agents]
  CLI --> BASE[discover-baseline<br/>evaluator-owned baseline evidence]
  BASE --> Store

  Store --> SUG[discover-suggest<br/>deep_agents/suggest.yaml]
  Store --> PLAN[discover-plan-candidates<br/>deep_agents/plan_candidates.yaml]
  Store --> IMP[discover-implement-candidate<br/>deep_agents/implement_candidate.yaml]
  Store --> REV[discover-review<br/>configured review profile]
  Store --> RUN[discover-run<br/>deep_agents/discovery_loop.yaml]
  Store --> TRN[discover-trainable-checkpoint<br/>evaluator-owned training]
  Store --> ANA[discover-analyze<br/>deep_agents/analyze.yaml]
  Store --> TS2[discover-ts2-pass-through<br/>simulator-owned evaluator]
  Store --> FIN[discover-final-report<br/>artifact-bound, no agents]
  Store --> PRO[discover-promote<br/>deep_agents/promote.yaml]

  subgraph DA[Deep Agents offline execution]
    direction TB
    BS[Baseline Steward] --> HA[Hypothesis Agent]
    HA --> SA[Selector Agent]
    SA --> PA[Prompt Agent]
    PA --> TP[Coding Task Packet Agent]
    TP --> CIA[Candidate Implementation Agent]
    CIA --> CHM[candidate_harness_manifest]
    CHM --> DACH[DeepAgentsCandidateHarness<br/>controlled candidate workspace]
    DACH --> COUT[Accepted candidate.py + candidate_metadata.json]
    COUT --> RA[Code Review Agent]
    RA --> EO[Evaluation Orchestrator<br/>command_intent only]
    EO --> EVAL[Simulator-owned evaluator<br/>cascade + KPI scoring]
    EVAL --> AA[Analysis Agent]
    AA -.feedback.-> SA
    AA --> PD[Promotion Drafter]
  end

  SUG --> DA
  PLAN --> DA
  IMP --> DA
  REV --> DA
  RUN --> DA
  ANA --> DA
  PRO --> DA

  TRN --> EVAL
  TS2 --> EVAL

  DA --> Store
  EVAL --> Store
  Store --> Reports[analysis/*, final_report/*, champion_review.json, champion_pr.md]
  PD --> H
  FIN --> H

  subgraph Cascade[Simulator-backed evaluator cascade]
    direction TB
    G1[1 static scan + metadata]
    G2[2 import/API smoke]
    G3[3 tiny deterministic invariant rollout]
    G4[4 baseline_structure smoke]
    G5[5 TS1 search ranking with CRN]
    G6[6 TS1 validation ranking]
    G7[7 optional TS1/TS2 stress]
    G8[8 hidden promotion seeds/scenarios]
    G9[9 champion bakeoff + KPI decomposition + human review]
    G1 --> G2 --> G3 --> G4 --> G5 --> G6 --> G7 --> G8 --> G9
  end
  EVAL --> Cascade
  G8 -. redacted aggregate only .-> AA
```

Solid arrows are normative artifact and control flow. The dashed arrow from
`Analysis Agent` back to `Selector Agent` captures the outer-loop feedback that
`discover-run` automates through `deep_agents/discovery_loop.yaml` and updated
solution memory. Hidden promotion details reach analysis only as redacted
aggregate summaries; raw hidden-seed traces never enter agent inputs.

## End-to-End Workflow Sequence

This section maps each discovery CLI command to the production workflow and
agents it invokes. The runnable command order itself is the fenced bash block in
`README.md`; this section explains what runs inside each command.

### Discovery Smoke Tier

1. `inventory-lab discover-contract-check` - offline preflight. No agent
   workflow. No runtime agents. Produces
   `artifacts/discovery/contract_checks/ts1_contract_preflight.json`. It does
   not invoke agent runtimes or candidate harnesses.
2. `inventory-lab discover-review --candidate builtin:no_order
   --task-packet-id legacy_direct_evaluate` - exercises the Code Review Agent
   path against a trusted built-in candidate. Agents executed: Code Review
   Agent only.
3. `inventory-lab discover-evaluate --gate baseline_smoke --single-gate` -
   cheap simulator smoke gate. No agent workflow. No runtime agents. The
   simulator-owned evaluator writes `score.json` and `candidate_record.json`.

### TS1 10-NN Study Sequence

4. `inventory-lab discover-baseline` - evaluator-owned. Writes
   `baseline/baseline_evidence_pack.json`, baseline `score.json`, resolved
   config, and a redacted prompt-visible summary. No runtime agents.
5. `inventory-lab discover-suggest`
   (`configs/discovery/deep_agents/suggest.yaml`) executes Baseline Steward and
   Hypothesis Agent, writing immutable `ideas/<idea_id>.json` archives and live
   `ideas/index.jsonl` entries.
6. `inventory-lab discover-plan-candidates`
   (`configs/discovery/deep_agents/plan_candidates.yaml`) executes Selector
   Agent, Prompt Agent, and Coding Task Packet Agent. It reads bounded
   `context/context_pack.json`, writes selector decisions, prompt artifacts, and
   `task_packets/<task_packet_id>.json`.
7. `inventory-lab discover-implement-candidate`
   (`configs/discovery/deep_agents/implement_candidate.yaml`) executes the
   Candidate Implementation Agent, then `DeepAgentsCandidateHarness`, then the
   Code Review Agent. The harness validates outputs against the packet's
   allowlist, performs redaction and static scans, copies accepted files into
   the task packet's `artifact_output_dir`, and writes
   `candidate_harness_manifest`, `candidate_harness_run_record`, and
   `candidate_workspace_summary` records. The harness is the only sanctioned
   candidate-coding path; the agent runtime never runs shell commands or writes
   source outside the controlled workspace.
8. `inventory-lab discover-trainable-checkpoint` - evaluator-owned training.
   No runtime agents. Trains one checkpoint-backed neural candidate and updates
   candidate-store, experiment-tree, automated-review, and evidence-pack
   artifacts.
9. `inventory-lab discover-run`
   (`configs/discovery/deep_agents/discovery_loop.yaml`) is the artifact-backed
   outer loop. Per iteration it executes Baseline Steward, Hypothesis Agent,
   Selector Agent, Prompt Agent, Coding Task Packet Agent, Code Review Agent,
   Evaluation Orchestrator, and Analysis Agent. The Evaluation Orchestrator
   writes command intent only; the simulator-owned evaluator performs rollout
   and scoring.
10. `inventory-lab discover-analyze`
    (`configs/discovery/deep_agents/analyze.yaml`) executes Baseline Steward
    and Analysis Agent against `analysis_evidence/analysis_evidence_pack.json`.
    It writes per-candidate analysis reports and solution-memory records.
11. `inventory-lab discover-ts2-pass-through` - simulator-owned evaluator. No
    runtime agents. Resolves TS1-passing NN candidates and writes
    `ts2_stress/ts2_pass_through_manifest.json` plus selected result or
    exclusion artifacts.
12. `inventory-lab discover-promote`
    (`configs/discovery/deep_agents/promote.yaml`) executes Baseline Steward
    and Promotion Drafter only after deterministic promotion package builders
    assemble `champion_review.json` and `champion_pr.md`.
13. `inventory-lab discover-final-report` - artifact-bound final reporting. No
    runtime agents. Classifies winner/no-winner/no-passer/environment-blocked/
    artifact-contract-blocked outcomes from persisted artifacts only.

### Agent-To-CLI Table

| CLI command | Production workflow | Agents invoked |
| --- | --- | --- |
| `discover-contract-check` | none | n/a |
| `discover-review` | configured review profile | Code Review Agent |
| `discover-evaluate` | none | n/a |
| `discover-baseline` | none | n/a |
| `discover-suggest` | `deep_agents/suggest.yaml` | Baseline Steward -> Hypothesis Agent |
| `discover-plan-candidates` | `deep_agents/plan_candidates.yaml` | Selector Agent -> Prompt Agent -> Coding Task Packet Agent |
| `discover-implement-candidate` | `deep_agents/implement_candidate.yaml` plus `DeepAgentsCandidateHarness` | Candidate Implementation Agent -> candidate harness -> Code Review Agent |
| `discover-trainable-checkpoint` | none | n/a |
| `discover-run` | `deep_agents/discovery_loop.yaml` | Baseline Steward -> Hypothesis Agent -> Selector Agent -> Prompt Agent -> Coding Task Packet Agent -> Code Review Agent -> Evaluation Orchestrator -> Analysis Agent |
| `discover-analyze` | `deep_agents/analyze.yaml` | Baseline Steward -> Analysis Agent |
| `discover-ts2-pass-through` | none | n/a |
| `discover-promote` | `deep_agents/promote.yaml` | Baseline Steward -> Promotion Drafter |
| `discover-final-report` | none | n/a |

## Runtime Config And Traces

Production config changes belong under `configs/discovery/deep_agents/` and the
validated `agent_runtime` section of discovery config. They must not introduce
model routing through ad hoc CLI flags or native fallback generation paths.

Minimum runtime fields:

- runtime name, workflow config path, backend routes, model profiles, timeout,
  retry, temperature policy, and credential variable names;
- agent names, allowed tools, permission policy, input/output artifact kinds,
  context-budget references, and fail-closed behavior;
- telemetry path and local `AgentTraceRecord` schema version;
- candidate-harness runtime, manifest path, workspace-output contract, output
  allowlist, redaction checks, and source-tree side-effect checks.

`AgentTraceRecord` entries must include trace ID, workflow ID, agent role,
model profile, backend route hash, registered tool names, input artifact IDs,
output artifact IDs, permissions, prompt hash, response hash, redaction status,
success/failure state, timestamps, token/latency metadata when available, and
candidate-harness references when applicable. The local trace record remains the
source of truth even if optional external tracing is enabled.

## Bounded Context Inputs

The append-only archives described in
`docs/algorithmic-discovery/discovery-subsystem.md` are provenance, not prompt
input. Deep Agents workflows consume bounded packs:

- `baseline/baseline_evidence_pack.json` for baseline summary and prompt-safe
  baseline context.
- `candidate_evidence/candidate_evidence_pack.json` for compact elites,
  diverse alternatives, near misses, failures, and recent attempts.
- `context/context_pack.json` for bounded planning context.
- `analysis_evidence/analysis_evidence_pack.json` for bounded analysis input.
- promotion state and gate summaries for promotion drafting.

Every workflow trace, manifest, prompt, task packet, run summary, and analysis
report that consumes a pack must cite the pack ID and hash. Consumers fail
closed on missing packs, hash mismatches, malformed source refs, redaction audit
failures, budget-report gaps, unknown consumers, and missing downstream
citations.

## Candidate-Harness Artifact Schemas

### `CodingTaskPacket`

- Required fields include `task_packet_id`, `candidate_id`,
  `selected_idea_ids`, `prompt_artifact_id`, `candidate_family`,
  `policy_search_representation`, `action_format`, `candidate_api_contract`,
  `candidate_metadata_template`, `expected_outputs`, `artifact_output_dir`,
  `mutation_scope`, `allowed_imports`, `forbidden_imports`,
  `forbidden_behaviors`, `evaluation_plan`, `review_requirements`, and
  `redaction_audit`.
- `expected_outputs.candidate_file` and
  `expected_outputs.candidate_metadata_file` are candidate workspace-root paths.
  `artifact_output_dir` is the destination where the repo harness copies
  validated outputs after boundary checks pass.

### `candidate_harness_manifest`

- Produced from one explicit `CodingTaskPacket` and prompt artifact.
- Names `agent_runtime`, `candidate_harness_runtime`,
  `candidate_implementation_agent`, backend route hash, prompt hash,
  task-packet hash, allowed workspace output paths, timeout, redaction policy,
  source-tree snapshot hash, and expected output hashes when known.
- Stored under the run's candidate-harness job directory and referenced by the
  implementation handoff.

### `candidate_harness_run_record`

- Produced by `DeepAgentsCandidateHarness`.
- Records runtime status, start/end timestamps, manifest reference, workspace
  export summary, task-packet/prompt hashes, accepted output paths, rejected
  output paths, validation diagnostics, source-tree diff hash, trace record IDs,
  and redaction audit.
- A non-succeeded record blocks evaluator handoff.

### `candidate_workspace_summary`

- Records every accepted candidate-local output, hash, byte count, relative
  destination, metadata validation status, source-tree side-effect status,
  hidden-seed/stress/credential scan status, and allowed-output classification.
- The evaluator refuses generated candidates that lack a hash-consistent
  workspace summary and deterministic review record.

## Command Preconditions And Failure Behavior

- `discover-contract-check`: reads repo docs/config/source contracts, writes the
  preflight report, and does not invoke agent runtimes or candidate harnesses,
  generate candidates, run evaluators, execute TS1/TS2 workloads, select
  candidates, or generate final reports.
- `discover-suggest`: requires baseline evidence, Deep Agents workflow config,
  model profile routing, `read_redacted_artifacts`, and `write_idea_record`.
  Missing runtime, invalid trace, or redaction failure blocks the workflow.
- `discover-plan-candidates`: requires live idea index, context pack, selector,
  prompt, and task-packet tools. Missing context hashes or direct archive fan-in
  blocks the workflow.
- `discover-implement-candidate`: requires one task packet, one prompt,
  candidate-harness config, Deep Agents runtime packages, backend credentials,
  and hash-consistent harness outputs. Missing harness execution or invalid
  workspace summaries are `blocked_environment` or `blocked_artifact_contract`
  evidence, never fallback candidates.
- `discover-review`: requires candidate record and task packet. Agent-authored
  review findings cannot waive local static checks or evaluator gates.
- `discover-evaluate` and `discover-ts2-pass-through`: evaluator-owned. Missing
  agent traces do not block built-in or trainable candidates, but generated
  candidates require valid candidate-harness provenance.
- `discover-analyze`: consumes `analysis_evidence_pack`, not raw full-history
  score or candidate-record paths as prompt input.
- `discover-promote`: drafts prose only. Deterministic package generation and
  human review own eligibility.
- `discover-final-report`: artifact-bound and agent-free. It classifies the run
  from persisted evidence and redaction audits.

## Legacy Compatibility Appendix

NAT configs under `configs/discovery/nat/`, OpenCode wrappers, and historical
record class names remain compatibility surfaces for old artifacts and targeted
legacy regressions. They are not production discovery authority. Documentation
may mention them only in clearly labeled historical or legacy contexts, and new
operator guidance must name the Deep Agents runtime, `AgentTraceRecord`, and the
runtime-neutral candidate harness instead.
