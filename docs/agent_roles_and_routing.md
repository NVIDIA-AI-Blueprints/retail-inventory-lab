# docs/agent_roles_and_routing.md

## Purpose

This document defines how agents, remote model routing, NVIDIA Inference API,
optional NIM serving, the configured agent runtime, and legacy NAT/OpenCode
compatibility fit into `inventory-lab`.

Agents are supporting systems for offline orchestration, discovery, analysis,
and reporting. The simulator remains the authority on inventory dynamics, costs,
rewards, feasibility, and KPIs.

For governing rules, always read `docs/agent_governance.md` first.

---

## Core Rules

- Agents are downstream of simulator outputs. They may propose candidates,
  critique results, orchestrate runs, and draft review material; they do not
  define simulator truth.
- Agentic discovery is an offline outer loop:
  `prompt or mutation -> candidate -> evaluator -> artifacts -> selector -> next prompt or mutation`.
- Agents must not run inside simulator, rollout, or training hot paths.
- Agent workflows must run through the configured agent runtime. Deep Agents is
  the approved migration target. During migration, NAT remains the legacy compatibility runtime
  for commands that have not yet moved behind runtime-neutral contracts.
- Discovery commands that require agent-generated outputs must fail closed when
  the configured runtime is unavailable, misconfigured, missing required traces,
  or produces invalid artifacts.
- Non-agent simulator, training, and evaluation workflows must continue to work
  without any agent runtime. Disabling agents means not running agent workflow
  commands; it must not mean replacing agent outputs with native heuristic
  fallback output.
- Model names, endpoints, credentials, retries, timeouts, permissions, and
  service profiles must come from config or environment variables.
- Deep Agents permission rules must be explicit and deny-by-default. They cover
  only built-in filesystem tools; repo-owned custom tools must enforce their
  own artifact, path, redaction, seed-visibility, and mutation policy. Shell,
  MCP, and web tools are not production discovery or candidate-coding tools.
- Agent outputs must be traceable to configs, manifests, candidates, metrics,
  logs, checkpoints, reports, or artifacts.
- Any agent suggestion that changes state variables, decision variables,
  exogenous information, transition function, or objective function is a
  modeling proposal requiring explicit human review.
- Candidate promotion requires held-out evaluation, baseline comparison,
  reproducible artifacts, tests, KPI decomposition, and human review.

Forbidden without an explicit simulator-modeling phase:

- changing transition order, action semantics, demand, lead-time, supplier,
  lost-sales/backorder, rationing, inventory nonnegativity, cost, reward, KPI,
  or graph/config semantics
- adding wrapper-owned rollout, reward, cost, stochastic-process, or feasibility
  logic
- exposing held-out seeds/scenarios to prompt context
- approving discovered champions, scientific claims, PRs, or merges

---

## Current Scope

The current phase, phase status, and next-phase gate for the Deep Agents
migration live in `PLAN.md`. Read `PLAN.md` before agent-facing work and work
only on the phase marked current unless a human explicitly approves moving
forward. NAT and OpenCode names in current code or artifacts are legacy
compatibility surfaces until the owning migration phase replaces them.

The Phase 0 discovery contract lives in
`docs/algorithmic-discovery/discovery-subsystem.md`. Agent-facing discovery
work should align with that spec before adding evaluator or runner code.

Agents may support experiment setup, config assistance, batch orchestration,
result summaries, baseline comparison, profiling summaries, failure triage,
documentation, offline discovery orchestration, candidate proposal/mutation,
experiment trees, ablation, replication, aggregation, and promotion drafting.

The first search target is TS1 policy-representation search comparing
`centralized_mlp`, `decentralized_mlp`, and `gnn_policy` against configured
baselines. `baseline_structure` is for cheap smoke diagnostics; TS2 is a scaled
finalist or stress gate.

---

## Discovery Agents

This section is the canonical functional roster for discovery agents. The
target runtime is a Deep Agents supervisor/subagent graph reached through
repo-owned runtime-neutral contracts. The currently implemented legacy path
represents each role inside a NAT workflow (`configs/discovery/nat/*.yaml`),
binds it to a registered LLM profile, and invokes registered NAT
functions/tools defined in `src/inventory_lab/discovery/nat_tools.py`. The
README "Discovery Agent Roster" table summarizes the same functional roles; this
document is the authority on job, inputs, outputs, tools, models, and migration
boundaries.

Conventions used below:

- "Functional job" is what the agent is responsible for producing or deciding.
- "Inputs" lists the input-artifact kinds the agent consumes through
  runtime-owned tools. All consumed artifacts are seed-redacted; held-out
  promotion seed IDs and hidden stress details never enter agent prompts or tool
  inputs.
- "Outputs" lists the output-artifact kinds the agent writes. The target trace
  artifact is runtime-neutral `AgentTraceRecord`; the legacy path appends a
  `nat_trace` record under `nat/traces/`.
- "Tools" lists the repo-owned tool contract the agent is allowed to call.
  Legacy NAT configs use the same names as registered functions.
- "Model" gives the canonical model profile from
  `configs/discovery/nat/base_models.yaml` (`super`, `nano`, or `chatgpt`),
  with the exact model string used in NAT traces and run records.
- "Triggered by" names the CLI command and the current legacy NAT workflow
  config. Later phases will add matching Deep Agents workflow configs behind the
  same functional roster.

Cross-cutting rules: agents may not run inside simulator, rollout, training,
evaluator, or baseline hot paths; may not change simulator semantics, KPIs,
graph/config, reward, cost, action, or feasibility logic; may not see hidden
promotion seed IDs or hidden stress paths; and may not approve candidates,
score policies, or merge promotion packages.

### Baseline Steward

- **Functional job.** Ingest the bounded discovery context for the calling
  workflow (baseline evidence, planning context pack, analysis evidence pack,
  or promotion state) and emit a seed-redacted summary that downstream agents
  consume. Acts as the redaction boundary between persisted artifacts and the
  rest of the agent graph.
- **Inputs.** `baseline_evidence_pack`, `context_pack`, `analysis_evidence_pack`,
  `promotion_state`, `gate_summary`, `selector_decision`, `discovery_config`
  (which pack is read depends on the workflow). Inputs are read through
  hash-addressed evidence/context packs; raw historical archives are never
  passed in.
- **Outputs.** `redacted_artifact_summary` plus a `nat_trace` entry.
- **Tools.** `read_redacted_artifacts`.
- **Model.** `nano` profile (`nvidia/nvidia/Nemotron-3-Nano-30B-A3B`) when the
  steward runs inside `discovery_loop.yaml`, `analyze.yaml`, or `promote.yaml`.
  The standalone `suggest.yaml` workflow binds the steward step to the
  hypothesis-agent LLM (`super` =
  `nvidia/nvidia/nemotron-3-super-v3`).
- **Triggered by.** `inventory-lab discover-suggest`
  (`configs/discovery/nat/suggest.yaml`), `inventory-lab discover-run`
  (`configs/discovery/nat/discovery_loop.yaml`), `inventory-lab discover-analyze`
  (`configs/discovery/nat/analyze.yaml`), and `inventory-lab discover-promote`
  (`configs/discovery/nat/promote.yaml`).

### Hypothesis Agent

- **Functional job.** Propose seed-redacted inventory-control MDP policy ideas
  as immutable `IdeaRecord` artifacts and live-index catalog entries. Ideas
  describe mechanism, expected KPI impact, novelty/diversity tag, risk,
  mutation surface, prior-evidence citations, and an evaluation-cost estimate;
  the agent never patches code or changes simulator semantics.
- **Inputs.** `redacted_artifact_summary` from the Baseline Steward.
- **Outputs.** `idea_record` JSON archives under `ideas/`, a live-index entry
  in `ideas/index.jsonl`, and `nat_trace`.
- **Tools.** `write_idea_record`.
- **Model.** `super` (`nvidia/nvidia/nemotron-3-super-v3`).
- **Triggered by.** `inventory-lab discover-suggest`
  (`configs/discovery/nat/suggest.yaml`) and the planning step of
  `inventory-lab discover-run`
  (`configs/discovery/nat/discovery_loop.yaml`).

### Selector Agent

- **Functional job.** Choose ideas and/or candidates to act on next, balancing
  exploration vs exploitation, diversity, Pareto context, near misses,
  interesting failures, champion context, and user preferences. Writes a
  `SelectorDecision` artifact with explicit rationale and next-action
  intentions; it does not change evaluator rules or score policies.
- **Inputs.** `context_pack` (read through `read_redacted_artifacts`),
  `redacted_artifact_summary`, and `idea_record` entries from the live idea
  catalog.
- **Outputs.** `selector_decision` (under `selector/`) and `nat_trace`.
- **Tools.** `read_redacted_artifacts`, `select_hypotheses`.
- **Model.** `super` (`nvidia/nvidia/nemotron-3-super-v3`).
- **Triggered by.** `inventory-lab discover-plan-candidates`
  (`configs/discovery/nat/plan_candidates.yaml`) and the selection step of
  `inventory-lab discover-run`
  (`configs/discovery/nat/discovery_loop.yaml`).

### Prompt Agent

- **Functional job.** Convert an approved `SelectorDecision` and the bounded
  planning context into versioned, seed-redacted prompt artifacts that the
  coding boundary will see. Prompts must contain only candidate-visible
  search/validation summaries; hidden promotion seed IDs, hidden stress paths,
  and credentials are forbidden.
- **Inputs.** `selector_decision`, `context_pack`, `redacted_artifact_summary`.
- **Outputs.** `prompt` markdown plus JSON metadata under `prompts/`, and
  `nat_trace`.
- **Tools.** `write_prompt_artifact`.
- **Model.** `super` (`nvidia/nvidia/nemotron-3-super-v3`).
- **Triggered by.** `inventory-lab discover-plan-candidates`
  (`configs/discovery/nat/plan_candidates.yaml`) and the prompt step of
  `inventory-lab discover-run`
  (`configs/discovery/nat/discovery_loop.yaml`).

### Coding Task Packet Agent

- **Functional job.** Convert selected ideas and prompts into a
  `CodingTaskPacket` that fully specifies the candidate-local implementation
  job: allowed mutation surface, candidate API contract, candidate metadata
  template, expected outputs (`candidate.py`, `candidate_metadata.json`),
  artifact output directory, review gate requirements, evaluation plan, and
  governance constraints. The packet is the only document the candidate
  implementer is permitted to see.
- **Inputs.** `selector_decision`, `context_pack`, `prompt`.
- **Outputs.** `coding_task_packet` JSON under `task_packets/` and `nat_trace`.
- **Tools.** `write_task_packet`.
- **Model.** `super` (`nvidia/nvidia/nemotron-3-super-v3`).
- **Triggered by.** `inventory-lab discover-plan-candidates`
  (`configs/discovery/nat/plan_candidates.yaml`) and the task-packet step of
  `inventory-lab discover-run`
  (`configs/discovery/nat/discovery_loop.yaml`).

### Candidate Implementation Agent

- **Functional job.** Prepare a strict `OpenCodeJobManifest` from one explicit
  `CodingTaskPacket` and `prompt`, then hand off to the repo-owned OpenCode
  harness that runs `openai/openai/gpt-5.5` inside a controlled candidate
  workspace. OpenCode may edit only allowlisted candidate-local outputs;
  accepted outputs are copied into the discovery artifact store after
  redaction, static-scan, and hash checks pass. This agent does not score
  candidates, edit simulator/evaluator/baseline/graph/reward/cost/KPI logic,
  or generate native fallback candidates when NAT or OpenCode is unavailable.
- **Inputs.** `coding_task_packet`, `prompt`.
- **Outputs.** `opencode_job_manifest` and `nat_trace` from the agent itself;
  the downstream harness produces `OpenCodeRunRecord`,
  `CandidateWorkspaceOutputSummary`, accepted candidate files under the
  packet's `artifact_output_dir`, and harness logs. Candidate metadata records
  the resulting `implementation_provenance` (task-packet hash, prompt hash,
  source-diff hash, output-summary hash, review status, accept/reject reason).
- **Tools.** `prepare_opencode_job_manifest`. The repo-owned OpenCode harness
  is the only sanctioned execution path; NAT itself never runs arbitrary shell
  commands or writes candidate code directly.
- **Model.** `chatgpt` profile bound to `openai/openai/gpt-5.5` (both the
  NAT-side `candidate_implementation_agent` LLM and the harness-side
  `coding_agent_profile` must be the exact string `openai/openai/gpt-5.5`).
- **Triggered by.** `inventory-lab discover-implement-candidate`
  (`configs/discovery/nat/implement_candidate.yaml`).

### Code Review Agent

- **Functional job.** Produce a deterministic `ReviewRecord` that captures
  static checks, metadata validation, simulator-semantics violations,
  evaluator-loophole risk, hidden-seed access risk, hidden-CPU-sync risk, and
  side-effect-boundary status before the evaluator runs. The agent surfaces
  findings and may recommend repair; it cannot waive hard gates or change
  candidate status by itself.
- **Inputs.** `candidate_record`, `coding_task_packet` (and the accepted
  candidate files referenced therein).
- **Outputs.** `review_record` under `reviews/`, optional static-finding
  details, and `nat_trace`.
- **Tools.** `write_review_record`.
- **Model.** `chatgpt` = `openai/openai/gpt-5.5`. NAT traces and review
  records must preserve this exact `review_agent_profile` string.
- **Triggered by.** `inventory-lab discover-review` and the review step of
  `inventory-lab discover-run`
  (`configs/discovery/nat/discovery_loop.yaml`).

### Evaluation Orchestrator

- **Functional job.** Record evaluator command intent and the requested gate
  for a candidate, producing an auditable `command_intent` artifact. The
  simulator-owned evaluator does the actual rollout, scoring, gate decision,
  and KPI accounting; this agent never scores policies and never reads the
  raw simulator hot path.
- **Inputs.** `selector_decision`, `candidate_record`.
- **Outputs.** `command_intent` plus `nat_trace`.
- **Tools.** `schedule_evaluation_command`.
- **Model.** `nano` (`nvidia/nvidia/Nemotron-3-Nano-30B-A3B`), bound through
  the `steward` LLM profile inside `discovery_loop.yaml`.
- **Triggered by.** The evaluation-scheduling step of
  `inventory-lab discover-run`
  (`configs/discovery/nat/discovery_loop.yaml`).

### Analysis Agent

- **Functional job.** Draft per-candidate `AnalysisReport` prose (hypothesis,
  implementation summary, MDP-effects declaration, baseline comparison, KPI
  movement, statistical/reproducibility notes, guardrail status,
  runtime/memory, failure modes, mechanism plausibility, credible scientific
  improvement assessment, and next-experiment recommendations). Reports cite
  simulator-backed evidence by hash and distinguish "better score" from
  credible scientific improvement. Deterministic report fields are
  reconstructed from simulator artifacts; the agent owns prose only.
- **Inputs.** `analysis_evidence_pack` (read through
  `read_redacted_artifacts`).
- **Outputs.** `analysis_report` JSON and Markdown under `analysis/`, plus
  `nat_trace`.
- **Tools.** `read_redacted_artifacts`, `write_analysis_report`.
- **Model.** `super` (`nvidia/nvidia/nemotron-3-super-v3`).
- **Triggered by.** `inventory-lab discover-analyze`
  (`configs/discovery/nat/analyze.yaml`) and the analysis step of
  `inventory-lab discover-run`
  (`configs/discovery/nat/discovery_loop.yaml`).

### Promotion Drafter

- **Functional job.** Draft prose-only champion review and PR material for
  human reviewers from redacted promotion state, analysis reports, and gate
  summaries. The drafter never approves, ranks, authors deterministic state,
  or upgrades blocked promotion evidence into review eligibility.
- **Inputs.** `promotion_state`, `analysis_report`, `gate_summary` (read
  through `read_redacted_artifacts`).
- **Outputs.** `promotion_draft` material (the deterministic
  `champion_review.json` and `champion_pr.md` are inventory-lab-owned and
  populated alongside the drafter trace) plus `nat_trace`.
- **Tools.** `read_redacted_artifacts`, `draft_promotion_package`.
- **Model.** `super` (`nvidia/nvidia/nemotron-3-super-v3`).
- **Triggered by.** `inventory-lab discover-promote`
  (`configs/discovery/nat/promote.yaml`).

### Agent-to-CLI mapping

| CLI command | Current legacy workflow | Agents invoked (in order) |
| --- | --- | --- |
| `discover-baseline` | none (NAT-free baseline evidence build) | n/a |
| `discover-suggest` | `nat/suggest.yaml` | Baseline Steward, Hypothesis Agent |
| `discover-plan-candidates` | `nat/plan_candidates.yaml` | Selector Agent, Prompt Agent, Coding Task Packet Agent |
| `discover-implement-candidate` | `nat/implement_candidate.yaml` | Candidate Implementation Agent (then OpenCode harness, then Code Review Agent via `discover-review`) |
| `discover-review` | binds `code_review_agent` LLM only | Code Review Agent |
| `discover-run` | `nat/discovery_loop.yaml` | Baseline Steward, Hypothesis Agent, Selector Agent, Prompt Agent, Coding Task Packet Agent, Code Review Agent, Evaluation Orchestrator, Analysis Agent |
| `discover-analyze` | `nat/analyze.yaml` | Baseline Steward, Analysis Agent |
| `discover-ts2-pass-through` | none (simulator-owned evaluator) | n/a |
| `discover-final-report` | none (artifact-bound report generation) | n/a |
| `discover-promote` | `nat/promote.yaml` | Baseline Steward, Promotion Drafter |

### Deferred and forbidden agents

The roster above is the only sanctioned set of runtime agents for the current
phase. The following are explicitly out of scope until a human-approved future
phase introduces them with the matching simulator-modeling, security, and
validation contracts:

- a simulator-redesign or MDP-modeling agent without an explicit modeling phase;
- an unbounded codebase mutation agent (any agent that can edit
  `src/inventory_lab/sim/`, `src/inventory_lab/envs/`, evaluator code, graph
  compilation, cost/reward modules, or baselines);
- an inner-loop rollout, training, or evaluator-scoring agent;
- any held-out-seed-aware proposer, selector, prompt agent, or reviewer;
- an autonomous reward-redesign or KPI-redesign agent;
- an automated champion, PR, merge, or publication approver;
- a solver-bypass agent that produces ranking evidence without the
  simulator-owned evaluator;
- a debate-style loop that substitutes rhetoric for simulator evidence.

---

## Remote Model Routing And Runtime Usage

Use remote model profiles for discovery-agent reasoning, proposal, mutation,
critique, review, and promotion-drafting steps. Profiles are configuration
entries declared in workflow config and reused by every runtime adapter. During
migration, the legacy declarations live in
`configs/discovery/nat/base_models.yaml`; Deep Agents configs will preserve the
same profile strings behind runtime-neutral names. The mapping from agent to
profile is fixed by the "Discovery Agents" section above.

Default remote profiles (currently declared in
`configs/discovery/nat/base_models.yaml`):

| Profile name | Model | Endpoint class | Endpoint | Used by |
| --- | --- | --- | --- | --- |
| `super` | `nvidia/nvidia/nemotron-3-super-v3` | `nvidia_inference_api` | `https://inference-api.nvidia.com/v1/chat/completions` | Hypothesis Agent, Selector Agent, Prompt Agent, Coding Task Packet Agent, Analysis Agent, Promotion Drafter, and the Baseline Steward step inside `suggest.yaml` |
| `nano` | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` | `nvidia_inference_api` | `https://inference-api.nvidia.com/v1/chat/completions` | Baseline Steward (loop/analyze/promote), Evaluation Orchestrator |
| `chatgpt` | `openai/openai/gpt-5.5` | `openai_compatible` | `https://inference-api.nvidia.com/v1/chat/completions` | Candidate Implementation Agent (and the OpenCode harness it hands off to), Code Review Agent |

Use `inf_key` as the credential source for NVIDIA Inference API authentication.
Never include the credential value in prompts, manifests, logs, artifacts,
examples, or generated candidate context; documentation may mention only the
variable name.

Smoke-test findings from 2026-05-05:

- All three default remote profiles authenticated and returned HTTP 200 through
  the NVIDIA Inference API using `inf_key`.
- `openai/openai/gpt-5.5` rejected `temperature: 0`; use provider-default
  temperature unless the serving contract documents support for other values.
- `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` may spend small response budgets in
  `reasoning_content`; smoke probes should allow enough `max_tokens` for final
  `content`.

Use the configured agent runtime as the orchestration layer for multi-agent
discovery workflows. Deep Agents is the approved migration target. Legacy NAT
workflow `llms` entries currently bind to the remote model profiles above, and
workflow functions/tools consume explicit artifacts and configs rather than
hidden chat state.

Candidate-local implementation and repair must run through the configured
candidate harness. The current legacy harness uses OpenCode and keeps the exact
candidate coding and code-review profiles below until the Deep Agents
candidate-harness migration proves parity:

```yaml
coding_agent_profile: openai/openai/gpt-5.5
review_agent_profile: openai/openai/gpt-5.5
```

Do not replace these values with aliases, provider-shortened names, or fallback
models unless a future human-approved routing update changes the documented
contract. Agent traces, legacy NAT traces, OpenCode job manifests, run records,
and review records must preserve the exact configured string.

The configured agent runtime may plan candidates, prepare task packets, prepare
candidate-harness manifests, and record harness results through narrow
repo-owned tools. It must not execute arbitrary shell commands, write candidate
code directly outside the configured harness, synthesize native fallback
candidates when runtime or harness execution is unavailable, or score/promote
candidates.

The repo-owned candidate harness supplies a controlled candidate workspace,
constrained environment, explicit timeout, fixed command shape, and output
allowlist before copying accepted outputs into the discovery artifact store.
The current legacy harness invokes OpenCode; the target Deep Agents harness
must preserve or strengthen the same checks. Candidate coding may edit
candidate-local files in that workspace only. It is not a simulator, evaluator,
baseline, KPI, seed, graph/config, reward, cost, rollout, or promotion
authority.

Planned non-smoke candidates may reach evaluation only after the accepted
OpenCode job manifest, OpenCode run record, candidate workspace output summary,
copied candidate outputs, and deterministic review record are present and
hash-consistent. Candidate metadata records task-packet, prompt, source-diff,
output-summary, and review-status provenance; missing or rejected provenance is
a hard evaluator failure, not a fallback to native template generation.

For architecture diagrams, artifact schemas, CLI handoff shape, and config
integration notes, see `docs/multi-agent-architecture.md`. This file remains
the canonical source for agent policy, model routing, target Deep Agents
boundaries, and legacy NAT/OpenCode compatibility boundaries.

Agent-authored review material may use `review_agent_profile:
openai/openai/gpt-5.5`, but local review gates and evaluator checks remain the
authority. A review agent can surface static/API risks and draft findings; it
cannot waive hard gates, change candidate status by itself, or approve
promotion.

OpenCode-visible prompts, job manifests, traces, logs, and candidate files may
include redacted search or validation summaries, but they must not include
hidden promotion seed IDs, hidden stress scenario details, ambient credentials,
or candidate-invisible artifact paths.

Preserve NIM or other self-hosted serving as an optional alternative for
environments that need private model serving, access control, or deployment
isolation. The default documented path is the remote NVIDIA Inference API.

Agent workflows are config-defined orchestration layers around `inventory-lab`
artifacts. A workflow config must make the graph explicit with named tools,
model profiles, roles, permissions, backend routes, telemetry, and fail-closed
validation expectations. Legacy NAT config expresses these with `functions`,
`llms`, optional `embedders`, `retrievers`, `memory`, `general`, and `eval`
sections, then binds them through `workflow`.

Discovery CLI commands may load config, validate schemas, enforce seed
redaction, and invoke the configured agent workflow executor. They must not directly generate
ideas, selector decisions, prompts, task packets, reviews, analyses, or
promotion drafts as native fallback behavior.

Apply these patterns:

- Keep orchestration config-first: tools, roles, models, telemetry, evaluators,
  retries, endpoints, permissions, and service settings come from YAML,
  validated config, or environment interpolation.
- Model each agent-visible capability as a narrow reusable function/tool with
  explicit schemas and precise permissions.
- Use async orchestration for independent runs, artifact reads, evaluations, and
  reports; never translate it into per-environment rollout loops.
- Pass artifact identifiers, structured summaries, or validated config between
  agents, not implicit chat state.
- Register every agent-visible capability with the configured runtime as a
  named tool and bind each workflow step to registered tools by name.
- Give each function schema-validated inputs and outputs, preferably Pydantic
  models with `extra="forbid"`.
- Local Python may implement narrow tools, but agent workflows may call those
  tools only through the configured executor.
- Treat missing tools, invalid outputs, skipped artifacts, failed redaction, or
  non-`succeeded` traces as workflow failure.
- Use runtime telemetry for agent workflow quality: latency, token use, tool
  calls, bottlenecks, and traceability. Simulator KPIs remain the authority for
  policy ranking.
- Do not introduce MCP as an internal production discovery tool path unless a
  separate service-boundary phase explicitly approves it. Shell and MCP tools
  are denied to production discovery agents and candidate-coding agents.
- Use performance primitives such as parallel execution, speculative branching,
  priority routing, Dynamo hints, or cache-aware serving only for offline
  orchestration. They must not alter ranking rules, seed separation, simulator
  transitions, or final business-objective evaluation.

Minimum workflow config: purpose/phase, required agents, registered tools and
permissions, remote model profile, endpoint, credential variable name, timeout,
retry, temperature policy, input/output artifacts, telemetry mode, eval
  dataset/replay cases when applicable, evaluator metrics and thresholds when
  applicable, and fail-closed behavior for missing or invalid runtime execution.
Researcher UI agent-copilot surfaces use the same endpoint contract: an enabled
copilot must use a configured remote endpoint class (`nvidia_inference_api`,
`nim`, `openai_compatible`, or `nat`) or remain disabled with an explicit
diagnostic. Local mock action cards are test fixtures only and are not a
production fallback for missing or invalid model routing.

---

## Artifacts And Review

Agents should operate on explicit artifacts, not hidden state. Minimum manifest
contents:

- experiment name, config paths or snapshot, code revision, seeds, device,
  status, output locations, summary metrics, failure category, and artifact
  paths

Discovery artifacts should also preserve candidate code/config, prompt summary,
lineage, resolved configs, scenario, hardware, runtime, KPI decomposition,
baselines, journals, plots/tables when relevant, and validation commands.

Discovery start, resume, failure-triage, and promotion-handoff procedures are
defined in `docs/discovery_operations.md`.

Agent workflows must log agent role, model or endpoint, registered
function/tool name, input artifact IDs, output artifact IDs, permissions, key
decisions, requested commands/actions, success/failure state, timestamps, prompt
hash, response hash, and redaction status. Opaque actions that cannot be
reconstructed later are not acceptable.

Any recommendation changing simulator, reward, policy, or MDP semantics should
be written as a proposal with rationale, affected configs/modules, expected KPI
impact, and required validation steps.

---

## When Adding Agent Features

Before editing:

1. Verify the feature belongs to current agent scope and phase.
2. Identify whether it touches simulator semantics or only orchestration.
3. Define explicit inputs, outputs, artifacts, permissions, registered tools,
   executor behavior, and fail-closed conditions.
4. Stop if it requires inference in simulator, rollout, or training hot paths.

After editing:

1. Validate config and service-boundary handling.
2. Run real configured-runtime execution or a mocked executor workflow where practical.
3. Confirm logs, manifests, and artifacts are produced correctly.
4. Report changed files, commands, risks, and unresolved assumptions.
