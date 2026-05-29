# docs/agent_roles_and_routing.md

## Purpose

This document defines how discovery agents, remote model routing, the configured
agent runtime, optional NIM serving, and candidate-harness boundaries fit into
`inventory-lab`.

Agents are supporting systems for offline orchestration, discovery, analysis,
and reporting. The simulator remains the authority on inventory dynamics, costs,
rewards, feasibility, and KPIs. For governing rules, always read
`docs/agent_governance.md` first.

Production discovery agent workflows use the configured `agent_runtime` with
Deep Agents configs and runtime-neutral candidate-harness contracts.
Deep Agents is the production runtime for discovery agent orchestration, while
the simulator, evaluator, redaction gates, and artifact validators remain
repo-owned authority.

---

## Core Rules

- Agents are downstream of simulator outputs. They may propose candidates,
  critique results, orchestrate runs, and draft review material; they do not
  define simulator truth.
- Agentic discovery is an offline outer loop:
  `prompt or mutation -> candidate -> evaluator -> artifacts -> selector -> next prompt or mutation`.
- Agents must not run inside simulator, rollout, training, baseline, or
  evaluator hot paths.
- Agent workflows must run through the configured `agent_runtime`. Deep Agents
  is the production runtime for discovery agent orchestration.
- Discovery commands that require agent-generated outputs fail closed when the
  configured runtime is unavailable, misconfigured, missing required
  `AgentTraceRecord` artifacts, or produces invalid artifacts.
- Non-agent simulator, training, and evaluation workflows continue to work
  without any agent runtime. Disabling agents means not running agent workflow
  commands; it must not create native heuristic fallback output.
- Model names, endpoints, credentials, retries, timeouts, permissions, and
  service profiles come from config or environment variables.
- Deep Agents permission rules are explicit and deny-by-default. They cover only
  built-in filesystem tools; repo-owned custom tools enforce artifact, path,
  redaction, seed-visibility, and mutation policy internally. Shell, MCP, and
  web tools are not production discovery or candidate-coding tools.
- Agent outputs are traceable to configs, manifests, candidates, metrics, logs,
  checkpoints, reports, traces, or artifacts.
- Any agent suggestion that changes state variables, decision variables,
  exogenous information, transition function, objective function, graph/config,
  demand, lead-time, reward, cost, KPI, rollout, or action semantics is a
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
forward.

The canonical discovery contract lives in
`docs/algorithmic-discovery/discovery-subsystem.md`. Agent-facing discovery work
should align with that spec before adding evaluator or runner code.

The first search target is TS1 policy-representation search comparing
`centralized_mlp`, `decentralized_mlp`, and `gnn_policy` against configured
baselines. `baseline_structure` is a cheap smoke diagnostic; TS2 is a scaled
finalist or stress gate.

---

## Discovery Agents

The functional roster is stable across runtimes. Deep Agents supervisor and
subagent specs in `configs/discovery/deep_agents/*.yaml` are the production
configuration surface. Each role consumes seed-redacted evidence or context
packs, writes explicit artifacts, and records local `AgentTraceRecord` telemetry.

Conventions used below:

- "Functional job" is what the agent produces or decides.
- "Inputs" are artifact kinds consumed through runtime-owned tools. Promotion
  seed IDs and hidden stress details never enter agent prompts or tool inputs.
- "Outputs" are artifact kinds written by the agent plus `AgentTraceRecord`.
- "Tools" are repo-owned tool contracts the agent may call through the
  configured executor.
- "Model" is a named profile from `configs/discovery/deep_agents/base_models.yaml`.
- "Triggered by" names the CLI command and Deep Agents workflow config.

Cross-cutting rules: agents may not run inside simulator, rollout, training,
evaluator, or baseline hot paths; may not change simulator semantics, KPIs,
graph/config, reward, cost, action, or feasibility logic; may not see hidden
promotion seed IDs or hidden stress paths; and may not approve candidates,
score policies, or merge promotion packages.

### Baseline Steward

- **Functional job.** Ingest the bounded discovery context for the calling
  workflow and emit a seed-redacted summary downstream agents consume.
- **Inputs.** `baseline_evidence_pack`, `context_pack`,
  `analysis_evidence_pack`, `promotion_state`, `gate_summary`,
  `selector_decision`, and `discovery_config`, depending on workflow.
- **Outputs.** `redacted_artifact_summary` plus `AgentTraceRecord`.
- **Tools.** `read_redacted_artifacts`.
- **Model.** `nano` for loop/analyze/promote; the suggest workflow may bind the
  steward step to `super`.
- **Triggered by.** `discover-suggest`
  (`configs/discovery/deep_agents/suggest.yaml`), `discover-run`
  (`configs/discovery/deep_agents/discovery_loop.yaml`), `discover-analyze`
  (`configs/discovery/deep_agents/analyze.yaml`), and `discover-promote`
  (`configs/discovery/deep_agents/promote.yaml`).

### Hypothesis Agent

- **Functional job.** Propose seed-redacted inventory-control MDP policy ideas
  as immutable `IdeaRecord` artifacts and live-index catalog entries.
- **Inputs.** `redacted_artifact_summary`.
- **Outputs.** `idea_record` JSON under `ideas/`, a live-index entry in
  `ideas/index.jsonl`, and `AgentTraceRecord`.
- **Tools.** `write_idea_record`.
- **Model.** Standalone `discover-suggest` uses `openai/openai/gpt-5.5`
  through the `openai_compatible` JSON-schema profile; `discover-run` planning
  continues to bind the role through the `super` profile.
- **Triggered by.** `discover-suggest`
  (`configs/discovery/deep_agents/suggest.yaml`) and the planning step of
  `discover-run` (`configs/discovery/deep_agents/discovery_loop.yaml`).

### Selector Agent

- **Functional job.** Choose ideas and/or candidates to act on next while
  preserving exploration, diversity, Pareto context, and user preferences.
- **Inputs.** `context_pack`, `redacted_artifact_summary`, and live-index
  `idea_record` entries.
- **Outputs.** `selector_decision` under `selector/` plus `AgentTraceRecord`.
- **Tools.** `read_redacted_artifacts`, `select_hypotheses`.
- **Model.** `super`.
- **Triggered by.** `discover-plan-candidates`
  (`configs/discovery/deep_agents/plan_candidates.yaml`) and `discover-run`.

### Prompt Agent

- **Functional job.** Convert an approved `SelectorDecision` and bounded
  planning context into versioned, seed-redacted prompt artifacts.
- **Inputs.** `selector_decision`, `context_pack`, `redacted_artifact_summary`.
- **Outputs.** `prompt` markdown plus JSON metadata under `prompts/` and
  `AgentTraceRecord`.
- **Tools.** `write_prompt_artifact`.
- **Model.** `super`.
- **Triggered by.** `discover-plan-candidates` and `discover-run`.

### Coding Task Packet Agent

- **Functional job.** Convert selected ideas and prompts into a
  `CodingTaskPacket` that fully specifies candidate-local implementation:
  allowed mutation surface, candidate API contract, metadata template, expected
  outputs, artifact output directory, review gate requirements, evaluation
  plan, and governance constraints.
- **Inputs.** `selector_decision`, `context_pack`, `prompt`.
- **Outputs.** `coding_task_packet` JSON under `task_packets/` plus
  `AgentTraceRecord`.
- **Tools.** `write_task_packet`.
- **Model.** `super`.
- **Triggered by.** `discover-plan-candidates` and `discover-run`.

### Candidate Implementation Agent

- **Functional job.** Implement one explicit `CodingTaskPacket` inside the
  runtime-neutral candidate workspace. The production handoff uses
  `DeepAgentsCandidateHarness`, which receives bounded prompt/task-packet input,
  exposes only a controlled `/task/` and `/workspace/` virtual filesystem, and
  exports only allowlisted candidate-local outputs after validation.
- **Inputs.** `coding_task_packet`, `prompt`, approved config snapshots, and
  bounded evidence/context packs.
- **Outputs.** `candidate_harness_manifest`, `candidate_harness_run_record`,
  `candidate_workspace_summary`, accepted candidate files under the packet's
  `artifact_output_dir`, harness logs, and `AgentTraceRecord`. Candidate
  metadata records task-packet hash, prompt hash, source-diff hash,
  workspace-summary hash, review status, and accept/reject reason.
- **Tools.** `prepare_candidate_harness_manifest` and the repo-owned Deep
  Agents candidate harness. The agent runtime never runs arbitrary shell
  commands, edits source outside the controlled workspace, or writes native
  fallback candidates.
- **Model.** `candidate_implementation_agent`, currently routed to
  `openai/openai/gpt-5.5` by
  `configs/discovery/deep_agents/implement_candidate.yaml`. The candidate
  coding wall-clock budget is workflow-owned via
  `general.candidate_coding_timeout_sec`; evaluator candidate execution
  budgets remain separate and continue to govern review/evaluation work only.
- **Triggered by.** `discover-implement-candidate`
  (`configs/discovery/deep_agents/implement_candidate.yaml`).

### Code Review Agent

- **Functional job.** Produce a deterministic `ReviewRecord` capturing static
  checks, metadata validation, simulator-semantics violations, evaluator
  loophole risk, hidden-seed access risk, hidden-CPU-sync risk, and
  side-effect-boundary status before the evaluator runs.
- **Inputs.** `candidate_record`, `coding_task_packet`, and accepted candidate
  files referenced therein.
- **Outputs.** `review_record` under `reviews/`, optional static-finding
  details, and `AgentTraceRecord`.
- **Tools.** `write_review_record`.
- **Model.** `review_agent`, currently routed to `openai/openai/gpt-5.5`.
- **Triggered by.** `discover-review` and the review step of `discover-run`.

### Evaluation Orchestrator

- **Functional job.** Record evaluator command intent and requested gate for a
  candidate. The simulator-owned evaluator performs rollout, scoring, gate
  decisions, and KPI accounting.
- **Inputs.** `selector_decision`, `candidate_record`.
- **Outputs.** `command_intent` plus `AgentTraceRecord`.
- **Tools.** `schedule_evaluation_command`.
- **Model.** `nano`.
- **Triggered by.** The evaluation-scheduling step of `discover-run`.

### Analysis Agent

- **Functional job.** Draft per-candidate `AnalysisReport` prose from
  simulator-backed evidence by hash, distinguishing "better score" from
  credible scientific improvement.
- **Inputs.** `analysis_evidence_pack`.
- **Outputs.** `analysis_report` JSON and Markdown under `analysis/` plus
  `AgentTraceRecord`.
- **Tools.** `read_redacted_artifacts`, `write_analysis_report`.
- **Model.** `super`.
- **Triggered by.** `discover-analyze`
  (`configs/discovery/deep_agents/analyze.yaml`) and the analysis step of
  `discover-run`.

### Promotion Drafter

- **Functional job.** Draft prose-only champion review and PR material for
  human reviewers from redacted promotion state, analysis reports, and gate
  summaries.
- **Inputs.** `promotion_state`, `analysis_report`, `gate_summary`.
- **Outputs.** `promotion_draft` material plus `AgentTraceRecord`; deterministic
  `champion_review.json` and `champion_pr.md` remain inventory-lab-owned.
- **Tools.** `read_redacted_artifacts`, `draft_promotion_package`.
- **Model.** `super`.
- **Triggered by.** `discover-promote`
  (`configs/discovery/deep_agents/promote.yaml`).

### Agent-to-CLI Mapping

| CLI command | Production workflow | Agents invoked |
| --- | --- | --- |
| `discover-baseline` | none, simulator/evaluator-owned | n/a |
| `discover-suggest` | `deep_agents/suggest.yaml` | Baseline Steward, Hypothesis Agent |
| `discover-plan-candidates` | `deep_agents/plan_candidates.yaml` | Selector Agent, Prompt Agent, Coding Task Packet Agent |
| `discover-implement-candidate` | `deep_agents/implement_candidate.yaml` plus `DeepAgentsCandidateHarness` | Candidate Implementation Agent, candidate harness, Code Review Agent |
| `discover-review` | direct configured review profile | Code Review Agent |
| `discover-run` | `deep_agents/discovery_loop.yaml` | Baseline Steward, Hypothesis Agent, Selector Agent, Prompt Agent, Coding Task Packet Agent, Code Review Agent, Evaluation Orchestrator, Analysis Agent |
| `discover-analyze` | `deep_agents/analyze.yaml` | Baseline Steward, Analysis Agent |
| `discover-ts2-pass-through` | none, simulator-owned evaluator | n/a |
| `discover-final-report` | none, artifact-bound report generation | n/a |
| `discover-promote` | `deep_agents/promote.yaml` | Baseline Steward, Promotion Drafter |

### Deferred and Forbidden Agents

The roster above is the only sanctioned runtime-agent set for the current
production contract. Out of scope until a human-approved future phase introduces
matching simulator-modeling, security, and validation contracts:

- a simulator-redesign or MDP-modeling agent without an explicit modeling phase;
- an unbounded codebase mutation agent;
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
critique, review, and promotion-drafting steps. Profiles are declared in
`configs/discovery/deep_agents/base_models.yaml` and reused by the Deep Agents
runtime adapter.

Default production profiles:

| Profile name | Current model | Endpoint class | Used by |
| --- | --- | --- | --- |
| `super` | `nvidia/nvidia/nemotron-3-super-v3` | `nvidia_inference_api` | Hypothesis Agent in `discover-run`, Selector Agent, Prompt Agent, Coding Task Packet Agent, Analysis Agent, Promotion Drafter |
| `suggest:hypothesis_agent` | `openai/openai/gpt-5.5` | `openai_compatible` | Standalone `discover-suggest` Baseline Steward and Hypothesis Agent JSON idea generation |
| `nano` | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` | `nvidia_inference_api` | Baseline Steward for loop/analyze/promote, Evaluation Orchestrator |
| `candidate_implementation_agent` | `openai/openai/gpt-5.5` | `openai_compatible` | Candidate Implementation Agent through `DeepAgentsCandidateHarness` |
| `review_agent` | `openai/openai/gpt-5.5` | `openai_compatible` | Code Review Agent |

The default remote NVIDIA Inference API path uses the `inf_key` credential
variable. Never include the credential value in prompts, manifests, logs,
artifacts, examples, or generated candidate context; documentation may mention
only the variable name.

Smoke-test findings from 2026-05-05 remain relevant to model routing:

- Default remote profiles authenticated and returned HTTP 200 through the
  NVIDIA Inference API using `inf_key`.
- `openai/openai/gpt-5.5` rejected `temperature: 0`; use provider-default
  temperature unless the serving contract documents support for other values.
- `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` may spend small response budgets in
  `reasoning_content`; smoke probes should allow enough `max_tokens` for final
  `content`.

The configured agent runtime may plan candidates, prepare task packets, prepare
candidate-harness manifests, and record harness results through narrow
repo-owned tools. It must not execute arbitrary shell commands, write candidate
code directly outside the configured harness, synthesize native fallback
candidates when runtime or harness execution is unavailable, or score/promote
candidates.

The repo-owned candidate harness supplies a controlled candidate workspace,
constrained environment, explicit timeout, fixed command shape, and output
allowlist before copying accepted outputs into the discovery artifact store.
Candidate coding may edit candidate-local files in that workspace only. It is
not a simulator, evaluator, baseline, KPI, seed, graph/config, reward, cost,
rollout, or promotion authority.

Planned non-smoke candidates may reach evaluation only after the candidate
harness manifest, candidate harness run record, candidate workspace summary,
copied candidate outputs, and deterministic review record are present and
hash-consistent. Missing or rejected provenance is a hard evaluator failure, not
a fallback to native template generation.

Preserve NIM or other self-hosted serving as an optional alternative for
environments that need private model serving, access control, or deployment
isolation. The default documented path is the remote NVIDIA Inference API.

Agent workflows are config-defined orchestration layers around `inventory-lab`
artifacts. A workflow config must make the graph explicit with named tools,
model profiles, roles, permissions, backend routes, telemetry, and fail-closed
validation expectations.

Apply these patterns:

- Keep orchestration config-first: tools, roles, models, telemetry, evaluators,
  retries, endpoints, permissions, and service settings come from YAML,
  validated config, or environment interpolation.
- Model each agent-visible capability as a narrow reusable tool with explicit
  schemas and precise permissions.
- Use async orchestration for independent runs, artifact reads, evaluations, and
  reports; never translate it into per-environment rollout loops.
- Pass artifact identifiers, structured summaries, or validated config between
  agents, not implicit chat state.
- Register every agent-visible capability with the configured runtime as a
  named tool and bind each workflow step to registered tools by name.
- Give each function schema-validated inputs and outputs, preferably Pydantic
  models with `extra="forbid"`.
- Treat missing tools, invalid outputs, skipped artifacts, failed redaction, or
  missing/non-succeeded `AgentTraceRecord` artifacts as workflow failure.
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
retry, temperature policy, input/output artifacts, telemetry mode, evaluator
replay cases when applicable, evaluator metrics and thresholds when applicable,
and fail-closed behavior for missing or invalid runtime execution.

Researcher UI agent-copilot surfaces use the same endpoint contract: an enabled
copilot must use a configured remote endpoint class (`nvidia_inference_api`,
`nim`, or `openai_compatible`) through `agent_runtime`, or remain disabled with
an explicit diagnostic. Local mock action cards are test fixtures only and are
not a production fallback for missing or invalid model routing.

---

## Artifacts And Review

Agents operate on explicit artifacts, not hidden state. Minimum manifest
contents include experiment name, config paths or snapshot, code revision,
seeds, device, status, output locations, summary metrics, failure category, and
artifact paths.

Discovery artifacts should also preserve candidate code/config, prompt summary,
lineage, resolved configs, scenario, hardware, runtime, KPI decomposition,
baselines, journals, plots/tables when relevant, and validation commands.

Discovery start, resume, failure-triage, and promotion-handoff procedures are
defined in `docs/discovery_operations.md`.

Agent workflows log agent role, model or endpoint, registered tool name, input
artifact IDs, output artifact IDs, permissions, key decisions, requested
commands/actions, success/failure state, timestamps, prompt hash, response hash,
and redaction status. Opaque actions that cannot be reconstructed later are not
acceptable.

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
