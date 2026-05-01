# docs/agents.md

## Purpose

This document defines how agents, Nemotron-family models, NIM, and NeMo Agent
Toolkit fit into `inventory-lab`.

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
- Agent workflows must be disableable without breaking simulator, training, or
  evaluation code.
- Model names, endpoints, credentials, retries, timeouts, permissions, and
  service profiles must come from config or environment variables.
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

Phase 0 is active: Governance And Subsystem Spec. Work only on this phase until
a human approves moving forward.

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

## Recommended Roles

Roles are ordered by the roadmap. Phase 0 roles are active now; later roles are
design targets until the relevant phase is approved.

| Role | Phase | Core responsibility | Must not |
| --- | --- | --- | --- |
| Discovery Governance Steward | 0 | Maintain `docs/algorithmic-discovery/discovery-subsystem.md`; align `PLAN.md`, `docs/agent_governance.md`, and discovery distillations; document candidate families, forbidden semantic changes, MDP declarations, artifacts, staged evaluation, promotion rules, and default paths. | Implement simulator behavior or approve phase advancement. |
| Candidate Surface Curator | 0, 2 | Define narrow mutation surfaces for policies, heuristics, training recipes, reward shapers, curricula, analyzers, and search configs; require metadata for MDP effects, imports, mutation scope, device, budgets, hypothesis, and representation family. | Loosen simulator, KPI, graph/config, reward, action, rollout, or GPU hot-path rules. |
| Evaluator And Gate Designer | 0, 1, 5 | Specify deterministic `evaluate(candidate) -> metrics/artifacts`; design cascaded gates from static checks through TS1/TS2 and held-out promotion; keep search, validation, and held-out seeds separate. | Treat agent judgment as policy truth or make hard failures soft scores. |
| Artifact And Lineage Curator | 0, 1, 3 | Define candidate store, node record, manifest, journal, log, and artifact schemas; persist code/config, prompts, lineage, resolved configs, seeds, metrics, hardware, runtime, failures, and paths. | Hide failed candidates or overwrite search history. |
| Discovery Runner Coordinator | 3 | Orchestrate the offline loop, seed from clean baselines/templates, support approved mutations, preserve diversity, and curate prompt context from constraints, metrics, and failure summaries. | Expose held-out seeds, change simulator semantics, or approve candidates. |
| Experiment Tree Analyst | 4 | Maintain viability, tuning, main-run, ablation, replication, and aggregation nodes; flag metric/plot inconsistencies; recommend expand/repair/stop decisions. | Promote lucky seeds or polish unsupported narratives. |
| Throughput And Orchestration Analyst | 6 | Measure valid rate, timeout rate, diversity, candidates/hour, GPU-hours/valid candidate, runtime, memory, and agent overhead; separate NAT telemetry from simulator throughput. | Trade away evaluator correctness, seed separation, or GPU-native rollout semantics. |
| Promotion Review Drafter | 7 | Draft champion review material with MDP effects, baselines, seed policy, KPI decomposition, runtime/memory, ablations, failure modes, validation commands, and risks. | Merge, approve, or redefine simulator semantics. |

Deferred roles: simulator-redesign or MDP-modeling agent without an explicit
modeling phase; unbounded codebase mutation agent; inner-loop rollout/training
agent; held-out-seed-aware proposer or selector; autonomous reward redesign;
automated champion/PR/merge/publication approver; solver-bypass agent; debate
loop that substitutes rhetoric for simulator evidence.

---

## NVIDIA And NAT Usage

Prefer NVIDIA components when they add clear value:

- Target discovery LLM: `NVIDIA Nemotron 3 Super 120B-A12B BF16`, served through
  configurable NVIDIA/NIM profiles.
- Use Nemotron-family models for reasoning, planning, code review, and
  experiment analysis when available.
- Use NIM endpoints for model serving, access control, and deployment
  consistency.
- Use NeMo Agent Toolkit as the preferred framework for multi-agent workflow
  composition when practical.

NAT workflows are config-defined orchestration layers around `inventory-lab`
artifacts. A workflow config should make the agent graph explicit with named
`functions`, `llms`, optional `embedders`, `retrievers`, `memory`, `general`,
and `eval` sections, then bind them through `workflow`.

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
- Use NAT eval/profiling/telemetry for agent workflow quality: latency, token
  use, tool calls, bottlenecks, and traceability. Simulator KPIs remain the
  authority for policy ranking.
- Expose NAT workflows through MCP or A2A only as narrow service boundaries with
  filtered tools, inspected schemas, health checks, and localhost/trusted-network
  or authenticated reverse-proxy deployment.
- Use performance primitives such as parallel execution, speculative branching,
  priority routing, Dynamo hints, or cache-aware serving only for offline
  orchestration. They must not alter ranking rules, seed separation, simulator
  transitions, or final business-objective evaluation.

Minimum workflow config: purpose/phase, allowed tools and permissions, LLM
profile, endpoint, timeout, retry, temperature, input/output artifacts,
telemetry mode, eval dataset/replay cases when applicable, evaluator metrics and
thresholds when applicable, and a disable/fallback path.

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

Agent workflows must log agent role, model or endpoint, input artifact IDs, key
decisions, requested commands/actions, success/failure state, and timestamps.
Opaque actions that cannot be reconstructed later are not acceptable.

Any recommendation changing simulator, reward, policy, or MDP semantics should
be written as a proposal with rationale, affected configs/modules, expected KPI
impact, and required validation steps.

---

## When Adding Agent Features

Before editing:

1. Verify the feature belongs to current agent scope and phase.
2. Identify whether it touches simulator semantics or only orchestration.
3. Define explicit inputs, outputs, artifacts, permissions, and disable path.
4. Stop if it requires inference in simulator, rollout, or training hot paths.

After editing:

1. Validate config and service-boundary handling.
2. Run a dry-run or mock workflow where practical.
3. Confirm logs, manifests, and artifacts are produced correctly.
4. Report changed files, commands, risks, and unresolved assumptions.

