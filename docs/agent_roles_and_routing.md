# docs/agent_roles_and_routing.md

## Purpose

This document defines how agents, remote model routing, NVIDIA Inference API,
optional NIM serving, and NeMo Agent Toolkit fit into `inventory-lab`.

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
- Agent workflows must run through NeMo Agent Toolkit. Discovery commands that
  require agent-generated outputs must fail closed when live NAT execution is
  unavailable, misconfigured, or invalid.
- Non-agent simulator, training, and evaluation workflows must continue to work
  without NAT. Disabling agents means not running agent workflow commands; it
  must not mean replacing NAT with native heuristic fallback output.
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

The current phase, phase status, and next-phase gate for the OpenCode/NAT
candidate harness live in `PLAN.md`. Read `PLAN.md` before agent-facing work
and work only on the phase marked current unless a human explicitly approves
moving forward.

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

Roles are ordered by the roadmap. A role is active only when `PLAN.md` marks its
phase current or a human explicitly approves work in that phase; later roles are
design targets until approved.

| Role | Phase | Core responsibility | Must not |
| --- | --- | --- | --- |
| Discovery Governance Steward | 0 | Maintain `docs/algorithmic-discovery/discovery-subsystem.md`; align `PLAN.md`, `docs/agent_governance.md`, and discovery distillations; document candidate families, forbidden semantic changes, MDP declarations, artifacts, staged evaluation, promotion rules, and default paths. | Implement simulator behavior or approve phase advancement. |
| Candidate Surface Curator | 0, 3 | Define narrow mutation surfaces for policies, heuristics, training recipes, reward shapers, curricula, analyzers, and search configs; require metadata for MDP effects, imports, mutation scope, device, budgets, hypothesis, and representation family. | Loosen simulator, KPI, graph/config, reward, action, rollout, or GPU hot-path rules. |
| Evaluator And Gate Designer | 0, 4, 6 | Specify deterministic `evaluate(candidate) -> metrics/artifacts`; design cascaded gates from static checks through TS1/TS2 and held-out promotion; keep search, validation, and held-out seeds separate. | Treat agent judgment as policy truth or make hard failures soft scores. |
| Artifact And Lineage Curator | 0, 2, 3, 4 | Define candidate store, node record, manifest, journal, log, and artifact schemas; persist code/config, prompts, lineage, resolved configs, seeds, metrics, hardware, runtime, failures, and paths. | Hide failed candidates or overwrite search history. |
| Discovery Runner Coordinator | 2 | Orchestrate the offline loop, seed from clean baselines/templates, plan deterministic batches, score acquisition, route repairs, record stop decisions, preserve diversity, and curate prompt context from constraints, metrics, and failure summaries. | Expose held-out seeds, change simulator/evaluator semantics, run rollouts, score candidates, or approve candidates. |
| Experiment Tree Analyst | 4 | Maintain viability, tuning, main-run, ablation, replication, and aggregation nodes; flag metric/plot inconsistencies; recommend expand/repair/stop decisions. | Promote lucky seeds or polish unsupported narratives. |
| Throughput And Orchestration Analyst | 6 | Measure valid rate, timeout rate, diversity, candidates/hour, GPU-hours/valid candidate, runtime, memory, and agent overhead; separate NAT telemetry from simulator throughput. | Trade away evaluator correctness, seed separation, or GPU-native rollout semantics. |
| Promotion Review Drafter | 5 | Draft champion review material with MDP effects, baselines, seed policy, KPI decomposition, runtime/memory, ablations, failure modes, validation commands, and risks. | Merge, approve, or redefine simulator semantics. |

Deferred roles: simulator-redesign or MDP-modeling agent without an explicit
modeling phase; unbounded codebase mutation agent; inner-loop rollout/training
agent; held-out-seed-aware proposer or selector; autonomous reward redesign;
automated champion/PR/merge/publication approver; solver-bypass agent; debate
loop that substitutes rhetoric for simulator evidence.

---

## Remote Model Routing And NAT Usage

Use remote model profiles for discovery-agent reasoning, proposal, mutation,
critique, review, and promotion-drafting steps. Profiles are configuration
entries, not simulator logic.

Default remote routing:

| Task class | Model | Endpoint |
| --- | --- | --- |
| Large-model tasks | `nvidia/nvidia/nemotron-3-super-v3` | `https://inference-api.nvidia.com/v1/chat/completions` |
| Small-model tasks | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` | `https://inference-api.nvidia.com/v1/chat/completions` |
| Candidate coding and repair through OpenCode | `openai/openai/gpt-5.5` | OpenAI-compatible client with `base_url="https://inference-api.nvidia.com"` |
| Agent-authored code-review material | `openai/openai/gpt-5.5` | OpenAI-compatible client with `base_url="https://inference-api.nvidia.com"` |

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

Use NeMo Agent Toolkit as the required orchestration layer for multi-agent
discovery workflows. NAT workflow `llms` entries bind to the remote model
profiles above, and workflow functions/tools consume explicit artifacts and
configs rather than hidden chat state.

OpenCode is the configured coding boundary for candidate-local implementation
and repair. The exact required candidate coding and code-review profiles are:

```yaml
coding_agent_profile: openai/openai/gpt-5.5
review_agent_profile: openai/openai/gpt-5.5
```

Do not replace these values with aliases, provider-shortened names, or fallback
models unless a future human-approved routing update changes the documented
contract. NAT traces, OpenCode job manifests, run records, and review records
must preserve the exact configured string.

NAT may plan candidates, prepare task packets, write OpenCode job manifests,
and record harness results through narrow registered functions. It must not
execute arbitrary shell commands, write candidate code directly, synthesize
native fallback candidates when live NAT/OpenCode execution is unavailable, or
score/promote candidates.

The repo-owned OpenCode harness is the only supported path for invoking
OpenCode. The harness supplies a controlled candidate workspace, constrained
environment, explicit timeout, fixed command shape, and output allowlist before
copying accepted outputs into the discovery artifact store. OpenCode may edit
candidate-local files in that workspace only. It is not a simulator,
evaluator, baseline, KPI, seed, graph/config, reward, cost, rollout, or
promotion authority.

Planned non-smoke candidates may reach evaluation only after the accepted
OpenCode job manifest, OpenCode run record, candidate workspace output summary,
copied candidate outputs, and deterministic review record are present and
hash-consistent. Candidate metadata records task-packet, prompt, source-diff,
output-summary, and review-status provenance; missing or rejected provenance is
a hard evaluator failure, not a fallback to native template generation.

For detailed NAT architecture diagrams, artifact schemas, CLI handoff shape,
and config integration notes, see `docs/multi-agent-architecture.md`. This file
remains the canonical source for agent policy, model routing, and NAT/OpenCode
boundaries.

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

NAT workflows are config-defined orchestration layers around `inventory-lab`
artifacts. A workflow config must make the agent graph explicit with named
`functions`, `llms`, optional `embedders`, `retrievers`, `memory`, `general`,
and `eval` sections, then bind them through `workflow`.

Discovery CLI commands may load config, validate schemas, enforce seed
redaction, and invoke the NAT workflow executor. They must not directly generate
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
- Register every agent-visible capability with the NAT runtime as a named
  function/tool and bind each workflow step to registered functions by name.
- Give each function schema-validated inputs and outputs, preferably Pydantic
  models with `extra="forbid"`.
- Local Python may implement narrow NAT functions, but agent workflows may call
  those functions only through the NAT executor.
- Treat missing functions, invalid outputs, skipped artifacts, failed redaction,
  or non-`succeeded` traces as workflow failure.
- Use NAT eval/profiling/telemetry for agent workflow quality: latency, token
  use, tool calls, bottlenecks, and traceability. Simulator KPIs remain the
  authority for policy ranking.
- Do not introduce MCP as the internal tool-calling path unless explicitly
  designing a service boundary. Expose NAT workflows through MCP or A2A only as
  narrow service boundaries with filtered tools, inspected schemas, health
  checks, and localhost/trusted-network or authenticated reverse-proxy
  deployment.
- Use performance primitives such as parallel execution, speculative branching,
  priority routing, Dynamo hints, or cache-aware serving only for offline
  orchestration. They must not alter ranking rules, seed separation, simulator
  transitions, or final business-objective evaluation.

Minimum workflow config: purpose/phase, required agents, registered tools and
permissions, remote model profile, endpoint, credential variable name, timeout,
retry, temperature policy, input/output artifacts, telemetry mode, eval
dataset/replay cases when applicable, evaluator metrics and thresholds when
applicable, and fail-closed behavior for missing or invalid NAT execution.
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
3. Define explicit inputs, outputs, artifacts, permissions, registered NAT
   functions, executor behavior, and fail-closed conditions.
4. Stop if it requires inference in simulator, rollout, or training hot paths.

After editing:

1. Validate config and service-boundary handling.
2. Run real NAT execution or a mocked executor workflow where practical.
3. Confirm logs, manifests, and artifacts are produced correctly.
4. Report changed files, commands, risks, and unresolved assumptions.
