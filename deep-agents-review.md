# Deep Agents Review for the Discovery Workflow

Date reviewed: 2026-05-28

## Scope

This review compares the current `inventory-lab` discovery architecture against
LangChain Deep Agents, with emphasis on whether Deep Agents would reduce the
workflow brittleness caused by strict NAT/OpenCode/evaluator artifact contracts.

I reviewed the repo governance, discovery operations, multi-agent architecture,
NAT/OpenCode code paths, discovery config, evaluator gates, runner accounting,
and contract preflight. I also reviewed current LangChain Deep Agents
documentation:

- https://docs.langchain.com/oss/python/deepagents/overview
- https://docs.langchain.com/oss/python/deepagents/quickstart
- https://docs.langchain.com/oss/python/deepagents/customization
- https://docs.langchain.com/oss/python/deepagents/context-engineering
- https://docs.langchain.com/oss/python/deepagents/models
- https://docs.langchain.com/oss/python/deepagents/subagents
- https://docs.langchain.com/oss/python/deepagents/async-subagents
- https://docs.langchain.com/oss/python/deepagents/backends
- https://docs.langchain.com/oss/python/deepagents/permissions
- https://docs.langchain.com/oss/python/deepagents/sandboxes
- https://docs.langchain.com/oss/python/deepagents/human-in-the-loop
- https://docs.langchain.com/oss/python/deepagents/going-to-production

I did not run live NAT, OpenCode, evaluator, or GPU validation. This is a
review-only architecture report.

## Bottom Line

Deep Agents would be a better architecture to *learn from* for the discovery
workflow, but not a better wholesale replacement for the current production
architecture yet.

The current brittleness mostly comes from necessary research safety contracts:
simulator source-of-truth, hidden seed redaction, candidate workspace isolation,
typed artifact provenance, baseline/trivial comparisons, TS2 pass-through, and
final report citations. Deep Agents does not remove those requirements. If used
naively, it could actually weaken them because its filesystem permissions cover
only built-in filesystem tools, not custom tools, MCP tools, or sandbox shell
execution.

The best direction is:

1. Keep the simulator/evaluator, OpenCode harness, Pydantic artifact schemas,
   redaction checks, static scan, contract preflight, 10-NN resolver, and TS2
   resolver as repo-owned authority.
2. Keep NAT as the production orchestration layer unless repo governance is
   explicitly changed. `docs/agent_roles_and_routing.md` currently says agent
   workflows must run through NAT.
3. Adopt Deep Agents patterns selectively: a supervisor with durable state,
   task planning, context isolation, structured subagent outputs, human
   interrupts, and a virtual filesystem over existing bounded context packs.
4. Pilot Deep Agents only on low-risk NAT-equivalent surfaces first, such as
   `discover-suggest` or `discover-analyze`, where it produces the same typed
   artifacts through the same validators.

## Current Architecture Summary

The current discovery workflow is an offline outer loop:

```text
prompt or mutation -> candidate -> evaluator -> artifacts -> selector -> next prompt or mutation
```

Key repo facts:

- Governance makes the simulator the only authority for transition,
  stochastic process, feasibility, cost, reward, KPI, and action semantics.
- `PLAN.md` explicitly warns that NAT and OpenCode must not read repo-local
  `.cursor/skills` directly; skill-derived guidance must be distilled into
  owned prompt/task-packet/schema/validator contracts.
- `configs/discovery/baseline.yaml` defines the TS1 target, candidate
  families, OpenCode/trainable mechanisms, seed splits, gates, runtime hot-path
  budget, NAT workflow config, and 10 NN target.
- `configs/discovery/nat/discovery_loop.yaml` defines an explicit NAT workflow:
  baseline steward, hypothesis agent, selector, prompt agent, task-packet
  agent, review agent, evaluation orchestrator, and analysis agent.
- `src/inventory_lab/discovery/nat_runner.py` executes NAT fail-closed. It
  requires the NAT package and CLI, materializes a NAT-native config, runs
  `nat run`, then validates traces, declared functions, permissions, output
  artifact IDs, redaction, and required artifacts.
- `src/inventory_lab/discovery/nat_register.py` registers narrow artifact IO
  tools. It deliberately materializes repo-owned IDs, hashes, context-pack
  refs, task-packet hashes, prompt IDs, and review IDs rather than trusting the
  LLM to author audit metadata.
- `src/inventory_lab/discovery/opencode_harness.py` is the candidate coding
  boundary. It validates prompt tokens, manifest/task-packet parity, safe-mode
  flags, workspace path, source-tree side effects, session reads, hidden seed
  redaction, required outputs, metadata parity, and accepted output hashes.
- `src/inventory_lab/discovery/evaluator.py` owns static scan, candidate
  loading, metadata validation, review provenance, hidden seed checks, rollout,
  runtime hot-path gate, baseline/trivial comparisons, score JSON, and
  candidate records.
- `src/inventory_lab/discovery/runner.py` counts the 10-NN study from persisted
  artifacts, not command success. It also resolves TS2 pass-through over every
  artifact-resolved TS1-passing NN candidate.
- `src/inventory_lab/discovery/contract_check.py` exists because the workflow
  has many strict producer/consumer boundaries. It catches README command drift,
  config drift, prompt/task-packet/OpenCode drift, TS2 drift, and final-report
  blockers before long runs.

This is strict by design. The operational issue is that many contracts are
duplicated across docs, YAML, prompt builders, NAT schemas, OpenCode manifests,
the harness, evaluator records, runner resolvers, and tests. Deep Agents can
help organize orchestration, but it cannot eliminate the need for those
contracts.

Local evidence anchors:

- `src/inventory_lab/discovery/nat_runner.py:68-75` describes the NAT boundary
  as strict and fail-closed; `:90-176` executes `nat run`; `:382-450`
  validates trace steps, functions, permissions, and declared outputs.
- `src/inventory_lab/discovery/nat_register.py:279-365` shows repo-owned
  materialization of `CodingTaskPacket` IDs, hashes, context-pack refs, and
  contract refs from narrower LLM-authored proposal content.
- `src/inventory_lab/discovery/opencode_harness.py:279-420` validates and runs
  the OpenCode workspace; `:600-727` rejects prompt/manifest/runtime drift;
  `:1129-1231` constructs restrictive OpenCode permissions and repo read
  denies.
- `src/inventory_lab/discovery/evaluator.py:217-460` shows evaluator-owned
  config, seed, static scan, candidate loading, review provenance, context,
  runtime gate, rollout, and scoring flow.
- `src/inventory_lab/discovery/static_scan.py:1-7` states the conservative
  pre-import scanner purpose; `:165-268` performs AST checks before import.
- `src/inventory_lab/config/discovery.py:825-888` pins workflow count and NAT
  path/permission validation; `:963-1080` validates discovery config
  cross-field contracts.
- `src/inventory_lab/discovery/runner.py:436-452` defines persisted 10-NN
  progress; `:3731-3745` starts artifact-backed NN progress classification;
  `:1697-1785` runs TS2 pass-through or typed exclusions.
- `src/inventory_lab/discovery/contract_check.py:1-7` defines the checker as
  static and offline; `:204-260` runs config, OpenCode/task-packet, prompt,
  TS2, README, source, and optional run-dir diagnostics.

## Deep Agents Summary

Deep Agents is a LangGraph-backed agent harness that packages common agent
capabilities: planning/todos, virtual filesystem tools, context compression,
subagents, long-term memory, filesystem permissions, human-in-the-loop
interrupts, structured output, and optional filesystem/sandbox backends.

Relevant capabilities:

- `create_deep_agent` accepts model, tools, system prompt, middleware,
  subagents, skills, memory, permissions, backend, interrupts, structured
  response format, checkpointer, store, and cache.
- It works with LangChain chat models that support tool calling.
- Context engineering supports static system prompts, runtime context,
  compression, subagent isolation, long-term memory, and progressive skill
  loading.
- Subagents can have their own prompts, tools, models, permissions, and
  structured output. The parent can receive validated JSON from subagents.
- Async subagents can run concurrent background tasks, but the docs mark that
  feature as preview and API-changing.
- Filesystem permissions are declarative and first-match-wins, but the default
  is permissive if no rule matches.
- Permissions apply only to built-in filesystem tools. They do not cover custom
  tools, MCP tools, or sandbox `execute` tools.
- Local filesystem and shell backends require caution. Local shell execution
  runs on the host and is not isolated.
- Human-in-the-loop interrupts can pause sensitive tool operations and resume
  with approve, reject, or edit decisions.

## Findings

### 1. Deep Agents does not solve the main source of brittleness.

The repo is brittle because it intentionally requires exact agreement between
producers and consumers. Deep Agents does not replace the simulator,
redaction, evaluator, OpenCode handoff, or final-report evidence requirements.
Those remain necessary regardless of orchestration framework.

Deep Agents can reduce custom orchestration code around planning and
subagent delegation, but the hard parts in this repo are still:

- no simulator semantic drift
- no hidden seed leakage
- candidate-local-only code writes
- exact output files and metadata
- hash-consistent task packets and prompts
- accepted OpenCode provenance
- runtime hot-path evidence
- baseline and trivial-policy comparisons
- artifact-counted 10-NN completion
- TS2 pass-through or typed exclusions
- final report citations and redaction audit

Verdict: Deep Agents may reduce orchestration boilerplate, not contract
strictness.

### 2. The current NAT runner is a compliance gate, not just an agent runner.

`NatWorkflowExecutor` is doing much more than starting agents. It:

- loads repo-defined workflow YAML
- validates required input/output artifacts
- loads credentials without printing them
- materializes a NAT-native config
- invokes the NAT CLI
- validates every required workflow step emitted a succeeded trace
- rejects undeclared functions and permissions
- verifies output artifacts by workflow purpose
- scans outputs for hidden seed leaks

Deep Agents gives a more integrated Python harness, but a replacement would
still need an equivalent `DeepAgentsWorkflowExecutor` that validates every
artifact and trace against the existing models. Without that, the migration
would trade current brittleness for weaker guarantees.

### 3. Deep Agents permissions are weaker than the current OpenCode boundary.

Deep Agents filesystem permissions are useful, but their documented limits are
important for this repo:

- They apply to built-in filesystem tools only.
- They do not apply to custom tools or MCP tools.
- They do not apply to sandbox backends with arbitrary command execution.
- If no rule matches, access is allowed.
- Local shell execution runs directly on the host and can access paths outside
  the configured root.

The current OpenCode harness is stricter for candidate implementation because
it denies repo-local skill reads, denies `.env` reads, limits workspace files,
checks immutable input hashes, captures/redacts process output, detects
source-tree side effects, and copies only accepted outputs.

Verdict: Deep Agents permissions should not replace the OpenCode harness. At
most, they can be an additional front-end guard around a repo-owned backend.

### 4. Deep Agents context engineering fits the repo's context-pack design.

This is the strongest fit. The repo already builds bounded, seed-redacted,
hash-addressed context packs and evidence packs before NAT planning. Deep
Agents has the same conceptual shape: static prompt, runtime context, context
compression, subagent isolation, long-term memory, and progressive skills.

A Deep Agents version of discovery should not let agents browse raw
`artifacts/discovery/**`. It should expose a virtual filesystem rooted on:

- `context/context_pack.json`
- `candidate_evidence/candidate_evidence_pack.json`
- `analysis_evidence/analysis_evidence_pack.json`
- selected prompt/task-packet/manifest artifacts
- read-only governance memory that contains only candidate-visible distilled
  rules, not `.cursor/skills` bodies

Verdict: adopt Deep Agents' context isolation pattern, but keep repo-owned
context-pack builders and redaction validators.

### 5. Structured subagent outputs are a good fit for NAT-authored artifacts.

Deep Agents supports structured output for top-level agents and subagents. That
maps well to existing Pydantic models and NAT proposal payloads:

- `NatIdeaProposal`
- `NatSelectorDecisionProposal`
- `NatCodingTaskPacketProposal`
- `NatReviewRecordProposal`
- `NatAnalysisReportInput` / output models
- `NatPromotionDraftProse`

The current code already learned an important lesson: LLMs should author only
proposal content while repo code computes IDs, hashes, timestamps, paths,
contract refs, and budget reports. A Deep Agents pilot should preserve that
split exactly.

Verdict: good replacement candidate for individual NAT role execution, as long
as all outputs still flow through existing validators.

### 6. Deep Agents has better ergonomics for supervisor state and human gates.

The repo currently spreads workflow state across CLI commands, runner records,
NAT traces, context packs, `search_controller.json`, solution memory, and the
final report. Deep Agents and LangGraph offer a more natural supervisor model
for:

- planning with todos
- durable thread state
- traceable subagent delegation
- streaming progress
- human approval interrupts
- long-running background work via async subagents

This is useful for operator experience and failure triage. It does not change
the underlying evaluator or artifact contracts.

Verdict: good architecture to follow for the orchestration UX, not for
candidate acceptance.

### 7. Async subagents are not mature enough to anchor the production study.

Async subagents are attractive for parallel idea generation, parallel analysis,
or long-running report work. However, the docs mark them as preview and subject
to API change. The production discovery workflow has expensive GPU work,
strict artifacts, and a durable final report; it should not depend on preview
agent APIs for its core completion path.

Verdict: use async subagents only in an experimental or UI-facing layer until
the API is stable and the repo has replay tests.

### 8. A direct migration conflicts with current repo governance.

`docs/agent_roles_and_routing.md` says discovery commands that require
agent-generated outputs must run through NAT and fail closed when NAT is
unavailable or invalid. `pyproject.toml` depends on `nvidia-nat>=1.6.0` and
registers NAT components via the `nat.components` entry point.

Replacing NAT with Deep Agents is therefore not a local implementation detail.
It would require a human-approved governance and architecture update, plus
changes to:

- `docs/agent_governance.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `configs/discovery/nat/*.yaml`
- `src/inventory_lab/discovery/nat_runner.py`
- `src/inventory_lab/discovery/nat_register.py`
- `src/inventory_lab/discovery/nat_tools.py`
- CLI docs and README runnable workflow
- regression tests for NAT config, traces, redaction, task packets, OpenCode,
  runner, and contract check

Verdict: do not migrate wholesale without an explicit roadmap phase.

### 9. Deep Agents could reduce role/config duplication if introduced behind a strict adapter.

The current NAT YAML plus Python bridge has duplication:

- repo-specific workflow YAML with governance fields
- a materialized NAT-native YAML
- Pydantic NAT tool payloads
- trace validation
- output artifact validation
- separate prompt/task-packet rendering contracts

A Deep Agents adapter could collapse some of that into Python graph
composition, model instances, typed tools, and subagent specs. But this only
helps if the adapter remains thin and all artifact contracts stay owned by the
repo.

Verdict: possible medium-term simplification, but only after a small pilot
shows fewer moving parts while preserving all fail-closed tests.

## Architecture Recommendation

Use Deep Agents as a reference architecture and optional pilot harness. Do not
replace NAT/OpenCode/evaluator architecture now.

Recommended target shape:

```text
Discovery CLI
  -> repo-owned preflight and config validation
  -> optional agent supervisor harness
       -> typed proposal tools
       -> bounded redacted context filesystem
       -> specialized subagents
       -> human interrupts for sensitive operations
  -> repo-owned artifact validators
  -> OpenCode harness for candidate code
  -> repo-owned review/static scan
  -> simulator-owned evaluator
  -> artifact-counted runner and final report
```

In this shape, the harness is replaceable. The simulator, evaluator,
candidate workspace boundary, artifact contracts, and final report are not.

## Proposed Pilot

Do not start with `discover-implement-candidate`. That path has the highest
blast radius because it touches OpenCode, candidate code, static scan, review,
and evaluator gates.

Start with a low-risk pilot:

1. Add an optional `deepagents` extra or development-only dependency.
2. Create a `DeepAgentsWorkflowExecutorProtocol` that mirrors
   `NatWorkflowExecutorProtocol` and returns the same validated artifact shape.
3. Implement only `discover-suggest` behind an explicit experimental flag or
   separate command name. It must write the same `ideas/index.jsonl` and
   `IdeaRecord` artifacts.
4. Use existing `NatWriteIdeaRecordInput` / proposal models where possible.
5. Expose only bounded baseline evidence and resolved discovery config through
   a read-only backend.
6. Deny direct reads of `.cursor/skills`, hidden promotion seed files, `.env`,
   and raw discovery archives.
7. Run the same suggest/idea regression tests and add a parity test proving the
   Deep Agents path fails closed on hidden seed leaks and invalid idea schema.

Promotion criteria for any broader migration:

- no weakened governance rules
- no direct candidate access to repo-local skills
- no hidden seed or credential leaks
- no native fallback artifacts
- same or stronger trace fields than `NatTraceRecord`
- same or fewer duplicated contract constants
- all existing contract-check, task-packet, OpenCode, evaluator, runner, and
  final-report tests remain green
- fixture-backed replay of agent outputs is deterministic

## What To Avoid

- Do not use `LocalShellBackend` for production discovery agents.
- Do not let Deep Agents custom tools bypass repo-owned permissions, redaction,
  and artifact validators.
- Do not replace OpenCode workspace checks with Deep Agents filesystem
  permissions.
- Do not expose raw `artifacts/discovery/**` or `.cursor/skills/**` to agents.
- Do not move simulator rollout, training, evaluator scoring, or runtime
  hot-path logic into an agent graph.
- Do not use async subagents as the required path for the 10-NN study until the
  API is stable and replay-tested.
- Do not loosen literal prompt-token checks or schema validation as part of a
  framework migration. If token checks are too brittle, replace them with a
  stronger structured contract, not weaker prose matching.

## Decision

Deep Agents is a better conceptual model for the discovery supervisor layer:
planning, isolated subagents, context management, durable state, structured
outputs, and human approvals. It is not a better replacement for the repo's
strict artifact/evaluator architecture.

The recommended senior-engineering decision is:

- Keep NAT/OpenCode/evaluator as the production path for now.
- Use Deep Agents as a design reference for a cleaner supervisor and context
  model.
- Run a narrow Deep Agents pilot on idea generation or analysis only.
- Consider a broader migration only after governance explicitly allows a
  non-NAT agent path and the pilot proves it preserves every fail-closed
  contract with less code and less drift.
