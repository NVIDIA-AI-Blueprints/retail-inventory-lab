# LangChain Deep Agents Migration Plan

Date: 2026-05-28

## Scope

This document records findings and a migration plan for moving the current
NAT/OpenCode discovery workflow toward LangChain Deep Agents.

Requested external sources reviewed:

- https://docs.langchain.com/oss/python/deepagents/overview
- https://docs.langchain.com/oss/python/deepagents/permissions
- https://docs.langchain.com/oss/python/deepagents/backends
- https://docs.langchain.com/oss/python/deepagents/async-subagents

Local sources reviewed:

- `docs/agent_governance.md`
- every file under `docs/`
- `README.md` discovery workflow sections
- `PLAN.md`
- current discovery source/config/test surfaces that own NAT/OpenCode contracts:
  `src/inventory_lab/discovery/*`, `src/inventory_lab/config/discovery.py`,
  `configs/discovery/*`, and discovery regression tests.

Existing workspace note: `deep-agents-review.md` already contains a review of
Deep Agents as a possible discovery workflow architecture. This migration plan
does not modify that file.

## Executive Decision

Migrate in phases. Do not do a one-shot replacement.

Deep Agents is a credible replacement for NAT as the supervisor/subagent
orchestration layer because it provides planning, subagents, structured tool
calling, context management, virtual filesystem backends, and LangGraph-backed
execution state. It is not, by itself, a replacement for the simulator,
evaluator, redaction gates, artifact schemas, OpenCode workspace isolation, or
promotion evidence requirements.

The final target must remove NAT and OpenCode as required production
dependencies, but only after Deep Agents is wrapped by repo-owned contracts that
preserve the current fail-closed behavior:

```text
Discovery CLI
  -> repo-owned config and contract preflight
  -> Deep Agents workflow executor
       -> supervisor graph
       -> role-specific subagents
       -> repo-owned typed tools
       -> bounded redacted artifact backends
       -> candidate workspace backend
  -> repo-owned artifact validators
  -> repo-owned candidate implementation harness
  -> deterministic review/static scan
  -> simulator-owned evaluator
  -> artifact-counted runner, TS2 resolver, final report, and human review
```

The simulator and evaluator remain unchanged authority surfaces. Any migration
that weakens seed redaction, candidate isolation, accepted-output hashing,
runtime hot-path gates, baseline/trivial comparison, TS2 pass-through, or final
report citation contracts should be rejected.

## Deep Agents Findings

Deep Agents overview:

- Deep Agents is an agent harness on LangChain/LangGraph with planning,
  filesystem tools, subagent spawning, context compression, memory,
  human-in-the-loop, and skills.
- `create_deep_agent(...)` composes a model, tools, system prompt, backend,
  permissions, subagents, and related runtime pieces.
- Shell-capable backends can expose an `execute` tool, but this repo should not
  expose shell execution to production discovery agents or candidate-coding
  agents.

Permissions:

- Filesystem permissions require `deepagents>=0.5.2`.
- Rules are first-match-wins.
- If no permission rule matches, the operation is allowed. This permissive
  default is not acceptable for `inventory-lab`; every agent profile must end
  with a deny-all rule.
- Permissions apply only to built-in filesystem tools: `ls`, `read_file`,
  `glob`, `grep`, `write_file`, and `edit_file`.
- Permissions do not apply to custom tools, MCP tools, or sandbox command
  execution. Therefore every repo-owned custom tool must enforce artifact,
  seed-redaction, and permission checks internally.
- Subagents inherit parent permissions by default, but a subagent permission
  spec replaces the parent spec entirely. Every subagent spec must be explicit.
- With composite backends and sandbox defaults, path permissions must be scoped
  to known route prefixes. Path rules cannot be treated as protection from shell
  commands.

Backends:

- `StateBackend` is a good default for ephemeral internal agent files and
  offloaded context.
- `CompositeBackend` is a good fit for this repo because it can route separate
  virtual paths to different stores, for example `/context/`, `/evidence/`,
  `/workspace/`, and `/memories/`.
- Deep Agents can use custom backends. This repo should implement repo-owned
  read-only artifact backends and candidate workspace backends rather than
  allowing agents to browse raw `artifacts/discovery/**`.
- The backend factory pattern is deprecated as of `deepagents` 0.5.0; use
  constructed backend instances directly.
- Backend policy hooks are needed for audit logging, content inspection,
  write validation, and redaction checks because path permissions alone are
  insufficient.

Async subagents:

- Async subagents are a preview feature in `deepagents` 0.5.0, and APIs may
  change.
- Async subagents expose `start_async_task`, `check_async_task`,
  `update_async_task`, `cancel_async_task`, and `list_async_tasks`.
- ASGI co-deployment is the recommended starting topology when graphs are in
  the same `langgraph.json`; HTTP transport is for independent scaling or
  separate teams.
- Task metadata lives in a dedicated `async_tasks` state channel, which maps
  well to run-resume and UI reattach needs.
- Production TS1 completion should not depend on async subagents until replay
  tests prove task IDs, traces, and artifact outputs remain durable across
  context compaction and restarts.

## Local Documentation Findings

### Governing Rules

`docs/agent_governance.md` is the first migration blocker. It currently says
agent workflows may use remote profiles, optional NIM, and NeMo Agent Toolkit,
and it names NAT/OpenCode live smoke paths. It also requires:

- simulator source of truth
- mandatory MDP framing
- GPU-native hot paths
- config/manifests as run authority
- baselines for claims
- agents downstream of simulator evidence
- no candidate-visible hidden seed or hidden stress leakage
- cross-artifact contract fixes at the owner, not downstream shims

The migration must update governance before changing runtime behavior. The new
rule should be "agent workflows run through the configured agent runtime" with
Deep Agents as the approved runtime, not NAT. The validation examples must move
from NAT/OpenCode live smokes to Deep Agents executor and candidate-harness
smokes.

### Current Phase And Plan

`PLAN.md` says all phases are complete, but the plan text is still explicitly
NAT/OpenCode-shaped. It also forbids direct OpenCode/NAT access to repo-local
`.cursor/skills` and requires skill-derived guidance to become typed contracts.

Migration requires a new plan phase sequence. Without updating `PLAN.md`, a
Deep Agents implementation conflicts with the current instruction that
agent-generated outputs must run through NAT.

### Discovery Architecture Docs

`docs/agent_roles_and_routing.md` is the canonical NAT/OpenCode policy doc. It
currently says agent workflows must run through NAT and fail closed when NAT is
unavailable. It defines the agent roster, model profiles, CLI mapping,
permissions, traces, and OpenCode candidate boundary.

`docs/multi-agent-architecture.md` is a NAT technical appendix. It defines NAT
workflow YAML shape, NAT functions, NAT trace records, OpenCode manifests,
candidate output summaries, review records, analysis reports, promotion drafts,
and CLI/config integration.

`docs/discovery_operations.md` is the operator runbook. It says NAT/OpenCode
cards fail closed before spawn when credentials, workflow configs, OpenCode,
trace expectations, output summaries, or reviews are missing.

`docs/algorithmic-discovery/discovery-subsystem.md` is the canonical discovery
subsystem contract. It is reusable, but the "OpenCode Candidate Workspace And
Handoff" section and several operator expectations are OpenCode/NAT-specific.

These docs must be rewritten together. Changing one without the others will
break the repository's own docs guardrails.

### Simulator, Training, And Evaluation Docs

`docs/math_appendix.md`, `docs/data_contract.md`, `docs/training_rules.md`,
`docs/simulator_tests.md`, `docs/multi_node.md`, `docs/learning-config.md`,
and `docs/overhead-analysis.md` do not need semantic changes for Deep Agents.
They do require cross-reference cleanup wherever they mention NAT/OpenCode or
agent validation examples.

The migration must not alter:

- state `(inventory, pipeline, time)`
- action shape `(B, |F|)`
- 10-step transition order
- demand/lead-time generation
- proportional rationing
- five cost components
- PPO/training hot-path boundaries
- GPU evidence rules
- TS1/TS2 dimensions and gate semantics

### UI And Operations Docs

`docs/researcher_ui_contract.md` has explicit launch metadata fields for NAT,
OpenCode, `inf_key`, workflow config, and output checks. Deep Agents migration
requires new command metadata:

- `requires_deep_agents`
- `requires_langgraph_config`
- `requires_agent_protocol_server` when async/HTTP is used
- `requires_agent_model_credentials`
- `agent_runtime`
- `agent_graph_id`
- `agent_trace`
- `candidate_workspace_summary`

The UI must continue treating agent output as draft/provenance only. It must
not convert Deep Agents status into simulator or promotion evidence.

### Documentation Index And Ancillary Docs

`docs/README.md` must update the project index.
`docs/future-work.md` should record any postponed replacement of OpenCode shell
capabilities, async subagent production hardening, or richer Deep Agents
candidate sandboxing. `docs/mlflow-instructions.md` only needs updates if
LangSmith tracing is added as a parallel agent-observability backend.

## Current Code Findings

The current NAT/OpenCode architecture has two separate compliance gates:

1. `NatWorkflowExecutor` in `src/inventory_lab/discovery/nat_runner.py` runs
   `nat run`, then validates required traces, declared functions, declared
   permissions, output artifact IDs, schema-valid output artifacts, and hidden
   seed redaction.
2. `run_opencode_harness` in
   `src/inventory_lab/discovery/opencode_harness.py` creates a controlled
   candidate workspace, materializes only explicit inputs, runs OpenCode with a
   fixed command template, validates prompt tokens, checks immutable input
   hashes, denies repo-local skill and source reads, detects source-tree side
   effects, validates outputs, hashes accepted files, writes an output summary,
   and feeds deterministic review/evaluator gates.

Deep Agents migration must reproduce both gates. A direct call to
`create_deep_agent` is not a replacement.

Current hard-wired NAT/OpenCode surfaces include:

- `pyproject.toml`: hard dependency on `nvidia-nat>=1.6.0`, NAT component entry
  point, and `langchain-core` without `deepagents`.
- `configs/discovery/nat/*.yaml`: role, model, function, permission, and
  workflow definitions.
- `configs/discovery/baseline.yaml`: `nat.workflow_config`,
  `nat.trace_dir`, and NAT permissions.
- `src/inventory_lab/config/discovery.py`: `DiscoveryNatConfig`.
- `src/inventory_lab/discovery/nat_tools.py`: NAT Pydantic payloads, function
  contracts, redaction helpers, model calls, permissions, and workflow config
  loading.
- `src/inventory_lab/discovery/nat_register.py`: NAT component registration and
  step execution.
- `src/inventory_lab/discovery/nat_runner.py`: fail-closed NAT subprocess
  executor.
- `src/inventory_lab/discovery/implementation.py`: NAT prepares the OpenCode
  manifest.
- `src/inventory_lab/discovery/opencode_harness.py`: OpenCode candidate
  subprocess boundary.
- `src/inventory_lab/discovery/models.py`: `NatTraceRecord`,
  `OpenCodeJobManifest`, `OpenCodeRunRecord`,
  `CandidateWorkspaceOutputSummary`, and candidate provenance fields.
- `src/inventory_lab/discovery/runner.py`: NAT executor protocol and accepted
  OpenCode handoff accounting.
- `tests/regression/test_discovery_nat_config.py`,
  `tests/regression/test_discovery_opencode.py`,
  `tests/regression/test_discovery_implement_candidate.py`, and
  `tests/regression/test_discovery_contract_check.py`.

## Review Addendum: Missed High/Medium Issues

The following issues are additional blockers found during a follow-up review of
the current codebase. They should be treated as part of the migration scope; the
repository is not completely transitioned away from NAT/OpenCode until these are
closed.

High priority: public command facades still expose NAT/OpenCode as production
API.

`src/inventory_lab/run.py` exposes `nat_workflow_config`, `nat_executor`,
`opencode_runtime_config`, and `opencode_runner` parameters, and returns result
objects with `nat_result` and `opencode_result`. `src/inventory_lab/cli.py`
defines `--nat-workflow-config`, NAT/OpenCode help text, and success/failure
logic that inspects `result.opencode_result.run_record.status`. The migration
must refactor these public surfaces to `AgentWorkflowConfig`,
`AgentWorkflowExecutor`, and candidate-harness result names before NAT/OpenCode
can be removed. Final acceptance should include CLI help/output checks proving
production commands no longer mention NAT/OpenCode.

High priority: the candidate workspace contract is OpenCode-named at the owning
contract layer, not only in the harness.

`src/inventory_lab/discovery/constants.py` and
`src/inventory_lab/discovery/opencode_contract.py` own required candidate output
paths, prompt tokens, prompt path-rejection rules, and output allowlists used by
prompts, task packets, contract checks, and tests. A Deep Agents harness that
still imports `opencode_required_outputs()` or `missing_opencode_prompt_contract_tokens()`
has not actually replaced the OpenCode contract. The migration needs a
runtime-neutral `candidate_workspace_contract` owner, with OpenCode names kept
only as historical aliases for old artifacts.

High priority: candidate provenance vocabulary still makes OpenCode part of
live TS1/TS2 semantics.

`RunnerSourceKind` includes `opencode`; selector logic treats
`source_kind == "opencode"` and `implementation_mechanism == "opencode_candidate"`
as NN eligibility signals; TS2 exclusion and repair diagnostics include
`opencode_provenance_missing`; model fields store `opencode_job_manifest_path`
and `opencode_run_record_path`. The migration needs a new production vocabulary
such as `candidate_harness` / `agent_candidate`, plus historical readers that
map old OpenCode records without letting OpenCode remain the live eligibility
contract.

High priority: operator smoke scripts remain NAT/OpenCode execution entry
points.

`scripts/smoke_llm.py` imports `nat_register`, `nat_tools`, and
`live_opencode_smoke`; `scripts/run_live_opencode_smoke.py` and
`scripts/run_live_nat_opencode_smoke.py` still launch the legacy live paths.
Governance and README command examples also point at these scripts. The
migration needs replacement Deep Agents model/runtime/candidate-harness smokes
and must delete or explicitly quarantine the legacy scripts before final
closeout.

High priority: the Researcher UI source code still enforces NAT/OpenCode
preflight and output contracts.

The plan mentions UI docs, but the source migration must also replace
`CommandMeta.requires_nat_credentials`, `requires_opencode_binary`, `nat_trace`,
`opencode_run_record`, `_DEFAULT_WORKFLOW_CONFIGS` under
`configs/discovery/nat`, `_preflight_nat_runtime()`,
`_preflight_opencode_binary()`, `_validate_nat_trace()`, and
`_validate_opencode_run_record()`. Otherwise UI launches will still block on
`nat` and `opencode` even after the CLI path migrates.

Medium priority: the validation/test inventory is broader than the listed
discovery regressions.

The final migration must update or retire
`tests/unit/test_opencode_harness.py`,
`tests/regression/test_discovery_opencode_redaction.py`,
`tests/regression/test_discovery_live_opencode_smoke.py`,
`tests/smoke/test_cli.py`,
`tests/unit/researcher_ui/*`,
`tests/smoke/test_artifact_browser.py`,
`tests/smoke/test_agent_copilot.py`, and
`tests/integration/test_discovery_console_smoke.py` wherever they encode
NAT/OpenCode command metadata, artifact names, telemetry headings, or preflight
checks. Passing only the discovery regression subset is insufficient.

Medium priority: dependency closeout must include the lockfile and import graph.

Removing `nvidia-nat` from `pyproject.toml` is not enough. The migration must
update `uv.lock`, verify no production import path references NAT modules or
OpenCode harness modules, and ensure package metadata no longer advertises the
`nat.components` entry point.

Medium priority: historical compatibility needs a precise isolation boundary.

The plan allows historical NAT/OpenCode artifact readers, but final acceptance
needs to name where those readers live and prove they are not imported by normal
production command execution. A small legacy-reader module plus tests against
old trace/run-record fixtures is safer than leaving `Nat*` and `OpenCode*`
models mixed into live models indefinitely.

Medium priority: Deep Agents run state must be restart-safe enough for this
repo's resume model.

`StateBackend()` is acceptable for ephemeral notes, but long-running discovery,
UI reattach, and repair classification require durable graph/thread/run IDs,
checkpoint references, and local trace artifacts under the run directory. The
migration should define which Deep Agents state is disposable and which state is
persisted before async subagents or full `discover-run` are production paths.

## Target Architecture

### Agent Runtime Layer

Add a runtime-neutral layer before deleting NAT:

- `AgentWorkflowExecutorProtocol`
- `AgentWorkflowExecutionResult`
- `AgentTraceRecord`
- `AgentRuntimeConfig`
- `AgentWorkflowConfig`

Then provide:

- `DeepAgentsWorkflowExecutor`
- `LegacyNatWorkflowExecutor` as a temporary compatibility adapter, if needed
  during migration only.

Do not keep both runtimes indefinitely. The compatibility adapter exists only
to let each migration phase prove parity before deletion.

### Deep Agents Supervisor

Represent the current NAT roles as Deep Agents supervisor/subagent specs:

- baseline steward
- hypothesis agent
- selector agent
- prompt agent
- coding task packet agent
- candidate implementation agent
- code review agent
- evaluation orchestrator
- analysis agent
- promotion drafter

Each subagent spec must declare:

- model profile
- graph ID or role ID
- tool list
- structured output model
- permission rules
- backend routes
- input artifact kinds
- output artifact kinds
- fail-closed validation expectations

Start with synchronous subagents. Add async subagents only after synchronous
parity is passing and only for long-running planning, analysis, or UI progress
work.

### Tools

Reuse the current Pydantic models and repo-owned artifact writers. The LLM
should author proposal fields only. Repo code must continue computing IDs,
timestamps, hashes, paths, context-pack refs, budget reports, and redaction
status.

Deep Agents custom tools must enforce permissions internally because Deep Agents
filesystem permissions do not cover custom tools.

Required tool wrappers:

- `read_redacted_artifacts`
- `write_idea_record`
- `select_hypotheses`
- `write_prompt_artifact`
- `write_task_packet`
- `prepare_candidate_workspace`
- `write_candidate_outputs`
- `write_review_record`
- `schedule_evaluation_command`
- `write_analysis_report`
- `draft_promotion_package`
- `write_agent_trace`

Every tool must reject:

- hidden promotion seed IDs
- hidden stress paths
- credential material
- raw unbounded archive fan-in
- path traversal
- unknown artifact IDs
- missing context/evidence pack hashes
- simulator/evaluator/baseline/source mutation requests

### Backends And Permissions

Use `CompositeBackend` with explicit routes. Recommended virtual layout:

```text
/context/        read-only DiscoveryContextPack
/evidence/       read-only DiscoveryEvidencePack and BaselineEvidencePack
/task/           read-only current prompt/task packet for coder/reviewer
/workspace/      candidate output workspace for candidate-coding agent
/memories/       optional read-only or controlled long-term memory
/scratch/        StateBackend for ephemeral planning notes
```

Default backend should be `StateBackend()` so Deep Agents internal data remains
ephemeral. Artifact and workspace routes should be repo-owned custom backends
or tightly rooted filesystem backends with policy wrappers.

Permission rules must be deny-by-default. Examples:

- Planner agents: allow read `/context/**` and `/evidence/**`; deny all writes
  except through typed custom tools.
- Prompt/task-packet agents: same read permissions; no built-in filesystem
  writes to final artifacts.
- Candidate coding agent: allow read `/task/**`; allow write only
  `/workspace/candidate.py`, `/workspace/candidate_metadata.json`, and
  explicitly allowlisted notes/config outputs; deny everything else.
- Review agent: read-only access to `/task/**` and accepted candidate output
  snapshots.
- Promotion drafter: read only redacted promotion package inputs; no candidate
  or hidden seed access.

Do not enable Deep Agents shell execution or MCP tools for production discovery
agents until a separate security review proves they cannot bypass artifact,
seed, and workspace contracts.

### Candidate Implementation Harness

Replacing OpenCode is the highest-risk part of the migration.

Implement a `DeepAgentsCandidateHarness` that preserves the OpenCode harness
contract but changes the model runtime:

1. Build the same controlled candidate workspace from explicit artifacts:
   `prompt.md`, `task_packet.json`, `candidate_metadata_template.json`, and any
   first-class scaffold artifacts.
2. Invoke a Deep Agents coding subagent with only built-in filesystem tools and
   deny-by-default permissions.
3. Do not expose shell `execute`, MCP tools, web tools, repo source, `.env`,
   `.cursor/skills`, docs, tests, or hidden artifacts.
4. Export virtual workspace files to disk only after validation.
5. Reuse the existing static scan, metadata validation, redaction scans,
   source-tree side-effect checks, output hashing, pre-handoff report, review
   record, evaluator handoff, and runtime hot-path gates.
6. Persist a `CandidateWorkspaceOutputSummary` successor with the same evidence
   content plus Deep Agents graph/thread/run metadata.

The candidate harness is not production-ready until regression tests prove it
can reject the same forbidden cases currently rejected by OpenCode:

- repo-local skill path references
- hidden seed leaks
- credential leaks
- source-tree side effects
- non-allowlisted outputs
- symlinks/path traversal
- invalid metadata
- missing runtime hot-path contract
- missing TS1 neural implementation contract
- forbidden imports and host-sync patterns

### Tracing

Replace `NatTraceRecord` with a runtime-neutral trace model. Minimum fields:

- `trace_id`
- `agent_runtime: deep_agents`
- `agent_role`
- `model_profile`
- `model_name`
- `endpoint_class`
- `workflow_config_path`
- `graph_id`
- `thread_id`
- `run_id`
- `tool_name`
- `input_artifact_ids`
- `output_artifact_ids`
- `permissions`
- `backend_routes_hash`
- `status`
- `started_at`
- `completed_at`
- `prompt_hash`
- `response_hash`
- `tool_call_hash`
- `redaction_status`
- `telemetry`

LangSmith traces may be useful operational telemetry, but local trace artifacts
remain the repository source of truth for rerun, final report, and repair
classification.

## Required Documentation Changes

Update docs as one coordinated migration. Do not leave mixed NAT/OpenCode and
Deep Agents authority statements.

Required doc changes:

- `docs/agent_governance.md`: replace NAT/OpenCode-specific rules with
  configured agent-runtime rules; add Deep Agents permission caveats; add
  Deep Agents smoke commands; preserve simulator/MDP/GPU/seed rules.
- `PLAN.md`: add migration phases and current phase marker.
- `README.md`: update setup, dependency notes, discovery agent roster,
  workflow commands, live operator expectations, and repository map.
- `docs/agent_roles_and_routing.md`: redefine the canonical roster around Deep
  Agents supervisor/subagents, model profiles, tools, backends, permissions,
  and trace requirements.
- `docs/multi-agent-architecture.md`: replace NAT technical appendix with
  Deep Agents architecture, `langgraph.json` topology, backend routes,
  permission examples, tool schemas, and trace model.
- `docs/discovery_operations.md`: replace NAT/OpenCode preflight and runbook
  wording with Deep Agents executor and candidate-harness contracts.
- `docs/algorithmic-discovery/discovery-subsystem.md`: update candidate
  workspace/handoff, execution isolation, score provenance, context-pack
  consumers, and operator expectations.
- `docs/config_schema.md`: replace `nat` config examples with
  `agent_runtime` / `deep_agents` config examples.
- `docs/researcher_ui_contract.md`: update launch metadata, output checks,
  telemetry artifacts, agent action cards, and command prerequisites.
- `docs/README.md`: update the index entry for the multi-agent architecture.
- `docs/simulator_tests.md`: update agent workflow acceptance examples only.
- `docs/training_rules.md`: update any agent wording but keep training
  semantics unchanged.
- `docs/multi_node.md`: only update cross references if command names change.
- `docs/mlflow-instructions.md`: optionally add LangSmith as separate
  agent-trace telemetry; do not mix with simulator KPI tracking.
- `docs/future-work.md`: record deferred async-subagent production hardening,
  sandboxed candidate coding, or LangSmith deployment decisions.
- `docs/algorithmic-discovery/*.md`: update NAT model-profile references to
  Deep Agents profile references while preserving algorithm-discovery guidance.

Also update docs guardrails:

- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- any README workflow parser that currently expects NAT/OpenCode wording.

## Required Architecture Changes

### Dependencies

Change `pyproject.toml` in a migration phase:

- add `deepagents>=0.5.2`
- add required LangGraph runtime packages if not pulled by `deepagents`
- add provider integrations needed for the current model profiles, likely an
  OpenAI-compatible LangChain chat provider
- keep `langchain-core` only if still needed directly
- update `uv.lock` in the same phase as dependency changes
- remove `nvidia-nat` and the `nat.components` entry point only after all
  production commands are Deep Agents-backed and legacy tests are retired

### Configs

Add:

```text
configs/discovery/deep_agents/base_models.yaml
configs/discovery/deep_agents/suggest.yaml
configs/discovery/deep_agents/plan_candidates.yaml
configs/discovery/deep_agents/implement_candidate.yaml
configs/discovery/deep_agents/analyze.yaml
configs/discovery/deep_agents/promote.yaml
configs/discovery/deep_agents/discovery_loop.yaml
configs/discovery/deep_agents/permissions.yaml
configs/discovery/deep_agents/backends.yaml
langgraph.json
```

Deprecate, then delete:

```text
configs/discovery/nat/*.yaml
```

Update `configs/discovery/baseline.yaml`:

- replace `nat:` with `agent_runtime:` or `deep_agents:`
- include workflow config path, trace dir, graph IDs, backend policy, and
  permission profile
- preserve all current target, seed, gate, runtime hot-path, workflow-count,
  and readiness fields

### Source Modules

Add:

```text
src/inventory_lab/discovery/agent_runtime.py
src/inventory_lab/discovery/deep_agents_runner.py
src/inventory_lab/discovery/deep_agents_tools.py
src/inventory_lab/discovery/deep_agents_backends.py
src/inventory_lab/discovery/deep_agents_permissions.py
src/inventory_lab/discovery/deep_agents_graphs.py
src/inventory_lab/discovery/deep_agents_candidate_harness.py
src/inventory_lab/discovery/candidate_workspace_contract.py
src/inventory_lab/discovery/legacy_agent_artifacts.py
```

Refactor:

- `src/inventory_lab/config/discovery.py`: replace `DiscoveryNatConfig` with
  runtime-neutral `DiscoveryAgentConfig` and Deep Agents-specific nested config.
- `src/inventory_lab/discovery/models.py`: introduce runtime-neutral trace and
  candidate harness models while maintaining old model readers during
  migration.
- `src/inventory_lab/discovery/runner.py`: depend on
  `AgentWorkflowExecutorProtocol`, not NAT-specific protocol.
- `src/inventory_lab/discovery/implementation.py`: route candidate
  implementation through `DeepAgentsCandidateHarness` once parity is proven.
- `src/inventory_lab/run.py` and `src/inventory_lab/cli.py`: replace
  NAT/OpenCode parameters, help text, result-field handling, and public command
  messaging with runtime-neutral agent/candidate-harness names.
- `src/inventory_lab/discovery/constants.py` and
  `src/inventory_lab/discovery/opencode_contract.py`: move live workspace
  output, prompt-token, and path-visibility contracts to
  `candidate_workspace_contract.py`; leave OpenCode names only in legacy readers
  or historical aliases.
- `src/inventory_lab/discovery/contract_check.py`: add Deep Agents config,
  permission, backend, prompt/task-packet, candidate-harness, TS2, and final
  report drift diagnostics.
- `src/inventory_lab/discovery/prompts.py` and
  `src/inventory_lab/discovery/task_packets.py`: keep the same candidate-visible
  contracts, but rename NAT-specific metadata to agent-runtime metadata.
- `src/inventory_lab/discovery/analysis.py`, `promotion.py`, `planning.py`,
  `selector.py`, and `review.py`: replace NAT trace assumptions, OpenCode
  provenance vocabulary, and OpenCode environment-blocker diagnostics with
  runtime-neutral traces and candidate-harness provenance.
- `src/inventory_lab/researcher_ui/*`: update launch prerequisites and output
  validators from NAT/OpenCode to Deep Agents/candidate harness, including
  launch preview metadata, console preflights, artifact browser telemetry
  headings, and UI copilot trace builders.
- `scripts/smoke_llm.py`, `scripts/run_live_opencode_smoke.py`, and
  `scripts/run_live_nat_opencode_smoke.py`: replace with Deep Agents model,
  runtime, and candidate-harness smokes or move to a clearly legacy-only area.

Delete after migration:

```text
src/inventory_lab/discovery/nat_runner.py
src/inventory_lab/discovery/nat_register.py
src/inventory_lab/discovery/nat_tools.py
src/inventory_lab/discovery/opencode_contract.py
src/inventory_lab/discovery/opencode_harness.py
src/inventory_lab/discovery/live_opencode_smoke.py
scripts/run_live_opencode_smoke.py
scripts/run_live_nat_opencode_smoke.py
```

Do not delete OpenCode models until final report and old artifact readers can
either migrate or tolerate historical records.

### CLI

Keep user-facing command names where possible:

- `discover-suggest`
- `discover-plan-candidates`
- `discover-implement-candidate`
- `discover-review`
- `discover-run`
- `discover-analyze`
- `discover-promote`

Change flags gradually:

- introduce `--agent-workflow-config`
- deprecate `--nat-workflow-config`
- avoid a broad `--runtime` fallback flag for production; runtime should come
  from validated config

Commands requiring agent-generated outputs must still fail closed when Deep
Agents runtime, model credentials, graph registration, required traces, or
validated output artifacts are missing.

## Migration Phases

### Phase 0 - Governance And Design Freeze

Goal: Make Deep Agents an approved planned runtime before implementation.

Changes:

- update `PLAN.md`
- update `docs/agent_governance.md`
- add this migration plan to docs guardrails if desired
- add no runtime behavior

Acceptance:

- governance no longer requires NAT specifically
- simulator, MDP, GPU, redaction, and artifact rules are unchanged
- `scripts/check_discovery_docs.py` understands the new phase wording

### Phase 1 - Runtime-Neutral Agent Contracts

Goal: Introduce generic agent runtime contracts while keeping NAT behavior.

Changes:

- add `AgentWorkflowExecutorProtocol`
- add `AgentTraceRecord`
- add `DiscoveryAgentConfig`
- adapt runner/planning/analyze/promote code to generic interfaces
- keep `NatWorkflowExecutor` as legacy adapter

Acceptance:

- all existing NAT/OpenCode tests pass
- no command behavior changes
- docs state this is a compatibility layer, not a completed migration

### Phase 2 - Deep Agents Suggest And Analyze Pilot

Goal: Replace low-risk NAT workflows first.

Scope:

- `discover-suggest`
- `discover-analyze`

Why first:

- no candidate code execution
- no OpenCode replacement yet
- outputs are typed artifacts already validated by repo code

Acceptance:

- Deep Agents path writes the same `IdeaRecord`, idea index, analysis reports,
  solution-memory records, and trace artifacts
- hidden seed and credential leak tests pass
- invalid structured output fails closed
- no raw archive fan-in enters agent context
- NAT and Deep Agents fixture outputs are parity-tested

### Phase 3 - Deep Agents Planning And Task Packets

Goal: Replace NAT selector, prompt, and task-packet workflows.

Scope:

- `discover-plan-candidates`
- planning part of `discover-run`

Acceptance:

- `DiscoveryContextPack` remains the only planning context surface
- prompts and task packets still contain runtime hot-path and TS1 neural
  implementation contracts
- task-packet hashes and context-pack citations match existing validators
- no `.cursor/skills`, hidden seed IDs, hidden stress paths, `.env`, or
  candidate-invisible paths are visible

### Phase 4 - Deep Agents Candidate Harness Parity

Goal: Replace OpenCode with a Deep Agents candidate-coding harness.

Scope:

- `discover-implement-candidate`
- candidate implementation step inside `discover-run`

Acceptance:

- no shell execution in production candidate coding
- only allowlisted workspace outputs are writable
- existing OpenCode forbidden-case tests have Deep Agents equivalents
- candidate metadata and implementation provenance remain hash-consistent
- review and evaluator gates receive the same accepted candidate shape
- runtime hot-path fixture tests pass through the Deep Agents harness

No-go:

- if Deep Agents cannot safely produce candidate files without shell/MCP/custom
  tool bypass risk, do not declare the migration complete; keep OpenCode only as
  the current legacy boundary while a stronger non-OpenCode sandbox design is
  approved.

### Phase 5 - Deep Agents Full Discovery Loop

Goal: Run the TS1 10-NN workflow without NAT.

Scope:

- `discover-run`
- evaluation orchestrator trace
- analysis loop
- TS2/final report artifact citations

Acceptance:

- 10 completed NN candidates are counted only from artifacts
- TS2 pass-through still resolves every TS1-passing NN candidate
- final report classifies complete and blocked outcomes from persisted artifacts
- Deep Agents traces cite every agent-produced artifact
- missing Deep Agents runtime or credentials is `blocked_environment`
- missing/malformed output artifacts are `blocked_artifact_contract`

### Phase 6 - Remove NAT And OpenCode Production Dependencies

Goal: Delete legacy runtime surfaces.

Changes:

- remove NAT dependency and entry point
- delete NAT configs and source modules
- remove OpenCode install/run docs from production path
- remove `--nat-workflow-config` and OpenCode-specific public parameters from
  production CLI/API signatures
- replace OpenCode candidate provenance strings, run directories, output checks,
  and TS2 repair diagnostics with candidate-harness equivalents
- replace NAT/OpenCode live smoke scripts with Deep Agents runtime and
  candidate-harness smokes
- update `uv.lock` and verify no production package metadata advertises NAT
  entry points
- keep historical artifact readers for old run directories
- rename remaining `Nat*` symbols or provide compatibility aliases only for
  historical records

Acceptance:

- `rg "NAT|OpenCode|opencode|nvidia-nat|nat-workflow"` shows only historical
  compatibility notes or migration docs
- `inventory-lab --help` and `inventory-lab discover-* --help` expose only
  Deep Agents / agent-runtime production flags and output wording
- Researcher UI preflight and output checks no longer require `nat`,
  `opencode`, `nat_trace`, or `opencode_run_record` for production launches
- `uv lock` / dependency inspection shows `nvidia-nat` absent from the active
  environment
- docs guardrail passes
- full discovery regression suite passes
- final report can still read older NAT/OpenCode traces as historical inputs

## Validation Plan

Minimum validation during phases:

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
uv run python -m pytest tests/regression/test_discovery_contract_check.py -q
uv run python -m ruff check src/ tests/
```

Deep Agents pilot validation:

```bash
uv run python -m pytest tests/regression/test_discovery_nat_config.py -q
```

That test path should be renamed or duplicated for Deep Agents as migration
progresses.

Candidate harness parity validation:

```bash
uv run python -m pytest tests/regression/test_discovery_opencode.py -q
uv run python -m pytest tests/unit/test_opencode_harness.py tests/regression/test_discovery_opencode_redaction.py -q
uv run python -m pytest tests/regression/test_discovery_implement_candidate.py::test_fixture_opencode_neural_candidate_reaches_runtime_hot_path_gate tests/regression/test_discovery_implement_candidate.py::test_fixture_opencode_runtime_ratio_failure_writes_repair_context -q
```

Those should become Deep Agents candidate-harness tests before OpenCode removal.

UI/operator closeout validation:

```bash
uv run python -m pytest tests/smoke/test_cli.py tests/unit/researcher_ui tests/smoke/test_agent_copilot.py tests/smoke/test_artifact_browser.py tests/integration/test_discovery_console_smoke.py -q
uv run python -m pytest tests/regression/test_discovery_live_opencode_smoke.py -q
```

Those paths should be renamed or replaced so final validation proves Deep Agents
runtime/candidate-harness behavior, not live OpenCode.

Closeout validation for final migration:

```bash
uv run python -m pytest -m "not gpu and not slow"
uv run python -m pytest tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_evaluator.py -q
uv run python -m ruff check src/ tests/
uv lock --check
git diff --check
```

GPU-sensitive validation still depends on `configs/runtime/compute.yaml`. If it
requests CUDA, the migration is not complete for GPU-sensitive discovery claims
until CUDA-visible runtime hot-path evidence is collected.

## Risk Register

High risk: Deep Agents permissions do not cover custom tools or shell/sandbox
execution.

Mitigation: no production shell/MCP tools; repo-owned custom tools enforce
redaction and permission checks internally; deny-by-default filesystem rules.

High risk: replacing OpenCode removes an external coding boundary with known
safe-mode behavior.

Mitigation: implement Deep Agents candidate harness as a separate parity phase;
reuse all post-run validators; keep OpenCode only as the current legacy path
until non-OpenCode parity is proven, then remove it from production.

High risk: docs drift during partial migration.

Mitigation: introduce runtime-neutral names first, update docs in coordinated
phase sets, and extend docs guardrails before deleting old names.

High risk: OpenCode remains embedded as candidate provenance rather than only as
historical artifact vocabulary.

Mitigation: define new production source-kind and implementation-mechanism
values before Phase 4; migrate selector, TS2 resolver, final report, UI, and
repair diagnostics together; keep OpenCode aliases behind explicit
legacy-reader boundaries only.

High risk: UI and operator scripts continue to block on NAT/OpenCode after the
CLI migrates.

Mitigation: treat `src/inventory_lab/researcher_ui/*`, `scripts/smoke_llm.py`,
and live smoke scripts as migration-owned surfaces with dedicated closeout
tests.

Medium risk: async subagents are preview and may change.

Mitigation: use synchronous subagents for production path; pilot async only for
UI progress or analysis after replay tests.

Medium risk: LangSmith/LangGraph traces could be mistaken for repo artifacts.

Mitigation: local `AgentTraceRecord` remains source of truth; external tracing
is telemetry only.

Medium risk: model provider integration changes model names or request shape.

Mitigation: preserve exact model profile strings in config and traces; add
smoke tests that report only non-secret metadata.

Medium risk: lockfile or package metadata keeps NAT importable after source
cleanup.

Mitigation: update `uv.lock`, remove the `nat.components` entry point, and add
closeout checks over imports, CLI help, and dependency metadata.

## Open Human Decisions

The final target is no longer open: production discovery must transition away
from both NAT and OpenCode. Historical readers for old run directories may
remain, but they must not be production execution paths.

1. Whether Deep Agents should run only locally, or whether LangSmith
   Deployments / Agent Protocol HTTP subagents are allowed for selected roles.
2. Whether LangSmith tracing is desired as operational telemetry. It should not
   replace local artifact traces.
3. Which provider integration should back the current NVIDIA Inference API
   model profiles in LangChain model initialization.
4. Whether candidate-coding agents may ever receive shell execution. The
   recommended answer is no for production discovery.

## Bottom Line

The migration is feasible if Deep Agents is treated as an orchestration harness
behind the existing repository contracts. It is not feasible as a direct swap
for NAT/OpenCode without first rebuilding the compliance behavior NAT and
OpenCode currently provide.

The safest path is:

1. approve governance changes;
2. add runtime-neutral agent contracts;
3. pilot Deep Agents on suggest/analyze;
4. migrate planning/task packets;
5. prove a Deep Agents candidate harness matches OpenCode isolation;
6. migrate the full loop;
7. delete NAT/OpenCode production dependencies only after parity tests and docs
   guardrails pass.
