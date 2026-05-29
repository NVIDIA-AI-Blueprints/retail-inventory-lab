# Plan

## Current Phase

**Current Phase:** Phase 8 - Public CLI, UI, And Operator Smoke Migration

**Status:** pending

**Next Phase:** Phase 9 - Coordinated Documentation And Guardrail Migration

**Approval Gate:** Pending parent coordinator checkpoint and assignment. Do not
start Phase 8 without parent coordinator assignment.

This roadmap supersedes the completed NAT/OpenCode hot-path contract roadmap.
Completed work from the previous plan is intentionally not retained as active
phase work. The remaining work is the Deep Agents migration described in
`deep-agents-migration.md`, with the same executable phase contract required by
`.cursor/skills/implement-whole-plan/SKILL.md`.

## Problem Statement

The current discovery workflow is still shaped around NeMo Agent Toolkit (NAT)
and OpenCode. NAT is used as the discovery supervisor/subagent orchestration
layer, while OpenCode is used as the candidate coding boundary. Those surfaces
are now embedded in public CLI/API parameters, discovery config, docs, tests,
Researcher UI preflight logic, live smoke scripts, candidate provenance models,
runner eligibility logic, TS2 repair diagnostics, dependency metadata, and
candidate workspace contract names.

`deep-agents-migration.md` concludes that production discovery should migrate to
LangChain Deep Agents, but only behind repo-owned contracts. Deep Agents may
replace NAT/OpenCode orchestration and candidate-coding runtime requirements;
it must not replace the simulator, evaluator, artifact validators, redaction
gates, static scan, runtime hot-path gates, baseline comparison, TS2
pass-through, final report citations, or human review.

The implementation must proceed in phases. Early phases introduce
runtime-neutral contracts and a real Deep Agents execution layer while keeping
legacy behavior passing. Later phases migrate low-risk agent workflows, then
planning/task-packet workflows, then the candidate harness, then the full
discovery loop and public operator surfaces. Only after parity and closeout
tests pass may NAT and OpenCode production dependencies be deleted.

## Implementation Assumptions

- Deep Agents is the approved target production agent runtime for this roadmap.
- Production discovery uses synchronous Deep Agents supervisor/subagent
  execution until durable replay tests justify async subagents.
- Production candidate coding must not expose shell execution, MCP tools, web
  tools, repo source, `.env`, `.cursor/skills`, docs, tests, hidden artifacts,
  or unbounded artifact archives to the coding agent.
- Deep Agents filesystem permissions are deny-by-default and are not treated as
  sufficient protection for custom tools. Every repo-owned custom tool enforces
  redaction, artifact, path, permission, and mutation rules internally.
- Local persisted `AgentTraceRecord` artifacts remain the source of truth for
  rerun, repair classification, final reports, and audit. External traces such
  as LangSmith may be added only as optional telemetry.
- Existing NVIDIA Inference API model profile strings remain config-owned and are
  not changed by the adapter choice. The LangChain provider is selected from the
  validated `endpoint_class`, not hidden logic, using this map:
  `nvidia_inference_api` and `nim` -> `langchain-nvidia-ai-endpoints`
  (`ChatNVIDIA`, with the configured `endpoint_url`/base URL); `openai_compatible`
  -> `langchain-openai` (`ChatOpenAI`) with the configured base URL. Structured
  output maps the validated `structured_output` mode to a LangChain
  structured-output strategy: `guided_json` -> NVIDIA guided decoding via
  `ChatNVIDIA.with_structured_output(...)`; `json_schema` ->
  `with_structured_output(..., method="json_schema")`. The repo still computes
  IDs, hashes, paths, and audit metadata; the LLM authors only proposal fields.
- Historical NAT/OpenCode artifact readers may remain after migration, but only
  behind explicit legacy-reader boundaries that are not imported by normal
  production command execution. Those readers live in a single owned module,
  `src/inventory_lab/discovery/legacy_agent_artifacts.py`, introduced before any
  phase relies on historical-record compatibility.
- The migration's previously open human decisions are resolved for this
  roadmap and are not reopened mid-implementation:
  - Deep Agents runs locally with synchronous supervisor/subagent execution;
    LangSmith Deployments and Agent Protocol HTTP subagents are out of scope.
  - LangSmith may be added only as optional external telemetry; the local
    `AgentTraceRecord` remains the source of truth.
  - `langchain-nvidia-ai-endpoints` (`ChatNVIDIA`) backs `nvidia_inference_api`
    and `nim` model profiles; `langchain-openai` (`ChatOpenAI` with base URL)
    backs `openai_compatible` profiles. See the assumption above for the
    structured-output mapping.
  - Candidate-coding agents never receive shell execution, MCP, or web tools in
    production.

## Plan Review Findings And Resolutions

A 2026-05-28 implementation-readiness review of this plan against the current
codebase surfaced the following high/medium issues. Each is resolved here and in
the affected phase. Treat these resolutions as binding plan contracts.

### High Priority

- **H1 - Model-provider mapping is under-specified.** The model profiles use more
  than one `endpoint_class` (`nvidia_inference_api` and `openai_compatible` today;
  `nim` is also supported in code) and more than one `structured_output` mode
  (`guided_json` and `json_schema`). A single `langchain-nvidia-ai-endpoints` /
  `ChatNVIDIA` adapter does not cleanly back the `openai_compatible` profiles, and
  the guided-decoding vs json-schema structured-output split is the core of the
  "LLM authors proposal fields, repo validates" contract. Resolution: Phase 2
  must implement an explicit `endpoint_class -> LangChain provider` map and a
  `structured_output -> structured-output strategy` map, and add the
  OpenAI-compatible provider dependency. See updated Implementation Assumptions
  and Phase 2.

- **H2 - Docs-guardrail / doc-wording phase coupling.**
  `scripts/check_discovery_docs.py` `REQUIRED_TOKENS` currently *require* OpenCode
  tokens (`OpenCodeRunRecord`, `CandidateWorkspaceOutputSummary`, "does not invoke
  NAT/OpenCode", "OpenCode required prompt and workspace outputs") in `README.md`,
  `docs/discovery_operations.md`, and
  `docs/algorithmic-discovery/discovery-subsystem.md`. Phases 0, 3, and 8 each run
  the full token-enforcing `check_discovery_docs.py` while editing those same
  docs, but the required-token migration is deferred to Phase 9, and the script
  has no read-only mode. Resolution: the new "Cross-Phase Guardrail Coupling"
  plan-wide contract applies, Phase 8's non-existent "read-only" step is
  corrected, and any phase before Phase 9 must keep every still-required token
  present (relabeled as legacy if needed) so its own validation passes. See
  Plan-Wide Contracts, Phase 3, and Phase 8.

- **H3 - Candidate-harness isolation parity is the genuine migration risk.** Deep
  Agents filesystem permissions cover built-in filesystem tools only and default
  to allow-on-no-match; they are weaker than the current OpenCode subprocess
  boundary. Phase 6 may legitimately end `blocked` if Deep Agents cannot match
  OpenCode isolation without shell/MCP/custom-tool bypass. This is reflected in
  Phase 6 acceptance and is the dominant reason overall confidence is not higher.

### Medium Priority

- **M1 - Migration-doc phase numbering diverges from PLAN.md.**
  `deep-agents-migration.md` (a required read) numbers phases 0-6; this plan
  numbers phases 0-10. Resolution: `deep-agents-migration.md` is authoritative for
  findings, target architecture, tool/trace/backend contracts, and the risk
  register only. Its phase numbering and grouping are superseded by this PLAN.md.
  Approximate map: migration-doc Phase 2 -> PLAN Phase 3; migration-doc Phase 3 ->
  PLAN Phase 4; migration-doc Phase 4 -> PLAN Phase 6; migration-doc Phase 5 ->
  PLAN Phase 7; migration-doc Phase 6 -> PLAN Phases 8-10.

- **M2 - Existing suggest/selector regression coverage is unreferenced.** Current
  idea/selector behavior is covered by
  `tests/regression/test_discovery_ideas_selector.py`, which is not listed in any
  phase. Resolution: it is added to Phase 3 (suggest) and Phase 4 (selector) write
  surfaces and validation commands.

- **M3 - Legacy-reader test fixtures must be snapshotted before producers are
  deleted.** Phase 10 deletes NAT/OpenCode producers, but the Phase 5/Phase 10
  legacy-reader tests need frozen historical `NatTraceRecord` and
  `OpenCodeRunRecord` fixtures. Resolution: Phase 5 captures representative
  historical fixtures into the test tree while the producers still exist.

- **M4 - `coding_agent_profile` is pinned to an OpenCode literal in the typed
  task-packet contract.** `CodingTaskPacket` pins
  `coding_agent_profile: Literal[OPENCODE_REQUIRED_CODING_PROFILE]`. Resolution:
  Phases 4-5 introduce a runtime-neutral coding-profile contract with an OpenCode
  historical alias, not only renamed prose.

- **M5 - Candidate-implementation default-path ownership is ambiguous across
  Phases 6-7.** Resolution: Phase 6 builds and parity-proves
  `DeepAgentsCandidateHarness` and switches the standalone
  `discover-implement-candidate` production default to it; Phase 7 wires the same
  harness into the `discover-run` loop.

- **M6 - `langgraph.json` purpose under synchronous-only scope.** With async
  subagents and Agent Protocol HTTP out of scope, `langgraph.json` is graph
  topology/registration documentation for local synchronous `create_deep_agent`
  execution, not a deployment-server manifest. `requires_langgraph_config` and
  `requires_agent_protocol_server` (Phase 8) must be present-but-not-hard-blocking
  for local synchronous launches.

- **M7 - Dependency resolution is a real environment gate.** Phase 2 adds
  `deepagents>=0.5.2`, LangGraph, and provider integrations against
  `langchain-core>=1.4.0`; version compatibility and index access are required. If
  `uv lock`/import resolution cannot be satisfied offline or versions conflict,
  Phase 2 is `blocked_environment` with the exact unmet constraint.

- **M8 - Governance must not name smoke scripts before they exist.** Phase 0
  rewrites governance smoke examples, but `scripts/smoke_deep_agents.py` and the
  candidate-harness smoke do not exist until Phase 8. Resolution: Phase 0 labels
  those commands planned/forthcoming and keeps one working interim verification
  path documented.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `PLAN.md`
- `.cursor/skills/implement-whole-plan/SKILL.md`
- `deep-agents-migration.md`
- `deep-agents-review.md`
- `README.md`
- `docs/README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/algorithmic-discovery/inventory-mdp-policy-discovery.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `docs/researcher_ui_contract.md`
- `docs/config_schema.md`
- `docs/training_rules.md`
- `docs/math_appendix.md`
- `docs/simulator_tests.md`
- `docs/multi_node.md`
- `docs/future-work.md`
- `docs/mlflow-instructions.md`
- `configs/runtime/compute.yaml`
- `configs/discovery/baseline.yaml`
- `configs/discovery/seeds/` only when the active phase touches seed-bundle
  contracts; use `configs/discovery/baseline.yaml` for seed split wiring
  otherwise. Seed-bundle read restrictions below still apply.
- `configs/discovery/nat/` while legacy compatibility remains active.
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/run.py`
- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/nat_register.py` while legacy compatibility
  remains active.
- `src/inventory_lab/discovery/nat_runner.py` while legacy compatibility
  remains active.
- `src/inventory_lab/discovery/nat_tools.py` while legacy compatibility
  remains active.
- `src/inventory_lab/discovery/opencode_contract.py` while legacy compatibility
  remains active.
- `src/inventory_lab/discovery/opencode_harness.py` while legacy compatibility
  remains active.
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/static_scan.py`
- `src/inventory_lab/researcher_ui/`
- `scripts/check_discovery_docs.py`
- `scripts/smoke_llm.py` while legacy compatibility remains active.
- `scripts/run_live_opencode_smoke.py` while legacy compatibility remains
  active.
- `scripts/run_live_nat_opencode_smoke.py` while legacy compatibility remains
  active.
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_nat_config.py` while legacy compatibility
  remains active.
- `tests/regression/test_discovery_opencode.py` while legacy compatibility
  remains active.
- `tests/regression/test_discovery_opencode_redaction.py` while legacy
  compatibility remains active.
- `tests/regression/test_discovery_live_opencode_smoke.py` while legacy
  compatibility remains active.
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/smoke/test_cli.py`
- `tests/unit/researcher_ui/`
- `tests/smoke/test_agent_copilot.py`
- `tests/smoke/test_artifact_browser.py`
- `tests/integration/test_discovery_console_smoke.py`
- `pyproject.toml`
- `uv.lock`

Seed-bundle files are not blanket required reads. Read only the non-hidden seed
bundle files required by the active phase. Treat promotion or hidden seed
bundles as restricted: inspect them only when the phase explicitly owns
promotion-seed contract or redaction behavior, and never copy, print, summarize,
or expose hidden seed IDs in prompts, diagnostics, notes, tests, review
comments, or candidate-visible artifacts.

Repo-local `.cursor/skills` files are repository maintainer reference material
only. Read a specific skill file only when the active phase explicitly modifies
or cites it as a repo-maintainer checklist. Do not add `.cursor/skills` paths,
file bodies, or direct read permissions to Deep Agents backends, candidate
workspaces, prompts, task packets, manifests, evidence packs, trace artifacts,
or generated candidate context.

## Non-Goals

- Do not change simulator transition, demand, lead-time, supplier,
  lost-sales/backorder, rationing, inventory nonnegativity, cost, reward, KPI,
  graph, rollout, seed, or action semantics.
- Do not make Deep Agents, prompts, tools, backends, candidate harnesses,
  wrappers, UI code, or docs the source of simulator truth.
- Do not expose shell execution, MCP tools, web tools, repo source, `.env`,
  `.cursor/skills`, docs, tests, hidden artifacts, or unbounded artifact
  archives to production discovery agents or candidate-coding agents.
- Do not rely on Deep Agents path permissions alone for custom tool safety.
  Custom tools must validate permissions and redaction internally.
- Do not introduce placeholder, dummy, mock, no-op, fallback, or simulated
  success implementations as production migration work.
- Do not keep NAT and Deep Agents as indefinite parallel production runtimes.
  NAT compatibility is temporary and must be removed by the closeout phase.
- Do not keep OpenCode-named contracts as live production candidate workspace
  authority. OpenCode names may remain only in explicit historical readers.
- Do not weaken `runtime_gpu_hot_path`, `max_act_time_ratio`, static scan,
  runtime guards, import allowlists, artifact allowlists, prompt-token checks,
  redaction checks, hidden-seed protections, final report citations, or
  evaluator rejection categories.
- Do not switch CUDA hot-path validation to CPU to avoid enforcement. CPU
  timing remains diagnostic unless the configured runtime and evidence contract
  explicitly make GPU evidence unnecessary.
- Do not run live Deep Agents model calls, TS2 stress, champion bakeoff,
  promotion review, or long discovery runs unless the active phase explicitly
  lists that validation and required credentials/GPU access are available.
- Do not expose held-out seed IDs, hidden stress scenarios, credentials,
  generated artifact dumps, direct skill bodies, or unapproved discovery
  artifacts in prompts, artifacts, diagnostics, tests, notes, or review
  comments.

## Plan-Wide Contracts

- The simulator remains the source of truth for transition, stochastic-process,
  feasibility, cost, reward, KPI, and action semantics.
- Every changed candidate-facing, agent-facing, evaluator-facing, prompt,
  task-packet, tool, backend, trace, UI, or config contract must preserve MDP
  framing: state, decision, exogenous information, transition, and objective
  semantics remain simulator-owned.
- The evaluator remains the source of truth for candidate acceptance. Producer
  and Deep Agents checks may fail earlier, but they must not weaken downstream
  evaluator gates.
- Configuration and persisted manifests define runtime, model profiles,
  permissions, backend routes, graph IDs, seeds, artifact roots, budgets,
  candidate workspace outputs, traces, and execution settings.
- Deep Agents runtime behavior is accessed through repo-owned
  `AgentWorkflowExecutorProtocol`, `AgentWorkflowConfig`, `AgentRuntimeConfig`,
  `AgentTraceRecord`, and candidate harness models. Production code must not
  depend directly on NAT or OpenCode names after the migration phase that owns
  that surface.
- Deep Agents backends must be routed and deny-by-default. Recommended routes
  are `/context/`, `/evidence/`, `/task/`, `/workspace/`, `/memories/`, and
  `/scratch/`; repo-owned policy wrappers must audit reads and validate writes.
- Repo-owned Deep Agents custom tools author or persist artifacts only through
  existing Pydantic models and artifact writers. LLM outputs may propose fields;
  repo code computes IDs, timestamps, hashes, paths, context refs, budget
  reports, and redaction status.
- Agent-definition strictness is scoped, not blanket. The explicit definition
  this plan requires - per-subagent permission specs, deny-all tails, typed
  tools, validated artifacts, local traces, artifact-counted completion - is
  required by repo safety contracts, not by Deep Agents itself, which permits
  dynamic supervisor planning, optional subagents, and consolidated roles.
  Implementers may use that latitude where it is safe: the supervisor's internal
  planning/todos may be dynamic, and low-risk roles (for example suggest and
  analyze) may be consolidated into fewer subagents or tools rather than cloning
  the NAT role roster one-for-one. The latitude never reaches the contract
  boundaries - permission specs stay explicit and deny-by-default, custom tools
  enforce their own policy, artifact/trace/redaction contracts stay typed and
  repo-owned, the candidate-coding subagent stays a strictly isolated
  no-shell/no-MCP/no-web boundary, and agent planning or agent text is never the
  authority for success; completion and acceptance are judged only from
  persisted artifacts and the evaluator.
- Candidate workspaces expose only controlled inputs such as `prompt.md`,
  `task_packet.json`, `candidate_metadata_template.json`, and first-class
  generated scaffold artifacts with owners, allowlists, hashes, redaction
  checks, and tests.
- Generated TS1 neural `CandidatePolicy.act()` implementations must remain
  GPU-native, vectorized, shape-static, use observation values, rely on
  `context.action_dim`, emit shape `(B, |F|)`, and leave action decoding to the
  evaluator.
- Agent suggestions that change simulator, graph/config, reward, action,
  stochastic-process, feasibility, cost, KPI, or seed semantics are modeling
  proposals and must stop for explicit review.
- Historical compatibility must be isolated. Old NAT/OpenCode trace/run-record
  readers may parse previous run directories, but normal production command
  execution must not import or require NAT/OpenCode modules after closeout.
- Cross-phase guardrail coupling. Any phase that changes documentation wording,
  CLI help text, or output strings enforced by `scripts/check_discovery_docs.py`
  (`REQUIRED_TOKENS`, `RETIRED_TOKENS`, contract-preflight/diagnostic token sets),
  by `tests/regression/test_agent_governance_docs.py`, or by
  `src/inventory_lab/discovery/contract_check.py` must update the corresponding
  guardrail token set in the same phase. A phase may not leave the repo in a state
  where its own listed validation command fails. Where a phase defers the
  authoritative token migration to a later phase, it must keep the still-required
  tokens present (relabeled as legacy if needed) rather than removing them early.

## Phase Execution Schema

Each phase must include and preserve:

- `**Status:** pending|in_progress|complete|blocked`
- `**Phase-specific reads:**` listing any extra maintainer-only references
  beyond the plan-wide required reads, or `None beyond plan-wide required
  reads.`
- `**Expected write surfaces:**` listing files or modules the phase may modify.
- `**Implementation order:**` listing ordered substeps.
- `**Validation commands:**` listing exact commands to run before closeout.
- `**Acceptance checks:**` listing evidence required before marking complete.

Phase-specific reads are repository maintainer context only. They must not be
copied into Deep Agents backends, candidate workspaces, prompts, task packets,
manifests, evidence packs, trace artifacts, or generated candidate context
unless the phase explicitly creates a first-class owned artifact with validator
and redaction coverage.

If a phase cannot satisfy validation because of missing credentials, GPU access,
Deep Agents runtime support, model provider support, candidate sandboxing,
runtime budget, or a missing artifact contract, mark it `blocked` and state the
missing contract exactly. Do not invent placeholders, lower gates, widen
permissions, expose repo-local skills, or replace CUDA evidence with CPU-only
evidence for GPU-sensitive claims.

## Phase 0 - Deep Agents Governance And Design Freeze

**Goal:** Make Deep Agents the approved planned agent runtime and remove
governance blockers before runtime behavior changes.

**Status:** complete

**Phase-specific reads:**

- `docs/agent_governance.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `docs/discovery_operations.md`
- `docs/researcher_ui_contract.md`
- `deep-agents-migration.md`
- `deep-agents-review.md`

**Scope:**

- Update governance from NAT/OpenCode-specific production language to
  configured agent-runtime language with Deep Agents as the approved migration
  target.
- Add Deep Agents permission caveats: deny-by-default rules, filesystem
  permissions cover built-in filesystem tools only, custom tools enforce their
  own policy, and shell/MCP tools are not production discovery tools.
- Replace NAT/OpenCode live smoke examples with planned Deep Agents executor,
  model-profile, and candidate-harness smoke names. Because those scripts
  (`scripts/smoke_deep_agents.py`, the candidate-harness smoke) are not created
  until Phase 8, label them explicitly as planned/forthcoming and keep one working
  interim verification path documented, so governance never instructs running a
  script that does not yet exist.
- Update architecture and operator docs enough that Phase 1 can introduce
  runtime-neutral contracts without conflicting with repo governance.
- Extend docs guardrails for the new migration wording without changing
  simulator, evaluator, seed, GPU, or candidate acceptance semantics.

**Expected write surfaces:**

- `docs/agent_governance.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `docs/discovery_operations.md`
- `docs/researcher_ui_contract.md`
- `docs/README.md`
- `README.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Replace governance statements that require NAT/OpenCode with configured
   agent-runtime statements and name Deep Agents as the approved target runtime.
2. Add Deep Agents permission and backend caveats while preserving simulator,
   MDP, GPU, redaction, baseline, artifact, and validation rules.
3. Update role/routing, multi-agent architecture, operations, UI contract, and
   README wording so docs agree that NAT/OpenCode are legacy production paths
   during migration, not the target architecture.
4. Update docs guardrail script and tests to recognize Deep Agents runtime
   terminology and planned smoke command names.
5. Add implementation-notes entry documenting that this phase changes
   governance only and does not change runtime behavior.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
uv run python -m ruff check scripts/check_discovery_docs.py tests/regression/test_agent_governance_docs.py
git diff --check -- docs/agent_governance.md docs/agent_roles_and_routing.md docs/multi-agent-architecture.md docs/discovery_operations.md docs/researcher_ui_contract.md docs/README.md README.md scripts/check_discovery_docs.py tests/regression/test_agent_governance_docs.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Governance approves Deep Agents as the migration target and no longer says
  production agent workflows must run through NAT.
- Governance explicitly documents Deep Agents permission limits and denies
  production shell/MCP access for discovery agents and candidate-coding agents.
- Simulator, MDP, GPU, redaction, baseline, evaluator, and seed rules are
  unchanged.
- Docs guardrails pass and reject stale NAT/OpenCode authority wording where
  Deep Agents target wording is required.
- No runtime behavior, dependencies, configs, or candidate execution paths are
  changed in this phase.

## Phase 1 - Runtime-Neutral Agent Contracts

**Goal:** Introduce generic agent runtime contracts and public compatibility
names while preserving existing NAT/OpenCode behavior.

**Status:** complete

**Phase-specific reads:**

- `src/inventory_lab/discovery/nat_runner.py`
- `src/inventory_lab/discovery/nat_register.py`
- `src/inventory_lab/discovery/nat_tools.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/run.py`
- `src/inventory_lab/cli.py`

**Scope:**

- Add runtime-neutral config and protocol models:
  `AgentWorkflowExecutorProtocol`, `AgentWorkflowExecutionResult`,
  `AgentRuntimeConfig`, `AgentWorkflowConfig`, and `AgentTraceRecord`.
- Replace public planning, analysis, promotion, runner, CLI, and API references
  that can be runtime-neutral without changing behavior.
- Keep `NatWorkflowExecutor` as a temporary legacy adapter behind the generic
  protocol.
- Add `--agent-workflow-config` alongside deprecated `--nat-workflow-config`
  where commands currently need a workflow config. The deprecated flag must map
  to the same legacy path and produce an explicit deprecation notice or docs
  wording, not silent hidden behavior.
- Preserve all existing NAT/OpenCode tests and command behavior.

**Expected write surfaces:**

- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/agent_runtime.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/nat_runner.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/review.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/run.py`
- `src/inventory_lab/cli.py`
- `configs/discovery/baseline.yaml`
- `tests/regression/test_discovery_nat_config.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/smoke/test_cli.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Define runtime-neutral config/protocol/result/trace types without importing
   Deep Agents or changing existing NAT execution.
2. Adapt `NatWorkflowExecutor` to satisfy the generic protocol and emit or map
   NAT trace records through the runtime-neutral trace surface.
3. Thread generic executor/config names through runner, planning, analysis,
   promotion, review, `run.py`, and `cli.py` while preserving old flag behavior.
4. Add tests proving legacy NAT config and trace validation still fail closed
   through the generic interface.
5. Update docs and contract-check diagnostics to describe this as a temporary
   compatibility layer, not migration completion.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py tests/smoke/test_cli.py -q
uv run python -m ruff check src/inventory_lab/config/discovery.py src/inventory_lab/discovery/agent_runtime.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/nat_runner.py src/inventory_lab/discovery/planning.py src/inventory_lab/discovery/analysis.py src/inventory_lab/discovery/promotion.py src/inventory_lab/discovery/review.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/contract_check.py src/inventory_lab/run.py src/inventory_lab/cli.py tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py tests/smoke/test_cli.py
git diff --check -- src/inventory_lab/config/discovery.py src/inventory_lab/discovery/agent_runtime.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/nat_runner.py src/inventory_lab/discovery/planning.py src/inventory_lab/discovery/analysis.py src/inventory_lab/discovery/promotion.py src/inventory_lab/discovery/review.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/contract_check.py src/inventory_lab/run.py src/inventory_lab/cli.py configs/discovery/baseline.yaml tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py tests/smoke/test_cli.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Production code can depend on runtime-neutral protocol/config/result names
  while the legacy NAT adapter preserves current behavior.
- Existing NAT/OpenCode tests pass without weakening trace, permission, output
  artifact, or redaction validation.
- Public CLI/API surfaces expose `agent_workflow_config` or
  `--agent-workflow-config` where practical, and any remaining NAT names are
  marked legacy compatibility.
- No Deep Agents dependency, runtime call, candidate harness change, or
  simulator/evaluator semantic change is introduced in this phase.

## Phase 2 - Deep Agents Runtime Foundation

**Goal:** Add a real Deep Agents runtime foundation with validated configs,
deny-by-default permissions, backend routes, typed tools, and local trace
artifacts.

**Status:** complete

**Phase-specific reads:**

- `pyproject.toml`
- `uv.lock`
- `configs/discovery/nat/*.yaml`
- `src/inventory_lab/discovery/nat_tools.py`
- `src/inventory_lab/discovery/nat_register.py`
- `src/inventory_lab/discovery/contract_check.py`

**Scope:**

- Add `deepagents>=0.5.2`, required LangGraph runtime packages, and the LangChain
  provider integrations that back the existing model profiles:
  `langchain-nvidia-ai-endpoints` (`ChatNVIDIA`) for `nvidia_inference_api`/`nim`
  profiles and `langchain-openai` (`ChatOpenAI`) for `openai_compatible` profiles,
  to project dependencies. Verify
  `deepagents`/`langgraph`/`langchain-core>=1.4.0`/provider version
  compatibility; if it cannot resolve offline or versions conflict, mark the phase
  `blocked_environment` with the exact unmet constraint.
- Add Deep Agents config files for model profiles, workflows, permissions,
  backend routes, and graph topology.
- Implement production-grade modules for Deep Agents execution, tool wrappers,
  backend policy wrappers, permission compilation, graph/subagent specs, and
  trace writing.
- Implement tools for bounded artifact IO and workflow artifacts without
  granting raw repo, seed, credential, shell, MCP, or web access.
- Keep existing NAT behavior as the default until later phases explicitly
  migrate commands.

**Expected write surfaces:**

- `pyproject.toml`
- `uv.lock`
- `langgraph.json`
- `configs/discovery/deep_agents/base_models.yaml`
- `configs/discovery/deep_agents/suggest.yaml`
- `configs/discovery/deep_agents/plan_candidates.yaml`
- `configs/discovery/deep_agents/implement_candidate.yaml`
- `configs/discovery/deep_agents/analyze.yaml`
- `configs/discovery/deep_agents/promote.yaml`
- `configs/discovery/deep_agents/discovery_loop.yaml`
- `configs/discovery/deep_agents/permissions.yaml`
- `configs/discovery/deep_agents/backends.yaml`
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/agent_runtime.py`
- `src/inventory_lab/discovery/deep_agents_runner.py`
- `src/inventory_lab/discovery/deep_agents_tools.py`
- `src/inventory_lab/discovery/deep_agents_backends.py`
- `src/inventory_lab/discovery/deep_agents_permissions.py`
- `src/inventory_lab/discovery/deep_agents_graphs.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/contract_check.py`
- `tests/regression/test_discovery_deep_agents_config.py`
- `tests/regression/test_discovery_contract_check.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Add dependencies and lockfile updates for Deep Agents, LangGraph, and the
   provider integrations (`langchain-nvidia-ai-endpoints` and `langchain-openai`).
   Preserve the existing model-profile strings. Implement the
   `endpoint_class -> provider` and `structured_output -> strategy` maps from
   Implementation Assumptions; the adapter and structured-output strategy are
   selected from validated config, not hidden logic. `langgraph.json` records
   local graph topology/registration for synchronous `create_deep_agent`
   execution and is not a deployment-server manifest.
2. Add validated Deep Agents config schema fields and default config files that
   preserve existing model-profile names, trace directories, workflow purposes,
   permission profiles, and backend route policy.
3. Implement permission compilation with explicit deny-all tails for every
   supervisor and subagent profile.
4. Implement backend route construction and policy wrappers for context,
   evidence, task, workspace, memories, and scratch routes.
5. Implement typed Deep Agents tools that enforce artifact IDs, path traversal
   checks, redaction checks, hidden seed restrictions, credential rejection,
   mutation restrictions, and output schema validation internally.
6. Implement `DeepAgentsWorkflowExecutor` for fixture-backed and model-backed
   structured workflows, including local `AgentTraceRecord` persistence.
7. Extend contract checks and regression tests to fail closed on missing Deep
   Agents configs, missing deny-all rules, unsafe backend routes, undeclared
   tools, malformed traces, or raw hidden inputs.

**Validation commands:**

```bash
uv lock --check
uv run python -c "import deepagents; import langgraph; import langchain_nvidia_ai_endpoints; import langchain_openai; print('deepagents-runtime-ok')"
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_nat_config.py -q
uv run python -m ruff check src/inventory_lab/config/discovery.py src/inventory_lab/discovery/agent_runtime.py src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/deep_agents_backends.py src/inventory_lab/discovery/deep_agents_permissions.py src/inventory_lab/discovery/deep_agents_graphs.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/contract_check.py tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_contract_check.py
git diff --check -- pyproject.toml uv.lock langgraph.json configs/discovery/deep_agents src/inventory_lab/config/discovery.py src/inventory_lab/discovery/agent_runtime.py src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/deep_agents_backends.py src/inventory_lab/discovery/deep_agents_permissions.py src/inventory_lab/discovery/deep_agents_graphs.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/contract_check.py tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_contract_check.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Deep Agents dependencies, the `langchain-nvidia-ai-endpoints` provider
  integration, configs, permission profiles, backend routes, tools, executor,
  and traces are implemented and validated, with existing NVIDIA Inference API
  model-profile strings preserved.
- Every Deep Agents permission profile ends in deny-all behavior and every
  subagent permission spec is explicit rather than inherited implicitly.
- Custom tools reject hidden seed IDs, hidden stress paths, credentials, raw
  archive fan-in, path traversal, unknown artifact IDs, missing hashes, and
  simulator/evaluator/baseline/source mutation requests.
- Local `AgentTraceRecord` artifacts include runtime, role, model profile,
  graph/thread/run IDs where available, tool calls, artifact IDs, permissions,
  backend route hash, status, hashes, redaction status, and telemetry.
- Existing NAT/OpenCode tests still pass because production commands have not
  been switched yet.

## Phase 3 - Deep Agents Suggest And Analyze Pilot

**Goal:** Replace low-risk NAT suggest and analyze workflows with Deep Agents
while producing the same typed artifacts and preserving fail-closed validation.

**Status:** complete

**Phase-specific reads:**

- `configs/discovery/nat/suggest.yaml`
- `configs/discovery/nat/analyze.yaml`
- `configs/discovery/deep_agents/suggest.yaml`
- `configs/discovery/deep_agents/analyze.yaml`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/nat_tools.py`

**Scope:**

- Migrate `discover-suggest` and `discover-analyze` to the generic executor
  with Deep Agents configs as the production path.
- Keep legacy NAT fixture compatibility only where tests explicitly exercise
  historical behavior.
- Ensure Deep Agents writes the same `IdeaRecord`, idea index, analysis report,
  solution memory, and trace artifact shapes expected by validators.
- Add parity tests between legacy fixture outputs and Deep Agents fixture
  outputs for suggest/analyze.
- Preserve hidden seed redaction, credential redaction, bounded context packs,
  model-profile trace metadata, and invalid structured-output rejection.

**Expected write surfaces:**

- `configs/discovery/baseline.yaml`
- `configs/discovery/deep_agents/suggest.yaml`
- `configs/discovery/deep_agents/analyze.yaml`
- `configs/discovery/deep_agents/discovery_loop.yaml`
- `src/inventory_lab/discovery/agent_runtime.py`
- `src/inventory_lab/discovery/deep_agents_runner.py`
- `src/inventory_lab/discovery/deep_agents_tools.py`
- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/run.py`
- `src/inventory_lab/cli.py`
- `tests/regression/test_discovery_deep_agents_config.py`
- `tests/regression/test_discovery_agent_suggest.py`
- `tests/regression/test_discovery_ideas_selector.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/smoke/test_cli.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Route suggest/analyze command construction through
   `AgentWorkflowExecutorProtocol` and Deep Agents workflow configs.
2. Implement Deep Agents tool calls that materialize idea and analysis
   artifacts through existing repo-owned artifact writers and validators.
3. Preserve bounded context/evidence pack inputs and reject raw run-directory
   fan-in or hidden seed material.
4. Add fixture-backed Deep Agents suggest/analyze tests for succeeded outputs,
   malformed structured outputs, missing traces, undeclared tools, credential
   leaks, and hidden seed leaks.
5. Update CLI/API help text for suggest/analyze to name agent-runtime and Deep
   Agents production paths while identifying NAT as legacy-only. Do not perform
   authoritative documentation-authority edits in this phase (owned by Phase 9):
   any incidental doc edit must preserve every `check_discovery_docs.py`
   REQUIRED_TOKENS string so this phase's `check_discovery_docs.py` validation
   still passes (see Cross-Phase Guardrail Coupling).

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_agent_suggest.py tests/regression/test_discovery_ideas_selector.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_contract_check.py tests/smoke/test_cli.py -q
uv run python -m ruff check src/inventory_lab/discovery/agent_runtime.py src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/ideas.py src/inventory_lab/discovery/planning.py src/inventory_lab/discovery/analysis.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/contract_check.py src/inventory_lab/run.py src/inventory_lab/cli.py tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_agent_suggest.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_contract_check.py tests/smoke/test_cli.py
git diff --check -- configs/discovery/baseline.yaml configs/discovery/deep_agents/suggest.yaml configs/discovery/deep_agents/analyze.yaml configs/discovery/deep_agents/discovery_loop.yaml src/inventory_lab/discovery/agent_runtime.py src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/ideas.py src/inventory_lab/discovery/planning.py src/inventory_lab/discovery/analysis.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/contract_check.py src/inventory_lab/run.py src/inventory_lab/cli.py tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_agent_suggest.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_contract_check.py tests/smoke/test_cli.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- `discover-suggest` and `discover-analyze` can run through Deep Agents and
  produce schema-valid artifacts with local `AgentTraceRecord` citations.
- Hidden seed, credential, raw archive, malformed output, missing trace, and
  undeclared-tool cases fail closed.
- Deep Agents fixture outputs have parity with legacy NAT fixture outputs for
  artifact fields that remain part of the production contract.
- Candidate implementation, OpenCode harness, evaluator, TS2, and promotion
  behavior remain unchanged in this phase.

## Phase 4 - Deep Agents Planning And Task Packets

**Goal:** Replace NAT selector, prompt, and task-packet workflows with Deep
Agents while preserving candidate-visible contracts and artifact hashes.

**Status:** complete

**Phase-specific reads:**

- `configs/discovery/nat/plan_candidates.yaml`
- `configs/discovery/nat/discovery_loop.yaml`
- `configs/discovery/deep_agents/plan_candidates.yaml`
- `configs/discovery/deep_agents/discovery_loop.yaml`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/selector.py`

**Scope:**

- Migrate `discover-plan-candidates` and the planning portion of
  `discover-run` to Deep Agents.
- Preserve `DiscoveryContextPack` as the only planning context surface.
- Preserve prompt and task-packet runtime hot-path contracts, TS1 neural
  implementation contracts, context-pack citations, task-packet hashes, and
  no-direct-`.cursor/skills` boundaries.
- Ensure selector, prompt, and task-packet agent outputs are written only
  through repo-owned typed tools and validators.
- Replace the OpenCode-pinned `coding_agent_profile: Literal[OPENCODE_REQUIRED_CODING_PROFILE]`
  task-packet contract with a runtime-neutral coding-profile contract, keeping the
  OpenCode value only as a historical alias. Renaming prose alone is insufficient;
  the typed `Literal` constraint and its validators must migrate together
  (completed for the candidate workspace contract in Phase 5).
- Keep candidate implementation on the legacy harness until later phases.

**Expected write surfaces:**

- `configs/discovery/baseline.yaml`
- `configs/discovery/deep_agents/plan_candidates.yaml`
- `configs/discovery/deep_agents/discovery_loop.yaml`
- `src/inventory_lab/discovery/deep_agents_runner.py`
- `src/inventory_lab/discovery/deep_agents_tools.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/contract_check.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/regression/test_discovery_ideas_selector.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_deep_agents_config.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Route selector, prompt, and task-packet workflows through Deep Agents
   workflow configs and runtime-neutral executor interfaces.
2. Implement Deep Agents tools for idea selection, prompt artifact writing, and
   task-packet writing that reuse current prompt/task-packet builders and
   validators.
3. Preserve runtime hot-path and TS1 neural implementation contract rendering
   in prompts and task packets.
4. Add contract checks that reject missing context-pack hashes, prompt/task
   packet hash drift, stale runtime budget fields, skill path exposure, hidden
   seed exposure, or candidate-invisible path exposure.
5. Add fixture-backed tests for succeeded Deep Agents planning, malformed
   outputs, missing traces, and redaction failures.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_ideas_selector.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_deep_agents_config.py -q
uv run python -m ruff check src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/planning.py src/inventory_lab/discovery/selector.py src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/task_packets.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/contract_check.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_deep_agents_config.py
git diff --check -- configs/discovery/baseline.yaml configs/discovery/deep_agents/plan_candidates.yaml configs/discovery/deep_agents/discovery_loop.yaml src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/planning.py src/inventory_lab/discovery/selector.py src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/task_packets.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/contract_check.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_deep_agents_config.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Deep Agents planning writes selector decisions, prompts, and task packets
  through repo-owned typed tools and validators.
- Prompt/task-packet hashes, context-pack citations, runtime hot-path budget,
  TS1 neural guidance, and no-skill-access boundaries match existing
  acceptance contracts.
- Hidden seed IDs, hidden stress paths, `.env`, `.cursor/skills`, repo source,
  and candidate-invisible paths are absent from Deep Agents planning context
  and outputs.
- Candidate implementation remains on the legacy harness and evaluator
  semantics are unchanged.

## Phase 5 - Runtime-Neutral Candidate Workspace Contract

**Goal:** Move live candidate workspace ownership from OpenCode-named helpers
to a runtime-neutral contract while preserving legacy OpenCode behavior.

**Status:** complete

**Phase-specific reads:**

- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `tests/unit/test_opencode_harness.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_opencode_redaction.py`

**Scope:**

- Add `candidate_workspace_contract.py` as the owner of live candidate prompt
  tokens, required outputs, output allowlists, path rejection rules, workspace
  metadata, and validation diagnostics.
- Keep OpenCode-named functions only as legacy compatibility wrappers or
  historical aliases where tests still need old artifacts.
- Rename production candidate provenance vocabulary toward
  `candidate_harness` and `agent_candidate` while preserving historical reader
  compatibility.
- Introduce `src/inventory_lab/discovery/legacy_agent_artifacts.py` as the
  single owned home for historical NAT/OpenCode trace and run-record readers and
  provenance aliases, so Phases 6-7 can rely on a real legacy-reader boundary
  rather than mixing historical readers into live models. This module must not
  be imported by normal production command execution.
- Update prompt/task-packet/contract-check/harness/evaluator consumers to
  import the runtime-neutral owner for live production contracts.
- Do not replace the OpenCode execution harness yet; this phase only moves
  contract authority.

**Expected write surfaces:**

- `src/inventory_lab/discovery/candidate_workspace_contract.py`
- `src/inventory_lab/discovery/legacy_agent_artifacts.py`
- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/contract_check.py`
- `tests/unit/test_candidate_workspace_contract.py`
- `tests/unit/test_opencode_harness.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_opencode_redaction.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_legacy_agent_artifacts.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Extract OpenCode required outputs, prompt tokens, allowlists, path rejection
   rules, and workspace-output diagnostics into
   `candidate_workspace_contract.py`.
2. Convert production prompt, task-packet, contract-check, implementation,
   evaluator, and runner consumers to use the runtime-neutral owner.
3. Leave OpenCode helper names only as thin legacy wrappers that delegate to
   the runtime-neutral owner and are marked historical compatibility.
4. Introduce production provenance vocabulary for agent/candidate-harness
   candidates and map old OpenCode records through explicit compatibility
   aliases.
5. Create `legacy_agent_artifacts.py` as the single owned home for historical
   NAT/OpenCode trace and run-record readers and provenance aliases. Prove it is
   not imported by normal production command execution and add
   `tests/regression/test_discovery_legacy_agent_artifacts.py` over old
   trace/run-record fixtures. Capture representative historical `NatTraceRecord`
   and `OpenCodeRunRecord` fixtures into the test tree in this phase, while the
   NAT/OpenCode producers still exist, so the Phase 10 producer deletions do not
   strand the legacy-reader tests.
6. Add tests proving the runtime-neutral contract rejects the same forbidden
   cases as the OpenCode contract and that historical OpenCode fixtures still
   parse.

**Validation commands:**

```bash
uv run python -m pytest tests/unit/test_candidate_workspace_contract.py tests/unit/test_opencode_harness.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_opencode_redaction.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_legacy_agent_artifacts.py -q
uv run python -m ruff check src/inventory_lab/discovery/candidate_workspace_contract.py src/inventory_lab/discovery/legacy_agent_artifacts.py src/inventory_lab/discovery/constants.py src/inventory_lab/discovery/opencode_contract.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/task_packets.py src/inventory_lab/discovery/implementation.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/contract_check.py tests/unit/test_candidate_workspace_contract.py tests/unit/test_opencode_harness.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_opencode_redaction.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_legacy_agent_artifacts.py
git diff --check -- src/inventory_lab/discovery/candidate_workspace_contract.py src/inventory_lab/discovery/legacy_agent_artifacts.py src/inventory_lab/discovery/constants.py src/inventory_lab/discovery/opencode_contract.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/task_packets.py src/inventory_lab/discovery/implementation.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/contract_check.py tests/unit/test_candidate_workspace_contract.py tests/unit/test_opencode_harness.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_opencode_redaction.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_legacy_agent_artifacts.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Live candidate workspace contract authority lives in
  `candidate_workspace_contract.py`, not OpenCode-named helpers.
- OpenCode names remain only as legacy compatibility wrappers or historical
  aliases and are not the live contract imported by production candidate
  workflow code.
- Historical NAT/OpenCode trace and run-record readers live only in
  `legacy_agent_artifacts.py` and are not imported by normal production command
  execution.
- Prompt/task-packet/evaluator/harness consumers agree on required outputs,
  prompt tokens, allowlists, metadata, hashes, and redaction rules.
- Historical OpenCode artifact fixtures still parse without making OpenCode the
  live production eligibility contract.
- Simulator, evaluator, runtime hot-path, seed, and candidate acceptance
  semantics are unchanged.

## Phase 6 - Deep Agents Candidate Harness Parity

**Goal:** Replace OpenCode candidate coding with a Deep Agents candidate harness
that matches or exceeds the current isolation and validation behavior.

**Status:** complete

**Phase-specific reads:**

- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/live_opencode_smoke.py`
- `tests/unit/test_opencode_harness.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_opencode_redaction.py`
- `.cursor/skills/gpu-hot-path-review/SKILL.md` as maintainer-only guidance for
  hot-path rejection terminology. Do not expose this path or file body to Deep
  Agents, candidate workspaces, prompts, task packets, or traces.

**Scope:**

- Implement `DeepAgentsCandidateHarness` using controlled virtual workspace
  inputs and deny-by-default filesystem permissions.
- Do not expose shell execution, MCP tools, web tools, repo source, `.env`,
  `.cursor/skills`, docs, tests, hidden artifacts, or unbounded archives to the
  candidate-coding agent.
- Export virtual workspace files to disk only after validation passes.
- Reuse static scan, metadata validation, redaction scans, source-tree
  side-effect checks, output hashing, review records, pre-handoff validation,
  evaluator handoff, and runtime hot-path gates.
- Keep OpenCode only as the legacy harness until Deep Agents parity tests pass.
- Once parity tests pass, switch the standalone `discover-implement-candidate`
  production default to `DeepAgentsCandidateHarness`; wiring the same harness into
  the `discover-run` loop is owned by Phase 7. If parity cannot be met, mark this
  phase `blocked` and keep OpenCode as the only candidate-coding boundary.

**Expected write surfaces:**

- `src/inventory_lab/discovery/deep_agents_candidate_harness.py`
- `src/inventory_lab/discovery/deep_agents_backends.py`
- `src/inventory_lab/discovery/deep_agents_permissions.py`
- `src/inventory_lab/discovery/deep_agents_runner.py`
- `src/inventory_lab/discovery/candidate_workspace_contract.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/static_scan.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/review.py`
- `src/inventory_lab/discovery/contract_check.py`
- `configs/discovery/deep_agents/implement_candidate.yaml`
- `tests/unit/test_deep_agents_candidate_harness.py`
- `tests/unit/test_candidate_workspace_contract.py`
- `tests/regression/test_discovery_candidate_harness.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_contract_check.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Build the same controlled candidate workspace inputs from prompt,
   task-packet, candidate metadata template, and any first-class scaffold
   artifacts.
2. Invoke a Deep Agents coding subagent with built-in filesystem tools only,
   explicit deny-by-default permissions, route-scoped backend access, and no
   shell/MCP/web/custom bypass.
3. Validate virtual workspace outputs before export, including required files,
   metadata parity, hashes, output allowlist, path traversal, symlinks,
   redaction, prompt-token presence, source-tree side effects, and session
   summary.
4. Produce a runtime-neutral candidate workspace output summary with Deep
   Agents graph/thread/run metadata and the same evidence content as the
   legacy OpenCode summary.
5. Feed accepted candidates into existing review, static scan, evaluator, and
   runtime hot-path gates without changing simulator or evaluator semantics.
6. Add parity tests for every OpenCode forbidden case and for one compliant
   vectorized TS1 neural candidate reaching the hot-path gate.

**Validation commands:**

```bash
uv run python -m pytest tests/unit/test_deep_agents_candidate_harness.py tests/unit/test_candidate_workspace_contract.py tests/regression/test_discovery_candidate_harness.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_contract_check.py -q
uv run python -m ruff check src/inventory_lab/discovery/deep_agents_candidate_harness.py src/inventory_lab/discovery/deep_agents_backends.py src/inventory_lab/discovery/deep_agents_permissions.py src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/candidate_workspace_contract.py src/inventory_lab/discovery/implementation.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/static_scan.py src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/review.py src/inventory_lab/discovery/contract_check.py tests/unit/test_deep_agents_candidate_harness.py tests/unit/test_candidate_workspace_contract.py tests/regression/test_discovery_candidate_harness.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_contract_check.py
git diff --check -- src/inventory_lab/discovery/deep_agents_candidate_harness.py src/inventory_lab/discovery/deep_agents_backends.py src/inventory_lab/discovery/deep_agents_permissions.py src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/candidate_workspace_contract.py src/inventory_lab/discovery/implementation.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/static_scan.py src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/review.py src/inventory_lab/discovery/contract_check.py configs/discovery/deep_agents/implement_candidate.yaml tests/unit/test_deep_agents_candidate_harness.py tests/unit/test_candidate_workspace_contract.py tests/regression/test_discovery_candidate_harness.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_contract_check.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Deep Agents candidate harness produces accepted candidate files only through
  a controlled virtual workspace and exports them only after validation.
- The harness rejects repo-local skill path references, hidden seed leaks,
  credential leaks, source-tree side effects, non-allowlisted outputs, symlinks,
  path traversal, invalid metadata, missing runtime hot-path contract, missing
  TS1 neural contract, forbidden imports, and host-sync patterns.
- Review and evaluator gates receive the same accepted candidate shape and
  evidence as before, with runtime-neutral provenance.
- No shell, MCP, web, repo-source, docs, tests, `.env`, hidden-artifact, or
  `.cursor/skills` access is granted to production candidate coding.
- If Deep Agents cannot satisfy this isolation contract, the phase is marked
  `blocked` and OpenCode remains only the current legacy boundary.

## Phase 7 - Deep Agents Full Discovery Loop

**Goal:** Run the TS1 10-NN discovery loop through Deep Agents and
runtime-neutral candidate harness artifacts without NAT/OpenCode production
semantics.

**Status:** complete

**Phase-specific reads:**

- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/evaluator.py`
- `configs/discovery/deep_agents/discovery_loop.yaml`
- `configs/discovery/deep_agents/promote.yaml`

**Scope:**

- Migrate `discover-run` workflow orchestration to Deep Agents for planning,
  implementation handoff, evaluation orchestration traces, analysis loop, TS2
  resolver inputs, and final report citations.
- Count 10 completed NN candidates only from persisted artifacts, not command
  success or agent text.
- Replace live OpenCode/NAT provenance vocabulary in selector, runner, TS2
  exclusions, repair diagnostics, final reports, and promotion drafts with
  runtime-neutral `agent_candidate` and `candidate_harness` vocabulary.
- Preserve TS2 pass-through for every TS1-passing NN candidate and keep
  blocked outcome classifications artifact-backed.
- Keep historical NAT/OpenCode artifact readers available only through explicit
  legacy boundaries.

**Expected write surfaces:**

- `configs/discovery/baseline.yaml`
- `configs/discovery/deep_agents/discovery_loop.yaml`
- `configs/discovery/deep_agents/promote.yaml`
- `src/inventory_lab/discovery/agent_runtime.py`
- `src/inventory_lab/discovery/deep_agents_runner.py`
- `src/inventory_lab/discovery/deep_agents_tools.py`
- `src/inventory_lab/discovery/deep_agents_candidate_harness.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/review.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/run.py`
- `src/inventory_lab/cli.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_candidate_harness.py`
- `tests/smoke/test_cli.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Route `discover-run` through Deep Agents workflow config and the
   runtime-neutral candidate harness.
2. Update artifact resolvers and progress classifiers to count NN candidates
   from persisted candidate/evaluator artifacts with `agent_candidate` and
   `candidate_harness` provenance.
3. Update TS2 resolver, exclusions, final report inputs, analysis reports, and
   promotion drafts to cite runtime-neutral traces and candidate harness
   summaries.
4. Replace OpenCode/NAT environment blocker categories with Deep Agents
   runtime, model credentials, graph registration, trace, and artifact-contract
   categories.
5. Add tests for completed 10-NN artifact accounting, TS2 pass-through,
   missing Deep Agents runtime, missing credentials, malformed output
   artifacts, historical legacy trace reads, and final report citations.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_candidate_harness.py tests/smoke/test_cli.py -q
uv run python -m ruff check src/inventory_lab/discovery/agent_runtime.py src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/deep_agents_candidate_harness.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/selector.py src/inventory_lab/discovery/analysis.py src/inventory_lab/discovery/promotion.py src/inventory_lab/discovery/review.py src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/contract_check.py src/inventory_lab/run.py src/inventory_lab/cli.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_candidate_harness.py tests/smoke/test_cli.py
git diff --check -- configs/discovery/baseline.yaml configs/discovery/deep_agents/discovery_loop.yaml configs/discovery/deep_agents/promote.yaml src/inventory_lab/discovery/agent_runtime.py src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/deep_agents_candidate_harness.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/selector.py src/inventory_lab/discovery/analysis.py src/inventory_lab/discovery/promotion.py src/inventory_lab/discovery/review.py src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/contract_check.py src/inventory_lab/run.py src/inventory_lab/cli.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_candidate_harness.py tests/smoke/test_cli.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- `discover-run` can execute the TS1 workflow through Deep Agents-controlled
  artifacts and runtime-neutral candidate harness records.
- 10 completed NN candidates are counted only from persisted artifacts and TS2
  pass-through resolves every TS1-passing NN candidate.
- Missing Deep Agents runtime or model credentials is classified as
  `blocked_environment`; missing or malformed output artifacts are classified
  as `blocked_artifact_contract`.
- Final reports and promotion drafts cite local runtime-neutral trace and
  candidate harness artifacts.
- Historical NAT/OpenCode readers parse old runs without keeping NAT/OpenCode
  in live production eligibility logic.

## Phase 8 - Public CLI, UI, And Operator Smoke Migration

**Goal:** Remove NAT/OpenCode production requirements from user-facing
commands, Researcher UI preflights, operator runbooks, and live smoke scripts.

**Status:** pending

**Phase-specific reads:**

- `src/inventory_lab/researcher_ui/`
- `docs/researcher_ui_contract.md`
- `scripts/smoke_llm.py`
- `scripts/run_live_opencode_smoke.py`
- `scripts/run_live_nat_opencode_smoke.py`
- `tests/unit/researcher_ui/`
- `tests/smoke/test_agent_copilot.py`
- `tests/smoke/test_artifact_browser.py`
- `tests/integration/test_discovery_console_smoke.py`

**Scope:**

- Replace public command parameters, help text, result fields, and output
  messages that expose NAT/OpenCode as production API.
- Replace Researcher UI command metadata fields, preflights, trace validators,
  output checks, artifact browser headings, launch previews, and copilot trace
  builders with Deep Agents and candidate-harness terms.
- Replace legacy live smoke scripts with Deep Agents model/runtime and
  candidate-harness smoke scripts, or move legacy scripts behind explicit
  historical-only names that are not production runbook commands.
- Update README and operations docs only as needed for the new
  command/smoke surfaces to be runnable (Deep Agents setup, command examples,
  failure triage, no-shell/no-MCP/no-skill boundaries, and exact smoke
  commands).
- Defer the authoritative, repo-wide documentation rewrite, the orphaned
  canonical docs (`docs/algorithmic-discovery/discovery-subsystem.md`,
  `docs/future-work.md`), and the docs-guardrail required-token migration to
  Phase 9. This phase migrates source, UI, smoke scripts, and the inline
  command-example docs they depend on; it does not finalize doc authority.

**Expected write surfaces:**

- `README.md`
- `docs/discovery_operations.md`
- `docs/researcher_ui_contract.md`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/run.py`
- `src/inventory_lab/researcher_ui/step_runner.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/researcher_ui/discovery_console.py`
- `src/inventory_lab/researcher_ui/launch_preview.py`
- `src/inventory_lab/researcher_ui/agent_copilot.py`
- `scripts/smoke_deep_agents.py`
- `scripts/run_live_deep_agents_candidate_harness_smoke.py`
- `tests/smoke/test_cli.py`
- `tests/unit/researcher_ui/`
- `tests/smoke/test_agent_copilot.py`
- `tests/smoke/test_artifact_browser.py`
- `tests/integration/test_discovery_console_smoke.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Replace CLI/API parameters and result fields with runtime-neutral names,
   keeping deprecated aliases only where earlier phases still require backward
   compatibility.
2. Update Researcher UI launch metadata from NAT/OpenCode fields to
   `requires_deep_agents`, `requires_langgraph_config`,
   `requires_agent_protocol_server` when applicable,
   `requires_agent_model_credentials`, `agent_runtime`, `agent_graph_id`,
   `agent_trace`, and `candidate_workspace_summary`. Because async subagents and
   Agent Protocol HTTP are out of scope, `requires_agent_protocol_server` and
   `requires_langgraph_config` must not hard-block local synchronous launches; the
   hard production preflights are Deep Agents runtime availability, model
   credentials, local trace, and candidate-harness summary.
3. Replace UI preflight validators for `nat`, OpenCode binary, NAT traces, and
   OpenCode run records with Deep Agents runtime, graph/config, local trace,
   and candidate harness summary validators.
4. Replace live smoke scripts and docs examples with Deep Agents model/runtime
   and candidate-harness smokes that report only non-secret metadata.
5. Update UI/smoke tests so help, launch cards, artifact headings, and console
   output no longer require NAT/OpenCode. `check_discovery_docs.py` has no
   read-only mode and always enforces `REQUIRED_TOKENS`/`RETIRED_TOKENS`, so any
   `README.md`, `docs/discovery_operations.md`, or other doc edit in this phase
   must keep every current REQUIRED_TOKENS string present (NAT/OpenCode tokens such
   as `OpenCodeRunRecord`, `CandidateWorkspaceOutputSummary`, "does not invoke
   NAT/OpenCode", and "OpenCode required prompt and workspace outputs" stay as
   clearly labeled legacy text). The authoritative required-token migration is
   owned by Phase 9. If a needed Phase 8 edit cannot preserve a required token,
   that single token's doc and guardrail migration moves into this phase in
   lockstep (add `scripts/check_discovery_docs.py` and
   `tests/regression/test_agent_governance_docs.py` to the write surfaces and the
   diff-check); never leave `check_discovery_docs.py` failing.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/smoke/test_cli.py tests/unit/researcher_ui tests/smoke/test_agent_copilot.py tests/smoke/test_artifact_browser.py tests/integration/test_discovery_console_smoke.py -q
uv run python -m ruff check src/inventory_lab/cli.py src/inventory_lab/run.py src/inventory_lab/researcher_ui scripts/smoke_deep_agents.py scripts/run_live_deep_agents_candidate_harness_smoke.py tests/smoke/test_cli.py tests/unit/researcher_ui tests/smoke/test_agent_copilot.py tests/smoke/test_artifact_browser.py tests/integration/test_discovery_console_smoke.py
git diff --check -- README.md docs/discovery_operations.md docs/researcher_ui_contract.md src/inventory_lab/cli.py src/inventory_lab/run.py src/inventory_lab/researcher_ui scripts/smoke_deep_agents.py scripts/run_live_deep_agents_candidate_harness_smoke.py tests/smoke/test_cli.py tests/unit/researcher_ui tests/smoke/test_agent_copilot.py tests/smoke/test_artifact_browser.py tests/integration/test_discovery_console_smoke.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- `inventory-lab --help` and `inventory-lab discover-* --help` describe Deep
  Agents or runtime-neutral agent workflow flags for production paths and do
  not require NAT/OpenCode for production operation.
- Researcher UI preflight and output checks no longer require `nat`,
  `opencode`, `nat_trace`, or `opencode_run_record` for production launches.
- Operator docs and live smoke scripts use Deep Agents model/runtime and
  candidate-harness smoke names, report only non-secret metadata, and preserve
  fail-closed behavior.
- UI and smoke tests prove launch previews, console cards, artifact browser
  telemetry, and copilot traces use runtime-neutral or Deep Agents terms.

## Phase 9 - Coordinated Documentation And Guardrail Migration

**Goal:** Finalize all discovery documentation as one coordinated set so no
mixed NAT/OpenCode-versus-Deep-Agents authority remains, and migrate the
docs-guardrail token contracts to match. This phase runs after the source, UI,
and smoke surfaces are migrated (Phase 8) so docs describe the final command and
runtime surfaces, and before legacy removal (Phase 10) so closeout checks run
against finalized docs.

**Status:** pending

**Phase-specific reads:**

- `docs/agent_governance.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `docs/discovery_operations.md`
- `docs/researcher_ui_contract.md`
- `docs/config_schema.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/algorithmic-discovery/inventory-mdp-policy-discovery.md`
- `docs/future-work.md`
- `docs/mlflow-instructions.md`
- `docs/README.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`

**Scope:**

- Rewrite the canonical discovery-subsystem contract
  `docs/algorithmic-discovery/discovery-subsystem.md` so its "OpenCode Candidate
  Workspace And Handoff", execution-isolation, score-provenance, context-pack
  consumer, and operator-expectation sections describe the runtime-neutral
  candidate workspace contract and Deep Agents harness. This file is the largest
  remaining concentration of NAT/OpenCode authority wording and was previously
  unowned by any phase.
- Finalize the authoritative Deep Agents wording across
  `docs/agent_roles_and_routing.md`, `docs/multi-agent-architecture.md`,
  `docs/discovery_operations.md`, `docs/researcher_ui_contract.md`,
  `docs/config_schema.md` (`nat` -> `agent_runtime`/`deep_agents` examples),
  `docs/README.md`, and `README.md`, removing NAT/OpenCode as production
  authority while keeping clearly labeled historical/legacy notes.
- Update `docs/algorithmic-discovery/inventory-mdp-policy-discovery.md` and any
  other algorithmic-discovery docs that cite NAT model profiles to Deep Agents
  profile references, preserving algorithm-discovery guidance.
- Record deferred decisions in `docs/future-work.md`: async-subagent production
  hardening, richer non-OpenCode candidate sandboxing, and any LangSmith
  deployment decision.
- Add optional LangSmith telemetry guidance to `docs/mlflow-instructions.md`
  only as separate agent-trace telemetry that does not mix with simulator KPI
  tracking; the local `AgentTraceRecord` remains source of truth.
- Migrate `scripts/check_discovery_docs.py` `REQUIRED_TOKENS` and related token
  sets together with the docs: OpenCode/NAT tokens (for example
  `OpenCodeRunRecord`, `CandidateWorkspaceOutputSummary`,
  "does not invoke NAT/OpenCode", "OpenCode required prompt and workspace
  outputs") must no longer be *required* in production docs; replace them with
  the runtime-neutral candidate-harness and Deep Agents tokens, and allow
  NAT/OpenCode strings only as historical/legacy mentions. Update
  `tests/regression/test_agent_governance_docs.py` in lockstep.
- Do not change simulator, evaluator, seed, GPU, baseline, runtime hot-path, or
  candidate acceptance semantics.

**Expected write surfaces:**

- `README.md`
- `docs/agent_governance.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `docs/discovery_operations.md`
- `docs/researcher_ui_contract.md`
- `docs/config_schema.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/algorithmic-discovery/inventory-mdp-policy-discovery.md`
- `docs/future-work.md`
- `docs/mlflow-instructions.md`
- `docs/README.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Rewrite `discovery-subsystem.md` candidate-workspace/handoff, execution
   isolation, score provenance, context-pack consumer, and operator sections
   around the runtime-neutral contract and Deep Agents harness.
2. Finalize Deep Agents authority wording across the governance, roles/routing,
   multi-agent-architecture, operations, UI contract, config-schema, README,
   and docs index, keeping NAT/OpenCode only as labeled historical/legacy notes.
3. Update algorithmic-discovery NAT model-profile references to Deep Agents
   profiles and record deferred items in `future-work.md`.
4. Optionally document LangSmith as separate agent-trace telemetry in
   `mlflow-instructions.md` without mixing it with simulator KPI tracking.
5. Migrate `check_discovery_docs.py` required-token sets and
   `test_agent_governance_docs.py` so the guardrail requires the runtime-neutral
   tokens and permits NAT/OpenCode only as historical mentions, then run both to
   prove docs and guardrail agree.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
uv run python -m ruff check scripts/check_discovery_docs.py tests/regression/test_agent_governance_docs.py
git diff --check -- README.md docs/agent_governance.md docs/agent_roles_and_routing.md docs/multi-agent-architecture.md docs/discovery_operations.md docs/researcher_ui_contract.md docs/config_schema.md docs/algorithmic-discovery/discovery-subsystem.md docs/algorithmic-discovery/inventory-mdp-policy-discovery.md docs/future-work.md docs/mlflow-instructions.md docs/README.md scripts/check_discovery_docs.py tests/regression/test_agent_governance_docs.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- `docs/algorithmic-discovery/discovery-subsystem.md` describes the
  runtime-neutral candidate workspace contract and Deep Agents harness, with
  NAT/OpenCode appearing only as labeled historical/legacy references.
- No production-authority doc states that agent workflows must run through NAT
  or that OpenCode is the production candidate-coding boundary.
- `scripts/check_discovery_docs.py` requires runtime-neutral candidate-harness
  and Deep Agents tokens instead of OpenCode tokens, permits NAT/OpenCode only
  as historical mentions, and passes against the finalized docs.
- `tests/regression/test_agent_governance_docs.py` passes against the finalized
  governance wording.
- Simulator, evaluator, seed, GPU, baseline, runtime hot-path, and candidate
  acceptance semantics are unchanged; only documentation and docs guardrails
  change in this phase.

## Phase 10 - Legacy NAT/OpenCode Removal And Closeout

**Goal:** Delete NAT and OpenCode production dependencies, isolate historical
readers, and prove the active environment is Deep Agents-backed.

**Status:** pending

**Phase-specific reads:**

- `pyproject.toml`
- `uv.lock`
- `configs/discovery/nat/`
- `src/inventory_lab/discovery/nat_runner.py`
- `src/inventory_lab/discovery/nat_register.py`
- `src/inventory_lab/discovery/nat_tools.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/live_opencode_smoke.py`
- `scripts/run_live_opencode_smoke.py`
- `scripts/run_live_nat_opencode_smoke.py`
- `tests/regression/test_discovery_nat_config.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_opencode_redaction.py`
- `tests/regression/test_discovery_live_opencode_smoke.py`
- `tests/unit/test_opencode_harness.py`
- `src/inventory_lab/discovery/legacy_agent_artifacts.py`

**Scope:**

- Remove `nvidia-nat`, NAT component entry points, NAT workflow configs, NAT
  source modules, OpenCode harness modules, OpenCode live smoke modules, and
  production OpenCode script references.
- Finalize `legacy_agent_artifacts.py` (introduced in Phase 5) so all historical
  NAT/OpenCode trace and run-record readers live there and are not imported by
  normal production command execution.
- Rename or replace tests so production validation proves Deep Agents
  runtime/candidate-harness behavior instead of NAT/OpenCode behavior.
- Add a legacy-reference closeout checker that allows NAT/OpenCode references
  only in migration docs, historical-reader code, historical fixtures, and
  explicitly named legacy tests.
- Docs and the docs guardrail are already finalized in Phase 9; in this phase,
  only adjust documentation for references newly exposed by code/test deletion
  and rely on Phase 9's runtime-neutral guardrail token contract.
- Run the closeout validation suite and record GPU-sensitive limitations based
  on `configs/runtime/compute.yaml`.

**Expected write surfaces:**

- `pyproject.toml`
- `uv.lock`
- `configs/discovery/nat/` deletion
- `src/inventory_lab/discovery/legacy_agent_artifacts.py`
- `src/inventory_lab/discovery/nat_runner.py` deletion
- `src/inventory_lab/discovery/nat_register.py` deletion
- `src/inventory_lab/discovery/nat_tools.py` deletion
- `src/inventory_lab/discovery/opencode_contract.py` deletion or historical
  alias removal
- `src/inventory_lab/discovery/opencode_harness.py` deletion
- `src/inventory_lab/discovery/live_opencode_smoke.py` deletion
- `scripts/run_live_opencode_smoke.py` deletion
- `scripts/run_live_nat_opencode_smoke.py` deletion
- `scripts/check_legacy_agent_runtime_refs.py`
- `tests/regression/test_discovery_deep_agents_config.py`
- `tests/regression/test_discovery_candidate_harness.py`
- `tests/regression/test_discovery_legacy_agent_artifacts.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/smoke/test_cli.py`
- `tests/unit/researcher_ui/`
- `tests/smoke/test_agent_copilot.py`
- `tests/smoke/test_artifact_browser.py`
- `tests/integration/test_discovery_console_smoke.py`
- `README.md`
- `docs/`
- `implementation-notes.html`
- `PLAN.md` bookkeeping

**Implementation order:**

1. Remove NAT dependency, NAT package entry point, NAT configs, NAT source
   modules, OpenCode harness modules, and OpenCode live smoke scripts from
   production code and dependency metadata.
2. Finalize historical artifact readers in `legacy_agent_artifacts.py` and
   prove production command execution does not import legacy NAT/OpenCode
   modules.
3. Rename, replace, or delete NAT/OpenCode production tests so active tests
   validate Deep Agents runtime, candidate harness, historical readers, docs,
   CLI, UI, artifact browser, and runner behavior.
4. Add a closeout checker that fails on live production references to `NAT`,
   `OpenCode`, `opencode`, `nvidia-nat`, `nat-workflow`, `NatTraceRecord`, and
   `OpenCodeRunRecord` outside allowed historical and migration locations.
5. Adjust only the documentation references newly exposed by code/test deletion
   so remaining NAT/OpenCode references stay clearly historical compatibility
   notes or migration-history references. The authoritative doc rewrite and
   guardrail token migration were completed in Phase 9.
6. Run closeout validation, including dependency lock checks, collection,
   discovery regressions, UI/operator smoke tests, docs checks, ruff, and diff
   whitespace checks.

**Validation commands:**

```bash
uv lock --check
uv run python scripts/check_discovery_docs.py
uv run python scripts/check_legacy_agent_runtime_refs.py
uv run python -m pytest --collect-only -q
uv run python -m pytest -m "not gpu and not slow"
uv run python -m pytest tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_candidate_harness.py tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_legacy_agent_artifacts.py tests/smoke/test_cli.py tests/unit/researcher_ui tests/smoke/test_agent_copilot.py tests/smoke/test_artifact_browser.py tests/integration/test_discovery_console_smoke.py -q
uv run python -m ruff check src/ tests/ scripts/
git diff --check
```

**Acceptance checks:**

- `nvidia-nat` and NAT component entry points are absent from active dependency
  metadata and `uv.lock`.
- Production source, CLI/API help, Researcher UI preflights, smoke scripts,
  docs, and contract checks no longer require NAT, OpenCode, `nat_trace`, or
  `opencode_run_record`.
- Deep Agents runtime and candidate harness tests replace NAT/OpenCode
  production tests.
- Historical NAT/OpenCode artifacts can still be read by explicit legacy
  readers, and those readers are not imported by normal production commands.
- Closeout checker passes with remaining NAT/OpenCode references limited to
  migration docs, historical-reader code, historical fixtures, or explicitly
  named legacy tests.
- Full non-GPU/slow-excluded suite, targeted discovery regressions, docs
  guardrails, UI/operator tests, ruff, lock check, and diff check pass.
- GPU-sensitive evidence is recorded when required by
  `configs/runtime/compute.yaml`; otherwise the CPU-configured or
  GPU-unavailable limitation is documented without weakening acceptance.
