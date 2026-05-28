# Plan

## Current Phase

**Current Phase:** Phase 2 - TS1 Neural Implementation Guide And Scaffold Contract

**Status:** pending

**Next Phase:** Phase 3 - Producer-Side Static And Pre-Handoff Validation

**Approval Gate:** Human review of the Phase 1 contract fields, validator
boundary, and OpenCode/NAT visibility boundary before introducing any new
workspace guide, scaffold, or role-schema surface.

This roadmap starts after the completed 2026-05-28 contract skills review in
`contract-skills-review.md`. The completed audit work from the previous plan is
not retained as an active phase. The remaining work is to convert the review's
recommended fixes into config-sourced, validator-backed contracts without
granting OpenCode or NAT agents direct access to repo-local `.cursor/skills`.

## Problem Statement

The discovery workflow has useful repo-local skill guidance for TS1 neural
candidate implementation, GPU hot-path review, mechanism review, and evidence
curation. That guidance only helps unattended discovery if it is distilled into
candidate-visible prompt/task-packet contracts, workspace-local generated
guides or scaffolds, NAT schema fields, deterministic validators, and
regression tests.

OpenCode and NAT agents must not read repo-local `.cursor/skills` directly.
Direct access would violate the candidate workspace isolation and role-schema
contracts that prevent candidate-invisible docs, configs, source files, seed
material, and implementation paths from entering generated candidate context.

The highest-priority remaining blocker is that the configured
`runtime_gpu_hot_path` budget is an evaluator-enforced acceptance gate, but it
is not yet rendered as a structured producer-visible contract across the
prompt, task packet, NAT schemas, OpenCode preflight, and contract-check
diagnostics. Generated TS1 neural candidates can therefore satisfy the visible
API while still reaching the evaluator with slow or synchronization-prone
rollout code.

The fix is not to expose `.cursor/skills` to OpenCode or NAT, relax evaluator
gates, widen allowlists, hard-code the `25.0` ratio budget, patch generated
candidates in place, or move CUDA hot-path enforcement to CPU. The fix is to
make the producer, workspace, NAT, static-scan, review, pre-handoff, evaluator,
and documentation contracts agree.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `PLAN.md`
- `contract-skills-review.md`
- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/algorithmic-discovery/inventory-mdp-policy-discovery.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `docs/config_schema.md`
- `docs/training_rules.md`
- `docs/math_appendix.md`
- `configs/runtime/compute.yaml`
- `configs/discovery/baseline.yaml`
- `configs/discovery/seeds/` only when the active phase touches seed-bundle
  contracts; use `configs/discovery/baseline.yaml` for seed split wiring
  otherwise.
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/nat_register.py`
- `src/inventory_lab/discovery/nat_tools.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/static_scan.py`
- `src/inventory_lab/discovery/task_packets.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_nat_config.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_task_packets.py`

Seed-bundle files are not blanket required reads. Read only the non-hidden seed
bundle files required by the active phase. Treat promotion or hidden seed
bundles as restricted: inspect them only when the phase explicitly owns
promotion-seed contract or redaction behavior, and never copy, print, summarize,
or expose hidden seed IDs in prompts, diagnostics, notes, tests, review
comments, or candidate-visible artifacts.

Repo-local `.cursor/skills` files are repository maintainer reference material
only. Read a specific skill file only when the active phase explicitly modifies
or cites it as a repo-maintainer checklist. Do not add `.cursor/skills` paths,
file bodies, or direct read permissions to OpenCode workspaces, NAT artifacts,
candidate prompts, task packets, manifests, evidence packs, or generated
candidate context.

## Non-Goals

- Do not give OpenCode or NAT agents direct access to repo-local
  `.cursor/skills`.
- Do not add `.cursor/skills/**` to OpenCode read allowlists, workspace inputs,
  prompt artifacts, task packets, candidate metadata templates, NAT tool
  schemas, NAT role configs, or generated evidence packs.
- Do not attach repo-local skill bodies to NAT roles as free-form context.
  NAT-specific guidance must be schema-backed and validator-backed.
- Do not change simulator transition, demand, lead-time, supplier,
  lost-sales/backorder, rationing, inventory nonnegativity, cost, reward, KPI,
  graph, rollout, seed, or action semantics.
- Do not relax `runtime_gpu_hot_path`, `max_act_time_ratio`, static scan,
  runtime guards, import allowlists, artifact allowlists, prompt-token checks,
  redaction checks, hidden-seed protections, or evaluator rejection categories.
- Do not switch CUDA hot-path validation to CPU to avoid enforcement. CPU
  timing remains diagnostic unless the configured runtime and evidence contract
  explicitly make GPU evidence unnecessary.
- Do not hard-code runtime budgets outside validated discovery configuration.
- Do not patch generated candidates in place as a substitute for fixing the
  producer contract.
- Do not add fallback candidate generators, mock candidates, no-op policies, or
  smoke/action-scale substitutions for neural TS1 ideas.
- Do not make wrappers, prompts, NAT schemas, OpenCode scaffolds, repair skills,
  or review skills the source of simulator truth.
- Do not run NAT, OpenCode live generation, TS2 stress evaluation, champion
  bakeoffs, promotion review, or long discovery runs unless a phase explicitly
  lists that validation and required credentials/GPU access are available.
- Do not expose held-out seed IDs, hidden stress scenarios, credentials, or
  generated-artifact dumps in prompts, artifacts, diagnostics, tests, notes, or
  review comments.
- Do not commit generated discovery artifacts unless a human explicitly
  approves that scope.

## Plan-Wide Contracts

- The evaluator remains the source of truth for candidate acceptance. Producer
  checks may fail earlier, but they must not weaken downstream evaluator gates.
- The simulator remains the source of truth for transition, stochastic-process,
  feasibility, cost, reward, KPI, and action semantics.
- Every changed candidate-facing contract must preserve MDP framing: state,
  decision, exogenous information, transition, and objective semantics remain
  simulator-owned.
- `runtime_gpu_hot_path` is a structured producer-visible contract sourced from
  validated discovery config. Prompt, task packet, NAT schema, OpenCode
  preflight, contract-check, review, evaluator, and docs wording must agree on
  the budget source and evidence semantics.
- Generated TS1 neural `CandidatePolicy.act()` implementations must be
  GPU-native, vectorized, shape-static, and free of hidden host-device
  synchronization.
- Generated TS1 neural policies must use `context.action_dim` as the action
  width source, emit shape `(B, |F|)`, use observation values, rely on
  evaluator-owned action decoding, and keep module construction, static tensor
  creation, masks, and shape/device setup out of rollout-facing `act()`.
- Skill-derived guidance must become owned contracts with matching validators
  and regression tests. Free-form LLM-only reminders are not acceptance
  evidence.
- OpenCode receives only controlled workspace-local artifacts such as
  `prompt.md`, `task_packet.json`, `candidate_metadata_template.json`, and any
  future first-class generated guide/scaffold that has an owner, allowlist,
  preflight check, hash/redaction handling, and tests.
- NAT receives role-specific guidance through Pydantic schema descriptions,
  validated fields, tool contracts, and diagnostics. NAT must not receive
  `.cursor/skills` file bodies or paths as direct role context.
- `terminal-error-fix` remains the only top-level repair sub-agent skill for
  delegated command failures. Failure-specific repo-local skill references may
  guide repository repair agents, but they must not be handed to OpenCode or
  NAT as readable skill files.
- Deterministic static checks, review-record checks, pre-handoff validation,
  and evaluator gates must catch contract drift before long discovery runs
  whenever feasible.
- Configuration and manifests define budgets, devices, seeds, model profiles,
  permissions, artifacts, and execution settings. Hidden logic and implicit
  defaults are not acceptable contract sources.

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
copied into OpenCode workspaces, NAT artifacts, candidate prompts, task packets,
manifests, evidence packs, or generated candidate context unless the phase
explicitly creates a first-class owned artifact with validator and redaction
coverage.

If a phase cannot satisfy validation because of missing credentials, GPU access,
OpenCode, NAT, runtime budget, or a missing artifact contract, mark it
`blocked` and state the missing contract exactly. Do not invent placeholders,
lower gates, widen permissions, expose repo-local skills, or replace CUDA
evidence with CPU-only evidence for GPU-sensitive claims.

## Phase 1 - Candidate-Visible Runtime Hot-Path Contract

**Goal:** Render the configured `runtime_gpu_hot_path` budget and evidence
semantics into every producer-visible contract that can generate or validate a
TS1 neural candidate.

**Status:** complete

**Phase-specific reads:**

- `.cursor/skills/gpu-hot-path-review/SKILL.md` as maintainer-only guidance for
  CUDA evidence terminology and forbidden hot-path patterns. Do not expose this
  path or file body to OpenCode, NAT, prompts, task packets, or candidate
  artifacts.

**Scope:**

- Source `runtime_gpu_hot_path` details from validated discovery config, not
  hidden constants or duplicated prose.
- Add structured budget fields for `max_act_time_ratio`,
  `act_timing_warmup`, `act_timing_repeats`, `runtime_sync_policy`, timing
  source, and enforcement semantics.
- Render the contract into prompt markdown, task packet JSON,
  `candidate_api_contract` or `evaluation_plan`, NAT prompt/task-packet
  schemas, OpenCode preflight validation, and `discover-contract-check`
  diagnostics.
- Keep CPU timing diagnostic semantics distinct from CUDA-visible enforcement.
- Do not expose `.cursor/skills` to OpenCode or NAT as a way to communicate the
  budget.

**Expected write surfaces:**

- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/nat_tools.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_nat_config.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_task_packets.py`
- `implementation-notes.html`

**Implementation order:**

1. Trace the current `runtime_gpu_hot_path` fields from
   `configs/discovery/baseline.yaml` through `DiscoveryConfig` and existing
   evaluator gate models.
2. Define one structured candidate-visible runtime hot-path contract model or
   section owned by discovery config and shared by prompt/task-packet/NAT
   rendering.
3. Render the budget and evidence semantics into prompt markdown and task
   packet JSON without hard-coding the `25.0` ratio outside config.
4. Add NAT schema descriptions or validated fields that carry the same budget
   contract without embedding repo-local skill paths or bodies.
5. Extend OpenCode prompt/contract validation to fail closed when the runtime
   budget source or fields disappear.
6. Extend `discover-contract-check` diagnostics so missing or drifted
   hot-path-budget contracts are visible before a discovery run.
7. Add regressions that fail if prompt/task-packet/NAT/OpenCode contract
   surfaces omit the budget, misstate CPU-vs-CUDA evidence, or expose
   `.cursor/skills`.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py -q
uv run python -m ruff check src/inventory_lab/discovery/constants.py src/inventory_lab/discovery/contract_check.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/nat_tools.py src/inventory_lab/discovery/opencode_contract.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/task_packets.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py
git diff --check -- src/inventory_lab/discovery/constants.py src/inventory_lab/discovery/contract_check.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/nat_tools.py src/inventory_lab/discovery/opencode_contract.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/task_packets.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Prompt markdown, task packet JSON, NAT schemas, OpenCode validation, and
  contract-check diagnostics all expose the same config-sourced hot-path budget
  and evidence semantics.
- The runtime ratio budget is rendered from validated discovery config and is
  not duplicated as hidden logic.
- Contract validation fails when the budget source, max ratio, warmup/repeats,
  sync policy, or CUDA-vs-CPU evidence wording is missing or drifted.
- Tests prove that `.cursor/skills` paths or bodies are not introduced into
  OpenCode/NAT candidate-visible artifacts.
- Simulator semantics, evaluator thresholds, seed visibility, and promotion
  gates remain unchanged.

## Phase 2 - TS1 Neural Implementation Guide And Scaffold Contract

**Goal:** Convert TS1 neural implementation skill guidance into a first-class,
validator-backed candidate implementation contract that OpenCode can use
without reading repo-local `.cursor/skills`.

**Status:** pending

**Phase-specific reads:**

- `.cursor/skills/ts1-neural-candidate-implementer/SKILL.md` as
  maintainer-only source guidance to convert into owned prompt/task-packet or
  generated workspace contracts.
- `.cursor/skills/gpu-hot-path-review/SKILL.md` as maintainer-only source
  guidance for vectorized CUDA-safe `act()` expectations.

**Scope:**

- Distill `ts1-neural-candidate-implementer` and `gpu-hot-path-review` content
  into structured prompt/task-packet fields and, if needed, a generated
  workspace-local `implementation_guide.md` or scaffold artifact.
- Support `centralized_mlp`, `decentralized_mlp`, and `gnn_policy`
  representations without downgrading neural ideas to smoke templates or
  action-scale probes.
- Ensure any new guide/scaffold is generated from repo-owned constants,
  validated config, and task-packet metadata, not copied manually from
  `.cursor/skills`.
- Add an owner map, allowlist, hash/preflight, redaction, and regression
  boundary before any new guide/scaffold is visible to OpenCode.
- Keep OpenCode and NAT denied from reading `.cursor/skills`.

**Expected write surfaces:**

- `docs/algorithmic-discovery/discovery-subsystem.md`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/static_scan.py`
- `src/inventory_lab/discovery/task_packets.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_task_packets.py`
- `implementation-notes.html`

**Implementation order:**

1. Define the TS1 neural implementation contract: `CandidatePolicy` usage,
   metadata preservation, observation value use, `context.action_dim`, output
   shape `(B, |F|)`, evaluator-owned action decoding, and vectorized
   device-native `act()`.
2. Decide whether structured prompt/task-packet fields are sufficient or
   whether a generated workspace-local guide/scaffold artifact is required.
3. If a guide/scaffold is added, name its producer, workspace consumer,
   prompt/task-packet references, manifest/allowlist entry, hash or preflight
   validation, static/evaluator consumers, and tests in the owner map during
   this phase.
4. Render representation-specific guidance for centralized MLP,
   decentralized MLP, and GNN policies without exposing simulator internals,
   hidden seeds, or repo-local skill files.
5. Update OpenCode harness checks to reject missing or drifted guide/scaffold
   metadata before evaluator handoff.
6. Add regression tests that generated artifacts require module-backed,
   vectorized, setup-outside-`act()` neural candidates and forbid direct
   `.cursor/skills` visibility.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py -q
uv run python -m ruff check src/inventory_lab/discovery/contract_check.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/opencode_contract.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/static_scan.py src/inventory_lab/discovery/task_packets.py tests/regression/test_agent_governance_docs.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py
git diff --check -- docs/algorithmic-discovery/discovery-subsystem.md src/inventory_lab/discovery/contract_check.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/opencode_contract.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/static_scan.py src/inventory_lab/discovery/task_packets.py tests/regression/test_agent_governance_docs.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- OpenCode-visible TS1 neural guidance is available only through controlled
  prompt/task-packet fields or a first-class generated workspace artifact.
- No OpenCode or NAT contract grants direct read access to `.cursor/skills` or
  embeds repo-local skill file bodies.
- The contract requires `context.action_dim`, observation value use,
  evaluator-owned decoding, vectorized device-native inference, and setup
  outside rollout-facing `act()`.
- Any guide/scaffold artifact has a named owner, allowlist entry, preflight or
  hash check, redaction boundary, and regression coverage before use.
- Tests fail if the neural guide/scaffold drifts from prompt/task-packet or
  harness expectations.

## Phase 3 - Producer-Side Static And Pre-Handoff Validation

**Goal:** Catch common GPU hot-path violations before generated candidates
block longer discovery runs or reach promotion-grade evaluator gates.

**Status:** pending

**Phase-specific reads:**

- `.cursor/skills/gpu-hot-path-review/SKILL.md` as maintainer-only guidance for
  deterministic static checks and CUDA evidence boundaries.

**Scope:**

- Extend producer-side static checks for slow or synchronization-prone
  `act()` patterns that are not fully covered today.
- Add a cheap pre-handoff validation path that reuses evaluator/static-scan
  semantics rather than inventing a separate timing rule system.
- Preserve CUDA evidence semantics: CPU timing is diagnostic only; CUDA-event
  evidence is required for `hidden_cpu_sync` enforcement and promotion-grade
  GPU claims when configured.
- Produce repair-ready diagnostics without rewriting generated artifacts.

**Expected write surfaces:**

- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/static_scan.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/unit/test_discovery_runtime_guard.py`
- `implementation-notes.html`

**Implementation order:**

1. Add static-scan predicates for module/layer construction inside `act()`,
   obvious per-batch and per-action loops in `act()`, tensor factories inside
   `act()` that are not shape-static and device-native, and CPU tensor creation
   followed by device transfer.
2. Ensure static failures identify the owning contract and candidate source
   path without exposing hidden seeds or repo-local skill files.
3. Locate the generated-candidate handoff point used by the implementation
   command and parent discovery workflow.
4. Add an opt-in or configured narrow validation step that invokes existing
   evaluator/static gate logic for a generated candidate without launching
   ranking, TS2, or promotion gates.
5. Include candidate latency, baseline latency, ratio, budget, timing source,
   device, `gpu_synchronization_evidence`, and offending gate name in failure
   context.
6. Add regression coverage for explicit static rejection, CPU diagnostic mode,
   and CUDA-evidence enforcement using controlled evidence.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_opencode.py tests/unit/test_discovery_runtime_guard.py -q
uv run python -m ruff check src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/implementation.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/static_scan.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_opencode.py tests/unit/test_discovery_runtime_guard.py
git diff --check -- src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/implementation.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/static_scan.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_opencode.py tests/unit/test_discovery_runtime_guard.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Static scan rejects explicit setup, loop, and tensor-factory patterns that are
  known to cause hidden CPU sync or slow CUDA hot paths.
- The pre-handoff path uses evaluator-owned gates and does not duplicate or
  weaken timing semantics.
- Generated candidates that violate explicit sync/setup patterns fail before
  runtime gate execution with deterministic diagnostics.
- Generated candidates that only show runtime CUDA slowness fail with
  `hidden_cpu_sync` only when CUDA synchronization evidence is available.
- Failure context is sufficient for repair without inspecting hidden seeds,
  credentials, repo-local skill files, or candidate-invisible source.

## Phase 4 - Repair Diagnostics, Mechanism Review, And Evidence Curation

**Goal:** Make repeated discovery failures actionable for repair and review
without broadening repair scope or turning skills into direct OpenCode/NAT
inputs.

**Status:** pending

**Phase-specific reads:**

- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/gpu-hot-path-review/SKILL.md`
- `.cursor/skills/ts1-neural-candidate-implementer/SKILL.md`
- `.cursor/skills/candidate-mechanism-reviewer/SKILL.md`
- `.cursor/skills/discovery-evidence-curator/SKILL.md`

These are maintainer-only repair and review references. Do not route OpenCode
or NAT through repo-local skill file reads, paths, or file bodies.

**Scope:**

- Keep `terminal-error-fix` as the only top-level repair sub-agent skill for
  delegated command failures.
- Add failure-category repo-maintainer references for `hidden_cpu_sync`,
  `runtime_gpu_hot_path`, representation/mechanism drift, and stale evidence
  packs, while preserving the structured return schema.
- Encode `candidate-mechanism-reviewer` guidance as deterministic review-record
  checks and static-scan predicates where it affects candidate acceptance.
- Use `discovery-evidence-curator` guidance to make repeated failure evidence
  visible to future planning without exposing hidden seeds or generated dumps.
- Do not route OpenCode or NAT through repo-local skill file reads.

**Expected write surfaces:**

- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `docs/discovery_operations.md`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/static_scan.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_runner.py`
- `implementation-notes.html`

**Implementation order:**

1. Define minimal failure-context fields for hot-path failures: gate name,
   candidate latency, baseline latency, ratio, budget, timing source, device,
   synchronization evidence, candidate source path, and owning contract.
2. Extend `terminal-error-fix` repo-maintainer guidance so
   `hidden_cpu_sync`/`runtime_gpu_hot_path` repairs consult hot-path and TS1
   neural checklists, mechanism drift consults mechanism-review checklists, and
   stale/missing evidence consults evidence-curation checklists.
3. Keep parent workflow delegation limited to one concrete failed command and
   one top-level repair skill; do not delegate broad workflow ownership.
4. Add deterministic review/static checks for candidates that run but drift
   into `action_scale_probe`, constant-zero behavior, shape-only behavior, or
   representation metadata mismatch.
5. Ensure failure contexts and evidence packs redact hidden seeds, hidden
   stress details, credentials, and repo-local skill bodies.
6. Add tests that ratio/budget evidence, mechanism-review evidence, and
   redaction flags survive repair-context construction.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_runner.py -q
uv run python -m ruff check src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/static_scan.py tests/regression/test_agent_governance_docs.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_runner.py
git diff --check -- .cursor/skills/terminal-error-fix/SKILL.md .cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md docs/discovery_operations.md src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/static_scan.py tests/regression/test_agent_governance_docs.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_runner.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Repair contexts include enough evidence to distinguish explicit static-sync,
  runtime-ratio, mechanism-drift, and artifact-contract failures.
- `terminal-error-fix` remains the only top-level repair skill for delegated
  command failures.
- Skill references are repo-maintainer guidance only; OpenCode and NAT do not
  receive `.cursor/skills` read access, paths, or file bodies.
- Deterministic checks fail runnable candidates that implement the wrong
  representation or a non-neural action probe.
- Hidden seeds, hidden stress details, credentials, and generated artifact
  dumps remain absent from diagnostics and repair prompts.

## Phase 5 - Regression Suite And CUDA Evidence Gate

**Goal:** Lock the converted contracts with focused tests that cover static,
schema, diagnostic, and CUDA-evidence paths.

**Status:** pending

**Phase-specific reads:**

- `.cursor/skills/gpu-hot-path-review/SKILL.md` as maintainer-only guidance for
  CUDA synchronization and runtime-ratio evidence.
- `.cursor/skills/ts1-neural-candidate-implementer/SKILL.md` as
  maintainer-only guidance for compliant vectorized neural candidate fixtures.
- `.cursor/skills/candidate-mechanism-reviewer/SKILL.md` as maintainer-only
  guidance for mechanism-drift fixture coverage.

**Scope:**

- Add focused fixtures for the candidate-source patterns that have blocked the
  workflow repeatedly.
- Cover prompt/task-packet/NAT/OpenCode contract parity for hot-path budget,
  TS1 neural implementation guidance, and no direct skill access.
- Keep GPU-sensitive tests conditional on `configs/runtime/compute.yaml` and
  actual CUDA visibility.
- Verify that CPU-only timing remains diagnostic and cannot satisfy
  promotion-grade GPU evidence when CUDA evidence is required.

**Expected write surfaces:**

- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/static_scan.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_nat_config.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/unit/test_discovery_runtime_guard.py`
- `implementation-notes.html`

**Implementation order:**

1. Add generated-candidate fixtures for explicit `.item()`/`tolist()` sync,
   per-env loops, per-action loops, module construction in `act()`, CPU
   allocation followed by device copy, mechanism drift, and vectorized
   compliant neural policies.
2. Assert explicit host-sync and setup patterns fail deterministic static scan
   before runtime timing.
3. Assert runtime-ratio excess is diagnostic on CPU evidence and enforced only
   with CUDA-event synchronization evidence.
4. Assert prompt/task-packet/NAT/OpenCode fixtures preserve the same
   config-sourced hot-path budget and do not expose `.cursor/skills`.
5. Add a passing vectorized neural candidate smoke that exercises
   `context.action_dim`, observation value use, and evaluator-owned decoding.
6. Run a CUDA-visible targeted gate when `configs/runtime/compute.yaml`
   requires CUDA and the machine exposes CUDA; otherwise record the exact
   CPU-configured or GPU-unavailable limitation.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py tests/unit/test_discovery_runtime_guard.py -q
uv run python -m ruff check src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/static_scan.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py tests/unit/test_discovery_runtime_guard.py
git diff --check -- src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/static_scan.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py tests/unit/test_discovery_runtime_guard.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- Tests cover explicit static-sync rejection, setup/loop/tensor-factory
  rejection, mechanism-drift rejection, runtime CUDA ratio rejection, and a
  compliant vectorized neural pass.
- Tests prove CPU timing does not produce `hidden_cpu_sync` or promotion-grade
  GPU evidence when CUDA evidence is required.
- Tests fail if hot-path budget fields, TS1 neural guidance, or no-skill-access
  constraints disappear from prompt/task-packet/NAT/OpenCode surfaces.
- GPU evidence is recorded when required and available; otherwise the precise
  environment blocker is documented without weakening acceptance criteria.

## Phase 6 - Workflow Validation And Operator Runbook

**Goal:** Validate the repaired generation path on the smallest workflow slice
that can reproduce the former blockers, then document the operator runbook.

**Status:** pending

**Phase-specific reads:**

- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/gpu-hot-path-review/SKILL.md`
- `.cursor/skills/ts1-neural-candidate-implementer/SKILL.md`
- `.cursor/skills/discovery-evidence-curator/SKILL.md`

These are maintainer-only references for workflow validation and operator
runbook alignment. Do not expose repo-local skill file paths or bodies to
OpenCode, NAT, or candidate-visible artifacts.

**Scope:**

- Exercise the OpenCode implementation path, generated candidate handoff,
  targeted hot-path validation, repair diagnostics, and contract-check
  diagnostics.
- Prefer deterministic or fixture-backed workflow slices unless a human
  explicitly approves live NAT/OpenCode generation and required credentials/GPU
  access are available.
- Avoid TS2 stress, champion bakeoff, promotion review, or long discovery runs
  unless a human explicitly approves that validation scope.
- Update operator docs so future repeated blocks are triaged through the
  targeted producer contract and evaluator-owned gates first.

**Expected write surfaces:**

- `README.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/discovery_operations.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_opencode.py`
- `implementation-notes.html`

**Implementation order:**

1. Run the smallest deterministic workflow slice that generates or loads one
   TS1 neural candidate and evaluates only the static/interface/hot-path gates.
2. Confirm accepted candidates carry the hot-path budget contract, neural
   guide/scaffold metadata when applicable, and no direct `.cursor/skills`
   exposure.
3. Confirm rejected candidates produce one repair-ready failure with ratio,
   budget, device, timing source, evidence, source-path, and owning-contract
   details.
4. Update README and operations docs with the triage path, exact validation
   command, no-direct-skill-access boundary, and forbidden non-fixes.
5. Extend docs drift checks so README, operations docs, discovery subsystem
   docs, skill guidance, NAT schema terminology, OpenCode contract terminology,
   and evaluator terminology stay aligned.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_opencode.py -q
uv run python -m ruff check src/ tests/
git diff --check -- README.md docs/algorithmic-discovery/discovery-subsystem.md docs/discovery_operations.md scripts/check_discovery_docs.py tests/regression/test_agent_governance_docs.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_opencode.py implementation-notes.html PLAN.md
```

**Acceptance checks:**

- A generated or fixture-backed TS1 neural candidate reaches the targeted
  hot-path gate and produces artifact-backed pass/fail evidence.
- The former repeated blockers now fail earlier or with repair-ready diagnoses
  that point to candidate `act()`, producer scaffolding, schema drift, or
  artifact-contract drift.
- README, operations docs, discovery subsystem docs, repo-maintainer skills,
  NAT schema descriptions, OpenCode contracts, and evaluator terminology agree
  on runtime budget, TS1 neural guidance, CPU/CUDA evidence semantics, and
  no-direct-`.cursor/skills` access.
- No hidden seeds, hidden stress scenarios, credentials, generated artifact
  dumps, direct skill bodies, or unapproved discovery artifacts are committed.
