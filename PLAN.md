# Plan

## Current Phase

**Current Phase:** Phase 0 - Hidden CPU Sync Contract And Evidence Audit

**Status:** pending

**Next Phase:** Phase 1 - GPU-Native Candidate Template Contract

**Approval Gate:** Human review of the Phase 0 ownership map and repair
boundary before changing candidate-generation behavior.

This roadmap addresses repeated `hidden_cpu_sync` rejections from generated
OpenCode candidates. The repair target is the candidate producer and hot-path
validation workflow: generated TS1 neural candidates must be GPU-native by
construction and must fail early with actionable evidence when they are not.

## Problem Statement

OpenCode-generated TS1 neural candidates can satisfy the visible interface
contract while violating the rollout hot-path contract. The evaluator then
rejects the candidate with `hidden_cpu_sync` when CUDA-event timing shows that
`candidate_act_ms / baseline_no_order_act_ms` exceeds the configured
`runtime_gpu_hot_path.budget.max_act_time_ratio` budget.

This has blocked the workflow repeatedly because the implementation command has
too much freedom to emit plausible PyTorch that is not rollout-grade CUDA code.
The fix is not to relax the evaluator gate, raise the `25.0` ratio budget, move
the gate to CPU, or add exceptions for neural candidates. The fix is to make the
candidate producer, prompt/task-packet contract, local template, and targeted
validation path enforce the same GPU-native hot-path contract before candidates
enter expensive discovery loops.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `PLAN.md`
- `README.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/ts1-neural-candidate-implementer/SKILL.md`
- `.cursor/skills/gpu-hot-path-review/SKILL.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/algorithmic-discovery/inventory-mdp-policy-discovery.md`
- `docs/config_schema.md`
- `docs/training_rules.md`
- `docs/math_appendix.md`
- `configs/runtime/compute.yaml`
- `configs/discovery/baseline.yaml`
- `configs/discovery/seeds/`
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/static_scan.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/models.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_task_packets.py`

## Non-Goals

- Do not change simulator transition, demand, lead-time, supplier,
  lost-sales/backorder, rationing, inventory nonnegativity, cost, reward, KPI,
  graph, rollout, seed, or action semantics.
- Do not relax `runtime_gpu_hot_path`, `max_act_time_ratio`, static scan,
  runtime guards, import allowlists, artifact allowlists, prompt-token checks,
  redaction checks, hidden-seed protections, or evaluator rejection categories.
- Do not switch CUDA hot-path validation to CPU to avoid enforcement.
- Do not patch generated candidates in place as a substitute for fixing the
  producer contract.
- Do not add fallback candidate generators, mock candidates, no-op policies, or
  smoke/action-scale substitutions for neural TS1 ideas.
- Do not make wrappers, prompts, or repair skills the source of simulator truth.
- Do not run NAT, OpenCode live generation, TS2 stress evaluation, or long
  discovery runs unless a phase explicitly lists that validation and required
  credentials/GPU access are available.
- Do not expose held-out seed IDs, hidden stress scenarios, or credentials in
  prompts, artifacts, diagnostics, tests, or notes.
- Do not commit generated discovery artifacts unless a human explicitly approves
  that scope.

## Plan-Wide Contracts

- The evaluator remains the source of truth for candidate acceptance. Producer
  checks may fail earlier, but they must not weaken downstream evaluator gates.
- The `runtime_gpu_hot_path` budget is a producer-visible contract:
  `candidate_act_ms / baseline_no_order_act_ms` must stay within the configured
  `max_act_time_ratio` when CUDA synchronization evidence is available.
- Generated `CandidatePolicy.act()` implementations must be GPU-native,
  vectorized, shape-static, and free of hidden host-device synchronization.
- Generated TS1 neural policies must use `context.action_dim` as the action
  width source, emit shape `(B, |F|)`, and keep setup, module construction, and
  static tensor creation out of `act()`.
- Candidate-visible prompts, task packets, metadata templates, OpenCode
  manifests, harness checks, static scan diagnostics, evaluator gate details,
  and repair skill guidance must describe the same hot-path contract.
- Static checks catch explicit host-synchronization risks such as `.cpu()`,
  `.numpy()`, `.item()`, `tolist()`, tensor truthiness, tensor-to-Python
  conversion, and per-env Python loops. CUDA timing catches runtime behavior
  that remains too slow despite passing static checks.
- Regression coverage must include producer-side contract checks and
  evaluator-side enforcement; a passing producer test alone is not acceptance.
- Configuration and manifests define budgets and devices. Do not duplicate the
  `25.0` budget as hidden logic; read or render it from validated config.
- Every repair must preserve MDP framing: state, decision, exogenous
  information, transition, and objective semantics remain simulator-owned.

## Phase Execution Schema

Each phase must include and preserve:

- `**Status:** pending|in_progress|complete|blocked`
- `**Expected write surfaces:**` listing files or modules the phase may modify.
- `**Implementation order:**` listing ordered substeps.
- `**Validation commands:**` listing exact commands to run before closeout.
- `**Acceptance checks:**` listing evidence required before marking complete.

If a phase cannot satisfy validation because of missing credentials, GPU access,
OpenCode, runtime budget, or a missing artifact contract, mark it `blocked` and
state the missing contract exactly. Do not invent placeholders, lower gates, or
replace CUDA evidence with CPU-only evidence for GPU-sensitive claims.

## Phase 0 - Hidden CPU Sync Contract And Evidence Audit

**Goal:** Identify the single producer/consumer contract that lets generated
TS1 neural candidates reach the evaluator with CUDA hot-path violations.

**Status:** pending

**Scope:**

- Root-cause the repeated `hidden_cpu_sync` blocker as a contract and
  generation-surface issue.
- Name every producer, candidate-visible surface, persisted artifact, harness
  check, evaluator gate, and repair skill that owns or consumes the hot-path
  contract.
- Decide which future phase owns template changes, prompt/task-packet changes,
  pre-handoff validation, evaluator diagnostics, and documentation.
- No runtime behavior changes in this phase.

**Expected write surfaces:**

- `PLAN.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `implementation-notes.html`

**Implementation order:**

1. Inspect representative failed `score.json`, gate artifact, candidate source,
   task packet, prompt, and metadata template when a run directory is available.
2. Map the hot-path contract from `configs/discovery/baseline.yaml` through
   prompt generation, task-packet generation, OpenCode output validation,
   static scan, `runtime_gpu_hot_path`, review records, and repair context.
3. Classify common failure mechanisms: explicit host synchronization, tensor
   value conversion, per-env loops, per-action loops, module construction in
   `act()`, CPU tensor allocation, and repeated shape/device work in `act()`.
4. Define the owning source for the producer-visible budget wording and the
   repair diagnostic wording.
5. Record that simulator semantics, evaluator thresholds, seed visibility, and
   promotion gates remain unchanged.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
git diff --check -- PLAN.md docs/discovery_operations.md docs/algorithmic-discovery/discovery-subsystem.md implementation-notes.html
```

**Acceptance checks:**

- The audit names the producer, candidate-visible instruction surface,
  persisted artifact/schema, harness check, evaluator consumer, and repair
  consumer for the hot-path contract.
- The audit identifies whether the immediate failure is static-sync,
  runtime-ratio, or both.
- The next implementation phase has one clear repair boundary and does not rely
  on evaluator relaxation.
- Validation evidence is recorded, or the exact missing artifact/GPU contract is
  marked as blocked.

## Phase 1 - GPU-Native Candidate Template Contract

**Goal:** Make TS1 neural OpenCode candidates template-backed so `act()` is
GPU-native by construction before mechanism-specific logic is added.

**Status:** pending

**Scope:**

- Add or centralize a candidate-local TS1 neural scaffold for
  `centralized_mlp`, `decentralized_mlp`, and `gnn_policy` outputs.
- Ensure the scaffold preserves metadata, representation, action format,
  evaluator-owned decoding, `context.action_dim`, device placement, and
  vectorized inference.
- Keep all module construction, static tensors, masks, and shape-derived setup
  outside rollout-facing `act()`.
- Do not downgrade neural ideas to smoke templates or action-scale probes.

**Expected write surfaces:**

- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `implementation-notes.html`

**Implementation order:**

1. Define the template contract for neural candidate source: module-backed
   policy, vectorized tensor slicing/projection, no setup inside `act()`, no
   tensor-to-Python conversion, and output allocation on `observation.device`.
2. Render the configured `runtime_gpu_hot_path` ratio budget into
   candidate-visible prompt/task-packet context from validated config.
3. Add representation-specific scaffold requirements for centralized MLP,
   decentralized MLP, and GNN policy without exposing hidden simulator details.
4. Make OpenCode output validation fail closed if required template metadata,
   feature contract fields, or hot-path declarations are missing.
5. Add regression tests that generated prompt/task-packet artifacts contain the
   budget, device, action-width, and vectorized `act()` requirements.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_implement_candidate.py -q
uv run python -m ruff check src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/task_packets.py src/inventory_lab/discovery/opencode_contract.py src/inventory_lab/discovery/opencode_harness.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_implement_candidate.py
git diff --check -- src/inventory_lab/discovery/prompts.py src/inventory_lab/discovery/task_packets.py src/inventory_lab/discovery/opencode_contract.py src/inventory_lab/discovery/opencode_harness.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_implement_candidate.py implementation-notes.html
```

**Acceptance checks:**

- Candidate-visible artifacts explicitly state the configured hot-path ratio
  budget and source it from discovery config.
- Neural candidate instructions require module-backed, vectorized,
  device-native `act()` code and setup outside `act()`.
- The OpenCode harness rejects missing or drifted hot-path template metadata
  before evaluator handoff.
- Tests would fail if the prompt/task packet stopped carrying the hot-path
  budget or vectorized `act()` contract.

## Phase 2 - Pre-Handoff Hot-Path Validation

**Goal:** Add a cheap validation path that evaluates generated candidates
against the same hot-path contract before they block a longer discovery run.

**Status:** pending

**Scope:**

- Reuse existing evaluator/static-scan logic rather than inventing a separate
  benchmark.
- Run the narrowest deterministic gate sequence needed to classify generated
  candidates before ranking: static scan, interface validation, and
  `runtime_gpu_hot_path`.
- Preserve CUDA evidence semantics: CPU timing is diagnostic only; CUDA-event
  evidence is required for `hidden_cpu_sync` enforcement and promotion-grade
  claims.
- Produce repair-ready diagnostics without rewriting generated artifacts.

**Expected write surfaces:**

- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/models.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `implementation-notes.html`

**Implementation order:**

1. Locate the generated-candidate handoff point used by the implementation
   command and parent discovery workflow.
2. Add an opt-in or configured narrow validation step that invokes the existing
   evaluator gate path for the generated candidate without launching ranking or
   promotion gates.
3. Include candidate/baseline latency, ratio, budget, timing source,
   `gpu_synchronization_evidence`, and offending gate name in the failure
   context.
4. Ensure CPU-only hosts record diagnostics but do not produce false
   `hidden_cpu_sync` failures or GPU-sensitive promotion claims.
5. Add regression coverage for both CPU diagnostic mode and CUDA-evidence
   enforcement using controlled evaluator evidence.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py -q
uv run python -m ruff check src/inventory_lab/discovery/implementation.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/models.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py
git diff --check -- src/inventory_lab/discovery/implementation.py src/inventory_lab/discovery/opencode_harness.py src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/models.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_implement_candidate.py implementation-notes.html
```

**Acceptance checks:**

- The pre-handoff path uses evaluator-owned gates and does not duplicate timing
  semantics.
- Generated candidates that violate explicit sync patterns fail before runtime
  gate execution with `static_check_failed`.
- Generated candidates that only show runtime CUDA slowness fail with
  `hidden_cpu_sync` only when CUDA synchronization evidence is available.
- Failure context is sufficient for `terminal-error-fix` to repair the
  candidate producer or candidate source without inspecting hidden seeds.

## Phase 3 - Repair Loop Diagnostics And Skill Alignment

**Goal:** Make repeated `hidden_cpu_sync` failures actionable for repair skills
without broadening the repair scope or weakening gates.

**Status:** pending

**Scope:**

- Align evaluator failure details, operation docs, and repair skill guidance so
  a single blocked candidate maps to one concrete hot-path repair.
- Ensure parent workflow delegation packages the score/gate evidence needed to
  repair `act()` or the producer contract.
- Keep repair workers scoped to the failed command and generated candidate; do
  not rerun the whole workflow from a delegated repair.

**Expected write surfaces:**

- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/gpu-hot-path-review/SKILL.md`
- `.cursor/skills/ts1-neural-candidate-implementer/SKILL.md`
- `docs/discovery_operations.md`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/runner.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_runner.py`
- `implementation-notes.html`

**Implementation order:**

1. Define the minimal failure-context fields for `hidden_cpu_sync`: gate name,
   candidate latency, baseline latency, ratio, budget, timing source, device,
   synchronization evidence, and candidate source path.
2. Update repair guidance to prefer vectorization and setup relocation over
   evaluator, config, or workflow changes.
3. Ensure workflow repair delegation treats repeated `hidden_cpu_sync` as a
   candidate-producer or candidate-source failure unless evidence shows a
   missing evaluator artifact.
4. Add tests that the failure context preserves the ratio and budget while
   redacting hidden seeds and credentials.
5. Document the operator triage path for static-sync versus runtime-ratio
   failures.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_runner.py -q
uv run python -m ruff check src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/runner.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_runner.py
git diff --check -- .cursor/skills/terminal-error-fix/SKILL.md .cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md .cursor/skills/gpu-hot-path-review/SKILL.md .cursor/skills/ts1-neural-candidate-implementer/SKILL.md docs/discovery_operations.md src/inventory_lab/discovery/evaluator.py src/inventory_lab/discovery/runner.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_runner.py implementation-notes.html
```

**Acceptance checks:**

- Repair contexts include enough timing evidence to distinguish a slow
  GPU-native candidate from an explicit host-sync candidate.
- Skills instruct repair agents to fix `act()` vectorization or producer
  scaffolding, not budgets or evaluator gates.
- Hidden seeds, hidden stress details, and credentials remain absent from
  diagnostics and repair prompts.
- Regression coverage fails if ratio/budget evidence is dropped from
  `hidden_cpu_sync` failure context.

## Phase 4 - Regression Suite And CUDA Evidence Gate

**Goal:** Lock the hot-path contract with tests that cover static, diagnostic,
and CUDA-evidence paths.

**Status:** pending

**Scope:**

- Add focused tests for candidate-source patterns that have blocked the
  workflow repeatedly.
- Keep GPU-sensitive tests conditional on `configs/runtime/compute.yaml` and
  actual CUDA visibility.
- Verify that CPU-only timing remains diagnostic and cannot satisfy
  promotion-grade GPU evidence.

**Expected write surfaces:**

- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_opencode.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/unit/test_discovery_runtime_guard.py`
- `src/inventory_lab/discovery/static_scan.py`
- `src/inventory_lab/discovery/evaluator.py`
- `implementation-notes.html`

**Implementation order:**

1. Add generated-candidate fixtures for explicit `.item()`/`tolist()` sync,
   per-env loops, module construction in `act()`, CPU allocation followed by
   device copy, and vectorized compliant policies.
2. Assert explicit host-sync patterns fail static scan before runtime timing.
3. Assert runtime-ratio excess is diagnostic on CPU evidence and enforced only
   with CUDA-event synchronization evidence.
4. Add a passing vectorized neural candidate smoke that exercises
   `context.action_dim` and evaluator-owned decoding.
5. Run a CUDA-visible targeted gate when `configs/runtime/compute.yaml` requires
   CUDA and the machine exposes CUDA; otherwise record the exact CPU-configured
   or GPU-unavailable limitation.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_task_packets.py tests/unit/test_discovery_runtime_guard.py -q
uv run python -m ruff check src/inventory_lab/discovery/static_scan.py src/inventory_lab/discovery/evaluator.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_task_packets.py tests/unit/test_discovery_runtime_guard.py
git diff --check -- tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_implement_candidate.py tests/regression/test_discovery_task_packets.py tests/unit/test_discovery_runtime_guard.py src/inventory_lab/discovery/static_scan.py src/inventory_lab/discovery/evaluator.py implementation-notes.html
```

**Acceptance checks:**

- Tests cover both explicit static-sync rejection and runtime CUDA ratio
  rejection.
- Tests prove CPU timing does not produce `hidden_cpu_sync` or promotion-grade
  GPU evidence.
- A compliant vectorized neural candidate passes the targeted gate sequence.
- GPU evidence is recorded when required and available; otherwise the precise
  environment blocker is documented without weakening acceptance criteria.

## Phase 5 - Workflow Validation And Operator Runbook

**Goal:** Validate the repaired generation path end to end on the smallest
workflow slice that can reproduce the former blocker, then document the runbook.

**Status:** pending

**Scope:**

- Exercise the OpenCode implementation path, generated candidate handoff,
  targeted hot-path validation, and repair diagnostics.
- Avoid TS2 stress, champion bakeoff, promotion review, or long discovery runs
  unless a human explicitly approves that validation scope.
- Update operator docs so future repeated blocks are triaged through the
  targeted gate and producer contract first.

**Expected write surfaces:**

- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `implementation-notes.html`

**Implementation order:**

1. Run the smallest deterministic workflow slice that generates or loads one
   TS1 neural candidate and evaluates only the static/interface/hot-path gates.
2. Confirm accepted generated candidates carry the template metadata and pass
   the targeted hot-path gate.
3. Confirm rejected generated candidates produce a single repair-ready failure
   with ratio, budget, device, and source-path evidence.
4. Update README and operations docs with the triage path, exact validation
   command, and forbidden non-fixes.
5. Extend docs drift checks so the README, operations docs, skill guidance, and
   evaluator terminology stay aligned.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_opencode.py tests/regression/test_discovery_implement_candidate.py -q
uv run python -m ruff check src/ tests/
git diff --check -- README.md docs/discovery_operations.md docs/algorithmic-discovery/discovery-subsystem.md scripts/check_discovery_docs.py tests/regression/test_agent_governance_docs.py implementation-notes.html
```

**Acceptance checks:**

- A generated or fixture-backed TS1 neural candidate reaches the targeted
  hot-path gate and produces artifact-backed pass/fail evidence.
- The former repeated blocker now fails earlier or with a repair-ready
  diagnosis that points to candidate `act()` or producer scaffolding.
- README, operations docs, and skills agree that the fix is GPU-native candidate
  generation and targeted validation, not evaluator relaxation.
- No hidden seeds, hidden stress scenarios, credentials, generated artifact
  dumps, or unapproved discovery artifacts are committed.
