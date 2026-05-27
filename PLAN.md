# Plan

## Current Phase

**Current Phase:** Phase 3 - Actionable Blocked Contract Diagnostics

**Status:** pending

**Next Phase:** Phase 4 - Workflow Skill And Operator Integration

**Approval Gate:** Waiting for parent implement-whole-plan coordinator checkpoint
or explicit human approval before starting actionable blocked contract
diagnostics.

This roadmap replaces the completed 10-NN discovery workflow implementation
roadmap. Completed phase bodies from that roadmap have been removed. The active
plan implements the recommendations in `contract-review.md`: add a lightweight
contract preflight, centralize shared discovery contract constants, and make
blocked contract classifications actionable without weakening any simulator,
candidate, artifact, redaction, or workflow validator.

## Problem Statement

The discovery workflow is intentionally fail-closed across README commands,
skills, discovery config, prompt/task-packet generation, OpenCode manifests,
harness checks, candidate metadata, TS1/TS2 resolvers, evaluator score records,
and final report schemas. `contract-review.md` concludes that strictness is
mostly necessary, but repeated failures are hard to triage because a single path,
field, token, or hash can be owned in one place and consumed in many others.

The implementation goal is to reduce producer/consumer drift and shorten
diagnostic loops before expensive discovery runs. The fix is not to relax
validators. The fix is a fast preflight and shared contract ownership that can
name the exact missing or inconsistent contract, producer, consumer, owner, and
artifact path.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `PLAN.md`
- `contract-review.md`
- `README.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/agent_roles_and_routing.md`
- `docs/config_schema.md`
- `docs/training_rules.md`
- `scripts/check_discovery_docs.py`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/models.py`
- `configs/discovery/baseline.yaml`
- `configs/discovery/seeds/`
- `configs/discovery/nat/*.yaml`
- `configs/experiments/ts1_experiment.yaml`
- `configs/experiments/ts2_experiment.yaml`
- `configs/experiments/ts2_smoke_experiment.yaml`

## Non-Goals

- Do not change simulator transition, demand, lead-time, supplier,
  lost-sales/backorder, rationing, inventory nonnegativity, cost, reward, KPI,
  graph, rollout, or seed semantics.
- Do not relax existing validators, allowlists, prompt-token checks, redaction
  checks, artifact hash checks, source-tree checks, import restrictions, or
  hidden-seed protections.
- Do not make a preflight diagnostic command a substitute for TS1/TS2
  evaluation, final report generation, promotion review, or artifact-backed
  evidence.
- Do not execute NAT, OpenCode, long training runs, TS2 stress evaluation, or
  live external calls from the contract preflight unless a later phase
  explicitly adds an opt-in live mode.
- Do not inspect or print secret values from `.env`; only presence and
  non-secret metadata may be reported where environment checks are needed.
- Do not add fallback candidate generators, mocked NAT/OpenCode execution,
  generated-artifact rewrites, relaxed schemas, or one-off artifact translation
  paths.
- Do not generalize the current bounded study away from the configured
  10-neural-candidate contract.
- Do not commit generated discovery run artifacts unless a human explicitly
  approves that scope.

## Plan-Wide Contracts

- Existing simulator, evaluator, OpenCode harness, TS2 resolver, and final
  report validators remain the source of truth; new diagnostics make their
  contracts easier to check and explain.
- Every contract diagnostic must include a stable code, severity, classification
  impact, missing or invalid field when applicable, producer, consumer, owning
  contract, relevant path or command, and safe remediation hint.
- Diagnostic output must be available in human-readable CLI form and a
  machine-readable JSON artifact form.
- Preflight checks must be offline and cheap by default. They may parse docs,
  load validated configs, compare constants, render dry-run contracts, and
  inspect repository files, but they must not create discovery candidates or run
  evaluator workloads.
- Shared discovery constants must have one owning module or helper. Producers
  and consumers must import the owner rather than duplicating contract literals.
- Contract checks and diagnostics must preserve hidden-seed, hidden-stress, and
  credential redaction rules.
- README workflow parsing must retain the current single-command failure
  envelope and remain compatible with the repair skill's approved adaptations.
- The final report remains the durable research artifact. Contract diagnostics
  may explain why the report is blocked, but they do not replace it.

## Phase Execution Schema

Each phase must include and preserve:

- `**Status:** pending|in_progress|complete|blocked`
- `**Expected write surfaces:**` listing files or modules the phase may modify.
- `**Implementation order:**` listing ordered substeps.
- `**Validation commands:**` listing exact commands to run before closeout.
- `**Acceptance checks:**` listing evidence required before marking complete.

If a phase cannot satisfy validation because of missing credentials, GPU access,
OpenCode, runtime budget, or a missing artifact contract, mark it `blocked` and
state the missing contract exactly. Do not invent placeholders or lower gates.

## Phase 0 - Contract Diagnostic Contract And Ownership Map

**Goal:** Define the `discover-contract-check` contract, diagnostic schema, and
owner map before adding runtime diagnostic code.

**Status:** complete

**Scope:**

- Documentation-level contract for the new lightweight preflight recommended
  by `contract-review.md`.
- Owner map for contract surfaces that repeatedly drift: README workflow
  commands, discovery config target fields, prompt/task-packet contracts,
  OpenCode workspace outputs, TS2 pass-through artifacts, final report inputs,
  and blocked classification diagnostics.
- Diagnostic schema fields, exit-code semantics, redaction requirements, and
  default offline behavior.
- No simulator, evaluator, candidate-generation, OpenCode, NAT, TS1/TS2, or
  final-report runtime behavior changes.

**Phase-specific reads:**

- `contract-review.md`
- `README.md`, especially the Discovery Workflow and runnable workflow sections
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/models.py`

**Expected write surfaces:**

- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Add an owner map for the contract surfaces called out in
   `contract-review.md`, including producer, consumer, owning file or helper,
   and validation surface.
2. Define the `discover-contract-check` CLI contract: required arguments,
   optional `--run-dir` and `--output`, JSON output shape, human summary shape,
   default offline behavior, and exit codes.
3. Define the shared diagnostic fields: code, severity, classification impact,
   missing or invalid field, producer, consumer, owning contract, path or
   command, and redacted remediation hint.
4. Document that the command is a preflight and diagnostic aid only; it does not
   replace evaluator evidence, TS2 pass-through, or final report generation.
5. Extend docs drift checks so the README, operations docs, and skill references
   agree on the command name and offline contract.
6. Record the planning decision and validation gaps in
   `implementation-notes.html`.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
git diff --check -- PLAN.md README.md docs/discovery_operations.md docs/algorithmic-discovery/discovery-subsystem.md implementation-notes.html
```

**Acceptance checks:**

- Docs name the preflight command, its scope, its non-goals, and its exit-code
  semantics consistently.
- The owner map covers README command parsing, discovery config target count,
  prompt/task-packet expected outputs, OpenCode required prompt/workspace
  contracts, TS2 pass-through artifacts, and final report blocked inputs.
- The diagnostic schema can name the exact producer, consumer, owning contract,
  field, and path for a contract failure without exposing hidden seeds,
  hidden stress details, or credentials.
- No runtime validators are relaxed.

## Phase 1 - Discover Contract Check CLI

**Goal:** Implement an offline `inventory-lab discover-contract-check` preflight
that detects contract drift before a long discovery run.

**Status:** complete

**Scope:**

- New CLI command and supporting discovery module for static contract checks.
- Typed diagnostic/report models with human and JSON output.
- Checks for README runnable workflow command presence, approved shell shape,
  baseline discovery config contract, OpenCode/task-packet output parity,
  prompt contract token availability, TS2 gate shape, and final report command
  availability.
- Regression and smoke coverage for passing and failing diagnostic fixtures.
- No NAT/OpenCode execution, candidate generation, evaluator rollout, TS2 run,
  promotion, or final report generation.

**Phase-specific reads:**

- `src/inventory_lab/cli.py`
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/models.py`
- `README.md`
- `configs/discovery/baseline.yaml`
- `tests/smoke/test_cli.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/unit/test_opencode_harness.py`

**Expected write surfaces:**

- `src/inventory_lab/cli.py`
- new module `src/inventory_lab/discovery/contract_check.py`
- model additions in `src/inventory_lab/discovery/models.py`
- `README.md`
- `docs/discovery_operations.md`
- `scripts/check_discovery_docs.py`
- new tests in `tests/regression/test_discovery_contract_check.py`
- `tests/smoke/test_cli.py`
- `tests/regression/test_agent_governance_docs.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Add typed models for a contract-check report and individual diagnostics.
2. Implement the offline checker that loads the discovery config, parses the
   README runnable workflow, checks required discovery commands, validates
   approved shell constructs, and confirms the documented 10-NN workflow
   contract is represented.
3. Add OpenCode/task-packet parity checks for expected output paths, required
   metadata fields, candidate artifact output directory, prompt contract refs,
   and required prompt-token sources.
4. Add static TS2/final-report checks for the configured `ts2_scaled_stress`
   gate, pass-through command availability, final report command availability,
   and required artifact names.
5. Expose `inventory-lab discover-contract-check <discovery.yaml>` with
   optional `--run-dir`, `--output`, and JSON/human output modes.
6. Ensure errors exit nonzero, warnings exit zero by default, and all output is
   redacted.
7. Add passing and failing fixture tests that prove the command catches drift
   without running discovery workloads.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_contract_check.py -q
uv run python -m pytest tests/smoke/test_cli.py -q
uv run python scripts/check_discovery_docs.py
```

**Acceptance checks:**

- A clean repository contract produces a passing preflight report without
  creating discovery run artifacts.
- Fixture drift in README command shape, config target, OpenCode expected
  outputs, prompt token sources, TS2 gate wiring, or final report command
  availability produces a typed diagnostic.
- JSON output includes stable diagnostic codes and owner/producer/consumer
  fields suitable for repair automation.
- The command does not execute NAT, OpenCode, evaluator rollouts, training, TS2
  stress, promotion, or final report generation.

## Phase 2 - Shared Discovery Contract Constants

**Goal:** Centralize shared contract constants so producers and consumers import
one owner instead of duplicating literals.

**Status:** complete

**Scope:**

- Single-owner constants or helper functions for forbidden mutation surfaces,
  OpenCode workspace output paths, required prompt tokens, artifact directory
  names, task-packet expected output fields, and TS2 pass-through gate names.
- Refactors of producers and consumers to use the shared owners.
- Drift tests proving generated prompts, task packets, OpenCode manifests,
  harness validators, TS2 resolver code, and contract preflight compare against
  the same sources.
- No semantic changes to allowed imports, mutation surfaces, prompt content
  requirements, workspace allowlists, gate eligibility, scoring, or final report
  requirements.

**Phase-specific reads:**

- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/contract_check.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/unit/test_opencode_harness.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_selector.py`
- `tests/regression/test_discovery_analysis.py`

**Expected write surfaces:**

- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/contract_check.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/unit/test_opencode_harness.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_selector.py`
- `tests/regression/test_discovery_analysis.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Inventory duplicated contract literals and choose an owning module or helper
   for each surface.
2. Move forbidden simulator-semantic mutation surfaces and prompt governance
   surfaces to a shared owner used by prompt rendering and task-packet boundary
   validation.
3. Move required OpenCode prompt tokens, workspace output filenames, artifact
   output directory helpers, and metadata field expectations behind shared
   helpers used by task packets, prompts, harness validation, and preflight.
4. Move TS2 pass-through gate names and artifact filenames behind shared
   helpers used by runner, selector, analysis, docs checks, and preflight.
5. Update tests to assert producers and consumers agree through the shared
   owner rather than repeated literals.
6. Preserve existing contract hashes or update expected hashes only when the
   rendered contract content intentionally changes.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_task_packets.py -q
uv run python -m pytest tests/unit/test_opencode_harness.py -q
uv run python -m pytest tests/regression/test_discovery_contract_check.py -q
uv run python -m pytest tests/regression/test_discovery_runner.py tests/regression/test_discovery_selector.py tests/regression/test_discovery_analysis.py -q
```

**Acceptance checks:**

- Prompt rendering and task-packet validation share the same forbidden mutation
  surface owner.
- Task-packet expected outputs, OpenCode prompt tokens, harness required
  outputs, and preflight checks share the same owner.
- TS2 pass-through gate and artifact names are shared by runner, selector,
  analysis, and preflight.
- Existing strict validators stay fail-closed and retain the same behavioral
  acceptance criteria.

## Phase 3 - Actionable Blocked Contract Diagnostics

**Goal:** Make blocked environment and artifact-contract classifications list
the exact missing field, producer, consumer, and owning contract in CLI and
artifact output.

**Status:** pending

**Scope:**

- Shared diagnostic helper used by final report analysis, TS2 pass-through
  resolution, 10-NN progress/count checks where appropriate, and contract
  preflight.
- More actionable `blocked_artifact_contract` and `blocked_environment` outputs
  without exposing hidden seed IDs, hidden stress details, credentials, or raw
  generated artifacts.
- CLI output improvements for failed preflight, TS2 pass-through exclusions,
  and final report blocked classifications.
- Regression coverage for redacted diagnostic payloads and exact missing-field
  reporting.
- No changes to evaluator scoring, candidate eligibility, promotion authority,
  final ranking, or simulator semantics.

**Phase-specific reads:**

- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/cli.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_selector.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_opencode_redaction.py`

**Expected write surfaces:**

- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/contract_check.py`
- CLI presentation in `src/inventory_lab/cli.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_selector.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_opencode_redaction.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Add or reuse a redacted diagnostic model that can be embedded in preflight,
   TS2 resolver, runner progress, and final report blocked outputs.
2. Update TS2 pass-through exclusions to include missing or invalid field,
   producer artifact, consumer, owning contract, and remediation hint when the
   exclusion is caused by contract evidence rather than candidate performance.
3. Update final report blocked classifications to carry structured diagnostics
   for missing candidate store, NN progress, TS2 manifest, baseline/trivial
   comparisons, source refs, hashes, promotion status, and redaction audit
   failures.
4. Update CLI output to print concise diagnostic summaries and point to JSON
   artifacts for full details.
5. Add redaction checks so diagnostics cannot reveal hidden promotion seeds,
   hidden stress details, credential values, or raw generated traces.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_analysis.py -q
uv run python -m pytest tests/regression/test_discovery_selector.py -q
uv run python -m pytest tests/regression/test_discovery_runner.py -q
uv run python -m pytest tests/regression/test_discovery_contract_check.py -q
uv run python -m pytest tests/regression/test_discovery_opencode_redaction.py -q
```

**Acceptance checks:**

- `blocked_artifact_contract` outputs name the missing or invalid field,
  producer, consumer, owner, path, and safe remediation hint.
- `blocked_environment` outputs name the missing external contract without
  exposing secrets.
- TS2 typed exclusions distinguish candidate ineligibility from missing
  producer/consumer contract evidence.
- Final report diagnostics remain persisted, redacted, and reproducible from
  artifacts.

## Phase 4 - Workflow Skill And Operator Integration

**Goal:** Wire the contract preflight and improved diagnostics into the README
workflow, repair skill, and operator docs.

**Status:** pending

**Scope:**

- README runnable workflow updates that run `discover-contract-check` before
  long discovery commands.
- Repair skill handling for preflight diagnostics, including when to stop as a
  blocked artifact contract and when to delegate a concrete code defect.
- Operator docs for interpreting preflight results, blocked diagnostics, and
  required follow-up.
- Docs guardrails so command names, output locations, and classification
  wording stay aligned.
- No weakening of the current repair skill clean-restart, dirty-worktree,
  command-envelope, or secret-hygiene rules.

**Phase-specific reads:**

- `README.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.claude/commands/run-discovery-workflow-and-repair-errors.md`
- `.claude/commands/run-discovery-workflow-and-resolve-errors.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `scripts/check_discovery_docs.py`
- `src/inventory_lab/cli.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/smoke/test_cli.py`

**Expected write surfaces:**

- `README.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md` only if parent-mode blocked
  diagnostic handling requires a new boundary
- `.claude/commands/run-discovery-workflow-and-repair-errors.md`
- `.claude/commands/run-discovery-workflow-and-resolve-errors.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/smoke/test_cli.py`
- `tests/regression/test_discovery_contract_check.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Add `discover-contract-check` as an early README workflow step before
   commands that create or evaluate candidates.
2. Update the repair skill so preflight diagnostics are captured in the durable
   journal and classified as repairable code defects or blocked artifact
   contracts according to their diagnostic code.
3. Ensure the repair skill does not treat a preflight failure as a successful
   workflow completion and does not run long discovery commands after a hard
   preflight error.
4. Update operator docs with examples of passing, warning, and hard-error
   preflight outcomes.
5. Extend docs checks to keep README, skill, CLI help, and operations docs in
   sync.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
uv run python -m pytest tests/smoke/test_cli.py -q
uv run python -m pytest tests/regression/test_discovery_contract_check.py -q
```

**Acceptance checks:**

- README runnable workflow includes preflight before long discovery work.
- The repair skill records preflight report path, diagnostic count, hard-error
  status, and next action in its journal contract.
- Hard preflight errors stop before candidate generation or evaluator work.
- Docs and skill wording agree that diagnostics explain contract blockers but
  do not replace final report evidence.

## Phase 5 - End-To-End Contract Validation

**Goal:** Validate the new preflight, shared constants, diagnostics, and docs
integration at the highest practical non-live tier.

**Status:** pending

**Scope:**

- Full targeted validation of contract preflight, shared constants, TS2/final
  report diagnostics, redaction checks, CLI smoke, docs drift, and formatting.
- Optional live NAT/OpenCode smoke only if the phase discovers that live
  behavior was affected and credentials/runtime access are available.
- Phase bookkeeping and implementation notes closeout.
- No long 10-NN discovery run unless a human explicitly approves that runtime
  scope.

**Phase-specific reads:**

- `configs/runtime/compute.yaml`
- `README.md`
- `docs/discovery_operations.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/opencode_contract.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/runner.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/unit/test_opencode_harness.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_selector.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_opencode_redaction.py`
- `tests/smoke/test_cli.py`

**Expected write surfaces:**

- `README.md`
- `docs/discovery_operations.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/unit/test_opencode_harness.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_selector.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_opencode_redaction.py`
- `tests/smoke/test_cli.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Run the contract preflight against `configs/discovery/baseline.yaml` and
   confirm it produces a passing report without run artifacts.
2. Run targeted regression tests for contract preflight, task packets, OpenCode
   harness, TS2 resolver, final report diagnostics, runner progress, redaction,
   and CLI smoke.
3. Run docs drift checks and ruff for touched Python test/source files.
4. If compute config and touched behavior require GPU or live OpenCode evidence,
   run the relevant smoke or mark the exact external contract as blocked.
5. Update implementation notes with validation evidence and any gaps.
6. Ensure `PLAN.md` contains only the active roadmap and no old completed phase
   bodies.

**Validation commands:**

```bash
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_task_packets.py tests/unit/test_opencode_harness.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_selector.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_opencode_redaction.py tests/smoke/test_cli.py -q
uv run python -m ruff check src/ tests/ scripts/
git diff --check -- PLAN.md README.md docs/discovery_operations.md docs/algorithmic-discovery/discovery-subsystem.md .cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md implementation-notes.html
```

Optional live validation only if a touched behavior requires it and credentials,
GPU access, OpenCode, and runtime budget are available:

```bash
uv run python scripts/smoke_llm.py --env-file .env
INVENTORY_LAB_RUN_LIVE_OPENCODE_HELLO_WORLD=1 uv run python -m pytest tests/regression/test_discovery_live_opencode_smoke.py::test_live_opencode_hello_world_smoke_writes_program_at_workspace_root -q
```

**Acceptance checks:**

- Contract preflight passes on the intended baseline workflow and fails on
  seeded drift fixtures with actionable diagnostics.
- Shared contract constants are exercised by producer and consumer tests.
- Blocked final report and TS2 exclusion diagnostics name fields, producers,
  consumers, owners, paths, and redacted remediation hints.
- README, repair skill, operations docs, CLI help, and docs guardrails agree.
- Required validation passes or the phase is blocked by a named external
  contract.
