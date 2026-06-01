# Plan

## Current Phase

**Current Phase:** Phase 6 - Repair Workflow Skills And Runbook

**Status:** pending

**Next Phase:** None

**Approval Gate:** Waiting for explicit Phase 6 approval or parent
`/implement-whole-plan` coordinator assignment. Do not start Phase 6 from Phase
5 closeout.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `.cursor/skills/start-phase/SKILL.md`
- `.cursor/skills/finish-phase/SKILL.md`
- `loop-review.md`
- `contract-review.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/discovery_operations.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `docs/config_schema.md`
- `docs/training_rules.md`

## Phase 0 - Contract Repair Routing Schema

**Goal:** Add machine-readable repair routing to discovery contract diagnostics
without weakening final-report classification, simulator, seed, redaction, GPU,
or candidate-isolation gates.

**Status:** complete

**Scope:**

- Add diagnostic-level repair action fields for `continue`, `delegate_repair`,
  `clean_regenerate`, `blocked_environment`, and `manual_review`.
- Add report-level next-action aggregation for `discover-contract-check`.
- Keep `classification_impact` as final-report semantics, not repair routing.
- Update contract-check docs and tests so source/config drift, stale generated
  artifacts, and true environment blockers route differently.

**Phase-specific reads:**

- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/config/discovery.py`
- `configs/discovery/seeds/`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/discovery_operations.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/run-single-loop/SKILL.md`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/contract_check.py`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/discovery_operations.md`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_agent_governance_docs.py`

**Implementation order:**

1. Extend the shared contract diagnostic models with a redacted repair action
   field and report-level next action.
2. Update `contract_check.py` diagnostic builders and summary aggregation to
   assign precise actions without broadening any blocked classification.
3. Add regressions for delegate-repair source/config drift, clean-regenerate
   stale run-dir artifacts, and blocked environment diagnostics.
4. Update docs to define the new fields and clarify that repair action is
   separate from final-report classification.
5. Add implementation notes for the changed diagnostic contract.

**Validation commands:**

```bash
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m pytest tests/regression/test_discovery_contract_check.py tests/regression/test_agent_governance_docs.py -q
uv run python -m ruff check src/inventory_lab/discovery/models.py src/inventory_lab/discovery/contract_check.py tests/regression/test_discovery_contract_check.py tests/regression/test_agent_governance_docs.py
```

**Acceptance checks:**

- Contract-check JSON includes diagnostic repair actions and a report-level
  next action.
- Existing final-report classifications remain unchanged for the same blockers.
- Stale generated artifacts route to clean regeneration instead of generic
  source repair.
- Environment blockers remain fail-closed and do not route to source repair.

## Phase 1 - Structured Mutation Surface Contract

**Goal:** Replace late free-text mutation-surface rejection with a shared,
structured candidate-local mutation contract that still rejects simulator
semantic changes fail-closed.

**Status:** complete

**Scope:**

- Introduce structured mutation surface entries with owner, surface key,
  description, and explicit `mdp_semantic_change: false` semantics.
- Canonicalize candidate-local owner keys in one shared contract.
- Validate Deep Agents idea proposals before persistence, not only during
  combination or task-packet creation.
- Preserve hard rejection for graph/demand/transition/reward/cost/KPI
  semantic mutation requests.

**Phase-specific reads:**

- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/deep_agents_tools.py`
- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/selector.py`
- `tests/regression/test_discovery_deep_agents_config.py`
- `tests/regression/test_discovery_ideas_selector.py`
- `tests/regression/test_discovery_task_packets.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/deep_agents_tools.py`
- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/selector.py`
- `tests/regression/test_discovery_deep_agents_config.py`
- `tests/regression/test_discovery_ideas_selector.py`
- `tests/regression/test_discovery_task_packets.py`

**Implementation order:**

1. Add the structured mutation-surface model and canonical owner/key helpers.
2. Teach existing idea, selector, combination, and task-packet code to consume
   the structured contract while preserving compatibility only where an explicit
   producer migration is needed.
3. Validate Deep Agents idea records through the shared checker before writing
   idea artifacts.
4. Add allowed-case regressions for candidate-local demand EMA and
   graph-aware policy descriptors.
5. Add nearby forbidden-case regressions for demand-process, graph topology,
   simulator transition, reward, cost, KPI, and evaluator-scoring requests.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_ideas_selector.py tests/regression/test_discovery_task_packets.py -q
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m ruff check src/inventory_lab/discovery/constants.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/ideas.py src/inventory_lab/discovery/task_packets.py src/inventory_lab/discovery/selector.py tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_ideas_selector.py tests/regression/test_discovery_task_packets.py
```

**Acceptance checks:**

- Candidate-local policy/config descriptors validate before downstream
  artifacts are produced.
- Forbidden simulator-semantic mutation requests still fail before persistence.
- Combination planning and task-packet generation use the same surface owner
  table as Deep Agents idea materialization.
- No simulator graph, demand, transition, reward, cost, KPI, rollout, seed, or
  evaluator semantics change.

## Phase 2 - Workflow Budget And Success Contract

**Goal:** Make `discover-workflow-once` distinguish total evaluated-candidate
budget from the 10-NN artifact target and report success from artifacts rather
than exit code alone.

**Status:** complete

**Scope:**

- Align `discover-workflow-once --max-candidates` help/default behavior with
  `automation.candidate_budget` semantics.
- Keep `workflow.target_nn_candidates` as the completed-NN target.
- Make blocked final-report classifications return non-zero from
  `discover-workflow-once`.
- Require artifact-backed target-count evidence before the loop declares
  research workflow success.

**Phase-specific reads:**

- `src/inventory_lab/cli.py`
- `src/inventory_lab/discovery/workflow.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/run.py`
- `configs/discovery/baseline.yaml`
- `tests/smoke/test_cli.py`
- `tests/regression/test_discovery_workflow.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_analysis.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/discovery/workflow.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/run.py`
- `docs/discovery_operations.md`
- `README.md`
- `tests/smoke/test_cli.py`
- `tests/regression/test_discovery_workflow.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_analysis.py`

**Implementation order:**

1. Rename or clarify the workflow candidate-budget option so it no longer
   describes the 10-NN target.
2. Default workflow candidate budget to config-driven `automation.candidate_budget`
   unless explicitly overridden.
3. Add a workflow result target-count summary sourced from persisted
   `NNStudyProgress`.
4. Make blocked final-report classifications and unsatisfied 10-NN targets
   produce non-zero CLI exit behavior for `discover-workflow-once`.
5. Update docs and tests to describe the artifact-backed success contract.

**Validation commands:**

```bash
uv run python -m pytest tests/smoke/test_cli.py tests/regression/test_discovery_workflow.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py -q
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m ruff check src/inventory_lab/cli.py src/inventory_lab/run.py src/inventory_lab/discovery/workflow.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/analysis.py tests/smoke/test_cli.py tests/regression/test_discovery_workflow.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_analysis.py
```

**Acceptance checks:**

- `--max-candidates` or its replacement is documented as total evaluated
  candidate budget, not completed NN target.
- A run with non-counting candidates does not succeed before
  `target_nn_candidates_satisfied` is true.
- `blocked_environment` and `blocked_artifact_contract` final reports produce
  non-zero workflow CLI exits.
- Completed no-winner/no-passer outcomes remain valid only when artifact
  evidence is internally complete.

## Phase 3 - Agentic Candidate Production Loop

**Goal:** Make one workflow attempt capable of producing enough real
agent/trainable candidate artifacts to satisfy the 10-NN target, without using
smoke templates as NN discovery substitutes.

**Status:** complete

**Scope:**

- Iterate plan, implement, trainable-checkpoint, and runner slices until
  artifact-backed NN progress is satisfied or a typed budget/environment blocker
  is reached.
- Clarify `discover-plan-candidates candidate_budget` as task-packet
  materialization count or rename it.
- Keep the runner's refusal to synthesize non-smoke neural candidates strict.
- Preserve Deep Agents candidate-harness isolation and evaluator-owned scoring.

**Phase-specific reads:**

- `src/inventory_lab/discovery/workflow.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/trainable_checkpoint.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/deep_agents_runner.py`
- `src/inventory_lab/discovery/deep_agents_tools.py`
- `src/inventory_lab/discovery/task_packets.py`
- `tests/regression/test_discovery_workflow.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_deep_agents_config.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/discovery/workflow.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/trainable_checkpoint.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/deep_agents_runner.py`
- `src/inventory_lab/discovery/deep_agents_tools.py`
- `src/inventory_lab/discovery/task_packets.py`
- `docs/discovery_operations.md`
- `tests/regression/test_discovery_workflow.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_deep_agents_config.py`

**Implementation order:**

1. Define a workflow-internal iteration contract around persisted
   `NNStudyProgress`.
2. Materialize multiple candidate task packets and implementation handoffs
   through repo-owned Deep Agents tools and candidate harness boundaries.
3. Re-enter runner/training slices only through existing evaluator and
   trainable-checkpoint APIs.
4. Stop on typed budget, environment, or artifact blockers with repair routing
   from Phase 0.
5. Add deterministic fixture-backed regressions proving that multiple NN
   candidate artifacts can be produced and counted without using smoke-only
   renderer fallback.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_workflow.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_deep_agents_config.py -q
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m ruff check src/inventory_lab/discovery/workflow.py src/inventory_lab/discovery/planning.py src/inventory_lab/discovery/implementation.py src/inventory_lab/discovery/trainable_checkpoint.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/deep_agents_runner.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/task_packets.py tests/regression/test_discovery_workflow.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_deep_agents_config.py
```

**Acceptance checks:**

- A fixture-backed workflow can iterate candidate production beyond one task
  packet.
- Completed NN target progress is counted only from accepted agent/trainable
  candidate artifacts with valid TS1 evidence.
- Smoke-only candidates and built-ins remain non-counting for the 10-NN target.
- No candidate code, agent, wrapper, or runner path defines simulator
  transition, reward, cost, KPI, graph/config, demand, lead-time, or seed
  semantics.

## Phase 4 - Run-Dir Preflight And No-Resume Isolation

**Goal:** Make clean workflow attempts actually clean generated discovery
artifacts and prevent stale run-dir or promotion evidence from being consumed
silently.

**Status:** complete

**Scope:**

- Pass existing run directories into contract preflight when artifact
  inspection is relevant.
- Clean the configured output directory before attempt 1 when running
  `--no-resume`.
- Preserve the preflight JSON in a parent-safe journal path before cleanup.
- Apply clean-run semantics or a fresh sub-run to held-out promotion evidence
  when the parent workflow uses `resume=False`.

**Phase-specific reads:**

- `src/inventory_lab/discovery/workflow.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/analysis.py`
- `.cursor/skills/run-single-loop/SKILL.md`
- `docs/discovery_operations.md`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_workflow.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_runner.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/discovery/workflow.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/analysis.py`
- `.cursor/skills/run-single-loop/SKILL.md`
- `docs/discovery_operations.md`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_workflow.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_runner.py`

**Implementation order:**

1. Add workflow preflight support for optional `run_dir` artifact inspection.
2. Add safe `--no-resume` cleanup behavior scoped to generated discovery
   artifacts and preserving preflight evidence.
3. Route stale run-dir artifacts through the Phase 0 clean-regenerate action.
4. Fix held-out promotion runner resume semantics for clean workflow attempts.
5. Add regressions for first-attempt cleanup, run-dir preflight diagnostics,
   and stale promotion-split score isolation.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_workflow.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_runner.py -q
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m ruff check src/inventory_lab/discovery/workflow.py src/inventory_lab/discovery/contract_check.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/analysis.py tests/regression/test_discovery_workflow.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_runner.py
```

**Acceptance checks:**

- `--no-resume` does not consume stale prompt, context, task-packet, trace, or
  promotion-split score artifacts from a previous attempt.
- Existing generated-artifact drift is detected before candidate generation or
  evaluator work when a run directory exists.
- Cleanup remains confined to generated discovery artifacts.
- Hidden promotion seed IDs and hidden stress details remain redacted.

## Phase 5 - Contract Preflight Precision

**Goal:** Reduce false agent-loop contract blockers by replacing brittle
source-text and raw-artifact scans with visibility-aware, API-backed contract
checks where possible.

**Status:** complete

**Scope:**

- Replace raw source-text command sentinels with Typer/API-level command checks.
- Replace internal token-string checks with imports or small public-contract
  probes for TS2 and final-report artifact paths.
- Split planning-artifact marker diagnostics by visibility surface.
- Keep hidden seed/stress and credential leaks hard fail-closed on every
  surface.

**Phase-specific reads:**

- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/context_pack.py`
- `src/inventory_lab/discovery/prompts.py`
- `tests/regression/test_discovery_contract_check.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/context_pack.py`
- `src/inventory_lab/discovery/prompts.py`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/discovery_operations.md`
- `tests/regression/test_discovery_contract_check.py`

**Implementation order:**

1. Add API-level contract probes for CLI command availability and shared
   artifact path constants.
2. Replace source-text sentinels that are covered by those probes.
3. Classify pure source-shape drift with repair-action metadata instead of
   generic hard artifact blockers.
4. Split planning-artifact scans into candidate-visible prompt, agent-visible
   context, maintainer-only metadata, and task-packet surfaces.
5. Add regressions that harmless source formatting does not block, while actual
   missing commands, hidden seed/stress leaks, credentials, and forbidden
   candidate-visible paths still fail.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_contract_check.py -q
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m ruff check src/inventory_lab/discovery/contract_check.py src/inventory_lab/cli.py src/inventory_lab/discovery/constants.py src/inventory_lab/discovery/analysis.py src/inventory_lab/discovery/runner.py src/inventory_lab/discovery/task_packets.py src/inventory_lab/discovery/context_pack.py src/inventory_lab/discovery/prompts.py tests/regression/test_discovery_contract_check.py
```

**Acceptance checks:**

- Public command and artifact contracts are verified through executable APIs or
  shared constants, not fragile text-shape assumptions.
- Candidate-visible prompt leaks remain hard errors.
- Maintainer-only metadata drift receives precise repair routing.
- Hidden seed/stress details and credentials are never downgraded from
  fail-closed diagnostics.

## Phase 6 - Repair Workflow Skills And Runbook

**Goal:** Align unattended repair-loop skills and operator docs with the
artifact-backed workflow contract implemented in earlier phases.

**Status:** pending

**Scope:**

- Let repair workers run targeted reproductions and regressions while the parent
  owns the full clean workflow rerun.
- Require a durable repair report before long validation starts.
- Reword parent review gates to reject broad validator weakening while allowing
  narrow, tested validator precision fixes.
- Make `run-single-loop` parse artifact classification and NN target evidence
  before declaring success.

**Phase-specific reads:**

- `.cursor/skills/run-single-loop/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `README.md`
- `tests/regression/test_agent_governance_docs.py`
- `scripts/check_discovery_docs.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `.cursor/skills/run-single-loop/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `README.md`
- `tests/regression/test_agent_governance_docs.py`
- `scripts/check_discovery_docs.py`

**Implementation order:**

1. Update `terminal-error-fix` Parent Workflow Mode to use Phase 0 repair
   actions and targeted validation rules.
2. Update `run-single-loop` to require final-report classification and
   artifact-backed NN target evidence, not just CLI exit code.
3. Add durable repair-report and heartbeat/deadline guidance.
4. Reword validator-review guidance to allow narrow precision fixes with
   nearby forbidden-case regressions.
5. Update operator docs and governance doc tests for the new repair workflow.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
uv run python -m ruff check scripts/check_discovery_docs.py tests/regression/test_agent_governance_docs.py
```

**Acceptance checks:**

- Repair workers are no longer instructed to run the full parent workflow as
  their only validation path.
- The parent loop declares success only from non-blocked final-report
  classification plus satisfied NN target evidence.
- Validator precision fixes are allowed only when they preserve simulator,
  seed, redaction, GPU, and candidate-isolation boundaries and add forbidden
  nearby-case regressions.
- Runbook and skill docs agree with the machine-readable contract-check fields.
