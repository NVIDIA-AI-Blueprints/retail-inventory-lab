# Plan

## Current Phase

**Current Phase:** Phase 4 - Workflow Skill Integration And Resume Safety

**Status:** pending

**Next Phase:** Phase 5 - End-To-End Validation And Operator Runbook

**Approval Gate:** Waiting for parent `implement-whole-plan` coordinator or
human approval before Phase 4 implementation; Phase 3 checkpoint is ready.

This roadmap replaces the completed Discovery Loop Console roadmap. Completed
UI launch work has been removed. The active plan focuses on making
`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md` and the
README discovery workflow execute a bounded neural-network discovery study:
train 10 NN candidates on TS1, train/evaluate TS1 passers on TS2, and write a
full artifact-backed findings report.

## Problem Statement

The current README discovery workflow and repair skill are clear as a command
execution and repair harness, but they are not yet clear enough as an
experiment contract for the intended NN discovery run.

The revised goal is not to explore 100 NN candidates. The target is 10 fully
trained neural-network candidates on TS1. Candidates that pass on to TS2 must be
trained/evaluated on TS2. The final skill outcome is a complete findings report
from persisted artifacts, including whether any candidate beat the configured
`(s,S)` baseline. Beating `(s,S)` remains the research objective and a required
reported metric, not the skill's binary success condition.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `PLAN.md`
- `README.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/ts1-neural-candidate-implementer/SKILL.md`
- `.cursor/skills/candidate-mechanism-reviewer/SKILL.md`
- `.cursor/skills/discovery-evidence-curator/SKILL.md`
- `.cursor/skills/gate-runtime-calibrator/SKILL.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/agent_roles_and_routing.md`
- `docs/config_schema.md`
- `docs/training_rules.md`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/trainable_checkpoint.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/promotion.py`
- `configs/discovery/baseline.yaml`
- `configs/discovery/seeds/`
- `configs/discovery/nat/*.yaml`
- `configs/experiments/ts1_experiment.yaml`
- `configs/experiments/ts2_smoke_experiment.yaml`
- `configs/experiments/ts2_experiment.yaml`
- `configs/experiments/ts2_multigpu_fast_experiment.yaml`
- `configs/experiments/ts2_multigpu_scaleout_experiment.yaml`
- `configs/networks/test_structure_2/`
- `configs/simulator/gpu_batched_ts2.yaml`
- `configs/simulator/gpu_batched_ts2_multigpu.yaml`

## Non-Goals

- Do not change simulator transition, demand, lead-time, supplier,
  lost-sales/backorder, rationing, inventory nonnegativity, cost, reward, KPI,
  graph, rollout, or seed semantics.
- Do not make `(s,S)` outperformance a required skill success condition.
- Do not lower production TS1/TS2/promotion evidence requirements to make the
  workflow fast.
- Do not count built-in policies, smoke templates, action-scale probes, failed
  OpenCode runs, or untrained placeholders as part of the 10 NN candidate target.
- Do not treat no winner, no TS1 passer, or no promotion-ready candidate as a
  code defect when artifacts show the workflow completed honestly.
- Do not expose hidden promotion seed IDs, hidden stress details, credentials,
  or raw promotion traces in prompts, reports, logs, journals, or UI surfaces.
- Do not add fallback candidate generators, mocked NAT/OpenCode execution,
  fake subprocesses, generated-artifact rewrites, relaxed validators, or
  one-off artifact translation paths.
- Do not commit generated discovery run artifacts unless a human explicitly
  approves that scope.

## Plan-Wide Contracts

- The simulator and evaluator remain the authority for rollouts, costs,
  rewards, KPIs, baseline comparisons, gate results, and seed splits.
- The 10-candidate target means 10 neural-network candidates with persisted
  candidate lineage, candidate-local code or checkpoint workflow, training
  metadata, TS1 training evidence, evaluator scores, and baseline/trivial
  comparisons.
- Neural candidates are candidates whose `policy_search_representation` is one
  of `centralized_mlp`, `decentralized_mlp`, or `gnn_policy` and whose
  implementation mechanism is an actual NN path such as `opencode_candidate`,
  `trainable_module`, or `trained_checkpoint`.
- TS1 workflow completion is independent of `(s,S)` outperformance. Every
  candidate still reports configured-baseline and trivial-policy comparisons.
- TS2 work applies to every TS1-passing NN candidate unless a documented,
  artifact-backed eligibility rule excludes it.
- A no-winner run is a valid completed workflow outcome when the report contains
  complete artifact-backed evidence.
- Candidate-selection failures caused by no eligible candidate are not delegated
  to `terminal-error-fix` unless the artifacts show a producer/consumer defect.
- Final reporting is a first-class workflow output, not a chat summary.
- External readiness for GPU, NAT, `inf_key`, OpenCode, and expected runtime
  budget must be checked before long-running work.
- All generated reports must cite artifact paths and hashes where available and
  pass hidden-seed/credential redaction checks.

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

## Phase 0 - Workflow Contract And Success Semantics

**Goal:** Make the README and repair skill define the intended 10-NN workflow,
success semantics, no-winner semantics, TS2 pass-through rule, and final report
contract before implementation changes.

**Status:** complete

**Scope:**

- Documentation and skill-contract wording for the revised 10-NN discovery
  workflow.
- Operator-facing success, no-winner, TS2 pass-through, and final report
  semantics.
- Documentation drift checks for README, skill, and operations surfaces.
- No runtime workflow, simulator, evaluator, seed, graph, or training behavior
  changes.

**Phase-specific reads:**

- `README.md`, especially the Discovery Workflow and runnable workflow
  sections.
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.claude/commands/run-discovery-workflow-and-repair-errors.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/smoke/test_cli.py`

**Expected write surfaces:**

- `README.md`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.claude/commands/run-discovery-workflow-and-repair-errors.md` only if its
  wrapper text becomes stale
- `.claude/commands/run-discovery-workflow-and-resolve-errors.md` if operator
  docs keep the `run-discovery-workflow-and-resolve-errors` invocation name
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/researcher_ui_contract.md` only if console operator semantics change
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/smoke/test_cli.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Update README workflow prose to state the revised goal: 10 NN candidates on
   TS1, TS2 for TS1 passers, final findings report, and `(s,S)` outperformance
   as a reported metric rather than binary skill success.
2. Replace 100-candidate and single-finalist README language with the explicit
   10-NN study contract, while stating which details remain pending until
   Phases 1-3 add the required artifact resolvers.
3. Document whether `run-discovery-workflow-and-resolve-errors` is an alias for
   the existing repair skill or add a compatibility wrapper before operators
   can invoke that name.
4. Update the repair skill success and stop conditions so command-green alone
   is not sufficient; final report generation is required.
5. Add a no-winner/no-TS1-passer/no-TS2-passer completion class that does not
   launch `terminal-error-fix` when artifact evidence is valid.
6. Document TS2 pass-through semantics: every TS1-passing NN candidate is
   evaluated or explicitly excluded with an artifact-backed reason.
7. Align or explicitly scope the README Discovery Loop Console tier table so it
   does not reintroduce old 100-candidate or single-finalist semantics.
8. Add or update docs guardrails that catch drift between README, skill, and
   secondary operator surfaces.
9. Record decisions and validation gaps in `implementation-notes.html`.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/smoke/test_cli.py -q
```

**Acceptance checks:**

- README, skill, and operations docs agree on 10 NN candidates, TS1 full
  training, TS2 pass-through, no-winner outcomes, and final report output.
- The plan no longer depends on missing readiness files, and any
  resolve-vs-repair skill naming decision is documented or wrapped.
- The skill no longer defines success as merely "all commands exited zero."
- `(s,S)` outperformance is required in the report but not required for skill
  success.
- Secondary README operator surfaces do not contradict the runnable workflow.
- Documentation checks pass.

## Phase 1 - Ten-Candidate TS1 Workflow Wiring

**Goal:** Implement an artifact-backed workflow path that produces, trains, and
evaluates exactly 10 NN candidates on TS1 without counting smoke or built-in
policies toward the target.

**Status:** complete

**Scope:**

- Config, runner, candidate, and artifact contracts needed to produce exactly
  10 completed TS1-trained neural-network candidates.
- Persisted candidate metadata that distinguishes completed NN candidates from
  smoke probes, built-ins, failed preparation attempts, and placeholders.
- Regression and smoke coverage for candidate counting, representation
  propagation, TS1 score artifacts, and typed failure metadata.
- No TS2 pass-through implementation, final study report, promotion policy
  changes, or simulator semantics changes.

**Phase-specific reads:**

- `configs/discovery/baseline.yaml`
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/trainable_checkpoint.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/candidates.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/cli.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_trainable.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_evaluator.py`

**Expected write surfaces:**

- `configs/discovery/baseline.yaml`
- discovery config models in `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/trainable_checkpoint.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/candidates.py`
- `src/inventory_lab/discovery/models.py`
- CLI wiring in `src/inventory_lab/cli.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_trainable.py`
- `tests/regression/test_discovery_implement_candidate.py`
- `tests/regression/test_discovery_evaluator.py`
- smoke tests under `tests/smoke/`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Define a typed `target_nn_candidates: 10` contract in config or workflow
   metadata.
2. Define what counts as a completed NN candidate: representation,
   implementation mechanism, training artifacts, checkpoint hash when
   applicable, TS1 score, candidate record, and baseline/trivial comparisons.
3. Add workflow logic that creates or consumes NN candidate handoffs until 10
   TS1-trained NN candidates have terminal TS1 outcomes.
4. Ensure the count is based on completed neural candidate artifacts, not
   `discover-run --max-candidates`, stdout, task-packet count, or chat state.
5. Ensure smoke probes, built-ins, failed manifest preparations, failed
   OpenCode attempts, and untrained placeholders do not satisfy the count.
6. Preserve representation metadata from idea/task packet through candidate
   metadata, training, score, candidate store, and analysis artifacts.
7. Ensure candidate failures are retained with typed failure categories and
   still contribute to the report as attempted candidates only when training
   was actually attempted.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_runner.py -q
uv run python -m pytest tests/regression/test_discovery_trainable.py -q
uv run python -m pytest tests/regression/test_discovery_implement_candidate.py -q
uv run python -m pytest tests/regression/test_discovery_evaluator.py -q
```

**Acceptance checks:**

- A fixture workflow can distinguish 10 completed NN candidates from smoke and
  built-in candidates.
- Candidate count is driven by persisted artifacts, not chat state or stdout.
- TS1 score artifacts include configured-baseline and trivial-policy
  comparisons for every completed NN candidate.
- Failed candidates retain enough typed metadata for the final report.

## Phase 2 - TS2 Pass-Through Evaluation

**Goal:** Replace the single-finalist TS2 step with a typed pass-through stage
that evaluates every TS1-passing NN candidate on TS2 or records an explicit
artifact-backed exclusion.

**Status:** complete

**Scope:**

- Artifact-backed TS1-passer resolution for neural candidates.
- TS2 evaluation or typed exclusion for every TS1-passing NN candidate using
  the configured `ts2_scaled_stress` target.
- Persistence of per-candidate TS2 status, score paths, gate artifacts, and
  exclusion reasons.
- README or workflow-command updates required for candidate-set TS2 execution.
- No promotion-package redesign beyond preserving any one-candidate downstream
  review requirement.

**Phase-specific reads:**

- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/experiment_tree.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/cli.py`
- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `configs/experiments/ts1_experiment.yaml`
- `configs/experiments/ts2_smoke_experiment.yaml`
- `configs/experiments/ts2_experiment.yaml`
- `configs/networks/test_structure_2/`
- `configs/simulator/gpu_batched_ts2.yaml`
- `tests/regression/test_discovery_selector.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_evaluator.py`

**Expected write surfaces:**

- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/experiment_tree.py`
- `src/inventory_lab/discovery/models.py`
- CLI commands in `src/inventory_lab/cli.py`
- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `tests/regression/test_discovery_selector.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_experiment_tree.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Add a typed resolver that enumerates TS1-passing NN candidates from
   `candidate_store.json`, score artifacts, and candidate records.
2. Add TS2 execution logic for each resolver-selected candidate using the
   configured `ts2_scaled_stress` target and gate semantics.
3. Persist per-candidate TS2 status, score paths, gate artifacts, and exclusion
   reasons.
4. Ensure hidden stress details and promotion seeds remain outside
   candidate-visible context and report unsafe surfaces.
5. Update README runnable workflow or skill adaptation so TS2 operates over the
   candidate set rather than one stdout-selected finalist.
6. Retain singular finalist selection only for promotion-package drafting if
   downstream promotion review still requires one candidate at a time.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_selector.py -q
uv run python -m pytest tests/regression/test_discovery_runner.py -q
uv run python -m pytest tests/regression/test_discovery_evaluator.py -q
uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py -q
```

**Acceptance checks:**

- Every TS1-passing NN candidate has a TS2 result or typed exclusion reason.
- Single-finalist stdout selection is not the only TS2 path.
- TS2 artifacts cite the correct target and gate.
- Hidden seed and hidden stress redaction checks remain enforced.

## Phase 3 - Final Findings Report

**Goal:** Add a durable report artifact that summarizes the completed 10-NN
study and classifies the result without requiring baseline outperformance.

**Status:** complete

**Scope:**

- Durable final report schema and generation from persisted discovery
  artifacts.
- Result classifications for winner, no-winner, no-passer, and blocked
  outcomes.
- Reported `(s,S)` and trivial-policy comparisons, KPI movement, hardware and
  runtime evidence, artifact citations, hashes where available, and redaction
  audit results.
- Promotion package status reporting without making baseline outperformance a
  report-generation precondition.
- No changes to candidate generation, TS1 counting, TS2 execution semantics, or
  simulator/evaluator truth.

**Phase-specific reads:**

- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/solution_db.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/cli.py`
- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_promotion.py`
- `tests/regression/test_discovery_artifacts.py`

**Expected write surfaces:**

- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/solution_db.py`
- report models in `src/inventory_lab/discovery/models.py`
- CLI command or workflow output in `src/inventory_lab/cli.py`
- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_promotion.py`
- `tests/regression/test_discovery_artifacts.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Define a report schema for the full study: candidate lineage,
   representation, training status, TS1 metrics, TS2 metrics,
   baseline/trivial-policy comparisons, KPI movement, failure/blocker
   categories, hardware/runtime evidence, artifact paths, and redaction audit.
2. Generate the report from persisted artifacts only and expose it through an
   executable CLI or workflow command that the README block can run.
3. Add result classifications: `winner_found`, `completed_no_winner`,
   `completed_no_ts1_passers`, `completed_no_ts2_passers`,
   `blocked_environment`, and `blocked_artifact_contract`.
4. Include `(s,S)` comparison and whether each candidate beat `(s,S)` as a
   reported field, not a report-generation precondition.
5. Ensure promotion package status is reported as ready, blocked, not
   applicable, or not attempted with reason.
6. Add redaction checks for hidden seeds, credentials, and hidden stress paths.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_analysis.py -q
uv run python -m pytest tests/regression/test_discovery_promotion.py -q
uv run python -m pytest tests/regression/test_discovery_artifacts.py -q
```

**Acceptance checks:**

- The report can be regenerated without chat history.
- No-winner and blocked outcomes produce valid reports.
- Every reported claim cites artifact paths and hashes where available.
- Hidden seed and credential leak tests pass.

## Phase 4 - Workflow Skill Integration And Resume Safety

**Goal:** Make the repair skill execute the revised workflow safely across
long-running runs, restarts, and no-winner outcomes.

**Status:** pending

**Scope:**

- Parent repair skill integration for the revised 10-NN workflow, including
  resume-safe parsing, journal events, success classification, and final report
  dependency.
- Classification of valid negative research outcomes as completed report
  outcomes rather than terminal errors.
- Repair delegation boundaries for real command, schema, contract, artifact, or
  environment defects.
- Preservation of dirty-worktree protection, run-directory wipe boundaries, log
  handling, and secret hygiene.
- No new simulator, evaluator, seed, graph, or hidden-promotion semantics.

**Phase-specific reads:**

- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `scripts/check_discovery_docs.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/analysis.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_analysis.py`

**Expected write surfaces:**

- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md` only if its parent-mode contract
  needs a new non-repair classification
- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `scripts/check_discovery_docs.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_analysis.py`
- `PLAN.md` phase bookkeeping
- `implementation-notes.html`

**Implementation order:**

1. Add or update parsing/adaptation rules for any loop or resolver command
   introduced by Phases 1-3.
2. Teach the parent skill to classify valid no-winner outcomes as completed
   report outcomes rather than repair failures.
3. Add workflow journal events for NN candidate count, TS1 completion, TS2
   pass-through completion, final report path, and result classification.
4. Make success depend on the final report artifact and classification, not
   only successful command exits.
5. Keep repair delegation limited to true command, schema, contract, artifact,
   or environment defects.
6. Preserve dirty-worktree protection, run-dir wipe boundaries, log handling,
   and secret hygiene.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_discovery_runner.py -q
uv run python -m pytest tests/regression/test_discovery_analysis.py -q
```

**Acceptance checks:**

- The skill's success report includes candidate count, TS1 status, TS2 status,
  final report path, result classification, and git provenance.
- Valid negative results do not trigger `terminal-error-fix`.
- Repair paths still restart from a clean run directory after accepted fixes.

## Phase 5 - End-To-End Validation And Operator Runbook

**Goal:** Validate the revised workflow at the highest practical evidence tier
and document exact operator expectations for live 10-NN runs.

**Status:** pending

**Scope:**

- Highest practical non-live validation of the revised workflow contracts,
  deterministic fixture coverage, and TS1/TS2 structural checks.
- Optional live NAT/OpenCode and long-running workflow evidence when required
  credentials, GPU access, and runtime budget are available.
- Operator runbook updates for runtime expectations, GPU requirements, artifact
  locations, report interpretation, and no-winner or blocked outcomes.
- Targeted fixes only when validation exposes a contract gap inside this
  phase's expected surfaces.
- No lowering of production TS1/TS2 or promotion evidence requirements.

**Phase-specific reads:**

- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/agent_roles_and_routing.md`
- `configs/runtime/compute.yaml`
- `configs/experiments/ts1_experiment.yaml`
- `configs/experiments/ts2_smoke_experiment.yaml`
- `configs/experiments/ts2_experiment.yaml`
- `configs/experiments/ts2_multigpu_fast_experiment.yaml`
- `configs/experiments/ts2_multigpu_scaleout_experiment.yaml`
- `configs/networks/test_structure_2/`
- `configs/simulator/gpu_batched_ts2.yaml`
- `configs/simulator/gpu_batched_ts2_multigpu.yaml`
- `scripts/check_discovery_docs.py`
- `tests/performance/test_ts1_structure.py`
- `tests/performance/test_ts2_structure.py`
- `tests/regression/test_discovery_live_opencode_smoke.py`

**Expected write surfaces:**

- `README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `implementation-notes.html`
- `tests/regression/test_agent_governance_docs.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_runner.py`
- `tests/performance/test_ts1_structure.py`
- `tests/performance/test_ts2_structure.py`
- `PLAN.md` phase bookkeeping

**Implementation order:**

1. Run documentation and unit/regression validation.
2. Run CPU-compatible deterministic fixture coverage for the complete report
   and no-winner classifications.
3. When credentials and GPU access are available, run live NAT/OpenCode smoke
   and the appropriate long-running 10-NN workflow or explicitly record the
   missing external contract.
4. Verify final report artifacts cite TS1/TS2 scores, baseline comparisons,
   KPIs, hardware/runtime evidence, and redaction checks.
5. Update operator docs with expected runtime, GPU requirements, artifact
   locations, report interpretation, and no-winner handling.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest -m "not gpu and not slow"
uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py -q
```

Optional live validation when credentials/GPU access are available:

```bash
uv run python scripts/smoke_llm.py --env-file .env
INVENTORY_LAB_RUN_LIVE_OPENCODE_HELLO_WORLD=1 uv run python -m pytest tests/regression/test_discovery_live_opencode_smoke.py::test_live_opencode_hello_world_smoke_writes_program_at_workspace_root -q
```

**Acceptance checks:**

- Required non-live validation passes.
- Live validation is either completed with artifact paths or explicitly blocked
  by a named external contract.
- Operator docs explain how to run the 10-NN workflow and how to interpret
  winner, no-winner, and blocked outcomes.
- `PLAN.md` has no completed phase bodies from older roadmaps.
