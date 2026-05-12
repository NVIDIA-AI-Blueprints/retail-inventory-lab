# Plan: Automated Discovery With Human-Gated Promotion

This plan is the compact execution index for agents. Detailed contracts remain
in the referenced docs and code; do not duplicate those specs here.

## Current Phase

**Current Phase: Phase 6 - Scale, Reproducibility, And Operations Hardening `[x]`**

Phase 6 - Scale, Reproducibility, And Operations Hardening is complete as of
2026-05-12. No later roadmap phase is approved to start.

Status convention:

- `[ ]` Not started
- `[~]` In progress
- `[x]` Complete

When completing a phase:

1. Change its checkbox to `[x]`.
2. Add a short completion note under that phase.
3. Keep the top **Current Phase** marker on the completed phase and name the
   next incomplete phase that is waiting for human approval.
4. Record validation commands run and known gaps.

Do not start a later implementation phase unless all earlier phases are marked
complete, or a human explicitly approves the phase jump.

## Agent Execution Rules

- Read `docs/agent_governance.md` first, then this file, then the docs listed
  under the active phase.
- Work only on the current phase. Keep changes scoped to that phase's objective.
- The simulator remains the source of truth for transitions, stochastic
  processes, feasibility, costs, rewards, KPIs, and final ranking.
- Agents and NAT workflows may propose, plan, critique, diagnose, repair, and
  draft, but must not run inside simulator, rollout, training, or evaluator hot
  paths.
- Candidate code/config changes stay candidate-local unless a human opens an
  explicit simulator-modeling phase with MDP impact review.
- Keep search, validation, and hidden promotion seed splits separate. Hidden
  promotion seed IDs, hidden stress paths, and per-seed promotion traces must
  never appear in prompts, task packets, candidate-visible summaries, solution
  memory, reports, NAT traces, or candidate artifacts.
- Automation may recommend promotion readiness and draft review material, but it
  must not create `HumanDecisionRecord` artifacts, mark candidates as
  `champion` or `human_accepted`, synthesize human decisions, approve PRs,
  merge code, or change simulator/evaluator semantics.

## Objective

Build an unattended Discovery Mode that cycles through idea generation,
candidate planning, candidate-local implementation or mutation, static/review
gates, evaluation, scientific diagnosis, repair, selection, and solution-memory
updates.

Final promotion remains human gated.

```text
human intent
-> research program manager
-> automated discovery loop
-> candidate workbench
-> simulator judge
-> scientific diagnosis
-> solution memory
-> promotion package
-> human promotion decision
-> next research cycle
```

## Phase 0 - Documentation And Architecture Alignment `[x]`

Objective: make the roadmap, phase boundaries, and guardrails clear enough for
each agent to load before executing one phase.

In scope:

- Align this plan with `docs/agent_governance.md`.
- Keep Discovery Mode vs Promotion Mode and human-gated promotion rules explicit.
- Point agents to the canonical discovery, multi-agent, simulator, config, and
  seed-redaction contracts.
- Keep seed-bundle ownership explicit through `configs/discovery/seeds/`.

Out of scope:

- Implementing automation behavior.
- Marking existing code paths complete without evidence.

Primary references:

- `docs/agent_governance.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/multi-agent-architecture.md`
- `docs/math_appendix.md`
- `docs/config_schema.md`
- `docs/agents.md`
- `configs/discovery/seeds/`

Acceptance:

- `PLAN.md` is concise, phase-oriented, and has no dangling or incomplete
  sections.
- Current-phase workflow and phase-completion rules are explicit.
- Later phases are small enough for separate agents to execute with bounded
  context.
- Seed-bundle references trace to `configs/discovery/seeds/`.

Validation:

- Docs-only review of `PLAN.md`.
- `uv run python scripts/check_discovery_docs.py`
- No code tests required unless implementation files are changed.

Completion note 2026-05-12:

- Reworked `PLAN.md` into a compact phase-oriented execution index and kept the
  Phase 0 guardrails aligned with `docs/agent_governance.md`.
- Preserved explicit Discovery Mode, Promotion Mode, human-gated promotion,
  seed-redaction, and simulator-source-of-truth boundaries.
- Pointed agents to canonical discovery, multi-agent, simulator, config, agent,
  and seed-bundle references.
- Included the existing code-review skill update that flags stale roadmap phase
  numbers as review findings.
- Validation passed:
  `uv run python scripts/check_discovery_docs.py`;
  `uv run python -m pytest tests/regression/test_agent_governance_docs.py`;
  `uv run python -m ruff check src/ tests/`;
  `uv run python -m pytest --collect-only -q`.
- Known gaps: no code behavior changed, so no simulator, GPU, evaluator, or
  discovery runtime tests were required for Phase 0 closeout.

## Phase 1 - Automation Policy And Run Contract `[x]`

Objective: define the config and CLI contract for unattended discovery without
starting promotion automation.

In scope:

- Add or align an explicit discovery automation policy with fields for enablement,
  automation level, candidate/wall-clock/GPU budgets, batch size, planning
  interval, failure-rate stops, repeated-failure stops, no-improvement stops, and
  fail-closed promotion permissions.
- Extend `discover-run` help/config loading additively for adaptive runs.
- Preserve existing `discover-evaluate`, `discover-run`, and `discover-promote`
  compatibility.
- Ensure promotion permissions default to false:
  `allow_hidden_promotion_gates`, `allow_pr_creation`,
  `allow_champion_status`, and `allow_human_decision_synthesis`.

Out of scope:

- Full adaptive search behavior.
- Agent-authored candidate code changes.
- Any simulator/evaluator semantic changes.

Primary references:

- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/cli.py`
- `configs/discovery/`
- `tests/unit/test_config.py`
- `tests/smoke/test_cli.py`
- `docs/multi-agent-architecture.md`

Acceptance:

- Automation config validates and rejects unsafe promotion permissions by default.
- CLI previews/help expose the new run controls.
- Existing discovery configs and tests continue to work or are migrated with
  explicit notes.

Validation:

- `uv run python -m pytest tests/unit/test_config.py tests/smoke/test_cli.py`
- `uv run python -m ruff check src/ tests/`

Completion note 2026-05-12:

- Added `DiscoveryAutomationConfig` with explicit enablement, automation level,
  candidate/wall-clock/GPU budgets, batch size, planning interval, stop
  conditions, and fail-closed promotion permissions.
- Extended `discover-run`, runner wrappers, runner summary artifacts, and launch
  previews additively while preserving `discover-evaluate`, `discover-run`, and
  `discover-promote` compatibility.
- Kept promotion permissions false by default and rejected unsafe promotion
  permission settings in config validation.
- Updated `configs/discovery/baseline.yaml`, config docs, and multi-agent CLI
  integration notes to document the Phase 1 run contract.
- No simulator, evaluator scoring, rollout, reward, cost, KPI, graph, seed, or
  final-ranking semantics changed.
- Validation passed:
  `uv run python -m pytest tests/unit/test_config.py tests/smoke/test_cli.py`;
  `uv run python -m pytest tests/unit/test_config.py tests/smoke/test_cli.py tests/smoke/test_launch_preview.py tests/regression/test_discovery_runner.py`;
  `uv run python scripts/check_discovery_docs.py`;
  `uv run python -m pytest --collect-only -q`;
  `uv run python -m ruff check src/ tests/`;
  `uv run python -m pytest -m "not gpu and not slow"`.
- Known gaps: Phase 1 intentionally does not implement full adaptive search,
  agent-authored candidate code changes, or promotion automation. Phase 2
  remains gated on explicit human approval.

## Phase 2 - Deterministic Search Controller `[x]`

Objective: make `discover-run` a true adaptive loop controlled by deterministic
orchestration.

In scope:

- Cycle through plan, generate/mutate, review, evaluate, diagnose, update memory,
  and select next batch.
- Deterministic code owns budget accounting, acquisition scoring, gate
  escalation, repair routing, seed visibility, stop conditions, and promotion
  blocking.
- Add search operators and acquisition scoring without relying only on
  sequence-driven template mutation.
- Keep expensive gates reserved for promising candidates.

Out of scope:

- NAT fallback behavior for required agent-authored artifacts.
- Promotion package generation.
- Hidden promotion seed exposure.

Primary references:

- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/scoring.py`
- `src/inventory_lab/discovery/experiment_tree.py`
- `src/inventory_lab/discovery/seed_visibility.py`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_ideas_selector.py`

Acceptance:

- Adaptive batches honor configured budgets and stop conditions.
- Candidate-level failures are stored without aborting the run unless stop
  conditions require it.
- Search, validation, and promotion seed visibility rules are enforced in runner
  artifacts.

Validation:

- `uv run python -m pytest tests/regression/test_discovery_runner.py tests/regression/test_discovery_ideas_selector.py tests/unit/test_discovery_seed_visibility.py`
- `uv run python -m ruff check src/ tests/`

Completion note 2026-05-12:

- Added deterministic `discover-run` controller artifacts for batch planning,
  acquisition scoring, repair routing, stop decisions, explicit gate decisions,
  and automated promotion blocking.
- Stored candidate-level evaluator exceptions as failed runner nodes and
  journal outcomes without aborting unless configured stop conditions require
  it.
- Preserved evaluator ownership of simulator construction, reset, rollout,
  scoring, baselines, seed assignment, gate cascade, and artifacts. No
  simulator transition, reward, cost, KPI, graph, demand, lead-time, seed, or
  final-ranking semantics changed.
- Kept hidden promotion seed IDs redacted from runner summaries, prompt context,
  controller artifacts, and stored runner exception reasons. Explicit
  human-requested promotion gate runs remain compatible; the controller does
  not autonomously select hidden promotion gates.
- Updated discovery/controller docs and runner tests for controller artifacts,
  stop conditions, exception capture, seed redaction, and promotion-gate
  boundaries.
- Validation passed:
  `uv run python -m pytest tests/regression/test_discovery_runner.py tests/regression/test_discovery_ideas_selector.py tests/unit/test_discovery_seed_visibility.py`;
  `uv run python scripts/check_discovery_docs.py`;
  `uv run python -m pytest --collect-only -q`;
  `uv run python -m ruff check src/ tests/`;
  `uv run python -m pytest -m "not gpu and not slow"`.
- Known gaps: Phase 2 intentionally does not implement Phase 3 agent tasking,
  live NAT-authored candidate workbench behavior, promotion package generation,
  autonomous human-decision synthesis, PR approval, merge automation, or
  simulator-modeling changes. Phase 3 remains gated on explicit human approval.

## Phase 3 - Agent Tasking And Candidate Workbench `[x]`

Objective: make agent/NAT-supported tasking produce traceable, candidate-local
work while remaining outside simulator and evaluator hot paths.

In scope:

- Idea records, selector decisions, prompt artifacts, coding task packets, and
  candidate-local snapshots.
- Static scans, import/mutation boundaries, runtime guards, metadata validation,
  and review records before simulation.
- Fail closed when live NAT execution, succeeded traces, redaction checks, or
  schema-valid artifacts are missing for agent-authored outputs.

Out of scope:

- Agent calls inside simulator, rollout, training, or evaluator hot paths.
- Candidate edits to simulator, graph/config schema, demand, lead-time, supplier,
  rationing, cost, reward, KPI, rollout, or transition semantics.

Primary references:

- `src/inventory_lab/discovery/nat_runner.py`
- `src/inventory_lab/discovery/nat_tools.py`
- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/review.py`
- `src/inventory_lab/discovery/static_scan.py`
- `src/inventory_lab/discovery/runtime_guard.py`
- `tests/regression/test_discovery_nat_config.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/regression/test_discovery_review.py`

Acceptance:

- Agent-authored artifacts have schema-valid outputs and succeeded traces.
- Review/static gates block unsafe candidates before simulation.
- Candidate-visible context excludes hidden promotion seeds and evaluator
  internals.

Validation:

- `uv run python -m pytest tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_review.py tests/unit/test_discovery_runtime_guard.py`
- `uv run python -m ruff check src/ tests/`

Completion note 2026-05-12:

- Completed fail-closed NAT trace provenance checks for succeeded traces,
  declared output IDs, schema-valid artifacts, and function-scoped trace
  permissions.
- Completed candidate-local task-packet provenance by embedding required
  metadata fields in task packets and validating review/evaluator candidates
  against task packet IDs, selector decisions, idea IDs, hashes, mutation
  surfaces, and hidden seed redaction before simulation.
- Completed Phase 3 runner summary alignment by recording task-packet and prompt
  outputs under `phase3_artifacts` while retaining the previous compatibility
  alias.
- Validation passed: `uv sync --extra dev`;
  `uv run python -c "import inventory_lab; print(inventory_lab.__version__)"`;
  `uv run python -m pytest tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_review.py tests/unit/test_discovery_runtime_guard.py`;
  `uv run python -m pytest tests/regression/test_discovery_runner.py::test_runner_generates_100_stub_candidates_and_resumes`;
  `uv run python -m pytest --collect-only -q`;
  `uv run python scripts/check_discovery_docs.py`;
  `uv run python -m ruff check src/ tests/`;
  `uv run python -m pytest -m "not gpu and not slow"`.
- Known gaps: Phase 3 intentionally does not implement Phase 4 structured
  scientific diagnosis/repair routing, Phase 5 promotion decisions, simulator
  modeling changes, or agent/NAT calls inside simulator, rollout, training, or
  evaluator hot paths. Phase 4 remains gated on explicit human approval.

## Phase 4 - Evaluation, Scientific Diagnosis, And Repair `[x]`

Objective: make every evaluated candidate produce structured evidence and a
diagnosis that drives targeted repair or selection.

In scope:

- Structured diagnosis for each evaluated candidate.
- Distinguish `better_score` from `credible_scientific_improvement`.
- Categorize failures, near misses, reward-hacking attempts, interesting
  failures, and KPI tradeoffs.
- Route targeted repair packets before generating unrelated new candidates.
- Update solution memory with redacted, reproducible evidence.

Out of scope:

- Final promotion decisions.
- Ranking by shaped rewards or proxy metrics for final claims.
- Exposing held-out promotion seed IDs or per-seed traces.

Primary references:

- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/solution_db.py`
- `src/inventory_lab/discovery/artifacts.py`
- `src/inventory_lab/discovery/baseline.py`
- `tests/regression/test_discovery_evaluator.py`
- `tests/regression/test_discovery_analysis.py`
- `tests/regression/test_discovery_baseline.py`

Acceptance:

- Every evaluated candidate has score artifacts, gate status, failure category or
  pass evidence, and diagnosis.
- Solution memory records are append-only, redacted, and reproducible.
- Baseline and trivial-policy comparisons anchor improvement claims.

Validation:

- `uv run python -m pytest tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_baseline.py tests/regression/test_discovery_artifacts.py`
- `uv run python -m ruff check src/ tests/`

Startup note 2026-05-12:

- Human approval to begin Phase 4 was given with the request to run
  `start-phase` and begin Phase 4.
- Pre-edit verification passed: `uv sync --extra dev`;
  `uv run python -c "import inventory_lab; print(inventory_lab.__version__)"`;
  `uv run python -m pytest --collect-only`;
  `uv run python -m ruff check src/ tests/`;
  `git config core.hooksPath .githooks`.
- Pre-edit Phase 4 baseline passed:
  `uv run python -m pytest tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_baseline.py tests/regression/test_discovery_artifacts.py`.
- Phase 5 remains gated on explicit human approval.

Completion note 2026-05-12:

- Added evaluator-owned diagnosis artifacts for every evaluated candidate,
  including gate status, failure category or pass evidence, baseline anchors,
  repair route, preserved metric context, and an explicit
  `simulator_semantics_changed: false` statement.
- Added trivial no-order baseline evidence to evaluator and baseline evidence
  packs, while keeping final claims anchored to original `mean_total_cost`,
  configured KPI decomposition, and configured baseline comparisons.
- Extended analysis and solution memory with structured scientific diagnosis,
  repair recommendations, append-only diagnosis summaries, and redacted index
  entries that distinguish `better_score` from
  `credible_scientific_improvement`.
- Updated experiment-tree review and promotion-package fixtures so promotion
  evidence is rejected unless aggregation evidence includes a trivial-policy
  baseline comparison.
- Kept simulator, rollout, reward, cost, KPI, graph, seed, action, and final
  ranking semantics unchanged. Agents remain outside simulator, rollout,
  training, and evaluator hot paths.
- Validation passed:
  `uv run python -m pytest tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_baseline.py tests/regression/test_discovery_artifacts.py`;
  `uv run python -m pytest tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_baseline.py tests/regression/test_discovery_artifacts.py tests/regression/test_discovery_phase4.py`;
  `uv run python -m pytest tests/regression/test_discovery_runner.py`;
  `uv run python -m pytest tests/regression/test_discovery_phase5.py::test_promotion_package_writes_review_ready_pr_body tests/regression/test_discovery_phase5.py::test_promotion_package_blocks_non_crn_baseline_without_reason tests/regression/test_discovery_phase5.py::test_promotion_package_allows_documented_non_crn_baseline_reason`;
  `uv run python -m pytest --collect-only -q`;
  `uv run python -m ruff check src/ tests/`;
  `uv run python scripts/check_discovery_docs.py`;
  `uv run python -m pytest -m "not gpu and not slow"`.
- Known gaps: Phase 4 intentionally does not create promotion packages,
  synthesize human decisions, mark champions, approve PRs, merge code, expose
  hidden promotion seed IDs, or implement simulator-modeling changes. Phase 5
  remains gated on explicit human approval.

## Phase 5 - Promotion Package And Human Gate `[x]`

Objective: prepare promotion-readiness material while preserving explicit human
approval as the only promotion mechanism.

In scope:

- Promotion package drafting with held-out evidence, baseline comparison,
  trivial-policy comparison, reproducibility notes, ablation plan, KPI guardrail
  review, risks, and validation commands.
- Blocks for missing evidence, hidden-seed leaks, failed redaction, failed review,
  missing ablations, or missing human decision.
- Human decision recording only through explicit human interaction paths.

Out of scope:

- Automation-created `HumanDecisionRecord` artifacts.
- Automated `champion` or `human_accepted` status.
- Automated PR approval, merge, or simulator/evaluator semantic changes.

Primary references:

- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/human_interaction.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `tests/regression/test_discovery_human_interaction.py`
- `tests/smoke/test_artifact_browser.py`

Acceptance:

- Promotion package generation is allowed only when evidence and redaction gates
  pass.
- Human decisions require explicit human-provided records.
- Automation cannot mark candidates as champion or human accepted.

Validation:

- `uv run python -m pytest tests/regression/test_discovery_human_interaction.py tests/smoke/test_artifact_browser.py`
- `uv run python -m ruff check src/ tests/`

Startup note 2026-05-12:

- Human approval to begin Phase 5 was given with the request to run
  `start-phase` and implement all Phase 5 tasks.
- Pre-edit verification passed: `uv sync --extra dev`;
  `uv run python -c "import inventory_lab; print(inventory_lab.__version__)"`;
  `uv run python -m pytest --collect-only`;
  `uv run python -m ruff check src/ tests/`;
  `git config core.hooksPath .githooks`.
- Pre-edit Phase 5 baseline passed:
  `uv run python -m pytest tests/regression/test_discovery_human_interaction.py tests/smoke/test_artifact_browser.py`.
- Phase 6 remains gated on explicit human approval.

Completion note 2026-05-12:

- Added review-only promotion package authority fields, deterministic post-NAT
  gate reconciliation, configured-baseline and trivial-policy comparison
  checks, and fail-closed handling for NAT status that tries to bypass gates.
- Required explicit human-decision provenance fields and blocked accepted human
  decisions unless the candidate is a promotion candidate with an existing
  promotion review reference.
- Updated the artifact browser promotion review room to surface trivial-policy
  evidence and explicit human-decision readiness without exposing hidden
  promotion seed details.
- Removed stale future-phase labels from Discovery Mode promotion and human
  interaction surfaces and renamed the promotion package regression suite to
  `tests/regression/test_discovery_phase5.py`.
- No simulator, evaluator scoring, rollout, reward, cost, KPI, graph, seed, or
  final-ranking semantics changed.
- Validation passed:
  `uv run python -m pytest tests/regression/test_discovery_phase5.py tests/regression/test_discovery_human_interaction.py tests/smoke/test_artifact_browser.py`;
  `uv run python -m pytest tests/regression/test_discovery_nat_config.py tests/smoke/test_cli.py tests/unit/test_config.py`;
  `uv run python -m pytest --collect-only -q`;
  `uv run python -m ruff check src/ tests/`;
  `uv run python scripts/check_discovery_docs.py`;
  `git diff --check`;
  `uv run python -m pytest -m "not gpu and not slow"`;
  `uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"`;
  `uv run python -m pytest --collect-only -q -m gpu`;
  `uv run python -m pytest -m gpu`.
- GPU visibility note: `nvidia-smi -L` could not communicate with NVML in this
  environment, but PyTorch reported CUDA available with 8 devices and
  `NVIDIA H100 80GB HBM3` for device 0. GPU-marked pytest result was
  22 passed, 1 skipped, 1553 deselected.
- Known gaps: Phase 5 intentionally does not synthesize human decisions, mark
  champions, approve PRs, merge code, expose hidden promotion seed IDs, or
  implement simulator-modeling changes. Phase 6 remains gated on explicit human
  approval.

## Phase 6 - Scale, Reproducibility, And Operations Hardening `[x]`

Objective: harden unattended discovery for scaled scenarios and reproducible
operations.

In scope:

- TS1 ranking as the first discovery target and TS2 as the scaled finalist or
  stress gate.
- Artifact manifests sufficient to rerun without chat history.
- GPU-native rollout checks for simulator-facing and candidate-facing paths.
- Operational docs for unattended runs, resumes, failure triage, and promotion
  review handoff.

Out of scope:

- New simulator semantics without an explicit simulator-modeling phase.
- Multi-node candidate training unless separately approved and governed by
  `docs/multi_node.md`.

Primary references:

- `tests/performance/test_ts1_structure.py`
- `tests/performance/test_ts2_structure.py`
- `tests/performance/test_rollout.py`
- `docs/simulator_tests.md`
- `docs/training_rules.md`
- `docs/multi_node.md`
- `docs/researcher_ui_contract.md`

Acceptance:

- TS1/TS2 gates are wired and documented for discovery decisions.
- Reproducibility artifacts include resolved configs, seeds, hardware, metrics,
  failures, candidates, prompts, traces, and reports.
- GPU-sensitive behavior avoids hidden synchronization and CPU fallbacks in
  rollout hot paths.

Validation:

- `uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py tests/performance/test_rollout.py`
- `uv run python -m pytest -m "not gpu and not slow"`
- `uv run python -m ruff check src/ tests/`

Startup note 2026-05-12:

- Human approval to begin Phase 6 was given with the request to run
  `start-phase` and implement all Phase 6 tasks.
- Pre-edit verification passed: `uv sync --extra dev`;
  `uv run python -c "import inventory_lab; print(inventory_lab.__version__)"`;
  `uv run python -m pytest --collect-only`;
  `uv run python -m ruff check src/ tests/`;
  `git config core.hooksPath .githooks`.
- Pre-edit Phase 6 scaled/performance baseline passed:
  `uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py tests/performance/test_rollout.py`.
- No later roadmap phase is approved to start.

Completion note 2026-05-12:

- TS2 finalist stress wiring was added to the default TS1 discovery config as
  `ts2_scaled_stress`, with a gate-level `test_structure_2` target and explicit
  evaluator support for per-gate experiment resolution. The evaluator default
  remains TS1 search ranking when `--gate` is omitted.
- Evaluator and runner runs now write `manifest.json` plus
  `discovery_gate_catalog.json`, covering resolved configs, seed summaries,
  hardware, metrics, failures, candidates, prompts, traces, reports, rerun
  commands, gate roles, and GPU hot-path contract metadata without exposing
  hidden promotion seed IDs.
- Operational runbook added: `docs/discovery_operations.md`; related discovery,
  config-schema, agent, and researcher-UI docs updated.
- Focused discovery regression validation passed:
  `uv run python -m pytest tests/unit/test_config.py::TestDiscoveryConfig tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_evaluator_cascade.py tests/regression/test_discovery_runner.py tests/regression/test_discovery_baseline.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_phase5.py`
  (`102 passed`).
- CLI/UI smoke validation passed:
  `uv run python -m pytest tests/smoke/test_cli.py tests/smoke/test_artifact_browser.py`
  (`56 passed`).
- Required Phase 6 validation passed:
  `uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py tests/performance/test_rollout.py`
  (`153 passed in 30.70s`);
  `uv run python -m pytest -m "not gpu and not slow"`
  (`1507 passed, 73 deselected in 87.96s`);
  `uv run python -m ruff check src/ tests/` (`All checks passed`).
- Finish-phase closeout validation passed:
  `uv run python -m pytest --collect-only -q` (`1580 tests collected`);
  `uv run python scripts/check_discovery_docs.py`
  (`Discovery doc checks passed`);
  `uv run python -m pytest -m gpu`
  (`22 passed, 1 skipped, 1557 deselected in 101.28s`).
- GPU visibility note: `nvidia-smi -L` could not communicate with NVML in this
  environment, but PyTorch reported CUDA available with 8 devices and
  `NVIDIA H100 80GB HBM3` for device 0.
