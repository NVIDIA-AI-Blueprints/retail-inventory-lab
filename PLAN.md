# Plan: Multi-Agent Workflow Simplification and Research-Scientist Loop

## Current Objective

Implement a simplified, higher-impact multi-agent discovery workflow that turns
the current idea, selector, evaluator, analysis, and promotion machinery into a
clear research loop. The main additions are a portfolio-level Research Program
Manager, candidate-level Scientific Diagnosis artifacts, and an explicit split
between fast Discovery Mode and conservative Promotion Mode.

This plan is documentation and architecture alignment only. Future
implementation must be additive to the existing discovery subsystem and must
preserve the simulator-first, seed-redacted, candidate-local, NAT fail-closed,
artifact-backed evaluation, and human-promotion rules already captured in
`docs/agent_governance.md`, `docs/multi-agent-architecture.md`, and
`docs/algorithmic-discovery/discovery-subsystem.md`.

## Core Story

Human intent → Research Program Manager → Agent discovery lab → Candidate
workbench → Simulator judge → Evidence memory → Human promotion → next
research cycle.

“Agents generate hypotheses; the simulator judges; evidence compounds; humans
promote.”

## Non-Negotiable Architecture Rules

- The simulator remains the source of truth for transition, stochastic
  processes, feasibility, costs, rewards, KPIs, and final ranking.
- Agents may propose, select, plan, critique, analyze, diagnose, and draft
  promotion material, but they must not run in simulator, rollout, training, or
  evaluator hot paths.
- Candidate code and config changes remain candidate-local unless a human opens
  an explicit simulator-modeling phase with MDP impact review.
- Search, validation, and hidden promotion seed splits stay separate. Hidden
  promotion seed IDs, hidden stress scenario paths, and per-seed promotion
  traces must not appear in prompts, reports, NAT traces, task packets,
  candidate-visible summaries, or candidate artifacts.
- NAT-backed agent commands continue to fail closed when live execution,
  succeeded traces, redaction checks, or schema-valid output artifacts are
  missing.
- Existing artifact-backed evaluation remains mandatory: every candidate attempt
  keeps score, review, candidate, lineage, run, analysis, and solution-memory
  artifacts where applicable.
- Promotion remains human controlled and must require held-out evidence,
  baseline and trivial-policy comparisons, ablations, reproducibility, KPI
  guardrails, risk review, and an explicit human decision.
- Discovery and diagnosis may distinguish promising evidence from weak evidence,
  but they cannot redefine business objectives or turn a better search score
  into a champion claim.

## Proposed Architecture Changes

### 1. Research Program Manager

- Purpose: add a portfolio-level research strategy owner above the existing
  `IdeaRecord`, `SelectorDecision`, and task-packet flow.
- Responsibilities: translate human intent into research threads, choose which
  hypotheses to pursue, pause, combine, ablate, or promote, balance exploration
  vs. exploitation, allocate candidate and gate budgets, and produce a durable
  `research_plan.json`.
- New or changed artifacts: add `ResearchPlan`, `ResearchThread`, and
  `ResearchDecision`; link them from `run_summary.json`, `journal.jsonl`,
  `SelectorDecision`, `CodingTaskPacket`, and `solution_database.jsonl`.
- CLI/config implications: add `inventory-lab discover-plan-research` for
  portfolio planning; add optional `research_program` config under
  `configs/discovery/baseline.yaml`; add NAT workflow
  `configs/discovery/nat/plan_research.yaml`; allow `discover-run` to consume a
  research plan path.
- Source modules likely to change: `src/inventory_lab/discovery/models.py`,
  `planning.py`, `runner.py`, `selector.py`, `task_packets.py`,
  `solution_db.py`, `nat_tools.py`, `nat_runner.py`,
  `src/inventory_lab/config/discovery.py`, `src/inventory_lab/run.py`, and
  `src/inventory_lab/cli.py`.
- Tests to add: schema validation, NAT fail-closed planning, hidden seed
  redaction, selector linkage, budget allocation, and resume behavior tests in
  `tests/regression/test_discovery_ideas_selector.py` or a new
  `test_discovery_research_program.py`.
- Acceptance criteria: a research plan can be generated from redacted artifacts;
  selected ideas/task packets cite the plan and decision IDs; hidden promotion
  details are redacted; missing NAT traces fail closed; existing runner paths
  still work without a research plan.
- Risks and mitigations: overlap with `SelectorDecision` could duplicate logic;
  keep the Research Program Manager at portfolio strategy scope and leave
  per-batch selection to the selector. Agent overreach could weaken governance;
  restrict it to artifact reads and planning writes.

### 2. Scientific Diagnosis

- Purpose: turn evaluator output into scientific explanation rather than only
  pass/fail ranking.
- Responsibilities: for each evaluated candidate, explain likely mechanism, KPI
  movement, failure mode, statistical confidence, reproducibility confidence,
  guardrail status, and next ablation; explicitly separate `better_score` from
  `credible_scientific_improvement`.
- New or changed artifacts: add `scientific_diagnosis.json` per evaluated
  candidate and optionally `scientific_diagnosis.md`; link diagnoses from
  `AnalysisReport`, `analysis_summary.json`, `solution_database.jsonl`, and
  mode-specific run summaries. Reuse the existing `AnalysisReport` credible
  improvement fields where possible instead of duplicating promotion logic.
- CLI/config implications: add `inventory-lab discover-diagnose <run-dir>` for
  diagnosis generation; let `discover-analyze` optionally call diagnosis or
  consume existing diagnosis artifacts; add optional config thresholds for
  diagnosis coverage and confidence labels.
- Source modules likely to change: `models.py`, new `diagnosis.py` or an
  additive extension of `analysis.py`, `analysis.py`, `nat_tools.py`,
  `nat_runner.py`, `artifacts.py`, `seed_visibility.py`, `solution_db.py`,
  `run.py`, and `cli.py`.
- Tests to add: diagnosis schema tests, better-score vs. credible-improvement
  regression tests, KPI movement rendering, failure-mode classification,
  ablation recommendation, hidden seed redaction, and NAT fail-closed tests.
- Acceptance criteria: every configured evaluated candidate receives a
  schema-valid diagnosis; search-only wins are not credible promotion evidence;
  promotion diagnoses include held-out, ablation, reproducibility, and guardrail
  citations; Markdown summaries never leak hidden seeds or hidden paths.
- Risks and mitigations: diagnosis could sound more certain than the evidence;
  encode confidence as structured fields and require artifact citations. It
  could duplicate `AnalysisReport`; keep diagnosis as the mechanistic evidence
  layer and keep analysis/solution memory as the run-level summary layer.

### 3. Discovery Mode vs. Promotion Mode

- Purpose: make the workflow easier to explain and govern by separating fast
  exploration from audit-heavy champion review.
- Responsibilities: Discovery Mode uses cheap budgets, visible splits, fast
  diagnosis, and portfolio learning; Promotion Mode uses held-out evidence,
  ablations, reproducibility, KPI guardrails, redacted hidden summaries, and
  human approval.
- New or changed artifacts: add `WorkflowMode` config/model, mode metadata in
  `run_summary.json`, `throughput_summary.json`, `analysis_summary.json`, and
  promotion packages; add `promotion_readiness` and `blocked_reasons` summaries.
- CLI/config implications: add `discover-run --mode discovery` and
  `discover-run --mode promotion`, defaulting to `discovery` for compatibility;
  consider `discover-promote` as the strict Promotion Mode package builder, not
  a runner replacement. Additive config should allow mode-specific gate budgets
  without changing simulator/evaluator semantics.
- Source modules likely to change: `src/inventory_lab/config/discovery.py`,
  `runner.py`, `evaluator.py` gate selection only, `analysis.py`,
  `promotion.py`, `experiment_tree.py`, `human_interaction.py`, `run.py`,
  `cli.py`, and UI launch preview modules.
- Tests to add: mode config validation, discovery budget selection, promotion
  blocking without required evidence, seed visibility by mode, NAT fail-closed
  by mode, and backward-compatible `discover-run` tests.
- Acceptance criteria: Discovery Mode can run cheaply and write complete
  evidence memory; Promotion Mode blocks without held-out evidence, ablations,
  reproducibility checks, KPI guardrails, and a human decision; hidden promotion
  details remain redacted in every mode.
- Risks and mitigations: mode flags could bypass gates; enforce mode
  requirements in config validation and promotion/readiness checks. Budget
  changes could be mistaken for simulator changes; keep modes as orchestration
  and gate-policy metadata only.

## Data Model Plan

- `ResearchPlan`: `schema_version`, `research_plan_id`, `created_at`, `run_dir`,
  `workflow_mode`, `human_intent`, `objective`, `baseline_pack_id`,
  `input_artifact_ids`, `active_thread_ids`, `decisions`, `portfolio_budget`,
  `exploration_weight`, `exploitation_weight`, `stop_conditions`,
  `promotion_policy`, `artifact_visibility`, `seed_redaction`, `plan_hash`.
- `ResearchThread`: `thread_id`, `title`, `hypothesis`, `status`
  (`active|paused|combined|ablation|promotion_candidate|archived`), `family`,
  `representation_scope`, `mechanism_claim`, `idea_ids`, `candidate_ids`,
  `lineage`, `evidence_by_split`, `kpi_targets`, `guardrails`,
  `known_failures`, `ablation_requirements`, `next_actions`, `budget_spent`,
  `budget_remaining`, `artifact_citations`.
- `ResearchDecision`: `decision_id`, `created_at`, `decision_kind`
  (`pursue|pause|combine|ablate|promote|archive`), `thread_ids`,
  `candidate_ids`, `idea_ids`, `rationale`, `evidence_citations`,
  `expected_value`, `confidence`, `budget_allocation`, `risk_notes`,
  `next_actions`, `human_override_id`, `decision_hash`.
- `ScientificDiagnosis`: `schema_version`, `diagnosis_id`, `created_at`,
  `candidate_id`, `research_thread_id`, `input_score_ids`, `input_gate_ids`,
  `input_review_ids`, `better_score`, `credible_scientific_improvement`,
  `likely_mechanism`, `kpi_movement`, `failure_mode`, `statistical_confidence`,
  `mechanism_confidence`, `reproducibility_confidence`, `guardrail_status`,
  `ablation_recommendation`, `promotion_readiness`, `blocked_reasons`,
  `artifact_citations`, `seed_redaction`, `diagnosis_hash`.
- `WorkflowMode`: enum `discovery|promotion` plus `allowed_seed_splits`,
  `gate_policy`, `budget_profile`, `required_artifacts`,
  `required_ablation_evidence`, `required_reproducibility`, `human_approval`,
  `agent_visibility`, `nat_workflow_config`, `fail_closed`.
- Mode-specific run summary changes: add `workflow_mode`, `research_plan_path`,
  `research_decision_ids`, `diagnosis_paths`, `mode_gate_policy`,
  `promotion_readiness`, `blocked_reasons`, `seed_redaction_status`,
  `mode_config_hash`, and `evidence_completeness`.

## CLI and Config Plan

- Add `inventory-lab discover-plan-research <discovery.yaml> --run-dir ...`.
  This name matches existing `discover-plan-candidates` while making portfolio
  planning distinct from task-packet planning.
- Add `inventory-lab discover-diagnose <run-dir> [--candidate-id ...]`.
  This keeps mechanistic diagnosis separate from `discover-analyze`, while
  allowing `discover-analyze` to consume or trigger diagnoses later.
- Add `inventory-lab discover-run <discovery.yaml> --mode discovery`.
  This should be the default and should use search/validation-visible evidence,
  cheap gates, budget-aware selection, and complete evidence memory.
- Add `inventory-lab discover-run <discovery.yaml> --mode promotion`.
  This should enforce held-out evidence, ablations, reproducibility,
  KPI-guardrail checks, redacted promotion summaries, and human decision
  requirements. It should not expose hidden seed IDs.
- Extend `configs/discovery/baseline.yaml` additively with optional
  `workflow_modes`, `research_program`, and `scientific_diagnosis` sections.
- Add NAT config files additively: `configs/discovery/nat/plan_research.yaml`
  and `configs/discovery/nat/diagnose.yaml`. Existing `suggest.yaml`,
  `plan_candidates.yaml`, `analyze.yaml`, `promote.yaml`, and
  `discovery_loop.yaml` remain valid.

## Implementation Phases

### Phase 0: Documentation and architecture alignment

- Goal: align docs and current-plan markers before code changes.
- Files likely to change: `PLAN.md`, `docs/multi-agent-architecture.md`,
  `docs/algorithmic-discovery/discovery-subsystem.md`, and possibly
  `docs/researcher_ui_contract.md`.
- Tests to add/update: docs guardrail expectations in
  `tests/regression/test_agent_governance_docs.py` and
  `scripts/check_discovery_docs.py` if references change.
- Acceptance criteria: docs describe the simplified story, artifacts, modes,
  and non-negotiable boundaries without weakening existing rules.
- Acceptance criteria: `PLAN.md` explicitly traces discovery seed-bundle
  contracts through `configs/discovery/seeds/` alongside the discovery
  subsystem spec and docs guardrail.
- Validation commands: `uv run python scripts/check_discovery_docs.py`;
  `uv run python -m pytest tests/regression/test_agent_governance_docs.py`.
- Risks: governance drift. Mitigation: keep `docs/agent_governance.md` dense
  and update it only for canonical rule changes.

### Phase 1: Schemas and artifact store support

- Goal: add Pydantic models, artifact paths, read/write helpers, and redaction
  checks for research plans, decisions, diagnoses, and modes.
- Files likely to change: `models.py`, `artifacts.py`, `seed_visibility.py`,
  `solution_db.py`, and `tests/regression/test_discovery_artifacts.py`.
- Tests to add/update: schema validation, JSON/JSONL round trips,
  extra-forbid behavior, hidden seed/path redaction, and solution database links.
- Acceptance criteria: all new artifacts are schema-valid, hashable,
  seed-redacted, and readable without NAT execution.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_artifacts.py tests/unit/test_discovery_seed_visibility.py`.
- Risks: artifact sprawl. Mitigation: link new artifacts from existing run and
  solution-memory summaries instead of creating a parallel store.

### Phase 2: Research Program Manager planning loop

- Goal: implement `discover-plan-research` and insert Research Program Manager
  output before selector/task-packet planning.
- Files likely to change: new `research_program.py`, `planning.py`,
  `selector.py`, `task_packets.py`, `nat_tools.py`, `nat_runner.py`,
  `run.py`, `cli.py`, `configs/discovery/nat/plan_research.yaml`, and
  `configs/discovery/baseline.yaml`.
- Tests to add/update: NAT fail-closed planning, research decision validation,
  selector linkage, candidate-visible redaction, interactive selection
  compatibility, and resume behavior.
- Acceptance criteria: a succeeded NAT workflow writes `research_plan.json`;
  selector decisions and task packets cite research decisions; missing traces or
  invalid artifacts fail closed.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_nat_config.py tests/regression/test_discovery_ideas_selector.py`.
- Risks: Research Program Manager may duplicate selector ranking. Mitigation:
  portfolio decisions choose threads and budgets; selector decisions choose the
  next concrete ideas/candidates.

### Phase 3: Scientific diagnosis generation

- Goal: produce per-candidate `scientific_diagnosis.json` and optional Markdown
  summaries from evaluator, review, analysis, and experiment-tree artifacts.
- Files likely to change: new `diagnosis.py`, `analysis.py`, `models.py`,
  `nat_tools.py`, `nat_runner.py`, `solution_db.py`, `run.py`, `cli.py`, and
  `configs/discovery/nat/diagnose.yaml`.
- Tests to add/update: diagnosis generation for passed, failed, search-win,
  validation-win, and promotion-candidate cases; better-score vs. credible
  improvement; Markdown redaction; ablation recommendations.
- Acceptance criteria: diagnosis explains mechanism, KPI movement, failure
  mode, confidence, and next ablation for configured candidates without leaking
  hidden promotion details.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_analysis.py tests/regression/test_discovery_nat_config.py`.
- Risks: diagnoses may overstate weak evidence. Mitigation: require structured
  confidence and artifact citations, and keep promotion eligibility separate.

### Phase 4: Discovery/Promotion mode split

- Goal: add explicit mode configuration and runner behavior without changing
  simulator/evaluator semantics.
- Files likely to change: `src/inventory_lab/config/discovery.py`, `runner.py`,
  `evaluator.py` gate selection only, `analysis.py`, `promotion.py`,
  `human_interaction.py`, `experiment_tree.py`, `run.py`, `cli.py`, and
  `configs/discovery/baseline.yaml`.
- Tests to add/update: mode config validation, `discover-run --mode discovery`,
  `discover-run --mode promotion`, promotion blocking, seed visibility, and
  backward-compatible default mode.
- Acceptance criteria: Discovery Mode uses cheap, budget-aware gates and writes
  complete memory; Promotion Mode blocks without held-out evidence, ablations,
  reproducibility, guardrails, and human decision artifacts.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_runner.py tests/regression/test_discovery_human_interaction.py`.
- Risks: users may confuse mode with ranking semantics. Mitigation: document
  modes as orchestration/gate policy only; simulator metrics remain authoritative.

### Phase 5: Runner integration and summaries

- Goal: wire research plans, diagnoses, and modes into `discover-run` summaries,
  journals, throughput summaries, and solution memory.
- Files likely to change: `runner.py`, `experiment_tree.py`, `analysis.py`,
  `solution_db.py`, `promotion.py`, and tests under `tests/regression/`.
- Tests to add/update: run summary schema, journal events, resume, selected
  node links, diagnosis links, promotion readiness summaries, and NAT trace
  requirements.
- Acceptance criteria: one runner invocation can produce a coherent story from
  research plan through candidate evaluation, diagnosis, solution memory, and
  promotion readiness.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_runner.py tests/regression/test_discovery_phase4.py tests/regression/test_discovery_phase7.py`.
- Risks: runner becomes too coupled to analysis. Mitigation: keep artifact
  writes modular and let summary paths link independently generated artifacts.

### Phase 6: UI/dashboard storytelling updates

- Goal: expose the simplified story in read-only researcher surfaces and launch
  previews without adding approval authority.
- Files likely to change: `docs/researcher_ui_contract.md`,
  `src/inventory_lab/researcher_ui/artifact_browser.py`,
  `src/inventory_lab/researcher_ui/launch_preview.py`, and smoke tests.
- Tests to add/update: artifact-browser smoke tests for research plans,
  diagnoses, mode badges, promotion blockers, redacted hidden promotion
  summaries, and launch previews for new commands/flags.
- Acceptance criteria: UI can show the core story, research threads,
  diagnoses, mode, and promotion readiness from artifacts only.
- Validation commands: `uv run python -m pytest tests/smoke/test_artifact_browser.py tests/smoke/test_launch_preview.py`.
- Risks: UI could imply approval or ranking authority. Mitigation: keep UI
  read-only and cite simulator/evaluator artifacts for all claims.

### Phase 7: End-to-end regression and documentation closeout

- Goal: prove the whole workflow is additive, reproducible, redacted, and
  NAT-free in hot paths.
- Files likely to change: docs, tests, fixtures, and possibly
  `configs/discovery/baseline.yaml` defaults.
- Tests to add/update: CPU-safe end-to-end discovery run with mocked NAT,
  promotion-mode blocking, diagnosis artifacts, seed-redaction scans,
  docs checks, and CLI help tests.
- Acceptance criteria: non-GPU/non-slow tests pass; docs explain the simplified
  workflow; new artifacts validate; existing discovery commands remain
  backward compatible.
- Validation commands: `uv run python -m pytest -m "not gpu and not slow"`;
  `uv run python -m ruff check src/ tests/`; `uv run python scripts/check_discovery_docs.py`.
- Risks: end-to-end tests may become slow. Mitigation: keep CPU-safe fixtures
  tiny and reserve TS1/TS2 evidence for explicit promotion validation.

## Testing Strategy

- Unit: Pydantic schema validation, mode config validation, redaction helpers,
  artifact read/write helpers, and confidence/status classification.
- Regression: `discover-plan-research`, `discover-diagnose`, `discover-run`
  modes, `discover-analyze` compatibility, promotion readiness, and solution
  database updates.
- Smoke: CLI help and minimal command wiring through Typer, artifact browser
  loading, launch preview generation, and mocked NAT workflow success.
- Seed-redaction: scan JSON, JSONL, Markdown, NAT traces, task packets, run
  summaries, diagnosis artifacts, and UI previews for hidden promotion seed IDs
  and hidden stress paths.
- Artifact-schema: validate every new artifact with `extra="forbid"`, stable
  hashes, citations, and links from run summaries and solution memory.
- NAT-fail-closed: missing NAT executable, missing traces, non-succeeded traces,
  invalid output artifacts, failed redaction, and missing required outputs all
  exit nonzero for agent-authored artifacts.
- CPU-safe validation: prefer mocked NAT, baseline_structure fixtures, collect
  only, docs checks, ruff, and `pytest -m "not gpu and not slow"` for routine
  validation. GPU/TS1/TS2 evidence remains explicit promotion evidence, not a
  requirement for docs-only or schema-only changes.

## Documentation Updates

- `README.md`: update the Multi-Agent Policy Discovery story, new commands, and
  Discovery/Promotion Mode examples.
- `docs/multi-agent-architecture.md`: add the Research Program Manager role,
  Scientific Diagnosis artifact, mode split, and updated NAT workflows.
- `docs/algorithmic-discovery/discovery-subsystem.md`: add artifact contracts,
  mode semantics, promotion blockers, and seed-redaction requirements.
- `docs/agent_governance.md`: update only if a canonical governance rule
  changes; otherwise leave stable and reference detailed docs.
- `docs/researcher_ui_contract.md`: update if UI surfaces show research plans,
  diagnoses, mode badges, or promotion readiness.

## Open Questions

- Should the Research Program Manager be a NAT agent, a deterministic planner
  over artifacts, or a hybrid where NAT proposes and deterministic validation
  writes the final `research_plan.json`?
- Should `scientific_diagnosis.json` be mandatory for every evaluated candidate,
  every candidate analyzed by `discover-analyze`, or only candidates crossing a
  configurable evidence threshold?
- Which artifacts are candidate-visible: research plan summaries, selected
  research decisions, diagnosis summaries, or only task-packet excerpts?
- Should the mode split be represented primarily as a config section, a CLI
  flag, or separate workflow YAML files for Discovery and Promotion?
- Should `discover-analyze` always generate/consume diagnoses, or should
  `discover-diagnose` remain a separate explicit step?
- What minimum statistical confidence fields are required before a candidate can
  enter Promotion Mode?

## Closeout Criteria

- All new artifacts are schema-valid, hashable, linked from existing summaries
  where appropriate, and seed-redacted.
- Discovery Mode can run cheaply and produce complete evidence, including a
  research plan, evaluated candidates, diagnoses, analysis, and solution memory.
- Promotion Mode blocks without held-out evidence, ablations, reproducibility,
  KPI guardrails, promotion readiness, and an explicit human decision.
- Existing simulator, rollout, training, and evaluator hot paths remain NAT-free
  and agent-free.
- Candidate code/config boundaries remain candidate-local unless an explicit
  simulator-modeling phase is opened and reviewed.
- Existing non-GPU/non-slow tests pass, and lightweight docs/schema validation
  is recorded.
- Relevant docs explain the simplified workflow:
  Human intent → Research Program Manager → Agent discovery lab → Candidate
  workbench → Simulator judge → Evidence memory → Human promotion → next
  research cycle.
