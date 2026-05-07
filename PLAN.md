# Plan: NAT-Orchestrated Multi-Agent Algorithm Discovery

## Current Phase

**Current Phase:** Phase 8: Analysis, Solution Memory, Promotion, Human Interaction

**Current Status:** Completed. Phase 8 was started by explicit human approval on
2026-05-07 and closed out after passing analysis, solution-memory,
human-interaction, runner, documentation, lint, collection, whitespace, and
CPU-safe broad regression validation. The implementation adds
`inventory-lab discover-analyze`, candidate-level `AnalysisReport`
JSON/Markdown output, append-only `solution_database.jsonl`,
`solution_database_index.json`, hidden promotion seed redaction, explicit
human-decision artifacts, interactive idea-selection audit artifacts,
autonomous budget/stop-condition summaries, automatic runner
analysis/solution-memory output, and focused Phase 8 regression coverage.

**Temporary Config Reminder:** `configs/simulator/gpu_batched.yaml` is currently
set to `device: cpu` for CPU-only validation. Change it back to the GPU target
before running GPU-backed baseline/discovery experiments.

**Next Phase:** None defined. Phase 8 is complete and no subsequent phase has
been approved.

**Tracking Rule:** Update the phase table and each phase status as work lands.
Do not mark a phase complete until its acceptance criteria and validation
commands have passing evidence recorded in the implementation closeout.

## Completed Foundations

| Stage | Status | Completion Evidence |
| --- | --- | --- |
| Governance and discovery contract anchors | Completed | `docs/agent_governance.md`, `docs/algorithmic-discovery/discovery-subsystem.md`, `configs/discovery/seeds/` |
| Existing candidate evaluator and score artifacts | Completed | `inventory-lab discover-evaluate`, `src/inventory_lab/discovery/evaluator.py`, `src/inventory_lab/discovery/models.py`, `tests/regression/test_discovery_evaluator.py` |
| Existing local runner, candidate store, and experiment tree | Completed | `inventory-lab discover-run`, `src/inventory_lab/discovery/runner.py`, `src/inventory_lab/discovery/experiment_tree.py`, `tests/regression/test_discovery_runner.py` |
| Existing static scan, runtime guard, and seed-visibility utilities | Completed | `src/inventory_lab/discovery/static_scan.py`, `runtime_guard.py`, `seed_visibility.py`, unit/regression coverage |
| Existing promotion review package | Completed | `inventory-lab discover-promote`, `src/inventory_lab/discovery/promotion.py`, `tests/regression/test_discovery_phase7.py` |
| Existing UI agent audit/telemetry surfaces | Completed | `src/inventory_lab/researcher_ui/agent_copilot.py`, artifact browser telemetry tests |
| NAT architecture split | Completed | `docs/multi-agent-architecture.md` |

## 1. Architecture Reference

The target Mermaid diagram, NAT roles, tool/function boundaries, config/code
placement, and NAT trace/audit details live in
`docs/multi-agent-architecture.md`. Keep this plan aligned with that document,
`docs/algorithmic-discovery/discovery-subsystem.md`, and seed split configs under
`configs/discovery/seeds/`.

### Default Agent LLM Routing

Use these exact `model_name` values in NAT `llms` entries and mirror them in
trace `model_profile` fields. `super`, `nano`, and `chatgpt` are planning
aliases only; persisted configs and artifacts store the full model name.

| Alias | `model_name` | Default use |
| --- | --- | --- |
| `super` | `nvidia/nvidia/nemotron-3-super-v3` | high-context reasoning, synthesis, selector tradeoffs, analysis, promotion drafting |
| `nano` | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` | constrained structured tasks, validation summaries, orchestration bookkeeping |
| `chatgpt` | `openai/openai/gpt-5.5` | coding tasks, candidate-local implementation, code review |

| Agent | LLM alias | `model_name` | Rationale |
| --- | --- | --- | --- |
| Baseline Steward | `nano` | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` | validates structured baseline evidence and writes redacted summaries |
| Hypothesis Agent | `super` | `nvidia/nvidia/nemotron-3-super-v3` | proposes mechanism-grounded ideas from artifact evidence |
| Selector Agent | `super` | `nvidia/nvidia/nemotron-3-super-v3` | balances exploration, exploitation, Pareto context, diversity, and near misses |
| Prompt Agent | `super` | `nvidia/nvidia/nemotron-3-super-v3` | composes seed-redacted prompts from approved artifact IDs |
| Coding Task Packet Agent | `nano` | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` | converts selected ideas into constrained `CodingTaskPacket` artifacts |
| External Coding Agent | `chatgpt` | `openai/openai/gpt-5.5` | implements candidate-local code/config when automation is enabled |
| Code Review Agent | `chatgpt` | `openai/openai/gpt-5.5` | reviews code-level changes and repair proposals before local gates |
| Evaluation Orchestrator | `nano` | `nvidia/nvidia/Nemotron-3-Nano-30B-A3B` | schedules evaluation commands and records gate intent without scoring |
| Analysis Agent | `super` | `nvidia/nvidia/nemotron-3-super-v3` | drafts evidence-backed candidate analysis and failure interpretation |
| Promotion Drafter | `super` | `nvidia/nvidia/nemotron-3-super-v3` | drafts promotion packages for human review only |

## 2. Data Models And Artifacts

Use Pydantic models with `extra="forbid"` by default and serialize to local
JSON/JSONL. Keep existing `CandidateRecord`, `DiscoveryScore`, `GateResult`, and
`CandidateStore` compatibility.

### `BaselineEvidencePack`

- Required: `schema_version`, `baseline_pack_id`, `created_at`, `objective`,
  `constraints`, `scenario`, `scenario_config_snapshot_path`,
  `baseline_policy_ref`, `baseline_policy_kind`, `allowed_mutation_surface`,
  `evaluation_budget`, `seed_split_summaries`, `metrics`, `component_kpis`,
  `baseline_comparisons`, `gate_results`, `hardware`, `commands`,
  `artifact_paths`.
- Optional: `trivial_baseline_comparisons`, `ts1_readiness_checklist`,
  `known_limitations`, `human_notes`, `dashboard_links`.
- Hashes: `baseline_policy_hash`, `resolved_config_hash`, `score_hash`,
  `pack_hash`.
- Paths: `artifacts/discovery/<run_id>/baseline/baseline_evidence_pack.json`,
  plus score and resolved-config snapshots.
- Seed redaction: search/validation labels and aggregate counts are allowed;
  promotion seed IDs, hidden stress paths, and per-seed traces are forbidden.

### `IdeaRecord`

- Required: `schema_version`, `idea_id`, `created_at`, `source`, `mechanism`,
  `expected_kpi_impact`, `novelty_diversity_tag`, `risk`, `mutation_surface`,
  `prior_evidence_artifact_ids`, `evaluation_cost_estimate`, `status`.
- Optional: `parent_idea_ids`, `compatible_idea_ids`, `conflicting_idea_ids`,
  `ablation_requirements`, `user_preference_tags`, `selector_notes`.
- Hashes: `idea_hash`.
- Paths: `ideas/<idea_id>.json`, append summary to `ideas/index.jsonl`.
- Seed redaction: may cite redacted aggregate evidence only; no hidden promotion
  seed IDs or hidden scenario paths.

### `CodingTaskPacket`

- Required: `schema_version`, `task_packet_id`, `created_at`, `prompt_id`,
  `idea_ids`, `selector_decision_id`, `baseline_pack_id`,
  `allowed_mutation_surface`, `candidate_api_contract`,
  `candidate_metadata_template`, `expected_outputs`, `artifact_output_dir`,
  `review_gate_requirements`, `evaluation_plan`, `governance_constraints`.
- Optional: `human_approval_id`, `coding_agent_profile`, `repair_context`,
  `ablation_plan_id`, `combination_parent_ids`.
- Hashes: `task_packet_hash`, `prompt_hash`, `input_artifact_hashes`.
- Paths: `task_packets/<task_packet_id>.json`, `prompts/<prompt_id>.md`,
  `prompts/<prompt_id>.json`.
- Seed redaction: candidate-visible packets must include no promotion seed IDs,
  hidden stress paths, or promotion per-seed traces.

### `ReviewRecord`

- Required: `schema_version`, `review_id`, `created_at`, `candidate_id`,
  `task_packet_id`, `review_status`, `check_results`, `failure_categories`,
  `candidate_metadata_complete`, `no_simulator_semantic_changes`,
  `no_evaluator_loopholes`, `no_hidden_seed_access`, `no_hidden_cpu_sync`,
  `side_effect_boundary_status`, `reviewed_artifact_paths`.
- Optional: `review_agent_profile`, `static_findings`, `human_notes`,
  `repair_recommendation`, `waiver_request_id` for explicit simulator-modeling
  phases only.
- Hashes: `candidate_code_hash`, `candidate_config_hash`, `metadata_hash`,
  `review_hash`.
- Paths: `reviews/<review_id>.json`, linked from the solution database and
  candidate evaluation directory.
- Seed redaction: record hidden-seed access as category/status, not leaked
  values.

### `EvaluationGateResult`

- Required: `schema_version`, `gate_result_id`, `candidate_id`, `gate_name`,
  `gate_kind`, `status`, `seed_split`, `scenario`, `primary_metric`, `metrics`,
  `component_kpis`, `baseline_comparisons`, `failure_category`,
  `failure_reason`, `runtime_sec`, `peak_memory_bytes`, `hardware`,
  `artifact_paths`.
- Optional: `common_random_numbers`, `pareto_vector`, `guardrail_results`,
  `reproducibility_check`, `statistical_notes`, `escalation_decision`.
- Hashes: `gate_config_hash`, `resolved_config_hash`, `score_hash`,
  `candidate_record_hash`.
- Paths: existing `evaluations/<node_id>/score.json`; optional
  `evaluations/<node_id>/gates/<gate>.json`.
- Seed redaction: promotion gate details become redacted aggregate summaries for
  NAT, reports, and future prompts.

### `AnalysisReport`

- Required: `schema_version`, `analysis_report_id`, `created_at`,
  `candidate_id`, `hypothesis`, `implementation_summary`,
  `mdp_effects_declaration`, `baseline_comparison`, `kpi_movement`,
  `statistical_reproducibility_notes`, `guardrail_status`, `runtime_memory`,
  `failure_modes`, `mechanism_plausibility`, `candidate_status`,
  `credible_scientific_improvement`, `artifact_citations`.
- Optional: `plots`, `ablation_summary`, `review_feedback_summary`,
  `human_notes`, `next_experiment_recommendations`.
- Hashes: `analysis_hash`, `input_score_hashes`, `input_review_hash`,
  `candidate_record_hash`.
- Paths: `analysis/<candidate_id>/analysis_report.json`,
  `analysis/<candidate_id>/report.md`.
- Seed redaction: reports may cite held-out results only as redacted aggregates
  and must distinguish "better score" from credible scientific improvement.

### `SolutionDatabaseRecord`

- Required: `schema_version`, `solution_record_id`, `candidate_id`,
  `candidate_status`, `family`, `representation`, `hypothesis`, `idea_ids`,
  `lineage`, `prompt_ids`, `task_packet_id`, `review_record_ids`,
  `evaluation_gate_result_ids`, `analysis_report_ids`, `code_config_hashes`,
  `artifact_paths`, `seed_redacted_summary`, `created_at`, `updated_at`.
- Optional: `failure_category`, `interesting_failure_tags`, `pareto_rank`,
  `diversity_niche`, `promotion_review_id`, `human_decision_id`.
- Hashes: `candidate_code_hash`, `candidate_config_hash`,
  `resolved_config_hash`, `prompt_hashes`, `record_hash`.
- Paths: append-only `solution_database.jsonl`, optional
  `solution_database_index.json`.
- Seed redaction: store every candidate attempt, including rejected and failed
  ones, but never leak hidden promotion details.

### `SelectorDecision`

- Required: `schema_version`, `selector_decision_id`, `created_at`,
  `input_artifact_ids`, `candidate_pool_snapshot_id`, `exploration_weight`,
  `exploitation_weight`, `selected_idea_ids`, `selected_candidate_ids`,
  `rationale`, `diversity_coverage`, `pareto_context`, `near_miss_context`,
  `interesting_failure_context`, `user_preferences`, `next_actions`.
- Optional: `rejected_alternatives`, `combination_plan_id`, `ablation_plan`,
  `stop_condition_status`.
- Hashes: `input_pool_hash`, `decision_hash`.
- Paths: `selector/selector_decision_<timestamp>.json`.
- Seed redaction: selector context may include search/validation summaries and
  redacted promotion status labels only.

### `CandidateStatus`

Allowed values: `generated`, `review_rejected`, `static_failed`,
`valid_but_worse`, `interesting_failure`, `search_win`, `validation_win`,
`stress_win`, `promotion_candidate`, `champion`, `human_rejected`,
`human_accepted`.

Status rules:

- `search_win`, `validation_win`, and `stress_win` are evidence statuses, not
  promotion approval.
- `promotion_candidate` requires held-out eligibility, review artifacts, and an
  ablation plan.
- `champion` requires held-out evidence, baseline comparison, KPI guardrail
  review, reproducibility, ablations, and human review.
- `human_accepted` and `human_rejected` require explicit human decision records.

## 3. CLI And Config Plan

Preserve `discover-evaluate`, `discover-run`, and `discover-promote`; extend
them additively.

### `inventory-lab discover-baseline`

- Inputs: discovery config, baseline policy ref or default `(s, S)`, objective,
  constraints, evaluation budget, output directory, optional gate.
- Outputs: `BaselineEvidencePack`, baseline `score.json`, resolved config,
  command record, redacted prompt-visible summary.
- Failure behavior: config failures exit nonzero; baseline evaluation failures
  write failed evidence when possible; hidden promotion seeds never appear.

### `inventory-lab discover-suggest`

- Inputs: run directory or baseline pack, idea budget, optional NAT workflow,
  user preferences, `--nat disabled|auto|enabled`.
- Outputs: `IdeaRecord` files, `ideas/index.jsonl`, NAT or fallback trace.
- Failure behavior: `auto` falls back locally if NAT is unavailable; `enabled`
  fails with telemetry; invalid ideas are stored separately from candidates.

### `inventory-lab discover-plan-candidates`

- Inputs: run directory, idea IDs or selector query, baseline pack ID, budget,
  allowed mutation surface, optional `--interactive`, optional compatible
  combination flag.
- Outputs: `SelectorDecision`, combination records, prompt artifacts,
  `CodingTaskPacket` artifacts, ablation plans for combinations.
- Failure behavior: reject conflicting mutation surfaces and simulator-semantic
  mutation requests unless an explicit simulator-modeling approval exists.

### `inventory-lab discover-review`

- Inputs: candidate artifact path or ID, discovery config, task packet ID,
  output/run directory.
- Outputs: `ReviewRecord`, static scan details, metadata validation details,
  optional repair recommendation.
- Failure behavior: hard-check failures exit nonzero, write review artifacts,
  and do not run simulation.

### `inventory-lab discover-run`

- Inputs: existing discovery config, output run directory, candidate budget,
  worker budget, optional NAT workflow/mode, stop conditions, user preferences.
- Outputs: existing runner artifacts plus ideas, selector decisions, prompts,
  task packets, reviews, gate records, analysis reports, solution database, NAT
  traces.
- Failure behavior: candidate-level failures are stored and do not abort the run
  unless stop conditions require it; expensive gates receive only promising
  candidates.

### `inventory-lab discover-analyze`

- Inputs: run directory, candidate IDs or `--all-evaluated`, optional NAT
  workflow.
- Outputs: `AnalysisReport` JSON/Markdown per candidate and run-level summaries
  of winners, losers, near misses, review rejects, static failures, timeouts,
  memory failures, reward-hacking attempts, and interesting failures.
- Failure behavior: missing inputs produce blocked analysis records; reports
  cannot claim scientific improvement without held-out/reproducibility/ablation
  evidence.

### `inventory-lab discover-promote`

- Inputs: run directory, candidate node ID, validation commands, risks, optional
  NAT drafting workflow.
- Outputs: existing `champion_review.json` and `champion_pr.md`, plus optional
  promotion-drafter trace.
- Failure behavior: blocks without held-out evidence, baseline comparison, KPI
  guardrail review, artifacts, reproducibility, ablations, and human review.

Config changes:

- Extend `configs/discovery/baseline.yaml` additively with optional
  `selector`, `idea_generation`, `prompting`, `task_packets`,
  `solution_database`, `human_interaction`, and `nat` sections.
- Add `configs/discovery/nat/*.yaml`.
- Add optional NAT dependency only behind a separate extra after confirming the
  package/version; default install must keep current discovery commands working.

## 4. Implementation Phases

| Phase | Status | Notes |
| --- | --- | --- |
| Phase 0: Planning And Architecture Split | Completed | Architecture moved to `docs/multi-agent-architecture.md`; tracking plan updated. |
| Phase 1: Schema And Artifact Store | Completed | Pydantic record schemas, JSON/JSONL artifact helpers, hidden-seed leak scanning, and compatibility tests landed. |
| Phase 2: Baseline Intake | Completed | `discover-baseline` writes reproducible, NAT-free baseline evidence packs with score, resolved config, command, budget, and seed-redacted artifacts. |
| Phase 3: Ideas, Selector, Combination | Completed | Local idea, selector, and combination artifacts now flow through standalone commands and resume-aware discovery runner candidate planning. |
| Phase 4: NAT Optional Layer | Completed | Optional NAT configs, offline adapters, traces, permission checks, and fallback behavior landed without changing simulator/evaluator semantics. |
| Phase 5: Prompt And Task Packet Generation | Completed | Seed-redacted prompt and task-packet artifacts now flow through candidate planning and runner outputs. |
| Phase 6: Hard Review Gate | Completed | `discover-review` and `discover-evaluate` now write hard-review records before simulation. |
| Phase 7: Evaluation Cascade And Multi-Objective Scoring | Completed | Progressive cascade, scoring hooks, structured gate artifacts, CLI/provenance, and validation closeout passed. |
| Phase 8: Analysis, Solution Memory, Promotion, Human Interaction | Completed | Analysis reports, append-only solution memory, human decisions, interactive selection audit artifacts, runner summaries, and closeout validation passed. |

### Phase 0: Planning And Architecture Split

- Status: Completed.
- Goal: separate target architecture from the tracking plan and establish
  current/next phase metadata.
- Completion evidence: `PLAN.md`, `docs/multi-agent-architecture.md`, and a
  passing `uv run python scripts/check_discovery_docs.py` run.

### Phase 1: Schema And Artifact Store

- Status: Completed.
- Goal: add Pydantic schemas and JSON/JSONL helpers for all new records.
- Completion evidence: `BaselineEvidencePack`, `IdeaRecord`,
  `CodingTaskPacket`, `ReviewRecord`, `EvaluationGateResult`,
  `AnalysisReport`, `SolutionDatabaseRecord`, and `SelectorDecision` schemas;
  `DiscoveryArtifactStore`; `tests/regression/test_discovery_artifacts.py`;
  passing focused discovery diagnostics and docs checks recorded in closeout.
- Files likely to change: `src/inventory_lab/discovery/models.py`, new
  `src/inventory_lab/discovery/artifacts.py`,
  `src/inventory_lab/config/discovery.py`,
  `tests/regression/test_discovery_artifacts.py`.
- Tests to add: baseline pack creation, idea/candidate separation, failed and
  rejected candidate storage, hidden seed redaction, backward compatibility with
  existing discovery artifacts.
- Acceptance criteria: current `CandidateRecord`, `DiscoveryScore`, and runner
  artifacts still load; every new serializer supports seed-leak scanning.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_artifacts.py`;
  `uv run python -m pytest tests/regression/test_discovery_evaluator.py tests/regression/test_discovery_runner.py`.
- Risks: schema churn breaking UI loaders; mitigate with additive fields and
  compatibility fixtures.

### Phase 2: Baseline Intake

- Status: Completed.
- Goal: implement `discover-baseline` and `BaselineEvidencePack` generation from
  existing evaluator/baseline paths.
- Completion evidence: `src/inventory_lab/discovery/baseline.py`,
  `inventory-lab discover-baseline`, `tests/regression/test_discovery_baseline.py`,
  passing Phase 2 acceptance commands, discovery artifact/evaluator/runner
  regression coverage, docs check, collection, lint, and CPU-compatible broad
  regression closeout recorded in the implementation closeout.
- Files likely to change: `src/inventory_lab/cli.py`, `src/inventory_lab/run.py`,
  new `src/inventory_lab/discovery/baseline.py`,
  `tests/regression/test_discovery_baseline.py`.
- Tests to add: tiny CPU baseline pack creation, objective/constraints/budget
  capture, resolved config hash, command record, hidden seed redaction.
- Acceptance criteria: baseline pack is reproducible and NAT-free.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_baseline.py`;
  `uv run python -m pytest tests/unit/test_discovery_seed_visibility.py`.
- Risks: accidentally expensive TS1 defaults; require explicit budgets and use
  tiny configs in tests.

### Phase 3: Ideas, Selector, Combination

- Status: Completed.
- Goal: store ideas separately, add non-greedy selector decisions, and support
  compatible idea combinations with lineage and ablation plans.
- Files likely to change: new `ideas.py`, `selector.py`, `combination.py`,
  `src/inventory_lab/discovery/runner.py`,
  `tests/regression/test_discovery_ideas_selector.py`.
- Tests to add: selector diversity, controlled combination lineage, conflicting
  mutation-surface rejection, ablation planning for winning combinations.
- Acceptance criteria: selector considers champions, Pareto candidates,
  diversity niches, near misses, interesting failures, and user preferences.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_ideas_selector.py`;
  `uv run python -m pytest tests/regression/test_discovery_runner.py`.
- Completion evidence: `src/inventory_lab/discovery/ideas.py`,
  `selector.py`, `combination.py`, and `planning.py` add NAT-free idea,
  selector, and combination artifacts; `src/inventory_lab/discovery/runner.py`
  writes Phase 3 artifacts and resumes new candidates with idea, selector,
  combination, and ablation lineage; `inventory-lab discover-suggest` and
  `inventory-lab discover-plan-candidates` expose local command paths; Phase 3
  regression and CLI tests cover hidden-seed scanning, selector evidence
  contexts, conflict rejection, ablation plans, standalone artifacts, and
  resume lineage. Closeout validation passed with collect-only, lint, discovery
  docs, focused discovery/CLI coverage, and non-GPU broad pytest.
- Risks: selector overfitting to thin evidence; mitigated by transparent,
  artifact-backed rationale and retained diversity, Pareto, near-miss,
  interesting-failure, and user-preference contexts.

### Phase 4: NAT Optional Layer

- Status: Completed.
- Goal: add NAT workflow configs, function adapters, trace records, and disabled
  fallback behavior.
- Files likely to change: `configs/discovery/nat/*.yaml`, new
  `nat_tools.py`, `nat_runner.py`, `src/inventory_lab/researcher_ui/agent_copilot.py`,
  optional `pyproject.toml` extra, `tests/regression/test_discovery_nat_config.py`.
- Tests to add: NAT workflow config validation, trace schema, permission checks,
  NAT disabled/fallback path, no network requirement.
- Acceptance criteria: simulator, training, evaluator, and existing discovery
  commands work without NAT installed.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_nat_config.py`;
  `uv run python -m pytest tests/smoke/test_agent_copilot.py`.
- Completion evidence: `configs/discovery/nat/*.yaml`,
  `src/inventory_lab/discovery/nat_tools.py`,
  `src/inventory_lab/discovery/nat_runner.py`, additive `--nat` and
  `--nat-workflow-config` command options for `discover-suggest` and
  `discover-plan-candidates`, `NatTraceRecord`, UI copilot NAT trace metadata,
  and `tests/regression/test_discovery_nat_config.py`. Phase 4 closeout passed
  with the Phase 4 acceptance tests, CLI/config discovery coverage,
  collect-only, lint, and discovery docs checks; no live NAT package or network
  call is required.
- Risks: NAT API drift; isolate it behind thin adapters and test config shape
  without live model calls.

### Phase 5: Prompt And Task Packet Generation

- Status: Completed.
- Goal: produce reproducible, seed-redacted prompts and `CodingTaskPacket`
  artifacts from baseline evidence, selected ideas, winners/failures, review
  feedback, governance constraints, candidate API, and allowed mutation surface.
- Files likely to change: new `prompts.py`, `task_packets.py`,
  `src/inventory_lab/cli.py`, `src/inventory_lab/discovery/runner.py`,
  `tests/regression/test_discovery_task_packets.py`.
- Tests to add: prompt artifact reproducibility, hidden seed redaction, task
  packet metadata completeness, disallowed simulator-semantic mutation rejection.
- Acceptance criteria: coding agents receive only candidate-local policy/config
  scope unless human simulator-modeling approval exists.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_task_packets.py`;
  `uv run python -m pytest tests/unit/test_discovery_seed_visibility.py`.
- Completion evidence: `src/inventory_lab/discovery/prompts.py` and
  `src/inventory_lab/discovery/task_packets.py` add deterministic
  candidate-visible prompt and `CodingTaskPacket` generation with artifact
  hashes, seed-leak scanning, candidate API metadata, governance constraints,
  evaluation plans, and simulator-semantic mutation-surface rejection;
  `src/inventory_lab/discovery/planning.py`,
  `src/inventory_lab/discovery/runner.py`, `src/inventory_lab/cli.py`, and
  `src/inventory_lab/run.py` wire Phase 5 artifacts into
  `discover-plan-candidates`, runner summaries, and command output; focused
  Phase 5 and discovery regression coverage passed along with discovery docs,
  collect-only, lint, and non-GPU/non-slow closeout validation.
- Risks: prompt context bloat or hidden leakage; use artifact citations and
  structured summaries instead of raw logs.

### Phase 6: Hard Review Gate

- Status: Completed.
- Goal: make review a first-class pre-simulation artifact and expand hard
  rejection coverage.
- Completion evidence: `src/inventory_lab/discovery/review.py`,
  `inventory-lab discover-review`, evaluator hard-review gate integration,
  expanded `src/inventory_lab/discovery/static_scan.py` checks, and
  `tests/regression/test_discovery_review.py`; passing focused Phase 6 tests,
  evaluator/runtime guard regression tests, discovery docs check, collect-only,
  lint, and non-GPU/non-slow closeout validation.
- Files likely to change: new `review.py`, `static_scan.py`,
  `runtime_guard.py`, `evaluator.py`, `tests/regression/test_discovery_review.py`.
- Tests to add: syntax, import allow-list, interface conformance,
  shape/device/dtype, metadata completeness, simulator semantic changes,
  evaluator loopholes, hidden seed access, hidden CPU sync patterns
  (`.cpu()`, `.numpy()`, `.item()`, `tolist()`, tensor truthiness,
  tensor-to-Python conversion), filesystem/network/subprocess side effects, and
  reward/cost/KPI/feasibility/transition/graph/demand/lead-time redefinition.
- Acceptance criteria: accepted and rejected candidates both write
  `ReviewRecord`; simulation refuses candidates without accepted review except
  legacy compatibility mode.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_review.py`;
  `uv run python -m pytest tests/unit/test_discovery_runtime_guard.py`.
- Risks: false positives; prefer conservative rejection for rollout-facing code.

### Phase 7: Evaluation Cascade And Multi-Objective Scoring

- Status: Completed.
- Goal: implement progressive escalation and Pareto-ready scoring while keeping
  simulator-owned mean total cost or configured objective primary.
- Completion evidence: `src/inventory_lab/discovery/evaluator.py` now runs the
  configured cascade through visible gates, stops on failed or unpromising
  candidates before expensive gates, and writes root cascade summaries plus
  per-gate structured artifacts; `src/inventory_lab/discovery/scoring.py` adds
  evaluator-owned component KPI, Pareto vector, and user preference hooks;
  `src/inventory_lab/config/discovery.py` and
  `configs/discovery/baseline.yaml` expose cascade/scoring config;
  `src/inventory_lab/cli.py`, `src/inventory_lab/run.py`, and
  `src/inventory_lab/discovery/experiment_tree.py` preserve rerunnable gate
  intent and single-gate diagnostics; focused regression tests and the CPU-safe
  broad closeout tier passed.
- Files likely to change: `evaluator.py`, new `scoring.py`,
  `experiment_tree.py`, `config/discovery.py`, `configs/discovery/baseline.yaml`,
  `tests/regression/test_discovery_evaluator_cascade.py`.
- Tests to add: cascade escalation, static/import/smoke gate stopping, tiny
  deterministic invariant rollout, baseline-structure smoke, search/validation
  split separation, optional TS1/TS2 gate selection, Pareto ranking, user
  preference weighting hooks, hidden seed redaction.
- Acceptance criteria: only promising candidates reach expensive gates; every
  gate writes structured artifacts and failure categories; component metrics
  include fill rate, service level, lost sales, inventory turns, working capital,
  runtime, memory, variance, VaR, CVaR, reproducibility, complexity, and
  maintainability when available.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_evaluator_cascade.py`;
  `uv run python -m pytest tests/regression/test_discovery_evaluator.py`;
  `uv run python -m pytest tests/performance/test_ts1_structure.py --collect-only`.
- Risks: turning hard failures into soft scores; keep governance failures as
  hard rejects.

### Phase 8: Analysis, Solution Memory, Promotion, Human Interaction

- Status: Completed.
- Goal: report every evaluated candidate, store every attempt, and strengthen
  promotion/human interaction.
- Completion evidence: `src/inventory_lab/discovery/analysis.py` and
  `solution_db.py` add offline analysis report generation and append-only
  solution memory; `inventory-lab discover-analyze` writes
  `analysis_summary.json`, per-candidate reports, `solution_database.jsonl`, and
  `solution_database_index.json` with hidden promotion seed redaction.
  `src/inventory_lab/discovery/human_interaction.py` and
  `inventory-lab discover-human-decision` add explicit accept/reject decision
  artifacts; `discover-plan-candidates --interactive` records human idea
  selection; `discover-run` now records Phase 8 analysis and solution-memory
  artifacts plus autonomous budget/stop-condition summaries. Phase 8 closeout
  passed focused analysis, human interaction, runner, Phase 7 promotion,
  selector/task-packet, seed-visibility, artifact, docs, lint, collection,
  whitespace, and CPU-safe broad regression validation.
- Files likely to change: new `analysis.py`, `solution_db.py`,
  `promotion.py`, `researcher_ui/agent_copilot.py`, `researcher_ui/app.py`,
  `src/inventory_lab/cli.py`, `tests/regression/test_discovery_analysis.py`,
  `tests/regression/test_discovery_human_interaction.py`.
- Tests to add: analysis report generation, better-score vs credible-improvement
  distinction, winners/losers/near misses/review rejects/static failures/timeouts
  /memory failures/reward-hacking attempts/interesting failures stored, hidden
  seed redaction, interactive idea selection, autonomous budgets and stop
  conditions, promotion requirements.
- Acceptance criteria: every candidate attempt has a solution database record;
  every evaluated candidate has a report or blocked report; champion promotion
  requires held-out evidence, baseline comparison, KPI guardrail review,
  artifacts, reproducibility, ablations, and human review.
- Validation commands: `uv run python -m pytest tests/regression/test_discovery_analysis.py`;
  `uv run python -m pytest tests/regression/test_discovery_phase7.py`;
  `uv run python scripts/check_discovery_docs.py`; closeout additionally passed
  `uv run python -m pytest --collect-only -q`,
  `uv run python -m ruff check src/ tests/`,
  `uv run python -m pytest -m "not gpu and not slow"`, and
  `git diff --check`.
- Risks: reports overclaiming or hidden user state becoming control logic; store
  evidence tier, missing evidence, user preferences, approvals, and stop
  conditions explicitly.

## 5. Security, Governance, And Seed Redaction

- Simulator source-of-truth rule: simulator owns transition dynamics,
  stochastic processes, feasibility, costs, rewards, and KPIs. NAT, prompts,
  selectors, UI, and reports consume artifacts only.
- No candidate simulator-semantic edits: candidate-local policy code/config is
  the default mutation boundary. Any state, decision, exogenous information,
  transition, objective, reward, cost, KPI, demand, lead-time, graph, or
  feasibility change is a simulator-modeling proposal requiring explicit human
  approval.
- Candidate action contract: candidates ultimately emit nonnegative tensors
  shaped `(B, |F|)` over eligible edge-SKU actions on the expected device.
- No hot-path agent calls: no LLM, NAT, network, filesystem logging, or agent
  call inside simulator, rollout, training, or evaluator hot paths.
- Hidden CPU sync prevention: reject `.cpu()`, `.numpy()`, `.item()`,
  `tolist()`, tensor truthiness, and tensor-to-Python conversion in
  rollout-facing candidate code.
- Side-effect limits: candidate code may write only under its candidate artifact
  directory and may not use network, subprocess, or unapproved filesystem
  surfaces.
- Seed separation: search, validation, and hidden promotion seeds remain
  distinct. Hidden promotion seed IDs, hidden stress paths, and per-seed
  promotion traces must never appear in prompts, reports, NAT traces, task
  packets, candidate-visible summaries, or candidate artifacts.
- Reproducibility: persist code/config hashes, prompt IDs, idea IDs, task packet
  IDs, lineage, review artifacts, score artifacts, analysis reports, seed split
  labels, hardware, commands, and human decisions.
- Auditability: NAT telemetry is operational evidence only. It may diagnose
  orchestration overhead, latency, token use, and failures, but simulator KPIs
  remain the authority for policy ranking and champion promotion.
