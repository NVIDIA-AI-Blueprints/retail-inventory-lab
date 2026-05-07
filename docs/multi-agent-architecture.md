# Multi-Agent Architecture

This document captures the mandatory NeMo Agent Toolkit (NAT) and multi-agent
architecture for offline algorithmic discovery. `PLAN.md` tracks development
status; this file keeps the diagram, artifact contracts, CLI integration ideas,
and governance boundaries in one reference.

Repo anchors:

- `docs/algorithmic-discovery/discovery-subsystem.md` is the canonical discovery
  subsystem contract.
- `docs/agent_governance.md` is the canonical agent governance entrypoint.
- Seed split configs remain under `configs/discovery/seeds/`.

## Target NAT Architecture

Add NAT as the mandatory offline orchestration layer for discovery agent
workflows around the existing discovery evaluator, runner, artifact browser, and
promotion package flow. NAT may propose ideas, select hypothesis cards, build
prompts, create coding task packets, request local review/evaluation, write
reports, and draft promotion material. It must not run in simulator, rollout,
training, or evaluator hot paths.

NAT assumptions checked against current NVIDIA docs:

- YAML workflows use `functions`, `llms`, `workflow`, and optional `general` and
  `eval` sections:
  <https://docs.nvidia.com/nemo/agent-toolkit/latest/build-workflows/workflow-configuration.html>
- Functions/tools use Pydantic-validated schemas, and agents are functions:
  <https://docs.nvidia.com/nemo/agent-toolkit/latest/build-workflows/functions-and-function-groups/functions.html>
- Workflows can be run through `nat run --config_file ...` or the Python API:
  <https://docs.nvidia.com/nemo/agent-toolkit/latest/reference/cli.html>

```mermaid
flowchart TD
  H[Human researcher] --> CLI[Discovery CLI]
  H --> UI[Researcher UI / artifact browser]
  CLI --> Store[(Local JSON/JSONL artifacts)]
  UI --> Store

  Store --> BEP[BaselineEvidencePack]
  BEP --> NAT[NAT discovery workflow]

  subgraph NAT[NAT offline multi-agent loop]
    BS[Baseline Steward] --> HA[Hypothesis Agent]
    HA --> SA[Selector Agent]
    SA --> PA[Prompt Agent]
    PA --> TP[Coding Task Packet Agent]
    TP --> C[External coding agent or human]
    C --> RA[Code Review Agent]
    RA --> EO[Evaluation Orchestrator]
    EO --> AA[Analysis Agent]
    AA --> SA
    AA --> PD[Promotion Drafter]
  end

  subgraph Tools[NAT functions/tools]
    T1[read_redacted_artifacts]
    T2[write_idea_record]
    T3[select_hypotheses]
    T4[combine_ideas]
    T5[write_prompt_artifact]
    T6[write_task_packet]
    T7[run_review_gate]
    T8[schedule_evaluation_command]
    T9[write_analysis_report]
    T10[draft_promotion_package]
    T11[write_nat_trace]
  end

  NAT --> Tools --> Store
  Store --> Ideas[ideas/*.json]
  Store --> Packets[task_packets/*.json]
  Store --> Reviews[reviews/*.json]
  Store --> Scores[evaluations/*/score.json]
  Store --> Reports[analysis/*]
  Store --> DB[solution_database.jsonl]
  Store --> Traces[nat/traces/*.jsonl]

  EO --> Cascade[Evaluator cascade]
  subgraph Cascade[Progressive simulator-backed gates]
    G1[1 static scan + metadata]
    G2[2 import/API smoke]
    G3[3 tiny deterministic invariant rollout]
    G4[4 baseline_structure smoke]
    G5[5 search ranking with CRN where appropriate]
    G6[6 validation ranking]
    G7[7 optional TS1/TS2 stress]
    G8[8 hidden promotion seeds/scenarios]
    G9[9 champion bakeoff + KPI decomposition + human review]
    G1 --> G2 --> G3 --> G4 --> G5 --> G6 --> G7 --> G8 --> G9
  end

  Cascade --> Sim[Simulator source of truth]
  Sim --> Scores
  G8 -. redacted aggregate only .-> Reports
  PD --> H
```

## Placement And Boundaries

- Add NAT configs under `configs/discovery/nat/`: `base_models.yaml`,
  `suggest.yaml`, `plan_candidates.yaml`, `analyze.yaml`, `promote.yaml`, and
  `discovery_loop.yaml`.
- Add strict NAT adapters under `src/inventory_lab/discovery/nat_tools.py`
  and `src/inventory_lab/discovery/nat_runner.py`; do not import NAT from
  simulator, training, rollout, evaluator hot paths, or baseline policies.
- Keep Phase 1 storage local: JSON/JSONL under `artifacts/discovery/<run_id>/`.
  No external database, network service, or production NAT deployment is needed.
- Discovery agent commands invoke the configured NAT workflow executor and fail
  closed when live NAT execution, required traces, redaction checks, or output
  artifact validation fails. There is no `--nat` mode flag and no local/native
  generation fallback for agent artifacts.

NAT trace/audit records must include `trace_id`, `agent_role`, `model_profile`,
`endpoint_class`, `workflow_config_path`, `function_name`, `input_artifact_ids`,
`output_artifact_ids`, `proposed_command_or_task`, `permissions`, `status`,
`timestamp`, `prompt_hash`, `response_hash`, and `redaction_status`. Store raw
prompts/responses only as separate artifacts after seed-leak scans pass.

## Data Models And Artifacts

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

## CLI And Config Integration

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

- Inputs: run directory or baseline pack, idea budget, optional workflow config
  override, user preferences.
- Outputs: `IdeaRecord` files, `ideas/index.jsonl`, succeeded NAT traces.
- Failure behavior: NAT unavailable, missing required tool traces, non-succeeded
  traces, failed redaction, or schema-invalid ideas exit nonzero.

### `inventory-lab discover-plan-candidates`

- Inputs: run directory, idea IDs or selector query, baseline pack ID, budget,
  allowed mutation surface, optional `--interactive`, optional compatible
  combination flag.
- Outputs: `SelectorDecision`, combination records, prompt artifacts,
  `CodingTaskPacket` artifacts, ablation plans for combinations.
- Failure behavior: NAT unavailable, missing required selector/prompt/task
  traces, non-succeeded traces, failed redaction, or schema-invalid artifacts
  exit nonzero; local selector, prompt, and task-packet generation is not a
  fallback path.

### `inventory-lab discover-review`

- Inputs: candidate artifact path or ID, discovery config, task packet ID,
  output/run directory.
- Outputs: `ReviewRecord`, static scan details, metadata validation details,
  optional repair recommendation.
- Failure behavior: hard-check failures exit nonzero, write review artifacts,
  and do not run simulation.

### `inventory-lab discover-run`

- Inputs: existing discovery config, output run directory, candidate budget,
  worker budget, mandatory NAT workflow config, stop conditions, user preferences.
- Outputs: existing runner artifacts plus ideas, selector decisions, prompts,
  task packets, reviews, gate records, analysis reports, solution database, NAT
  traces.
- Failure behavior: candidate-level failures are stored and do not abort the run
  unless stop conditions require it; expensive gates receive only promising
  candidates. Agent-authored artifacts still require succeeded NAT traces and
  schema-valid outputs.

### `inventory-lab discover-analyze`

- Inputs: run directory, candidate IDs or `--all-evaluated`, mandatory NAT
  workflow for agent-authored analysis.
- Outputs: `AnalysisReport` JSON/Markdown per candidate and run-level summaries
  of winners, losers, near misses, review rejects, static failures, timeouts,
  memory failures, reward-hacking attempts, and interesting failures.
- Failure behavior: NAT unavailable, missing analysis traces, non-succeeded
  traces, failed redaction, missing solution-memory outputs, or schema-invalid
  reports exit nonzero.

### `inventory-lab discover-promote`

- Inputs: run directory, candidate node ID, validation commands, risks,
  mandatory NAT drafting workflow when promotion drafting is requested.
- Outputs: existing `champion_review.json` and `champion_pr.md`, plus succeeded
  promotion-drafter trace.
- Failure behavior: blocks without held-out evidence, baseline comparison, KPI
  guardrail review, artifacts, reproducibility, ablations, human review, or a
  succeeded promotion-drafter NAT trace.

Config changes:

- Extend `configs/discovery/baseline.yaml` additively with
  `selector`, `idea_generation`, `prompting`, `task_packets`,
  `solution_database`, `human_interaction`, and `nat` sections.
- Add `configs/discovery/nat/*.yaml`.
- NAT dependency is required for discovery agent commands; simulator, rollout,
  training, evaluator, and baseline paths remain NAT-free.

## Security, Governance, And Seed Redaction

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
# NAT-Orchestrated Multi-Agent Architecture

This document defines the target NeMo Agent Toolkit (NAT) architecture for
offline inventory-control algorithm discovery. The tracking plan lives in
`PLAN.md`.

## Scope

NAT is the mandatory orchestration layer for discovery agent workflows around
the existing discovery evaluator, runner, artifact browser, and promotion
package flow. NAT may propose ideas, select hypothesis cards, build prompts,
create coding task packets, request local review/evaluation, write reports, and
draft promotion material. It must not run in simulator, rollout, training, or
evaluator hot paths.

Repo anchors:

- Keep this architecture aligned with
  `docs/algorithmic-discovery/discovery-subsystem.md`.
- Seed split configs remain under `configs/discovery/seeds/`.
- Discovery artifacts remain local JSON/JSONL for the first implementation.

NAT assumptions checked against current NVIDIA docs:

- YAML workflows use `functions`, `llms`, `workflow`, and optional `general` and
  `eval` sections:
  <https://docs.nvidia.com/nemo/agent-toolkit/latest/build-workflows/workflow-configuration.html>
- Functions/tools use Pydantic-validated schemas, and agents are functions:
  <https://docs.nvidia.com/nemo/agent-toolkit/latest/build-workflows/functions-and-function-groups/functions.html>
- Workflows can be run through `nat run --config_file ...` or the Python API:
  <https://docs.nvidia.com/nemo/agent-toolkit/latest/reference/cli.html>

## Diagram

```mermaid
flowchart TD
  H[Human researcher] --> CLI[Discovery CLI]
  H --> UI[Researcher UI / artifact browser]
  CLI --> Store[(Local JSON/JSONL artifacts)]
  UI --> Store

  Store --> BEP[BaselineEvidencePack]
  BEP --> NAT[NAT discovery workflow]

  subgraph NAT[NAT offline multi-agent loop]
    BS[Baseline Steward] --> HA[Hypothesis Agent]
    HA --> SA[Selector Agent]
    SA --> PA[Prompt Agent]
    PA --> TP[Coding Task Packet Agent]
    TP --> C[External coding agent or human]
    C --> RA[Code Review Agent]
    RA --> EO[Evaluation Orchestrator]
    EO --> AA[Analysis Agent]
    AA --> SA
    AA --> PD[Promotion Drafter]
  end

  subgraph Tools[NAT functions/tools]
    T1[read_redacted_artifacts]
    T2[write_idea_record]
    T3[select_hypotheses]
    T4[combine_ideas]
    T5[write_prompt_artifact]
    T6[write_task_packet]
    T7[run_review_gate]
    T8[schedule_evaluation_command]
    T9[write_analysis_report]
    T10[draft_promotion_package]
    T11[write_nat_trace]
  end

  NAT --> Tools --> Store
  Store --> Ideas[ideas/*.json]
  Store --> Packets[task_packets/*.json]
  Store --> Reviews[reviews/*.json]
  Store --> Scores[evaluations/*/score.json]
  Store --> Reports[analysis/*]
  Store --> DB[solution_database.jsonl]
  Store --> Traces[nat/traces/*.jsonl]

  EO --> Cascade[Evaluator cascade]
  subgraph Cascade[Progressive simulator-backed gates]
    G1[1 static scan + metadata]
    G2[2 import/API smoke]
    G3[3 tiny deterministic invariant rollout]
    G4[4 baseline_structure smoke]
    G5[5 search ranking with CRN where appropriate]
    G6[6 validation ranking]
    G7[7 optional TS1/TS2 stress]
    G8[8 hidden promotion seeds/scenarios]
    G9[9 champion bakeoff + KPI decomposition + human review]
    G1 --> G2 --> G3 --> G4 --> G5 --> G6 --> G7 --> G8 --> G9
  end

  Cascade --> Sim[Simulator source of truth]
  Sim --> Scores
  G8 -. redacted aggregate only .-> Reports
  PD --> H
```

## NAT Roles

- Baseline Steward: validates baseline evidence and writes redacted baseline
  summaries.
- Hypothesis Agent: writes `IdeaRecord` artifacts only; no code patches.
- Selector Agent: writes `SelectorDecision` with exploration/exploitation,
  Pareto, diversity, near-miss, failure, champion, and user-preference context.
- Prompt Agent: writes versioned prompt artifacts from approved input artifact
  IDs.
- Coding Task Packet Agent: writes `CodingTaskPacket` for a coding agent or
  human to implement candidate-local code/config.
- Code Review Agent: proposes review findings and invokes local review/static
  checks; it cannot waive hard gates.
- Evaluation Orchestrator: schedules local CLI evaluation commands and records
  gate intent; the evaluator owns actual rollout and scoring.
- Analysis Agent: writes candidate reports from score/review/artifact records.
- Promotion Drafter: drafts promotion packages for human review only.

## Config And Code Placement

- NAT configs live under `configs/discovery/nat/`: `base_models.yaml`,
  `suggest.yaml`, `plan_candidates.yaml`, `analyze.yaml`, `promote.yaml`, and
  `discovery_loop.yaml`.
- Strict NAT adapters live under `src/inventory_lab/discovery/nat_tools.py`
  and `src/inventory_lab/discovery/nat_runner.py`.
- NAT must not be imported from simulator, training, rollout, evaluator hot
  paths, or baseline policies.
- Phase 1 storage stays local under `artifacts/discovery/<run_id>/`.
- Discovery agent commands use the real NAT workflow executor by default. Tests
  may mock the executor, but mocked success must still write schema-valid
  artifacts and `status=succeeded` traces for every required workflow step.

## Trace And Audit

Every NAT trace record must include:

- `trace_id`
- `agent_role`
- `model_profile`
- `endpoint_class`
- `workflow_config_path`
- `function_name`
- `input_artifact_ids`
- `output_artifact_ids`
- `proposed_command_or_task`
- `permissions`
- `status`
- `timestamp`
- `prompt_hash`
- `response_hash`
- `redaction_status`

Store raw prompts and model responses only as separate artifacts after seed-leak
scans pass. Hidden promotion seed IDs, hidden stress paths, and per-seed
promotion traces must never be written to candidate-visible artifacts, prompt
artifacts, analysis reports, or NAT traces.
