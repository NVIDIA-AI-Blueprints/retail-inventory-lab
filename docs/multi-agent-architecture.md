# Multi-Agent Architecture

This document is the technical appendix for NeMo Agent Toolkit (NAT) workflow
shape, diagrams, artifact contracts, and CLI/config integration notes.
Normative agent policy, remote model routing, NAT/OpenCode boundaries, and
fail-closed rules live in `docs/agent_roles_and_routing.md` and `docs/agent_governance.md`.
`PLAN.md` tracks development status.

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
    TP --> OJM[OpenCode job manifest]
    OJM --> OCH[Repo OpenCode harness]
    OCH --> C[Candidate artifact]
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
    T12[write_opencode_job_manifest]
    T13[record_opencode_run]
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
- Coding Task Packet Agent: writes `CodingTaskPacket` artifacts for the
  repo-owned OpenCode harness or a human-approved manual implementation path.
- Code Review Agent: uses `review_agent_profile:
  openai/openai/gpt-5.5` for agent-authored review material, proposes review
  findings, and invokes local review/static checks; it cannot waive hard gates.
- Evaluation Orchestrator: schedules local CLI evaluation commands and records
  gate intent; the evaluator owns actual rollout and scoring.
- Analysis Agent: writes candidate reports from score/review/artifact records.
- Promotion Drafter: drafts promotion packages for human review only.

## Model Profile Invariants

Canonical model-profile policy and exact OpenCode/code-review routing
requirements live in `docs/agent_roles_and_routing.md`, with governing rules in
`docs/agent_governance.md`. This appendix only describes where those profile
strings are recorded in NAT traces, manifests, run records, and review records.

## Placement And Boundaries

- Add NAT configs under `configs/discovery/nat/`: `base_models.yaml`,
  `suggest.yaml`, `plan_candidates.yaml`, `implement_candidate.yaml`,
  `analyze.yaml`, `promote.yaml`, and `discovery_loop.yaml`.
- Add strict NAT adapters under `src/inventory_lab/discovery/nat_tools.py`
  and `src/inventory_lab/discovery/nat_runner.py`; do not import NAT from
  simulator, training, rollout, evaluator hot paths, or baseline policies.
- Keep initial discovery storage local: JSON/JSONL under
  `artifacts/discovery/<run_id>/`.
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

Append-only archive artifacts are provenance, not direct LLM prompt input.
Bounded working context is defined by `DiscoveryEvidencePack` and
`DiscoveryContextPack` in
`docs/algorithmic-discovery/discovery-subsystem.md`; NAT workflows consume those
hash-addressed, seed-redacted packs instead of globbing raw historical archives.
Planning workflows receive a single
`candidate_evidence/candidate_evidence_pack.json` reference for prior candidate
memory. They do not pass unbounded per-candidate score or record paths as NAT
input artifact IDs.
Candidate-planning workflows now receive `context/context_pack.json` as the
single NAT planning input surface. The pack contains compact live-index idea
entries and references to candidate-evidence sections; traces and runner
manifests cite its `context_pack_hash` for audit.
Analysis workflows receive `analysis_evidence/analysis_evidence_pack.json` as
the single NAT analysis input surface. The pack contains bounded
`analysis_findings` and `recent_attempts` sections from candidate attempts and
solution memory; traces cite its `evidence_pack_hash` and do not list raw
full-history score, review, candidate-record, or solution-database artifacts as
NAT input IDs.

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
- Paths: immutable `ideas/<idea_id>.json`, plus a live `ideas/index.jsonl`
  catalog entry with lifecycle status, catalog visibility, replacement or
  supersession metadata, full-record persisted-byte hash, compact-summary hash,
  and inclusion reason. Planning reads the live index through `IdeaCatalog`
  rather than globbing all idea archives.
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
- Output contract: `expected_outputs.candidate_file` and
  `expected_outputs.candidate_metadata_file` are OpenCode workspace-root paths
  (`candidate.py`, `candidate_metadata.json`). `artifact_output_dir` is the
  run-dir-relative destination where the repo harness copies validated outputs
  after the workspace allowlist, redaction, static-scan, and hash checks pass.
- Seed redaction: candidate-visible packets must include no promotion seed IDs,
  hidden stress paths, or promotion per-seed traces.

### `OpenCodeJobManifest`

- Required: `schema_version`, `manifest_id`, `created_at`, `task_packet_id`,
  `prompt_hash`, `input_artifact_hashes`, `coding_agent_profile`, `run_dir`,
  `workspace_path`, `timeout_sec`, `command_template_hash`,
  `redaction_status`, `required_outputs`, `allowed_output_paths`,
  `validation_intent`, `opencode_session_output_required`.
- Optional: `output_hashes` is empty before execution and populated only after
  the manifest is finalized with passed redaction.
- Model profile: `coding_agent_profile` must be the exact string
  `openai/openai/gpt-5.5`.
- Paths: `<run_dir>/opencode/jobs/opencode_job_<task_packet_id>.json` unless a
  registered NAT payload supplies an explicit manifest artifact id.
- Seed redaction: manifests may reference only candidate-visible prompt and
  task-packet artifacts; hidden promotion seed IDs, hidden stress paths,
  credentials, and candidate-invisible paths are forbidden.

### `OpenCodeRunRecord`

- Required: `schema_version`, `run_record_id`, `manifest_id`,
  `task_packet_id`, `prompt_hash`, `input_artifact_hashes`,
  `coding_agent_profile`, `run_dir`, `workspace_path`, `timeout_sec`,
  `command_template_hash`, `redaction_status`, `status`, `started_at`,
  `completed_at`, `run_log_path`, `file_hash_manifest_path`,
  `opencode_session_output_reference`, `opencode_session_output_hash`,
  `validation_intent`.
- Optional: `exit_code`, `timeout_exceeded`, `accepted_output_paths`,
  `output_hashes`, `output_summary`, `failure_category`, `failure_reason`.
  Succeeded runs require `exit_code=0`, `timeout_exceeded=false`,
  `redaction_status=passed`, non-empty accepted outputs and hashes, and a
  matching `output_summary`.
- Model profile: `coding_agent_profile` must remain
  `openai/openai/gpt-5.5`.
- Paths: `<run_dir>/opencode/runs/<run_record_id>.json`, plus
  harness-captured logs and the accepted output summary when present.
- Failure behavior: nonzero exits, missing outputs, forbidden imports, path
  traversal, symlinks, hidden seed leaks, source-tree side effects, or model
  mismatch fail closed.

### `CandidateWorkspaceOutputSummary`

- Required: `schema_version`, `output_summary_id`, `task_packet_id`,
  `prompt_hash`, `input_artifact_hashes`, `coding_agent_profile`, `run_dir`,
  `workspace_path`, `timeout_sec`, `command_template_hash`,
  `redaction_status`, `candidate_module_path`, `candidate_metadata_path`,
  `run_log_path`, `file_hash_manifest_path`,
  `opencode_session_output_reference`, `opencode_session_output_hash`,
  `validation_intent`, `accepted_output_paths`, `output_hashes`.
- Model profile: `coding_agent_profile` must remain
  `openai/openai/gpt-5.5`.
- Paths: summary JSON at `<run_dir>/opencode/runs/<output_summary_id>.json`;
  copied accepted outputs under the task packet's `artifact_output_dir` before
  local review and evaluator handoff.

### Candidate Implementation Provenance

- Agent-authored candidate metadata must include `implementation_provenance`
  before evaluation. Required fields are `task_packet_hash`, `prompt_hash`,
  `source_diff_hash`, `output_summary_hash`, `review_status`, and
  `accepted_rejected_reason`.
- The metadata also records relative artifact paths for the OpenCode job
  manifest, run record, output summary, and deterministic review record.
- Evaluation fails closed unless the OpenCode manifest, run record, output
  summary, copied candidate outputs, and accepted review record are present,
  schema-valid, redaction-passed, hash-consistent, and tied to the same task
  packet and prompt hash.

### `ReviewRecord`

- Required: `schema_version`, `review_id`, `created_at`, `candidate_id`,
  `task_packet_id`, `review_status`, `check_results`, `failure_categories`,
  `candidate_metadata_complete`, `no_simulator_semantic_changes`,
  `no_evaluator_loopholes`, `no_hidden_seed_access`, `no_hidden_cpu_sync`,
  `side_effect_boundary_status`, `reviewed_artifact_paths`.
- Optional: `review_agent_profile`, `static_findings`, `human_notes`,
  `repair_recommendation`, `waiver_request_id` for explicit simulator-modeling
  phases only.
- Model profile: when agent-authored review material is present,
  `review_agent_profile` must be `openai/openai/gpt-5.5`.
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

### `inventory-lab discover-implement-candidate`

- Inputs: discovery config, run directory, task packet ID or path, mandatory
  `implement_candidate.yaml` NAT workflow config, OpenCode executable/config
  settings, and credential variable names from config or environment.
- Outputs: `OpenCodeJobManifest`, `OpenCodeRunRecord`,
  `CandidateWorkspaceOutputSummary`, harness logs, accepted candidate files, and
  succeeded NAT traces.
- Failure behavior: missing NAT, missing OpenCode, invalid traces, failed
  redaction, model-profile mismatch, non-allowlisted outputs, source-tree side
  effects, invalid metadata, hidden seed leaks, missing candidate artifacts, or
  missing accepted deterministic review artifacts exit nonzero. Native
  heuristic candidate generation is not a fallback path.

### `inventory-lab discover-review`

- Inputs: candidate artifact path or ID, discovery config, task packet ID,
  output/run directory.
- Outputs: `ReviewRecord`, static scan details, metadata validation details,
  optional repair recommendation.
- Failure behavior: hard-check failures exit nonzero, write review artifacts,
  and do not run simulation.

### `inventory-lab discover-run`

- Inputs: existing discovery config, output run directory, automation policy
  (`enabled`, `automation_level`, candidate/wall-clock/GPU budgets, batch size,
  planning interval, and stop conditions), worker budget, mandatory NAT workflow
  config, user preferences. Promotion permissions remain fail-closed and false
  by default.
- Outputs: existing runner artifacts plus ideas, selector decisions, prompts,
  task packets, reviews, gate records, analysis reports, solution database, NAT
  traces.
- Failure behavior: candidate-level failures are stored and do not abort the run
  unless stop conditions require it; expensive gates receive only promising
  candidates. Agent-authored artifacts still require succeeded NAT traces and
  schema-valid outputs.

### `inventory-lab discover-analyze`

- Inputs: run directory, candidate IDs or `--all-evaluated`, mandatory NAT
  workflow for agent-authored analysis, and the run-local bounded
  `analysis_evidence/analysis_evidence_pack.json` built from selected candidate
  attempts plus existing solution records.
- Outputs: `AnalysisReport` JSON/Markdown per candidate and run-level summaries
  of winners, losers, near misses, review rejects, static failures, timeouts,
  memory failures, reward-hacking attempts, and interesting failures.
- Failure behavior: NAT unavailable, missing analysis traces, non-succeeded
  traces, missing or hash-mismatched analysis evidence pack, failed redaction,
  raw full-history artifacts passed as NAT inputs, missing solution-memory
  outputs, or schema-invalid reports exit nonzero.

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

Canonical simulator source-of-truth rules, MDP modeling boundaries, seed
separation, hidden-promotion redaction, hot-path restrictions, and validation
expectations live in `docs/agent_governance.md`. Canonical agent policy,
model-routing requirements, NAT/OpenCode boundaries, and fail-closed behavior
live in `docs/agent_roles_and_routing.md`. This appendix applies those rules to the technical
artifact shapes above rather than redefining them.
