# Multi-Agent Architecture

This document is the technical appendix for `inventory-lab` discovery agent
workflow shape. Deep Agents is the approved migration target for the production
agent runtime. The current implemented sequence still uses legacy NAT workflows
and the OpenCode candidate harness until later migration phases replace those
runtime-specific surfaces behind repo-owned contracts.

Normative agent policy, the canonical agent roster, remote model routing,
target Deep Agents boundaries, legacy NAT/OpenCode compatibility boundaries,
and fail-closed rules live in
`docs/agent_roles_and_routing.md` and `docs/agent_governance.md`. The runnable
discovery command sequence lives in `README.md` under "Discovery Workflow".
`PLAN.md` tracks development status.

Repo anchors:

- `README.md` "Discovery Workflow" is the operator-facing runnable command
  sequence and is consumed verbatim by
  `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`.
- `docs/agent_roles_and_routing.md` is the canonical roster of runtime
  discovery agents (functional job, inputs, outputs, tools, model profile, and
  the CLI command plus the current legacy workflow that triggers each agent).
- `docs/algorithmic-discovery/discovery-subsystem.md` is the canonical
  discovery subsystem contract.
- `docs/agent_governance.md` is the canonical agent governance entrypoint.
- Seed split configs remain under `configs/discovery/seeds/`.

## Target Agent Runtime Direction

Deep Agents is the approved migration target for offline discovery agent
workflows around the existing discovery evaluator, runner, artifact browser,
and promotion package flow. The target architecture uses a configured
agent-runtime executor, explicit supervisor/subagent specs, deny-by-default
permissions, repo-owned custom tools, backend route policy, and local
`AgentTraceRecord` artifacts. Agent workflows may propose ideas, select
hypothesis cards, build prompts, create coding task packets, prepare
candidate-harness manifests, draft review records, record evaluator command
intent, write analysis reports, and draft promotion material. They must not run
in simulator, rollout, training, or evaluator hot paths, and they never issue
evaluator scores.

Current implementation note: until later phases introduce runtime-neutral
contracts and Deep Agents execution, the legacy production path remains NAT plus
the repo-owned OpenCode candidate harness. The legacy details below describe the
current compatibility path; they are not the target architecture.

Deep Agents safety caveats that shape the target design:

- Filesystem permissions must be explicit and deny-by-default.
- Filesystem permissions apply only to built-in filesystem tools; every
  repo-owned custom tool must enforce redaction, artifact, path, permission,
  mutation, and seed-visibility policy internally.
- Shell, MCP, and web tools are not production discovery or candidate-coding
  tools.
- Candidate coding must use a controlled candidate workspace and a
  repo-owned candidate harness; the agent runtime is not a simulator,
  evaluator, baseline, seed, reward, cost, KPI, graph/config, or promotion
  authority.

## Legacy NAT Compatibility Architecture

NAT is the current legacy offline orchestration layer for discovery agent
workflows around the existing discovery evaluator, runner, artifact browser,
and promotion package flow. NAT may propose ideas, select hypothesis cards,
build prompts, create coding task packets, prepare OpenCode job manifests,
draft review records, record evaluator command intent, write analysis reports,
and draft promotion material. It must not run in simulator, rollout, training,
or evaluator hot paths, and it never writes candidate source code directly or
issues evaluator scores.

NAT assumptions checked against current NVIDIA docs:

- YAML workflows use `functions`, `llms`, `workflow`, and optional `general` and
  `eval` sections:
  <https://docs.nvidia.com/nemo/agent-toolkit/latest/build-workflows/workflow-configuration.html>
- Functions/tools use Pydantic-validated schemas, and agents are functions:
  <https://docs.nvidia.com/nemo/agent-toolkit/latest/build-workflows/functions-and-function-groups/functions.html>
- Workflows can be run through `nat run --config_file ...` or the Python API:
  <https://docs.nvidia.com/nemo/agent-toolkit/latest/reference/cli.html>

The end-to-end picture, with discovery CLI commands as the operator-facing
entry points, the NAT workflow configs they invoke, the runtime agents those
workflows execute (in order), and the simulator-owned evaluator that turns
candidates into ranking evidence:

```mermaid
flowchart TD
  H[Human researcher] --> CLI[Discovery CLI]
  H --> UI[Researcher UI / artifact browser / Discovery Loop Console]
  CLI --> Store[(Local JSON/JSONL artifacts under artifacts/discovery/&lt;run_id&gt;/)]
  UI --> Store

  CLI --> PRE[discover-contract-check<br/>offline preflight, no agents]
  CLI --> BASE[discover-baseline<br/>NAT-free baseline evidence pack]
  BASE --> Store

  Store --> SUG[discover-suggest<br/>nat/suggest.yaml]
  Store --> PLAN[discover-plan-candidates<br/>nat/plan_candidates.yaml]
  Store --> IMP[discover-implement-candidate<br/>nat/implement_candidate.yaml]
  Store --> REV[discover-review<br/>code_review_agent LLM only]
  Store --> RUN[discover-run<br/>nat/discovery_loop.yaml]
  Store --> TRN[discover-trainable-checkpoint<br/>evaluator-owned training]
  Store --> ANA[discover-analyze<br/>nat/analyze.yaml]
  Store --> TS2[discover-ts2-pass-through<br/>simulator-owned evaluator]
  Store --> FIN[discover-final-report<br/>artifact-bound, no agents]
  Store --> PRO[discover-promote<br/>nat/promote.yaml]

  subgraph NAT[NAT offline multi-agent execution]
    direction TB
    BS[Baseline Steward] --> HA[Hypothesis Agent]
    HA --> SA[Selector Agent]
    SA --> PA[Prompt Agent]
    PA --> TP[Coding Task Packet Agent]
    TP --> CIA[Candidate Implementation Agent]
    CIA --> OJM[OpenCodeJobManifest]
    OJM --> OCH[Repo-owned OpenCode harness<br/>controlled candidate workspace]
    OCH --> COUT[Accepted candidate.py + candidate_metadata.json]
    COUT --> RA[Code Review Agent]
    RA --> EO[Evaluation Orchestrator<br/>command_intent only]
    EO --> EVAL[Simulator-owned evaluator<br/>cascade + KPI scoring]
    EVAL --> AA[Analysis Agent]
    AA -.feedback.-> SA
    AA --> PD[Promotion Drafter]
  end

  SUG --> NAT
  PLAN --> NAT
  IMP --> NAT
  REV --> NAT
  RUN --> NAT
  ANA --> NAT
  PRO --> NAT

  TRN --> EVAL
  TS2 --> EVAL

  NAT --> Store
  EVAL --> Store
  Store --> Reports[analysis/*, final_report/*, champion_review.json, champion_pr.md]
  PD --> H
  FIN --> H

  subgraph Cascade[Simulator-backed evaluator cascade]
    direction TB
    G1[1 static scan + metadata]
    G2[2 import/API smoke]
    G3[3 tiny deterministic invariant rollout]
    G4[4 baseline_structure smoke]
    G5[5 TS1 search ranking with CRN]
    G6[6 TS1 validation ranking]
    G7[7 optional TS1/TS2 stress]
    G8[8 hidden promotion seeds/scenarios]
    G9[9 champion bakeoff + KPI decomposition + human review]
    G1 --> G2 --> G3 --> G4 --> G5 --> G6 --> G7 --> G8 --> G9
  end
  EVAL --> Cascade
  G8 -. redacted aggregate only .-> AA
```

Solid arrows are normative artifact and control flow. The dashed arrow from
`Analysis Agent` back to `Selector Agent` captures the outer-loop feedback that
`discover-run` automates by reusing `nat/discovery_loop.yaml` and updated
solution memory across iterations. The dashed arrow from gate 8 to the Analysis
Agent emphasises that hidden promotion details reach analysis only as redacted
aggregate summaries; raw hidden-seed traces never enter agent inputs.

## End-to-End Workflow Sequence

This section is the canonical mapping from each discovery CLI command to the
NAT workflow it invokes and the agents that workflow executes, in order. It is
the appendix to `README.md` "Discovery Workflow" and to the agent roster in
`docs/agent_roles_and_routing.md`. The runnable command order itself is the
fenced bash block in `README.md`; this section explains what runs inside each
command.

### Discovery smoke tier

1. `inventory-lab discover-contract-check` - offline preflight. No NAT
   workflow. No runtime agents. Produces
   `artifacts/discovery/contract_checks/ts1_contract_preflight.json`.
2. `inventory-lab discover-review --candidate builtin:no_order
   --task-packet-id legacy_direct_evaluate` - exercises the Code Review Agent
   path against a trusted built-in candidate. Agents executed: Code Review
   Agent only.
3. `inventory-lab discover-evaluate --gate baseline_smoke --single-gate` -
   cheap simulator smoke gate. No NAT workflow. No runtime agents. The
   simulator-owned evaluator writes `score.json` and `candidate_record.json`.

### TS1 10-NN study sequence

4. `inventory-lab discover-baseline` - NAT-free. Writes
   `baseline/baseline_evidence_pack.json`, baseline `score.json`, resolved
   config, and a redacted prompt-visible summary. No runtime agents.
5. `inventory-lab discover-suggest`
   (`configs/discovery/nat/suggest.yaml`) executes, in order:
   1. **Baseline Steward** runs `read_redacted_artifacts` on the baseline
      evidence pack and discovery config, producing a
      `redacted_artifact_summary`. (In `suggest.yaml` the steward step binds
      to the `hypothesis_agent` LLM; in the loop/analyze/promote workflows it
      uses the `steward` profile.)
   2. **Hypothesis Agent** runs `write_idea_record`, materialising immutable
      `ideas/<idea_id>.json` archives and live-index entries in
      `ideas/index.jsonl`.
6. `inventory-lab discover-plan-candidates`
   (`configs/discovery/nat/plan_candidates.yaml`) executes, in order:
   1. **Selector Agent** runs `read_redacted_artifacts` over the bounded
      `context/context_pack.json`.
   2. **Selector Agent** runs `select_hypotheses`, writing
      `selector/selector_decision_<timestamp>.json`.
   3. **Prompt Agent** runs `write_prompt_artifact`, writing
      `prompts/<prompt_id>.md` and `prompts/<prompt_id>.json`.
   4. **Coding Task Packet Agent** runs `write_task_packet`, writing
      `task_packets/<task_packet_id>.json`.
7. `inventory-lab discover-implement-candidate`
   (`configs/discovery/nat/implement_candidate.yaml`) executes, in order:
   1. **Candidate Implementation Agent** runs
      `prepare_opencode_job_manifest`, writing
      `<run_dir>/opencode/jobs/opencode_job_<task_packet_id>.json`.
   2. The repo-owned **OpenCode harness** then runs `openai/openai/gpt-5.5`
      inside a controlled candidate workspace, validates outputs against the
      packet's allowlist, performs redaction and static scans, copies accepted
      files into the task packet's `artifact_output_dir`, and writes
      `OpenCodeRunRecord` and `CandidateWorkspaceOutputSummary` records. The
      harness is the only sanctioned execution path; NAT itself never runs
      shell commands or writes candidate code.
   3. **Code Review Agent** (invoked through the same command) runs
      `write_review_record`, producing a deterministic `reviews/<review_id>.json`
      whose `review_agent_profile` is exactly `openai/openai/gpt-5.5`.
8. `inventory-lab discover-trainable-checkpoint` - evaluator-owned training
   stage. No NAT workflow. No runtime agents. Trains one checkpoint-backed
   neural candidate, writes
   `trainable_checkpoints/<candidate_id>/workflow.json`, the reusable
   `checkpoint_candidate.py`, and updates `candidate_store.json`,
   `experiment_tree.json`, `automated_review.json`, and
   `candidate_evidence/candidate_evidence_pack.json`.
9. `inventory-lab discover-run`
   (`configs/discovery/nat/discovery_loop.yaml`) is the artifact-backed outer
   loop. Per iteration it executes, in order:
   1. **Baseline Steward** runs `read_redacted_artifacts`
      (`gather_loop_context`).
   2. **Hypothesis Agent** runs `write_idea_record` (`propose_ideas`).
   3. **Selector Agent** runs `select_hypotheses`
      (`select_candidate_plan`).
   4. **Prompt Agent** runs `write_prompt_artifact`
      (`write_candidate_prompt`).
   5. **Coding Task Packet Agent** runs `write_task_packet`
      (`write_coding_task_packet`).
   6. **Code Review Agent** runs `write_review_record`
      (`review_candidate_code`).
   7. **Evaluation Orchestrator** runs `schedule_evaluation_command`
      (`schedule_candidate_evaluation`), writing a `command_intent` artifact
      only. The simulator-owned evaluator performs the actual rollout and
      scoring.
   8. **Analysis Agent** runs `write_analysis_report`
      (`draft_candidate_analysis`).
10. `inventory-lab discover-analyze`
    (`configs/discovery/nat/analyze.yaml`) executes, in order, against
    retained candidates and the run-local
    `analysis_evidence/analysis_evidence_pack.json`:
    1. **Baseline Steward** runs `read_redacted_artifacts`
       (`summarize_evidence`). The workflow YAML labels this step's
       `agent_role` as `analysis_agent` for execution purposes; the
       redaction-boundary role it plays is the Baseline Steward role per
       `docs/agent_roles_and_routing.md`.
    2. **Analysis Agent** runs `write_analysis_report` (`draft_analysis`).

### TS2 pass-through, final report, and promotion sequence

11. `inventory-lab discover-ts2-pass-through` - simulator-owned evaluator
    over every TS1-passing NN candidate, or records typed artifact-backed
    exclusions. No NAT workflow. No runtime agents.
12. Optional repeat of `inventory-lab discover-run --gate held_out_promotion
    --single-gate` for held-out promotion-status evidence, followed by another
    `inventory-lab discover-analyze` invocation to refresh solution memory.
13. `inventory-lab discover-promote`
    (`configs/discovery/nat/promote.yaml`) executes, in order:
    1. **Baseline Steward** runs `read_redacted_artifacts` over
       `promotion_state`, `analysis_report`, and `gate_summary`
       (`summarize_promotion_evidence`). The workflow YAML labels this
       step's `agent_role` as `promotion_drafter` for execution purposes; the
       redaction-boundary role it plays is the Baseline Steward role per
       `docs/agent_roles_and_routing.md`.
    2. **Promotion Drafter** runs `draft_promotion_package`
       (`draft_human_review_material`), writing prose-only champion-review
       and PR draft material. The deterministic `champion_review.json` and
       `champion_pr.md` are inventory-lab-owned and populated alongside the
       drafter trace. Promotion remains human-reviewed.
14. `inventory-lab discover-final-report` - artifact-bound report generator.
    No NAT workflow. No runtime agents. Writes
    `final_report/final_findings_report.json` and
    `final_report/final_findings_report.md` with a `winner_found`,
    `completed_no_winner`, `completed_no_ts1_passers`,
    `completed_no_ts2_passers`, `blocked_environment`, or
    `blocked_artifact_contract` classification.

### Agent-to-CLI matrix

The following table is the per-CLI view of the same sequence. It mirrors the
"Agent-to-CLI mapping" table in `docs/agent_roles_and_routing.md`; this
appendix is responsible for keeping the two views consistent. Where this table
and the agent-routing table disagree, the agent-routing table wins.

| CLI command | NAT workflow | Agents invoked (in order) |
| --- | --- | --- |
| `discover-contract-check` | none (offline preflight) | n/a |
| `discover-baseline` | none (NAT-free baseline evidence build) | n/a |
| `discover-evaluate` | none (simulator-owned evaluator) | n/a |
| `discover-suggest` | `nat/suggest.yaml` | Baseline Steward -> Hypothesis Agent |
| `discover-plan-candidates` | `nat/plan_candidates.yaml` | Selector Agent (read) -> Selector Agent (decide) -> Prompt Agent -> Coding Task Packet Agent |
| `discover-implement-candidate` | `nat/implement_candidate.yaml` | Candidate Implementation Agent -> OpenCode harness -> Code Review Agent (via `discover-review`) |
| `discover-review` | binds `code_review_agent` LLM only | Code Review Agent |
| `discover-trainable-checkpoint` | none (evaluator-owned training) | n/a |
| `discover-run` | `nat/discovery_loop.yaml` | Baseline Steward -> Hypothesis Agent -> Selector Agent -> Prompt Agent -> Coding Task Packet Agent -> Code Review Agent -> Evaluation Orchestrator -> Analysis Agent (per loop iteration) |
| `discover-analyze` | `nat/analyze.yaml` | Baseline Steward (read) -> Analysis Agent (draft) |
| `discover-ts2-pass-through` | none (simulator-owned evaluator) | n/a |
| `discover-promote` | `nat/promote.yaml` | Baseline Steward -> Promotion Drafter |
| `discover-final-report` | none (artifact-bound report generation) | n/a |

The runtime agent roster (functional job, inputs, outputs, tools, model
profile, triggered-by mapping) is defined once, in
`docs/agent_roles_and_routing.md` under "Discovery Agents". This appendix does
not duplicate that material; it only describes the workflow shape and
execution order.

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
them additively. The execution order across these commands is defined in
"End-to-End Workflow Sequence" above and is the same order as the runnable
fenced block in `README.md` "Discovery Workflow". This section documents the
per-command inputs, outputs, and fail-closed behaviour rather than the
inter-command sequence.

### `inventory-lab discover-contract-check`

- Inputs: required `<discovery-yaml>`; optional `--run-dir <path>`,
  `--output <path>`, `--format human|json`.
- Outputs: machine-readable JSON diagnostic report (default
  `artifacts/discovery/contract_checks/ts1_contract_preflight.json`) and a
  short human stdout summary unless `--format json` is selected.
- Failure behavior: exit `0` for no `error`/`fatal` diagnostics, `1` for
  contract diagnostics, `2` for invalid invocation or unreadable required
  input, `3` for preflight checker failure. The preflight is offline,
  diagnostic-only, and never generates candidates, invokes NAT/OpenCode, runs
  evaluator workloads, runs TS1 or TS2, selects candidates, or generates the
  final report. Diagnostic remediation hints must not expose hidden seed IDs,
  hidden stress details, credentials, or unredacted telemetry.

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

### `inventory-lab discover-evaluate`

- Inputs: discovery config, candidate reference (built-in name, candidate
  artifact, or stored ID), optional `--gate <name>`, optional `--single-gate`,
  output directory.
- Outputs: simulator-owned `score.json`, `candidate_record.json`, resolved
  config, manifest, and optional per-gate records under
  `<output>/<candidate>/`.
- Failure behavior: NAT-free; runs the simulator-owned evaluator only. Missing
  candidate, invalid config, or evaluator failure exits nonzero. This command
  does not invoke NAT agents or write idea/selector/prompt/task-packet
  artifacts.

### `inventory-lab discover-trainable-checkpoint`

- Inputs: discovery config, `--run-dir <path>`, mandatory
  `--training-experiment <experiment.yaml>` (single-GPU or
  `*_multigpu_*_experiment.yaml`), required `--stage`
  (`trainable_smoke` for wiring or `ts1_ranking_training` for ranking
  evidence).
- Outputs: `trainable_checkpoints/<candidate_id>/workflow.json`, a reusable
  `checkpoint_candidate.py`, and updates to `candidate_store.json`,
  `experiment_tree.json`, `automated_review.json`, and
  `candidate_evidence/candidate_evidence_pack.json`. With
  `compute.device: cuda`, multiple visible GPUs, and a multi-GPU experiment
  the command launches `torch.distributed.run` for the training stage and
  records `distributed_training` plus the actual rank count in
  evaluator-owned artifacts.
- Failure behavior: NAT-free; evaluator-owned training. Missing experiment
  config, missing GPU visibility for GPU-only stages, invalid stage, or
  evaluator failure exits nonzero. Do not wrap discovery commands with
  `scripts/train.sh`.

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

### `inventory-lab discover-ts2-pass-through`

- Inputs: discovery config, run directory, optional `--output <path>` for the
  TS2 stress artifact root (default `<run-dir>/ts2_stress`).
- Outputs: `ts2_stress/ts2_pass_through_manifest.json`,
  `ts2_stress/ts2_pass_through_resolution.json`, per-candidate
  `ts2_pass_through_result.json`, and simulator-owned TS2 `score.json` and
  `candidate_record.json` for every TS1-passing NN candidate or a typed
  artifact-backed exclusion record.
- Failure behavior: NAT-free; simulator-owned evaluator. Missing TS1 evidence,
  invalid resolution, missing GPU/runtime budget, or evaluator failure exits
  nonzero. The candidate set is resolved from TS1 score and candidate-record
  artifacts; one-candidate selector output is compatibility-only.

### `inventory-lab discover-promote`

- Inputs: run directory, candidate node ID, validation commands, risks,
  mandatory NAT drafting workflow when promotion drafting is requested.
- Outputs: existing `champion_review.json` and `champion_pr.md`, plus succeeded
  promotion-drafter trace.
- Failure behavior: blocks without held-out evidence, baseline comparison, KPI
  guardrail review, artifacts, reproducibility, ablations, human review, or a
  succeeded promotion-drafter NAT trace.

### `inventory-lab discover-final-report`

- Inputs: discovery config, run directory, optional `--output <path>` for the
  report root (default `<run-dir>/final_report`).
- Outputs: `final_report/final_findings_report.json` and
  `final_report/final_findings_report.md` reconstructed from persisted
  artifacts. The report cites `manifest.json`,
  `discovery_gate_catalog.json`, resolved configs, code revision, seeds,
  hardware, baseline and trivial-policy comparisons, KPI decomposition,
  runtime/memory, prompts, NAT traces, analysis reports, validation commands,
  artifact paths, and hashes where available.
- Failure behavior: NAT-free; artifact-bound. Classifies the run as
  `winner_found`, `completed_no_winner`, `completed_no_ts1_passers`,
  `completed_no_ts2_passers`, `blocked_environment`, or
  `blocked_artifact_contract`. `(s,S)` outperformance is reported per
  candidate but is not a precondition for report generation. Missing required
  citations, hashes, redaction checks, or TS1/TS2 status fields exit nonzero
  with `blocked_artifact_contract`.

Config changes:

- Extend `configs/discovery/baseline.yaml` additively with
  `selector`, `idea_generation`, `prompting`, `task_packets`,
  `solution_database`, `human_interaction`, and `nat` sections.
- Add `configs/discovery/nat/*.yaml`.
- During legacy compatibility, NAT is required for discovery agent commands
  that have not yet moved behind runtime-neutral contracts. The target runtime
  is Deep Agents. Simulator, rollout, training, evaluator, and baseline paths
  remain free of agent-runtime dependencies.

## Security, Governance, And Seed Redaction

Canonical simulator source-of-truth rules, MDP modeling boundaries, seed
separation, hidden-promotion redaction, hot-path restrictions, and validation
expectations live in `docs/agent_governance.md`. Canonical agent policy,
model-routing requirements, Deep Agents target boundaries, legacy NAT/OpenCode
compatibility boundaries, and fail-closed behavior live in
`docs/agent_roles_and_routing.md`. This appendix applies those rules to the
technical artifact shapes above rather than redefining them.
