# Researcher UI Contract

This document is the UI Phase 0 contract for the future researcher cockpit. It
defines what the UI may read, show, launch, and pass to agents before
interactive workflow implementation begins.

The UI is downstream of simulator, evaluator, discovery, tracking, and promotion
artifacts. It does not define simulator state transitions, stochastic processes,
feasibility, costs, rewards, KPIs, policy ranking, or champion approval.

## Personas And Workflows

| Persona | Primary workflows | Required boundaries |
| --- | --- | --- |
| Researcher | Browse discovery runs, compare candidates against baselines, inspect failed candidates, review gates, open KPI dashboards, plan next experiments. | Research views may read immutable artifacts and create draft notes or previews only. They must not mutate simulator configs, candidate code, or artifact history. |
| Reviewer | Inspect promotion packages, trace claims to artifacts, check MDP declarations, baseline comparisons, held-out evidence summaries, KPI decomposition, validation commands, and risks. | Review views cannot approve, merge, hide missing evidence, or expose hidden promotion seed IDs to candidate-visible or agent-visible context. |
| Operator | Monitor queues, throughput, memory, GPU visibility, artifact-write status, model/NAT telemetry, and failed launches. | Operational telemetry must stay separate from simulator KPI ranking and cannot turn orchestration health into policy evidence. |

## Trusted Artifact Inputs

The UI may read only explicit artifact files, validated configs, manifests, and
stored metadata. Chat history and UI-only calculations are not trusted sources
for ranking or promotion.

| Artifact | Source of truth | UI use |
| --- | --- | --- |
| `summary.json` | Evaluation reporting and dashboard loader | Aggregate KPIs, graph labels, SKU metadata, demand summaries, dashboard context. |
| `episodes.parquet` | Evaluation reporting | Per-episode costs, fill rate, service level, tail-risk and distribution views. |
| `node_sku_kpis.parquet` | Evaluation reporting | Node/SKU drill-down and service diagnostics. |
| `trajectories/*.pt` | Optional evaluation trajectory export | Read-only inventory, demand, lost-sales, cost, and action trajectories. |
| `manifest.json` | Evaluation or discovery manifest | Config snapshot, code revision or candidate hashes, seed summaries, hardware, runtime environment, rerun commands, prompts/traces/reports, and artifact links. |
| `resolved_config.json` | Run snapshot | Exact config used for train/evaluate/discovery execution. |
| `baseline/baseline_evidence_pack.json` | `discover-baseline` | Baseline policy, purpose, gate name, ranking eligibility, candidate context role, seed-redacted split summaries, baseline/trivial comparisons, TS1 readiness notes, and source hashes. |
| `score.json` | Discovery evaluator | Candidate status, primary metric, KPI guardrails, baseline comparisons, gates, failure category, runtime, memory, hardware, artifact links. |
| `candidate_record.json` | Discovery evaluator | Family, representation, hypothesis, lineage, hashes, MDP declaration, allowed imports, mutation scope, budgets, prompt summary, artifact paths. |
| `candidate_store.json` | Discovery runner | Candidate inventory, node status, score path, record path, lineage and run directory links. |
| `ideas/index.jsonl` | Discovery idea catalog | Live idea eligibility, lifecycle status, catalog visibility, full-record hashes, compact-summary hashes, inclusion reasons. |
| `candidate_evidence/candidate_evidence_pack.json` | Discovery planning memory | Bounded candidate-evidence sections, source refs, budget reports, redaction audit, omitted-count summaries for planning. |
| `context/context_pack.json` | Discovery planning context | Bounded NAT planning context, live-index idea summaries, candidate-evidence refs, context-pack hash, budget reports, redaction audit. |
| `analysis_evidence/analysis_evidence_pack.json` | Discovery analysis memory | Bounded NAT analysis context, analysis findings, recent attempts, evidence-pack hash, inclusion reasons, omitted-count summaries, redaction audit. |
| `journal.jsonl` | Discovery runner | Append-only run decisions, evaluator outcomes, repairs, resumes, and orchestration events. |
| `discovery_gate_catalog.json` | Discovery evaluator/runner | TS1/TS2 gate order, gate-level targets, budgets, seed split visibility, and decision role. |
| `experiment_tree.json` | Discovery experiment tree | Viability, tuning, main-run, ablation, replication, and aggregation evidence nodes. |
| `automated_review.json` | Discovery automated review | Review findings, claim checks, missing evidence, and warnings. |
| `run_summary.json` | Discovery runner | Run-level status, evaluated counts, best candidates, artifact paths, and redaction summaries. |
| `throughput_summary.json` | Discovery runner | Valid rate, timeout rate, failure mix, candidates/hour, GPU runtime, memory, GPU visibility. |
| `scheduler_summary.json` / `queue_summary.json` | Discovery scheduler or runner | Queue status counts, worker health, scheduler failures, launch bottlenecks, and scheduler artifact paths. |
| `agent_telemetry*.json` / `model_telemetry*.json` / `nat_telemetry*.json` | Agent/NAT orchestration | Agent workflow latency, retries, token use, tool calls, failures, and model endpoint metadata. |
| `champion_review.json` | Promotion package | Human review evidence bundle, MDP declaration, held-out summary, KPI decomposition, risks. |
| `champion_pr.md` | Promotion package | Draft PR material derived from artifacts. |
| PR drafts | Promotion package or agent action artifact | Draft text only; never approval authority. |

## Write Boundaries And Launch Permissions

Phase 1 through Phase 3 UI surfaces are read-only. They may cache parsed data in
memory and render warnings for missing or legacy artifacts, but they must not
write configs, candidates, simulator state, evaluator outputs, discovery stores,
promotion packages, or source files.

Launch-capable surfaces begin only in Phase 4 and require explicit human
approval before execution. Before that approval exists, the UI may show command
previews and dry-run validation results only. Any future write must be captured
as an audit artifact under a configured artifact root, not a hidden UI path.

Allowed future launch commands are limited to documented CLI workflows:

- `inventory-lab evaluate`
- `inventory-lab dashboard`
- `inventory-lab discover-evaluate`
- `inventory-lab discover-run`
- `inventory-lab discover-promote`

The UI must not add new simulator, reward, cost, transition, demand, lead-time,
rationing, or KPI semantics around those commands.

## Seed-Split Visibility

Seed split handling follows `docs/algorithmic-discovery/discovery-subsystem.md`
and `docs/config_schema.md`.

| Split | UI display | Agent or candidate context |
| --- | --- | --- |
| `search` | May show split label, configured visible seed identifiers, aggregate metrics, gates, failures, and candidate-visible summaries. | May receive summaries and candidate-visible artifacts. |
| `validation` | May show split label, validation status, aggregate metrics, baseline deltas, CRN flag, and limitations. | May receive summaries. Raw seed bundle details are included only when the seed bundle is explicitly candidate-visible. |
| `promotion` | Shows only redacted held-out evidence summaries, aggregate metrics, hidden-status labels, and missing-evidence warnings. | Must never receive promotion seed IDs, hidden stress scenario paths, or per-seed promotion traces. |

Every surface that combines splits must preserve the split label in navigation,
visual grouping, exported summaries, and agent context assembly. Promotion
evidence cannot be copied into future candidate prompts except as redacted
aggregate review findings.

Baseline evidence surfaces must show `purpose`, `gate_name`,
`ranking_eligible`, and `candidate_context_role` next to the metrics. A
`baseline_smoke` pack is displayed as non-ranking wiring evidence. TS1 planning
views should warn when the selected baseline pack is not ranking eligible, and
promotion-review rooms must keep hidden held-out baseline context out of
candidate-visible prompts.

## Planned UI Surfaces

| Surface | Read or launch | Consumed artifacts |
| --- | --- | --- |
| Research inbox | Read-only | `run_summary.json`, `throughput_summary.json`, `candidate_store.json`, `score.json`, `automated_review.json`, `champion_review.json`. |
| Read-only artifact browser | Read-only | `manifest.json`, `resolved_config.json`, `score.json`, `candidate_record.json`, `candidate_store.json`, `journal.jsonl`, `experiment_tree.json`, logs and artifact paths. |
| KPI dashboard integration | Read-only | `summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`, optional `trajectories/*.pt`, `manifest.json`, `score.json`, `candidate_record.json`. |
| Discovery workbench | Read-only | `candidate_store.json`, `score.json`, `candidate_record.json`, `journal.jsonl`, `experiment_tree.json`, `automated_review.json`, `run_summary.json`. |
| Config composer and launch preview | Preview first; launch only after explicit approval | Discovery configs, seed bundle configs, resolved configs, candidate records, command previews, dry-run results, launch audit records. |
| Artifact-grounded agent copilot | Draft/action-card only | Selected artifact IDs, bounded context/evidence packs, redacted summaries, candidate records, score JSON, manifests, experiment-tree nodes, promotion packages, audit records. |
| Promotion review room | Read-only review | `champion_review.json`, `champion_pr.md`, `candidate_record.json`, `score.json`, `manifest.json`, `resolved_config.json`, `experiment_tree.json`, validation commands. |
| Ops and throughput view | Read-only until launch phase | `throughput_summary.json`, `run_summary.json`, optional `scheduler_summary.json` / `queue_summary.json`, gate timings from `score.json`, hardware metadata, launch audits, NAT/model telemetry audit artifacts. |

## Audit Records

Launch requests and agent action cards must be persisted as explicit artifacts
before they are used as evidence or replay inputs.

Minimum `ui_launch_request` fields:

```json
{
  "schema_version": 1,
  "audit_id": "ui_launch_<timestamp_or_uuid>",
  "surface": "config_composer",
  "actor": "local_user_or_service_identity",
  "requested_at": "ISO-8601 UTC",
  "permission_state": "preview_only|approved|denied",
  "command_kind": "evaluate|dashboard|discover-evaluate|discover-run|discover-promote",
  "command_preview": ["inventory-lab", "discover-run", "..."],
  "input_artifact_ids": [],
  "config_snapshot_path": null,
  "config_snapshot_sha256": null,
  "output_root": "artifacts/discovery",
  "expected_outputs": [],
  "dry_run_status": "not_run|passed|failed",
  "execution_status": "not_started|running|passed|failed|cancelled",
  "code_revision": "git_sha_or_unknown",
  "environment": {},
  "started_at": null,
  "completed_at": null
}
```

Minimum `agent_action_card` fields:

```json
{
  "schema_version": 1,
  "action_id": "agent_action_<timestamp_or_uuid>",
  "scope": {"run_id": null, "candidate_id": null, "artifact_ids": []},
  "agent_role": "triage|repair_proposal|review_draft|next_experiment",
  "model_profile": null,
  "endpoint_class": null,
  "permissions": "read_only|propose_only|launch_preview",
  "input_artifact_ids": [],
  "seed_redaction": {"promotion_seed_ids_visible": false, "hidden_stress_paths_visible": false},
  "artifact_citations": [],
  "proposed_command": null,
  "proposed_config_diff": null,
  "mdp_impact": "none|modeling_proposal",
  "status": "draft|accepted|rejected|superseded",
  "created_at": "ISO-8601 UTC",
  "updated_at": "ISO-8601 UTC"
}
```

Minimum `agent_telemetry` fields:

```json
{
  "schema_version": 1,
  "telemetry_id": "agent_telemetry_<timestamp_or_uuid>",
  "action_id": null,
  "scope": {"run_id": null, "candidate_id": null, "artifact_ids": []},
  "model_profile": null,
  "endpoint_class": "nat|nvidia_inference_api|nim|openai_compatible|mock",
  "permissions": "read_only|propose_only|launch_preview",
  "status": "passed|failed|cancelled",
  "created_at": "ISO-8601 UTC",
  "telemetry": {
    "latency_ms": null,
    "retry_count": null,
    "token_usage": {"input_tokens": null, "output_tokens": null, "total_tokens": null},
    "tool_call_count": null,
    "failure_count": 0,
    "failures": []
  },
  "seed_redaction": {"promotion_seed_ids_visible": false, "hidden_stress_paths_visible": false}
}
```

If an agent suggestion changes state variables, decision variables, exogenous
information, transition function, objective function, reward, cost, KPI, demand,
lead time, graph semantics, or rollout behavior, the card must set
`mdp_impact` to `modeling_proposal` and require explicit human review outside
normal UI launch controls.

## Architecture Decision

The first implementation should introduce a separate researcher UI shell that
embeds or deep-links the existing Dash/Plotly KPI dashboard under
`src/inventory_lab/dashboard/`.

Rationale:

- The current Dash app is a read-only KPI dashboard created by
  `src/inventory_lab/dashboard/app.py` and loaded from one evaluation result
  directory through `src/inventory_lab/dashboard/data_loader.py`.
- Future UI phases need run picking, artifact browsing, discovery workbench
  navigation, launch previews, agent action cards, and promotion review state.
  Those surfaces should not force the KPI dashboard to own discovery artifact
  routing or launch permissions.
- The existing dashboard remains the reusable KPI module for
  `summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`, and optional
  `trajectories/*.pt`. It should continue to work standalone for legacy
  evaluation artifacts.

The shell must pass dashboard-ready result directories to the Dash module
without recalculating KPI rankings. Candidate-vs-baseline context around the
dashboard must come from evaluator artifacts such as `score.json`,
`candidate_record.json`, `manifest.json`, and `resolved_config.json`.

## MDP And Simulator Boundary

UI Phase 0 touches no simulator-facing MDP elements:

- State variables: not read directly from simulator state; displayed only from
  persisted artifacts.
- Decision variables: no action tensors are emitted or transformed.
- Exogenous information: no demand, lead-time, reset, or stress streams are
  generated or modified.
- Transition function: no transition order, feasibility, rationing, or pipeline
  behavior is defined by the UI.
- Objective function: ranking remains evaluator-owned `mean_total_cost` with
  configured KPI guardrails and held-out promotion evidence.

The UI may display candidate MDP declarations and warn on modeling proposals,
but it cannot approve them or convert them into simulator behavior.

## Validation For Phase 0

Phase 0 validation is documentation-only unless code changes are introduced.
Minimum closeout evidence:

- Run `uv run python scripts/check_discovery_docs.py` after restoring durable
  discovery anchors in `PLAN.md`.
- Run targeted searches for the artifact names listed in this contract and the
  existing dashboard loader paths under `src/inventory_lab/dashboard/`.
- Confirm `docs/README.md`, `README.md`, and `PLAN.md` link to this contract.
