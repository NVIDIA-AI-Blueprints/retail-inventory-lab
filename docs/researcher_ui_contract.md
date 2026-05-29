# Researcher UI Contract

This document is the contract for the researcher cockpit and launch-capable
Discovery Loop Console. It defines what the UI may read, show, launch, persist,
and pass to agents.

The UI is downstream of simulator, evaluator, discovery, tracking, and promotion
artifacts. It does not define simulator state transitions, stochastic processes,
feasibility, costs, rewards, KPIs, policy ranking, or champion approval.

## Personas And Workflows

| Persona | Primary workflows | Required boundaries |
| --- | --- | --- |
| Researcher | Browse discovery runs, compare candidates against baselines, inspect failed candidates, review gates, open KPI dashboards, plan next experiments. | Research views may read immutable artifacts and create draft notes or previews only. They must not mutate simulator configs, candidate code, or artifact history. |
| Reviewer | Inspect promotion packages, trace claims to artifacts, check MDP declarations, baseline comparisons, held-out evidence summaries, KPI decomposition, validation commands, and risks. | Review views cannot approve, merge, hide missing evidence, or expose hidden promotion seed IDs to candidate-visible or agent-visible context. |
| Operator | Monitor queues, throughput, memory, GPU visibility, artifact-write status, model/agent-runtime telemetry, and failed launches. | Operational telemetry must stay separate from simulator KPI ranking and cannot turn orchestration health into policy evidence. |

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
| `context/context_pack.json` | Discovery planning context | Bounded Deep Agents planning context, live-index idea summaries, candidate-evidence refs, context-pack hash, budget reports, redaction audit. |
| `analysis_evidence/analysis_evidence_pack.json` | Discovery analysis memory | Bounded Deep Agents analysis context, analysis findings, recent attempts, evidence-pack hash, inclusion reasons, omitted-count summaries, redaction audit. |
| `journal.jsonl` | Discovery runner | Append-only run decisions, evaluator outcomes, repairs, resumes, and orchestration events. |
| `discovery_gate_catalog.json` | Discovery evaluator/runner | TS1/TS2 gate order, gate-level targets, budgets, seed split visibility, and decision role. |
| `experiment_tree.json` | Discovery experiment tree | Viability, tuning, main-run, ablation, replication, and aggregation evidence nodes. |
| `automated_review.json` | Discovery automated review | Review findings, claim checks, missing evidence, and warnings. |
| `run_summary.json` | Discovery runner | Run-level status, evaluated counts, best candidates, artifact paths, and redaction summaries. |
| `throughput_summary.json` | Discovery runner | Valid rate, timeout rate, failure mix, candidates/hour, GPU runtime, memory, GPU visibility. |
| `scheduler_summary.json` / `queue_summary.json` | Discovery scheduler or runner | Queue status counts, worker health, scheduler failures, launch bottlenecks, and scheduler artifact paths. |
| `agent_telemetry*.json` / `model_telemetry*.json` / `nat_telemetry*.json` | Agent-runtime orchestration; `nat_telemetry` is legacy compatibility | Agent workflow latency, retries, token use, tool calls, failures, and model endpoint metadata. |
| `champion_review.json` | Promotion package | Human review evidence bundle, MDP declaration, held-out summary, KPI decomposition, risks. |
| `champion_pr.md` | Promotion package | Draft PR material derived from artifacts. |
| PR drafts | Promotion package or agent action artifact | Draft text only; never approval authority. |

## Write Boundaries And Launch Permissions

UI surfaces may cache parsed data in memory and render warnings for missing or
legacy artifacts, but they must not write configs, candidates, simulator state,
evaluator outputs, discovery stores, promotion packages, or source files.

Launch-capable surfaces require explicit human approval before execution. Before
that approval exists, the UI may show command previews and dry-run validation
results only. Any UI write must be captured as a durable launch reservation or
audit artifact under the configured artifact root, not a hidden UI path. The UI
does not edit YAML configs; optional launch controls preserve config defaults
unless the user explicitly sets an override or the blueprint requires a safety
flag.

Allowed future launch commands are limited to documented CLI workflows:

- `inventory-lab evaluate`
- `inventory-lab dashboard`
- `inventory-lab discover-baseline`
- `inventory-lab discover-evaluate`
- `inventory-lab discover-review`
- `inventory-lab discover-suggest`
- `inventory-lab discover-plan-candidates`
- `inventory-lab discover-implement-candidate`
- `inventory-lab discover-trainable-checkpoint`
- `inventory-lab discover-run`
- `inventory-lab discover-analyze`
- `inventory-lab discover-human-decision`
- `inventory-lab discover-promote`

`inventory-lab discover-select-candidate` is resolver-backed. The UI may render
and audit a resolver preview, but it is not a normal artifact-producing launch
and captured stdout is not promotion-selection truth. A UI promotion launch must
use a typed resolver selection event or a future durable CLI artifact contract.

The UI must not add new simulator, reward, cost, transition, demand, lead-time,
rationing, or KPI semantics around those commands.

The UI must render commands as argv lists through the documented CLI surface. It
must not add UI-only CLI flags such as `--launched-by-ui`.

### Launch Command Metadata

The table below documents the production launch metadata. Agent workflows use
Deep Agents and runtime-neutral candidate-harness terms. The legacy
NAT/OpenCode fields are no longer production preflight requirements; they may
appear only in historical audit readers. Runtime-neutral metadata preserves
fail-closed behavior through `requires_agent_runtime`, `requires_deep_agents`,
`agent_runtime`, `agent_graph_id`, `requires_agent_model_credentials`,
`requires_langgraph_config`, `requires_agent_protocol_server`, `agent_trace`,
and `candidate_workspace_summary`. Legacy docs-token alias:
`candidate_harness_summary` refers to the production `candidate_workspace_summary`
output-check field until Phase 9 migrates the documentation guardrail tokens.
For the local synchronous Deep Agents target, LangGraph registration metadata
and Agent Protocol metadata may be present without hard-blocking the launch.

Every preview is backed by typed `command_meta` and exactly one preview builder.
`launch_kind=batch` previews require a durable `output_root`; service previews
require `service_endpoint`; resolver-only previews must not declare an artifact
output root. `interactive_allowed=false` means the preview builder must reject
any rendered `--interactive` flag.

| command_kind | launch_kind | requires_deep_agents | requires_agent_model_credentials | requires_langgraph_config | requires_agent_protocol_server | agent_runtime | agent_graph_id | promotion redaction | interactive_allowed | persistent output | allow_blocked | OutputCheck identifiers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `evaluate` | `batch` | no | no | no | no | none | none | no | false | yes | no | `evaluation_summary`, `evaluation_episodes`, `evaluation_node_sku_kpis`, `evaluation_manifest` |
| `dashboard` | `service` | no | no | no | no | none | none | no | false | no | no | `dashboard_ready_artifacts` |
| `discover-baseline` | `batch` | no | no | no | no | none | none | no | false | yes | no | `baseline_evidence_pack`, `baseline_score`, `baseline_resolved_configs` |
| `discover-evaluate` | `batch` | no | no | no | no | none | none | no | false | yes | no | `discovery_score`, `candidate_record`, `resolved_config` |
| `discover-review` | `batch` | no | no | no | no | none | none | no | false | yes | no | `review_record` |
| `discover-suggest` | `batch` | yes | yes | warning-only | not_applicable | `deep_agents` | `discovery_deep_agents_suggest` | no | false | yes | no | `idea_index`, `agent_trace` |
| `discover-plan-candidates` | `batch` | yes | yes | warning-only | not_applicable | `deep_agents` | `discovery_deep_agents_plan_candidates` | no | false | yes | no | `selector_decision`, `context_pack`, `task_packet`, `agent_trace` |
| `discover-implement-candidate` | `batch` | yes | yes | warning-only | not_applicable | `deep_agents` | `discovery_deep_agents_implement_candidate` | no | false | yes | no | `candidate_workspace_summary`, `implementation_handoff`, `review_record`, `discovery_score`, `agent_trace` |
| `discover-trainable-checkpoint` | `batch` | no | no | no | no | none | none | no | false | yes | no | `trainable_checkpoint_workflow`, `checkpoint_candidate`, `discovery_score`, `candidate_record`, `candidate_store`, `candidate_evidence_pack`, `experiment_tree` |
| `discover-run` | `batch` | yes | yes | warning-only | not_applicable | `deep_agents` | `discovery_deep_agents_loop` | no | false | yes | no | `candidate_store`, `journal`, `experiment_tree`, `run_summary`, `throughput_summary` |
| `discover-analyze` | `batch` | yes | yes | warning-only | not_applicable | `deep_agents` | `discovery_deep_agents_analyze` | no | false | yes | no | `analysis_summary`, `analysis_reports`, `analysis_evidence_pack`, `solution_database`, `agent_trace` |
| `discover-human-decision` | `batch` | no | no | no | no | none | none | yes | false | yes | no | `human_decision_record`, `solution_database` |
| `discover-select-candidate` | `resolver_only` | no | no | no | no | none | none | no | false | no | no | `resolver_selection_event` |
| `discover-promote` | `batch` | yes | yes | warning-only | not_applicable | `deep_agents` | `discovery_deep_agents_promote` | yes | false | yes | yes | `champion_review`, `champion_pr`, `agent_trace` |

The terminal `discover-plan-candidates --interactive` workflow remains valid for
operator shells only. UI previews must not render `--interactive`; they must use
explicit selected `--idea-id` values or a resolver-backed selection surface.

Optional CLI flags are omitted unless the user explicitly overrides them or a
blueprint safety requirement sets them. For example, a default `discover-run`
preview must not inject `--max-candidates 100`, `--max-workers 1`, or
`--resume`; an `evaluate` preview must include `--output-dir` because it is the
durable artifact root for a batch command.

The held-out promotion runner card is a blueprint-level redaction override on
`discover-run`: it pins `--gate held_out_promotion --single-gate`, renders the
display `command_preview` through the promotion redactor, and leak-scans hidden
promotion seed IDs before launch. This does not change the generic
`discover-run` command metadata or any simulator semantics.

`discover-promote --allow-blocked` is launch metadata and exit-behavior only. It
may allow a blocked package-writing process to exit zero, but it cannot change
promotion eligibility, approval, or champion status. The UI preview builder must
reject `candidate_node_id == "auto"`; promotion selection must come from the
resolver-backed selected node id.

`discover-human-decision --decision accepted` requires explicit reviewer
confirmation in the UI in addition to reviewer and rationale fields. The runner
persists a non-interactive human decision confirmation event with reviewer,
rationale, decision, selected candidate ID, and `permission_state:
explicit_human_decision`; this event is audit provenance only and does not
replace the typed `human_decision_record` artifact.

### Preview Rendering Surfaces

Each preview has two command surfaces:

- `command_preview`: display argv rendered through `redact_for_ui`. Commands
  requiring promotion redaction must also pass a hidden-seed leak scan before
  the preview can pass dry-run validation. If the run summary, discovery
  config, or promotion seed bundle cannot be read, the preview records
  `leak_scan_status: not_available` and fails closed.
- `replay_command`: sealed argv retained in audit and reservation payloads for
  exact replay. It may contain values redacted from `command_preview`.

Redaction metadata is explicit: `redaction_applied`, `redaction_summary`, and
`leak_scan_status` (`not_required`, `not_available`, `passed`, or `failed`).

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

## UI Surfaces And Console Workflows

| Surface | Read or launch | Consumed artifacts |
| --- | --- | --- |
| Research inbox | Read-only | `run_summary.json`, `throughput_summary.json`, `candidate_store.json`, `score.json`, `automated_review.json`, `champion_review.json`. |
| Read-only artifact browser | Read-only | `manifest.json`, `resolved_config.json`, `score.json`, `candidate_record.json`, `candidate_store.json`, `journal.jsonl`, `experiment_tree.json`, logs and artifact paths. |
| KPI dashboard integration | Read-only | `summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`, optional `trajectories/*.pt`, `manifest.json`, `score.json`, `candidate_record.json`. |
| Discovery workbench | Read-only | `candidate_store.json`, `score.json`, `candidate_record.json`, `journal.jsonl`, `experiment_tree.json`, `automated_review.json`, `run_summary.json`. |
| Config composer and launch preview | Preview first; launch only after explicit approval | Discovery configs, seed bundle configs, resolved configs, candidate records, command previews, dry-run results, launch audit records. |
| Artifact-grounded agent copilot | Draft/action-card only | Selected artifact IDs, bounded context/evidence packs, redacted summaries, candidate records, score JSON, manifests, experiment-tree nodes, promotion packages, audit records. |
| Promotion review room | Read-only review | `champion_review.json`, `champion_pr.md`, `candidate_record.json`, `score.json`, `manifest.json`, `resolved_config.json`, `experiment_tree.json`, validation commands. |
| Ops and throughput view | Read-only plus launch-state inspection | `throughput_summary.json`, `run_summary.json`, optional `scheduler_summary.json` / `queue_summary.json`, gate timings from `score.json`, hardware metadata, launch audits, `ui_launches/<launch_id>/latest_state.json`, agent/model telemetry audit artifacts. |
| Discovery Loop Console | Launch after explicit approval | Step readiness from artifact prerequisites, local preflight checks, command previews, durable runner reservations, typed output validators, and service state. |

The implemented Discovery Loop Console exposes these workflows:

| Workflow | Step IDs | Launch commands |
| --- | --- | --- |
| `smoke` | `smoke-review-builtin`, `smoke-evaluate-baseline-gate` | `discover-review`, `discover-evaluate --gate baseline_smoke --single-gate` |
| `ts1_step_through` | `ts1-baseline-pack`, `ts1-suggest-ideas`, `ts1-plan-candidates`, `ts1-implement-candidate`, `ts1-analyze` | `discover-baseline`, `discover-suggest`, non-interactive `discover-plan-candidates`, `discover-implement-candidate`, `discover-analyze` |
| `ts1_trainable_checkpoint` | `ts1-trainable-checkpoint` | `discover-trainable-checkpoint --stage ts1_ranking_training` |
| `one_click_runner` | `ts1-one-click-runner` | `discover-run` with omitted optional defaults unless overridden |
| `ts2_stress` | `ts2-stress-evaluate` | `discover-evaluate --gate ts2_scaled_stress --single-gate` |
| `promotion_review` | `promotion-held-out-run`, `promotion-analyze`, `promotion-select-candidate`, `promotion-build-package`, `promotion-human-decision` | held-out `discover-run`, `discover-analyze`, resolver-only `discover-select-candidate`, `discover-promote --allow-blocked`, `discover-human-decision` |

Step readiness is artifact-grounded. Input checks validate configs, baseline
evidence packs, idea catalogs, explicit idea-selection events, selector
decisions, task packets, candidate stores, TS1/TS2 scores, promotion evidence,
analysis readiness, resolver-backed promotion selection, and champion review
readiness. Preflight checks validate required credentials, `inf_key`, Deep
Agents runtime availability, model credential presence, local trace contracts,
candidate-harness summary contracts, workflow config paths, and required review
artifacts. `requires_langgraph_config` and `requires_agent_protocol_server` are
metadata or warnings for local synchronous launches, not hard blockers. Output
checks validate the typed artifacts listed in `command_meta.output_checks`.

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
  "command_kind": "evaluate|dashboard|discover-baseline|discover-evaluate|discover-review|discover-suggest|discover-plan-candidates|discover-implement-candidate|discover-trainable-checkpoint|discover-run|discover-analyze|discover-human-decision|discover-select-candidate|discover-promote",
  "command_preview": ["inventory-lab", "discover-run", "..."],
  "replay_command": ["inventory-lab", "discover-run", "..."],
  "command_meta": {
    "requires_agent_runtime": false,
    "requires_deep_agents": false,
    "requires_langgraph_config": false,
    "requires_agent_protocol_server": false,
    "requires_agent_model_credentials": false,
    "requires_candidate_harness": false,
    "agent_runtime": null,
    "agent_graph_id": null,
    "requires_promotion_redaction": false,
    "interactive_allowed": false,
    "launch_kind": "batch|service|resolver_only",
    "persistent_output_required": true,
    "allow_blocked_supported": false,
    "output_checks": []
  },
  "launch_kind": "batch|service|resolver_only",
  "interactive_allowed": false,
  "persistent_output_required": true,
  "allow_blocked": false,
  "allow_blocked_supported": false,
  "service_endpoint": null,
  "redaction_applied": false,
  "redaction_summary": {},
  "leak_scan_status": "not_required|not_available|passed|failed",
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

Schema additions are additive. Browser and ops readers must tolerate older
records that do not yet include `replay_command`, `command_meta`,
`service_endpoint`, `allow_blocked`, or redaction fields.

### Persistent Launch Reservations

Approved batch launches use the durable runner registry rooted at
`<artifact_root>/ui_launches/<launch_id>/`. The reservation is created before
`subprocess.Popen`, so a browser refresh or UI restart can reattach to a launch
even when the intended output directory has not been created yet. For batch
commands, `intended_output_root` is the preview-supplied output root and equals
`produced_output_root`.

Each reservation contains:

- `latest_state.json`: materialized state with `record_kind:
  ui_launch_latest_state`, `launch_id`, `reservation_status`,
  `execution_status`, intended and produced output roots, `output_root`
  (`null` for service launches), redacted `command_preview`, sealed
  `replay_command`, command metadata, approval event, environment summary,
  process metadata, output offsets, stdout/stderr tails, journal offsets,
  journal tail, `journal_error`, artifact snapshot, artifact changes, typed
  `output_checks`, `validator_status`, redaction summary, `leak_scan_status`,
  `allow_blocked`, `blocker_findings`, service endpoint/health/stop state for
  service launches, return code, timestamps, event hash, and any structured
  `blocked_reason`.
- `events.jsonl`: append-only, hash-linked transition and selection events.
- `event_head.json`: the latest event hash.
- `process.pid`: recorded after process spawn when a child PID exists.

The registry also contains `index/by_intended_output/<sha256>.json` axis-1 UI
reservation locks keyed by intended output root.

Approved dashboard launches use the same registry with `launch_kind=service`.
Service latest-state records carry `service_endpoint`, `service_health`,
`service_stop_state`, PID/process metadata, stdout/stderr tails, and explicit
stop events. They set `output_root` to `null`, keep `expected_outputs` empty,
and do not run the batch expected-output checklist. Service endpoint collision
locks live under `index/by_service_endpoint/<sha256>.json`; stopping a service
sets `service_stop_state=stopped` and releases the endpoint lock.

The reservation lifecycle is:

```text
reserved -> spawning -> running -> passed|failed|cancelled
reserved|spawning -> abandoned
reserved|spawning -> failed  # pre-spawn preview, readiness, or lock block
```

Reattach treats `reserved` or `spawning` reservations older than the configured
threshold and without a PID as `abandoned`, records the reason in `events.jsonl`,
and releases the axis-1 intended-output lock.

Execution locking has two axes:

- Axis 1 blocks UI-vs-UI collisions through the intended-output index under
  `ui_launches/`.
- Axis 2 runs immediately before spawn and inspects the intended output root for
  active PID sentinels, recent `journal.jsonl` writes, in-progress
  `experiment_tree.json` nodes, and persisted journal offset rewind conditions.

Either axis records a structured `blocked_reason` and fails the reservation
before spawning. Legacy `launch_audits/ui_launch_*.json` records remain readable
as non-reattachable provenance; only `ui_launches/<launch_id>/latest_state.json`
is runner state.

Completion status is derived from the Phase 1 typed output validators, not from
process exit alone. Exit code 0 with missing or invalid expected artifacts is a
failed launch. For `discover-promote --allow-blocked`, a written
`champion_review.json` with `package_status` / `status` of `blocked` is still a
failed execution and surfaces blocker findings for human review.

Non-interactive UI selections are explicit audit events in the same reservation
log. Idea selections and promotion-candidate selections record selected IDs,
source artifact refs, and source artifact hashes; stdout-only helper commands
are not treated as artifact-producing selection truth.

Selection event payloads are versioned and non-interactive:

```json
{
  "schema_version": 1,
  "event_kind": "ui_idea_selection|ui_promotion_candidate_selection",
  "selection_event_id": "ui_selection_<hash>",
  "selected_ids": ["artifact_or_candidate_id"],
  "source_artifact_refs": [
    {"path": "ideas/index.jsonl", "sha256": "sha256_or_null"}
  ],
  "actor": "local_user_or_service_identity",
  "created_at": "ISO-8601 UTC",
  "interactive": false,
  "rationale": null
}
```

Human decision confirmation events use the same append-only reservation log and
carry `event_kind: ui_human_decision_confirmation`, selected candidate IDs,
reviewer, rationale, decision, `accepted_confirmed`, and
`permission_state: explicit_human_decision`. This event is UI provenance only;
the durable `human_decision_record` artifact remains the typed decision output.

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
  "endpoint_class": "nvidia_inference_api|nim|openai_compatible|mock",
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

The implementation uses a separate researcher UI shell that embeds or deep-links
the existing Dash/Plotly KPI dashboard under `src/inventory_lab/dashboard/`.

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

## Validation

UI contract validation covers preview builders, artifact-grounded readiness,
the durable runner, audit/browser compatibility, service launch state,
promotion redaction, and discovery-doc guardrails. Minimum closeout evidence:

- Run `uv run python -m pytest tests/unit/researcher_ui/ tests/integration/test_discovery_console_smoke.py tests/smoke/test_artifact_browser.py tests/smoke/test_launch_preview.py -q`.
- Run `uv run python -m pytest -m "not gpu and not slow"`.
- Run `uv run python -m ruff check src/ tests/`.
- Run `uv run python scripts/check_discovery_docs.py`.
- Confirm README, operations docs, this contract, browser audit readers,
  preview code, and durable runner state agree on `command_kind`,
  `launch_kind`, `service_endpoint`, `service_health`, `service_stop_state`,
  `allow_blocked`, `interactive_allowed`, redaction fields, selection events,
  output checks, and audit/reservation schemas.
