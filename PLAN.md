# Inventory Lab Phase Plan

## Current Phase

**Current Phase:** UI Phase 7 - Ops And Throughput View

**Status:** Complete

**Completed:**

- UI Phase 0 - Product Contract And Artifact Inventory
- UI Phase 1 - Read-Only Artifact Browser
- UI Phase 2 - Evaluation Dashboard Integration
- UI Phase 3 - Discovery Workbench
- UI Phase 4 - Config Composer And Launch Preview
- UI Phase 5 - Artifact-Grounded Agent Copilot
- UI Phase 6 - Promotion Review Room
- UI Phase 7 - Ops And Throughput View

**Next Phase:** Not designated; waiting for human approval.

The completed algorithmic-discovery implementation roadmap closed on
2026-05-05. Durable discovery contracts now live in the supporting docs listed
below; `PLAN.md` stays focused on the active forward roadmap.

## Purpose

`PLAN.md` is the compact phase marker and roadmap that agents can load on every
task. Detailed contracts, rationale, and reusable workflow guidance belong in
the referenced docs, not here.

The next forward work is a researcher UI: a research cockpit with an
artifact-aware agent copilot for discovery, evaluation, promotion, and
throughput workflows.

## Required References

Read only the references relevant to the task after this file and
`docs/agent_governance.md`:

- `docs/math_appendix.md` - formal simulator MDP and tensor contract
- `docs/training_rules.md` - training boundaries and GPU rollout rules
- `docs/agents.md` - agent model-routing, optional NIM, NAT boundaries, and
  audit expectations
- `docs/algorithmic-discovery/discovery-subsystem.md` - discovery subsystem
  contract, candidate APIs, evaluator artifacts, seed policy, TS1/TS2 targets,
  and promotion rules
- `docs/researcher_ui_contract.md` - UI Phase 0 personas, artifact inventory,
  surface map, seed redaction, audit schemas, and architecture decision
- `docs/future-work.md` - deferred validation, modeling, performance, policy
  tuning, observation, and regularization follow-ups
- `docs/overhead-analysis.md` - TS2 memory diagnostic and minibatch-generator
  fix notes
- `src/inventory_lab/config/discovery.py` - discovery config Pydantic anchor
  consumed by future UI config preview and validation surfaces
- `configs/discovery/seeds/` - named search, validation, and hidden promotion
  seed bundles used by UI redaction and split labeling
- `scripts/check_discovery_docs.py` - discovery documentation guardrail that
  remains part of UI Phase 0 docs-only validation

## Live Guardrails

- The simulator remains the source of truth for state transitions, stochastic
  processes, feasibility, costs, rewards, and KPIs.
- UI, dashboard, and agent layers consume simulator and evaluator artifacts;
  they do not define ranking semantics or MDP behavior.
- Search, validation, and held-out promotion evidence must remain visually and
  programmatically separated so hidden promotion seeds or stress scenarios do
  not leak into future candidate context.
- Every chart, recommendation, and action must trace back to explicit configs,
  manifests, score artifacts, candidate records, seed split labels, hardware,
  code hashes, commands, and artifact paths.
- Launch and agent actions must be auditable records with input artifact IDs,
  model/profile when applicable, permissions, proposed command or config diff,
  expected outputs, status, and timestamps.
- UI work must preserve the documented validation tiers, scaled-network
  coverage expectations for TS1/TS2 wiring changes, and GPU hot-path discipline.
- TS1 readiness limitations remain tracked in `docs/future-work.md`. Keep those
  limitations visible in evaluator output, UI summaries, and promotion artifacts
  until the baseline calibration and candidate-visible observation questions are
  explicitly closed or accepted by human review.

## Future Researcher UI Roadmap

Assumption: the primary user is a researcher or engineer running discovery,
evaluation, and promotion workflows. The UI is a research cockpit with an
artifact-aware agent copilot. Dashboards remain the source of truth for
simulator and evaluator evidence; the agent helps explain, triage, propose,
orchestrate, and draft from explicit artifacts. A free-form chatbot is not the
system of record.

### UI Phase 0 - Product Contract And Artifact Inventory

**Status:** Complete

Goal: define what the UI may read, show, launch, and ask agents to do before any
interactive workflow is implemented.

Implemented by `docs/researcher_ui_contract.md`.

Key work:

- Define personas and workflows for researchers, reviewers, and operators.
- Inventory required artifacts from evaluation and discovery runs:
  `summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`, optional
  trajectories, manifests, score JSON, candidate records, resolved configs,
  journals, experiment trees, automated reviews, throughput summaries, champion
  review packages, and PR drafts.
- Define read-only versus launch-capable surfaces. Initial UI surfaces should be
  read-only unless a human explicitly approves command execution.
- Define seed-split visibility rules for search, validation, and held-out
  promotion evidence.
- Define audit-record schemas for UI launches and agent action cards.
- Decide whether the first implementation extends the existing Dash app or
  introduces a separate UI shell that embeds the Dash KPI dashboard.

Acceptance:

- A UI contract doc or section names personas, artifact inputs, trusted data
  sources, write boundaries, launch permissions, seed redaction rules, and audit
  records.
- The contract maps each planned UI surface to the artifact types it consumes.
- Held-out promotion seed IDs and hidden stress scenarios are excluded from all
  candidate-visible and agent-visible context by design.
- The selected UI architecture explains how it reuses or embeds the existing
  Dash/Plotly dashboard under `src/inventory_lab/dashboard/`.

Validation notes:

- Run documentation checks or targeted searches showing the contract references
  existing artifact names and docs.
- No simulator, GPU, or launch validation is required for this phase unless code
  changes are introduced.

### UI Phase 1 - Read-Only Artifact Browser

**Status:** Complete

Goal: make discovery and evaluation artifacts navigable without changing runs or
launching commands.

Key work:

- Add a run picker for `artifacts/discovery/<run_id>/` and dashboard-ready
  evaluation result directories.
- Show manifests, resolved configs, score JSON, candidate records, gate
  timelines, failure taxonomy, logs, journals, run summaries, throughput
  summaries, and artifact paths.
- Keep failed candidates browsable with failure category, rejection reason,
  static-check output, timing, memory, and relevant logs.
- Show seed split labels without revealing hidden promotion seed IDs.
- Add schema-aware validation and graceful missing-artifact states.

Acceptance:

- A researcher can select a run and inspect all core artifacts without opening
  raw files manually.
- Missing or legacy artifacts produce clear warnings rather than broken pages.
- Search, validation, and promotion artifacts are separated in navigation and
  visual treatment.
- The browser is read-only and cannot mutate configs, artifacts, candidates, or
  simulator state.

Validation notes:

- Add synthetic artifact fixtures covering success, failure, missing-file, and
  hidden-seed-redaction cases.
- Exercise the UI loader and route/page tests without requiring a GPU.

### UI Phase 2 - Evaluation Dashboard Integration

**Status:** Complete

Goal: connect candidate and run context to the existing KPI dashboard while
preserving evaluator authority.

Key work:

- Extend or embed the existing Dash/Plotly dashboard created by
  `src/inventory_lab/dashboard/app.py`.
- Preserve existing loading support in `src/inventory_lab/dashboard/data_loader.py`
  for `summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`, and optional
  trajectory tensors.
- Add candidate-vs-baseline context around total cost, cost components, fill
  rate, service level, inventory turns, working capital, VaR, and CVaR.
- Link KPI views back to candidate records, score JSON, manifests, resolved
  configs, seed split labels, hardware, and validation commands.
- Keep existing dashboard pages for overview, distributions, node/SKU,
  trajectories, and realizations usable for standalone evaluation artifacts.

Acceptance:

- A selected candidate or baseline evaluation can open KPI views with explicit
  artifact provenance.
- Candidate-vs-baseline comparisons prioritize `mean_total_cost` and preserve
  configured KPI guardrails.
- Existing dashboard smoke tests continue to pass with legacy evaluation
  artifacts.
- KPI pages do not infer ranking from UI-only calculations that are absent from
  evaluator artifacts.

Validation notes:

- Extend dashboard tests with paired candidate/baseline fixtures.
- Run the focused dashboard smoke tests for changed pages and loaders.

### UI Phase 3 - Discovery Workbench

**Status:** Complete

Goal: support research triage across candidates, representations, lineage, and
experiment-tree evidence.

Key work:

- Add a leaderboard sorted by evaluator primary metric, with KPI guardrails,
  baseline deltas, gate status, runtime, memory, seed split, representation
  family, and failure category.
- Add experiment-tree views for viability, tuning, main-run, ablation,
  replication, and aggregation nodes.
- Add candidate lineage and mutation history from candidate records and journals.
- Add candidate-vs-baseline comparison pages with evidence links and
  representation-family filters for `centralized_mlp`, `decentralized_mlp`,
  `gnn_policy`, and other supported families.
- Keep failed and repaired candidates visible for research triage.

Acceptance:

- A researcher can identify promising, blocked, failed, repaired, and
  promotion-ready candidates from one workbench.
- Leaderboards show evaluator status and failure categories, not just numeric
  scores.
- Experiment-tree and lineage views link back to immutable artifacts and
  commands.
- Representation-ranking claims remain labeled as limited until TS1 readiness
  questions in `docs/future-work.md` are closed or accepted by human review.

Validation notes:

- Use synthetic discovery stores with diverse candidate statuses and families.
- Add tests for sorting, filtering, failure visibility, lineage links, and TS1
  limitation labels.

### UI Phase 4 - Config Composer And Launch Preview

**Status:** Complete

Goal: make run setup safer by validating configs and previewing commands before
execution.

Key work:

- Add schema-backed editing or generation for discovery configs, target
  scenarios, candidate family, allowed imports, mutation scope, seed bundles,
  gate cascade, timeouts, memory budgets, and device budgets.
- Add dry-run validation that resolves config paths and reports schema errors
  before launch.
- Add command previews for `discover-evaluate`, `discover-run`,
  `discover-promote`, `evaluate`, and dashboard launch workflows.
- Add queued execution only after read-only browsing and dry-run validation are
  stable.
- Record every launch request with config snapshots, user intent, command,
  environment hints, output path, status, and timestamps.

Acceptance:

- The UI can produce a validated config snapshot and exact command preview
  without launching it.
- Launch-capable controls are permission-gated and auditable.
- Commands write outputs under configured artifact roots rather than hidden UI
  paths.
- Dry-run failures are actionable and do not allocate simulator or GPU resources
  unless explicitly required by the command.

Validation notes:

- Test config validation with valid, missing-file, schema-error, and permission
  denied cases.
- Mock queued execution before enabling real command execution.

### UI Phase 5 - Artifact-Grounded Agent Copilot

**Status:** Complete

Goal: add an agent interface that explains and proposes from artifacts without
becoming the authority for simulator or evaluator truth.

Key work:

- Bind chat context to a selected run, candidate, config, gate, promotion
  package, or artifact set.
- Add action cards for proposed repairs, next experiments, summaries, review
  drafts, and command/config changes.
- Require every agent response that recommends action to cite artifact IDs and
  preview the command or config diff.
- Log model/profile, endpoint class, permissions, input artifact IDs, requested
  action, status, and timestamps according to `docs/agents.md`.
- Redact held-out promotion seed IDs and hidden stress scenarios from
  agent-visible context.

Acceptance:

- The copilot can summarize a candidate, explain a failure, propose a repair, or
  draft review material from selected artifacts.
- Agent output is stored as an auditable artifact and never replaces evaluator
  metrics or human approval.
- Agent suggestions that change an MDP element are labeled as modeling
  proposals requiring explicit human review.
- The UI works with agent workflows disabled.

Validation notes:

- Use mocked model responses and fixture artifacts for deterministic tests.
- Test redaction, artifact citation requirements, disabled-agent behavior, and
  action-card audit records.

### UI Phase 6 - Promotion Review Room

**Status:** Complete

Goal: assemble champion evidence for human review without approving or merging
the candidate.

Key work:

- Show champion evidence bundles from `discover-promote`, including
  `champion_review.json` and `champion_pr.md`.
- Present MDP declaration, baseline comparisons, held-out evidence summary,
  KPI decomposition, ablations, replication, runtime, memory, validation
  commands, risks, and known failure modes.
- Redact hidden promotion seed IDs while preserving enough evidence for review.
- Add checklist state for human review readiness without providing merge or
  approval authority.
- Link to relevant candidate records, score JSON, manifests, resolved configs,
  logs, and experiment-tree nodes.

Acceptance:

- A reviewer can inspect the complete promotion package and trace every claim to
  artifacts.
- The room blocks or warns on missing held-out evidence, missing baseline
  comparisons, missing KPI decomposition, or unresolved TS1 readiness labels.
- The UI cannot approve, merge, or silently redefine simulator semantics.
- PR draft material is clearly marked as draft text derived from artifacts.

Validation notes:

- Test complete, incomplete, and redacted promotion package fixtures.
- Verify hidden promotion seed IDs are absent from UI text and agent context.

### UI Phase 7 - Ops And Throughput View

**Status:** Complete

Goal: monitor discovery throughput and orchestration health separately from
simulator KPI ranking.

Key work:

- Show valid rate, timeout rate, failure mix, diversity, candidates per hour,
  GPU-hours per valid candidate, queue state, runtime, and memory.
- Add GPU budget and memory views from evaluator and scheduler artifacts.
- Add NAT/model telemetry for agent orchestration latency, retries, token use,
  tool calls, and failures.
- Keep model/agent telemetry separate from simulator KPIs and policy ranking.
- Add alerts for stalled queues, high invalid-candidate rate, memory-budget
  failures, and artifact-write failures.

Acceptance:

- Operators can diagnose throughput bottlenecks without confusing orchestration
  telemetry for simulator evidence.
- Throughput metrics link to run summaries, candidate records, gate timings, and
  hardware metadata.
- The view distinguishes evaluator failures, scheduler failures, and agent
  workflow failures.
- Queue and launch controls obey the Phase 4 permission and audit model.

Validation notes:

- Test throughput summaries with healthy, degraded, and failed-run fixtures.
- Validate that simulator KPI pages and agent/NAT telemetry remain separate.

## Global UI Success Criteria

1. Every chart, recommendation, and action links back to configs, manifests,
   score artifacts, candidate records, seed split labels, hardware, code hashes,
   commands, and artifact paths.
2. Search, validation, and promotion evidence are visually separated so hidden
   promotion details cannot leak into future candidate prompts.
3. Failed candidates remain browsable and useful for research triage.
4. The simulator and evaluator remain the ranking authority; UI and agent layers
   only read, compare, launch with permission, and explain.
5. Agent workflows are optional and auditable, and disabling them does not break
   simulator, training, evaluation, discovery, or dashboard workflows.
