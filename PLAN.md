# Plan

## Current Phase

**Current Phase:** Phase 4 - Prompt And Task Packet Compaction

**Status:** pending

**Next Phase:** Phase 5 - Analysis, Docs, And Operations Hardening

**Approval Gate:** Phase 4 is pending. It may be launched by explicit human
approval or by a parent `/implement-whole-plan` coordinator; this Phase 3
closeout does not start it.

This roadmap fixes discovery LLM context growth by separating append-only
provenance from bounded, seed-redacted LLM working context. Each phase is scoped
so GPT-5.5 can be initialized with the phase brief, required reads, and
acceptance checks below.

## Problem Statement

The README discovery workflow currently lets archived idea and candidate
artifacts leak into planning context. `discover-plan-candidates` loads ideas from
all `ideas/idea_*.json` files, while `discover-suggest` refreshes
`ideas/index.jsonl`; stale or inactive ideas therefore keep entering NAT
planning. Candidate score artifacts, selector context, prompt metadata, and task
packets also grow with run history. The fix is a durable context contract, not a
larger model context window or manual artifact cleanup.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/multi-agent-architecture.md`
- `docs/discovery_operations.md`
- `configs/discovery/seeds/`
- `README.md` Multi-Agent Policy Discovery section
- Phase-specific files listed below

## Non-Goals

- Do not change simulator transition, demand, lead-time, reward, cost, KPI,
  graph, evaluator, rollout, or seed semantics.
- Do not expose hidden promotion seed IDs, hidden stress configs, or per-seed
  promotion traces to candidate prompts.
- Do not add LLM calls, network calls, plotting, or filesystem logging to
  simulator, rollout, training, or evaluator hot paths.
- Do not solve this by deleting historical artifacts or increasing token limits.

## Plan-Wide Implementation Contracts

Every phase must preserve these contracts:

- `Current Phase` means the next actionable incomplete phase. Completed phases
  are recorded in their roadmap section status, not in the top marker.
- Search, validation, and promotion seed visibility remains unchanged:
  promotion seed IDs, hidden stress-config paths, and per-seed promotion traces
  never become candidate-visible or NAT planning context.
- Context budgets are measured in explicit units, not only item counts. Bounded
  artifacts must report `max_items`, `max_chars_per_item`, `max_total_chars`,
  optional `max_bytes`, raw source count, included count, omitted count, emitted
  chars/bytes, truncation reason, and inclusion reason.
- LLM/NAT working-context coverage is entry-point specific. Idea-production
  changes cover `discover-suggest` and `configs/discovery/nat/suggest.yaml`;
  planning changes cover standalone `discover-plan-candidates`, the
  `discover-run --resume` NAT planning path, and the relevant planning NAT
  configs; analysis changes cover `discover-analyze` and
  `configs/discovery/nat/analyze.yaml`. Shared context-schema changes must
  cover every affected consumer.
- Hash-addressed artifacts must hash the exact persisted bytes or canonical JSON
  payload used by downstream consumers, and manifests/traces must cite the
  artifact IDs and hashes they consumed.

Evidence summaries share one canonical contract across planning and analysis
surfaces. Phase 0 must define this contract before later phases wire behavior.
Minimum required fields:

- `evidence_pack_id`, `evidence_pack_hash`, `schema_version`, and `created_at`.
- `source_artifact_refs`: artifact ID, path, kind, hash, candidate-visible flag,
  and consumed byte or canonical JSON hash basis.
- `sections`: typed summary sections such as elites, diverse alternatives, near
  misses, failures, recent attempts, or analysis findings.
- `budget_report`: the plan-wide budget units for every evidence section.
- `redaction_audit`: hidden seed IDs absent, hidden stress paths absent,
  per-seed promotion traces absent, and scanned artifact paths.
- `consumer_contract`: allowed consumers, fail-closed requirements, and required
  downstream citation fields.

`DiscoveryContextPack` is the typed boundary between append-only archives and
LLM/NAT working context. Phase 0 must define it before later phases wire
behavior. Minimum required fields:

- `schema_version`, `context_pack_id`, `context_pack_hash`, `created_at`.
- `source_artifact_refs`: artifact ID, path, kind, hash, candidate-visible flag.
- `idea_catalog`: selected compact idea entries with lifecycle status,
  visibility, inclusion reason, omitted counts, and full-record hash/path.
- `candidate_evidence`: references to canonical evidence-pack sections with
  inclusion reason, omitted-count summaries, and source score/record hashes.
- `budget_report`: the budget units listed above for every pack section.
- `redaction_audit`: hidden seed IDs absent, hidden stress paths absent,
  per-seed promotion traces absent, and scanned artifact paths.
- `consumer_contract`: allowed consumers, required fail-closed behavior, and the
  downstream artifact fields that must cite the context pack hash.

Idea lifecycle status and catalog visibility are separate concepts:

- Lifecycle `status` continues to describe the idea record state, for example
  `proposed`, `selected`, `rejected`, `combined`, `implemented`, or `archived`.
- Catalog `visibility` determines planning eligibility: `active` ideas may enter
  default planning context; `inactive` ideas stay archived and are excluded
  unless explicitly allowed by a reviewed operator flow.
- Legacy/default mapping is explicit: `proposed`, `selected`, `combined`, and
  `implemented` default to `active`; `rejected` and `archived` default to
  `inactive`. Any future `superseded` state must map to `inactive` unless the
  index explicitly reactivates a replacement.
- Explicit `--idea-id` requests must fail closed for missing IDs, inactive IDs,
  hash/path mismatches, and malformed index entries.

## Phase 0 - Discovery Context Contract

**Goal:** Define the archive, index, and LLM working-context contract before
changing behavior.

**Status:** complete

**Scope:**

- Add the `DiscoveryContextPack` design to discovery docs.
- Define live idea index semantics, lifecycle status versus catalog visibility,
  the shared evidence-pack schema, context budgets, inclusion reasons, artifact
  hashes, and redaction requirements.
- Add typed config/model fields for `DiscoveryContextPack` and
  `DiscoveryContextBudgetConfig` without wiring behavior yet.
- Define the byte/hash contract for persisted packs, budget reports, redaction
  audits, and downstream context-pack citations.

**Phase-specific reads:**

- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/nat_tools.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`

**Acceptance checks:**

- Docs state that append-only archives are not LLM prompt input.
- Config schema exposes bounded context budgets with conservative defaults and
  explicit `max_items`, `max_chars_per_item`, `max_total_chars`, and optional
  `max_bytes` units.
- `DiscoveryContextPack` schema is versioned, hash-addressed, seed-redacted, and
  includes source refs, budget report, redaction audit, and consumer contract.
- The shared evidence-pack schema is versioned, hash-addressed, seed-redacted,
  budgeted by section, and reusable by both planning and analysis contexts.
- Docs define idea lifecycle status versus catalog visibility, including legacy
  status mapping and fail-closed explicit `--idea-id` behavior.
- `uv run python scripts/check_discovery_docs.py`
- Focused config/model tests pass.

## Phase 1 - Index-Driven Idea Catalog

**Goal:** Make idea visibility explicit and deterministic.

**Status:** complete

**Scope:**

- Introduce an `IdeaCatalog` API that reads the authoritative live index instead
  of globbing all idea JSON artifacts for planning.
- Preserve full idea files as immutable archive records.
- Add index fields for lifecycle status, catalog visibility, replacement or
  supersession metadata, full-record hash, compact summary hash, and inclusion
  reason.
- Keep `discover-suggest` index refresh and `write_idea_record` append behavior
  consistent with the new catalog contract.

**Phase-specific reads:**

- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/nat_register.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/task_packets.py`
- `configs/discovery/nat/suggest.yaml`
- `tests/regression/test_discovery_ideas_selector.py`
- `tests/regression/test_discovery_nat_config.py`

**Acceptance checks:**

- Stale `ideas/idea_*.json` files do not enter planning unless active in the
  live index.
- Explicit `--idea-id` still works and fails closed for inactive or missing IDs.
- Explicit `--idea-id` also fails closed for index/full-record hash mismatches,
  path traversal, malformed index entries, and inactive superseded ideas.
- `discover-suggest`, NAT result registration, and `write_idea_record` produce
  the same lifecycle, visibility, hash, path, and inclusion-reason fields that
  `IdeaCatalog` consumes.
- Existing seed-redaction scans remain enforced.
- Large synthetic idea-pool tests prove the idea-catalog portion of NAT planning
  input cardinality and emitted chars/bytes is bounded.

## Phase 2 - Bounded Candidate Evidence Memory

**Goal:** Replace raw all-candidate artifact fan-in with deterministic evidence
summaries.

**Status:** complete

**Scope:**

- Add `CandidateEvidenceMemory` that summarizes elites, diverse alternatives,
  near misses, failures, and recent attempts under explicit quotas.
- Make `discover-plan-candidates` and the `discover-run --resume` planning path
  pass bounded evidence-pack artifacts to NAT instead of every evaluated
  candidate score and record path.
- Replace raw candidate artifact fan-in in planning with one hash-addressed
  `candidate_evidence_pack` artifact and compact references to full artifacts.
- Keep full score, gate, review, and candidate artifacts linked by hash and path
  for audit and rerun.

**Phase-specific reads:**

- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/discovery/analysis.py`
- `configs/discovery/nat/plan_candidates.yaml`
- `configs/discovery/nat/discovery_loop.yaml`
- `tests/regression/test_discovery_runner.py`
- `tests/regression/test_discovery_analysis.py`

**Acceptance checks:**

- Candidate evidence pack size and emitted chars/bytes are bounded by config even
  with 100+ candidates.
- Selector context records inclusion reasons and omitted-count summaries.
- Full evaluator artifacts remain reproducible and discoverable by hash/path.
- No hidden promotion evidence is visible in planning context.
- NAT `input_artifact_ids` for planning remains bounded and cites the evidence
  pack rather than raw per-candidate score/record paths.

## Phase 3 - Context-Pack Planning Flow

**Goal:** Make `DiscoveryContextPack` the only NAT planning input surface.

**Status:** complete

**Scope:**

- Build and persist a context pack before NAT plan-candidate execution.
- Change `discover-plan-candidates` so `read_redacted_artifacts` receives the
  context pack and selected compact references, not the entire archive.
- Change the `discover-run --resume` planning path to consume the same context
  pack contract as standalone planning.
- Hydrate full idea bodies only after selector output chooses IDs, using
  hash/path validation against the live index.
- Add manifest and trace references to the context pack for audit.

**Phase-specific reads:**

- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/nat_runner.py`
- `src/inventory_lab/discovery/nat_register.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `configs/discovery/nat/plan_candidates.yaml`
- `configs/discovery/nat/discovery_loop.yaml`
- `tests/regression/test_discovery_nat_config.py`

**Acceptance checks:**

- NAT planning input artifacts remain bounded as idea and candidate archives
  grow.
- Context packs are seed-redacted and hash-addressed.
- NAT traces cite the context pack ID and input hash.
- Planning workflow traces, manifests, and NAT input metadata cite the context
  pack hash instead of rebuilding planning context from raw archives.
- Standalone `discover-plan-candidates` and `discover-run --resume` produce the
  same bounded context-pack shape for equivalent archives.
- Existing fail-closed NAT behavior remains intact.

## Phase 4 - Prompt And Task Packet Compaction

**Goal:** Stop duplicating large boilerplate and full context in candidate-facing
artifacts.

**Status:** pending

**Scope:**

- Refactor prompt and task-packet builders to consume context-pack references and
  validated selected details produced by Phase 3.
- Keep candidate-visible text focused on objective, selected mechanisms,
  mutation surface, hard constraints, and evaluation intent.
- Reference shared API, governance, and evaluation contracts by version/hash
  where the harness can validate them.
- Add prompt/task-packet size checks using the plan-wide budget units.

**Phase-specific reads:**

- `src/inventory_lab/discovery/prompts.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/opencode_harness.py`
- `tests/regression/test_discovery_task_packets.py`

**Acceptance checks:**

- Prompt markdown and metadata stay under configured budgets.
- Prompt metadata and task-packet JSON contain context-pack references and
  budget reports, not duplicated full context payloads.
- Task packets remain sufficient for candidate implementation and rerun.
- Candidate-visible artifacts include no hidden seed or stress details.
- OpenCode harness validation still has all required hashes and contracts.

## Phase 5 - Analysis, Docs, And Operations Hardening

**Goal:** Extend bounded context to analysis and document the new operator flow.

**Status:** pending

**Scope:**

- Make `discover-analyze` consume bounded evidence packs instead of unbounded
  run-history artifacts.
- Ensure `discover-analyze` and analysis NAT configs consume bounded analysis
  evidence packs rather than raw full-history score/review/candidate artifacts.
- Update README and discovery runbooks to show the context-pack workflow.
- Add troubleshooting guidance for live indexes, context packs, inclusion
  reasons, and omitted-count summaries.
- Add scale regression coverage for large idea and candidate archives.

**Phase-specific reads:**

- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/solution_db.py`
- `configs/discovery/nat/analyze.yaml`
- `README.md`
- `docs/discovery_operations.md`
- `docs/researcher_ui_contract.md`

**Acceptance checks:**

- Analysis context remains bounded in item count and emitted chars/bytes with
  many candidates and solution records.
- README sequential commands describe context-pack inspection.
- README and runbooks document how to inspect budget reports, redaction audits,
  inclusion reasons, omitted counts, and context-pack hashes.
- Docs guardrail passes.
- Focused discovery regression tests pass.

## Final Closeout Criteria

- `discover-suggest`, `discover-plan-candidates`, `discover-run`, and
  `discover-analyze` distinguish archive artifacts from LLM working context.
- Large synthetic runs prove idea and candidate growth does not increase NAT
  planning or analysis context beyond configured item, char, and byte budgets.
- Prompt and task-packet artifacts are compact, seed-redacted, hash-addressed,
  and reproducible.
- Every NAT trace, prompt metadata, task packet, run summary, and manifest that
  used bounded planning context cites the relevant context-pack or evidence-pack
  hash.
- Existing simulator/evaluator semantics and GPU hot-path boundaries are
  unchanged.
- Validation evidence includes focused discovery tests, docs guardrails, and any
  affected lint checks.
