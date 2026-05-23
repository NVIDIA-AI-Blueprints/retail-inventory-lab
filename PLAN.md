# Plan

## Current Phase

**Current Phase:** Phase 0 - UI Launch Contract And Preview Parity

**Status:** pending

**Next Phase:** Phase 1 - Artifact-Grounded Blueprint And Prerequisite Resolver

**Approval Gate:** This plan is ready for `/implement-whole-plan`. Implementation
starts at Phase 0 and proceeds sequentially only after each phase passes its
finish-phase validation.

This roadmap replaces the completed TS1 discovery repair roadmap. It is the
self-contained executable implementation contract for the Discovery Loop Console
and incorporates the reviewed UI-plan and `PLAN.md` requirements directly into
the phase scopes, plan-wide contracts, acceptance checks, and final closeout
criteria. Completed work from the old roadmap has been removed from this file.

## Problem Statement

The prior UI plan proposes a launch-capable Dash console for the discovery loop, but
several parts of the design would make implementation unsafe or brittle:

- It assumes the launch audit `command_kind` is free-form even though
  `docs/researcher_ui_contract.md` and `launch_preview.py` currently enumerate a
  narrower command set.
- It treats UI audit state as the prerequisite source of truth instead of the
  existing artifact graph, hashes, score files, and manifests.
- It stores long-running subprocess state in Dash process memory, which cannot
  survive browser refreshes, server reloads, debug reloader forks, or UI process
  restarts.
- It asks the UI to launch interactive CLI flows and dashboard server processes
  through the same batch-step lifecycle used for terminating discovery commands.
- It describes mutable "immutable" audit records and raw promotion stdout
  handling in ways that can weaken provenance and hidden-seed redaction.

The implementation must fix these root causes at the contract and workflow
boundaries. Do not solve them with local button disablement, nullable audit
fields, ad hoc path checks, hidden fallback execution, or in-memory-only process
state.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `PLAN.md`
- `.cursor/skills/implement-whole-plan/SKILL.md`
- `.cursor/skills/start-phase/SKILL.md`
- `.cursor/skills/finish-phase/SKILL.md`
- `README.md`
- `docs/researcher_ui_contract.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/config_schema.md`
- `docs/agent_roles_and_routing.md`
- `src/inventory_lab/config/discovery.py`
- `configs/discovery/seeds/`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/researcher_ui/app.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/researcher_ui/launch_preview.py`
- `tests/smoke/test_launch_preview.py`
- `tests/smoke/test_artifact_browser.py`
- `tests/smoke/test_cli.py`

## Non-Goals

- Do not change simulator transition, demand, lead-time, supplier,
  lost-sales/backorder, rationing, inventory nonnegativity, cost, reward, KPI,
  graph, rollout, or seed semantics.
- Do not move simulator, evaluator, baseline-comparison, gate, score, or
  promotion authority into the UI.
- Do not expose hidden promotion seed IDs, hidden stress config paths, or
  per-seed promotion traces through stdout panes, audit records, agent action
  cards, candidate-visible context, launch previews, or UI caches.
- Do not implement launch behavior with mocked commands, fake subprocesses in
  production paths, fallback runners, hidden in-process evaluator calls, or
  terminal stdin automation.
- Do not make dashboard servers participate in discovery-step dependency
  decisions.
- Do not let a `passed` audit record override missing, stale, invalid, or
  mismatched artifacts.
- Do not add broad repository-wide UI rewrites, unrelated visual redesigns, or
  card-heavy landing pages.

## Plan-Wide Implementation Contracts

Every phase must preserve these contracts:

- `Current Phase` means the next actionable incomplete phase. Completed phases
  are recorded in their phase sections, not in the top marker.
- The UI is downstream of discovery artifacts. It may launch documented CLI
  commands after explicit approval, but artifacts remain authoritative for
  score, status, baseline comparison, seed split, promotion eligibility, and KPI
  movement.
- Every launch preview must be schema-backed, preview-first, approval-gated,
  audit-recorded, and reproducible from persisted argv plus validated inputs.
- Audit records must be explicit artifacts under a durable launch reservation
  that is created before process spawn and linked to the relevant run or result
  directory once that directory is known. State transitions must be append-only
  or hash-linked with atomic writes; do not rely on in-memory state for
  provenance.
- The canonical launch registry is `ui_launches/<launch_id>/` with a
  materialized latest-state record and append-only events. Existing
  `launch_audits/ui_launch_*.json` records are legacy provenance inputs only;
  the browser must read them without treating them as reattachable runner state.
- Run-local artifact references must be normalized, run-relative when possible,
  readable, hash-addressed where the producer exposes hashes, and redaction
  checked before display.
- NAT/OpenCode-backed steps must fail closed when credentials, `inf_key`,
  `opencode`, workflow traces, model telemetry, output summaries, or required
  reviews are missing. This readiness is a prerequisite gate before any
  affected UI launch, not only a post-launch failure category.
- The browser can infer launchable actions from existing artifacts, including
  CLI-created runs. UI audit records are launch provenance, not artifact truth.
- Commands whose authoritative result is stdout-only must not be modeled as
  artifact-producing launch steps. The console must either use an
  artifact-grounded resolver and explicit UI selection event, or first add a
  durable CLI output artifact contract with typed validation.
- `discover-promote` launched from the UI must always carry a resolver-resolved
  candidate node ID with a persisted UI selection event. The CLI's `"auto"`
  literal is forbidden in UI launch previews, runner spawn paths, and any
  audit-recorded `command_preview` or `replay_command`.
- Every UI-launched batch command must set an explicit output flag whose value
  becomes the produced run or result directory. `evaluate` previews must
  always supply `--output-dir`. The launch reservation's intended output root
  equals the produced output root for batch commands, so no post-launch
  rename or scan is needed to link provenance.
- Dashboard launches are service-kind. Their launch records track
  `service_endpoint` (host, port, URL), health, and stop state instead of an
  output root or expected-output checklist.
- Promotion-aware streams and previews must pass through `redact_for_ui` and a
  hidden-seed leak check before display or UI-managed persistence. Each launch
  carries two preview surfaces: a display `command_preview` that has been
  redacted and leak-scanned, and a sealed `replay_command` retained only
  inside the reservation for exact rerun. Builders fail closed when the leak
  scan rejects a token.
- Execution locking for batch launches uses two axes. Axis 1 is the UI
  reservation lock under `<artifact_root>/ui_launches/<launch_id>/` that
  blocks UI-vs-UI collisions for the same intended output root. Axis 2 is a
  runner pre-spawn freshness probe against the intended output root that
  detects an active CLI or prior UI runner sentinel (PID file, recent
  journal-tail mtime, in-progress experiment-tree node). Either axis failing
  blocks the launch before `subprocess.Popen` with a structured
  `blocked_reason`.
- Launch reservations follow an explicit `reservation_status` lifecycle:
  `reserved -> spawning -> running -> {passed, failed, cancelled, abandoned}`.
  Reservations stuck in `reserved` or `spawning` past a configured threshold
  with no recorded PID are transitioned to `abandoned`, releasing the axis-1
  lock for the intended output root.
- Optional CLI controls must preserve config defaults unless the user explicitly
  sets an override or a blueprint requires a safety flag.
- Documentation guardrails must continue to pass, including
  `uv run python scripts/check_discovery_docs.py`.

## Phase Execution Schema For `implement-whole-plan`

Each phase is intended to be executed by one fresh phase sub-agent under
`.cursor/skills/implement-whole-plan/SKILL.md`. To keep phase boundaries
machine-checkable, every phase section must include:

- `**Status:** pending|in_progress|complete|blocked`
- `**Expected write surfaces:**` listing the files, directories, or modules the
  phase is allowed to modify.
- `**Implementation order:**` listing ordered substeps for the phase agent.
- `**Validation commands:**` listing exact commands the phase agent must run
  before closeout.
- `**Acceptance checks:**` listing evidence that must be true before
  `finish-phase` can mark the phase complete.

If a phase cannot satisfy its validation commands because a required fixture,
credential, GPU-visible run, or interface contract is missing, mark the phase
`blocked`, state the missing contract exactly, and stop. Do not invent
placeholder implementations, fake fixtures, fallback libraries, hidden mocks, or
simulated success paths to satisfy the plan.

## Phase 0 - UI Launch Contract And Preview Parity

**Goal:** Make every launchable discovery-console command explicit in the UI
contract and preview layer before adding execution.

**Status:** pending

**Scope:**

- Update `docs/researcher_ui_contract.md` so Phase 4 launch commands include
  every UI-launched `discover-*` command from README, plus `evaluate` and
  `dashboard` where those remain launchable.
- Extend `CommandKind`, `LaunchPreview`, audit records, and tests for
  `discover-baseline`, `discover-review`, `discover-suggest`,
  `discover-plan-candidates`, `discover-implement-candidate`,
  `discover-analyze`, and `discover-human-decision`.
- Classify `discover-select-candidate` as resolver-backed and not a normal
  artifact-producing launch unless a durable CLI output artifact contract is
  added deliberately. Do not use captured stdout as promotion-selection truth.
- Fix existing preview builders so optional CLI flags are omitted unless a user
  override or blueprint safety requirement sets them.
- Add `discover-promote --allow-blocked` preview support and the `allow_blocked`
  audit-metadata field, and preserve the fact that it affects process exit
  behavior only, not promotion eligibility. The typed `champion_review.json`
  validator that maps `package_status="blocked"` to `execution_status=failed`
  lands with the Phase 1 resolver and is enforced by the Phase 2 runner.
- Forbid `candidate_node_id == "auto"` in the `discover-promote` preview
  builder and reject it at preview-validation time. UI-launched promotion must
  always carry a resolver-resolved node ID derived from the Phase 1
  artifact-grounded selector with a persisted UI selection event.
- Require every UI-launched batch command preview to set an explicit output
  flag, including `evaluate --output-dir`. Builders must reject a preview
  whose batch command has no durable output root.
- Add command metadata as a typed `command_meta` table covering at minimum
  `requires_nat_credentials`, `requires_opencode_binary`, `requires_inf_key`,
  `requires_workflow_config`, `requires_promotion_redaction`,
  `interactive_allowed`, `launch_kind` (`batch|service|resolver_only`),
  `persistent_output_required`, `allow_blocked_supported`, and the named
  `OutputCheck` identifiers per command. Phase 0 owns the schema, the
  per-command metadata values, and tests asserting metadata presence; the
  preflight execution and `OutputCheck` validator implementations land in
  Phase 1, and runner enforcement lands in Phase 2.
- Add typed preview-rendering support for two surfaces per command: a
  `command_preview` for display that has been passed through `redact_for_ui`
  and the hidden-seed leak scan when the command is marked
  `requires_promotion_redaction`, and a sealed `replay_command` retained only
  inside the launch reservation. Audit records must include
  `redaction_applied`, the redaction summary, and the post-redaction leak-scan
  status. Builders fail closed when the leak scan rejects a token.
- Reject any preview that renders `--interactive` for a command flagged
  `interactive_allowed=False`. Use the typed metadata, not a literal substring
  check, so future builder refactors cannot quietly re-enable interactive
  prompts from the UI.
- Extend `_validate_discovery_output_path` enforcement to every new preview
  builder that writes artifacts under a UI-supplied path. Outputs outside the
  discovery config `artifact_root` must be rejected at preview time.
- Reconcile README and operations examples that use terminal-only
  `discover-plan-candidates --interactive` with the UI contract: CLI docs may
  document interactive terminal use, but UI blueprints must use explicit Dash
  selection controls and repeated `--idea-id` flags.
- Do not add `--launched-by-ui` or other UI-only CLI flags in Phase 0. Document
  launch provenance fields in the UI audit schema; the persistent runner owns
  launch provenance until a downstream artifact schema can store it honestly.
- Keep command rendering through argv lists. Do not shell-quote strings for
  execution.

**Phase-specific reads:**

- `src/inventory_lab/researcher_ui/launch_preview.py`
- `src/inventory_lab/cli.py`
- `src/inventory_lab/run.py`
- `src/inventory_lab/discovery/baseline.py`
- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/implementation.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/human_interaction.py`
- `tests/smoke/test_launch_preview.py`
- `tests/smoke/test_cli.py`
- `tests/smoke/test_artifact_browser.py`

**Expected write surfaces:**

- `src/inventory_lab/researcher_ui/launch_preview.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `README.md`
- `docs/researcher_ui_contract.md`
- `docs/discovery_operations.md`
- `tests/smoke/test_launch_preview.py`
- `tests/smoke/test_cli.py`
- `tests/smoke/test_artifact_browser.py`
- `tests/unit/researcher_ui/test_launch_preview_commands.py`
- `PLAN.md` phase bookkeeping only

**Implementation order:**

1. Update the contract first, including command kinds, the typed
   `command_meta` table, launch-kind metadata, two-surface preview rendering
   (`command_preview` vs `replay_command`), and audit fields for explicit
   approval, service launch state, resolver-only actions, human action,
   redaction status, `allow_blocked`, and `service_endpoint`.
2. Extend `CommandKind`, `LaunchPreview`, and audit serialization without
   breaking existing preview consumers. Add the per-command `command_meta`
   values and a metadata-presence test for every command.
3. Add preview builders for the missing discovery commands, using exact CLI
   signatures and preserving omitted optional flags. Reject any batch-kind
   preview that cannot identify a durable output root (including `evaluate`
   without `--output-dir`); service-kind and resolver-only commands are
   exempt and must record `service_endpoint` or resolver-only metadata
   instead.
4. Add command-specific dry-run validation that can run without external
   services: config paths, run dirs, candidate refs, baseline packs, task
   packet refs, idea IDs, `--allow-blocked` preview semantics, the
   `discover-promote auto` disallowance, the `interactive_allowed=False`
   guard against rendering `--interactive`, and the
   `_validate_discovery_output_path` artifact-root enforcement for every
   builder that writes artifacts. Declare NAT/OpenCode requirements through
   `command_meta` only; the preflight check executions and typed
   `OutputCheck` validators land in Phase 1.
5. Implement the two-surface preview rendering: pass the display
   `command_preview` through `redact_for_ui` and the hidden-seed leak scan
   when `requires_promotion_redaction=True`, fail closed on leak detection,
   and persist the sealed `replay_command` plus redaction metadata in the
   preview/audit record.
6. Document launch provenance in audit metadata without adding UI-only CLI
   flags or changing discovery command behavior.
7. Update existing browser/audit consumers so Phase 0 schema additions remain
   readable before the persistent runner lands.
8. Add focused tests for command argv rendering, omitted defaults, audit
   schema, artifact-browser compatibility, dashboard service metadata,
   promotion blocked-preview semantics, `discover-promote auto` rejection,
   `interactive_allowed` enforcement, `evaluate --output-dir` requirement,
   two-surface preview redaction, and `_validate_discovery_output_path`
   coverage for every new builder.
9. Update phase bookkeeping after validation passes.

**Validation commands:**

```bash
uv run python -m pytest tests/smoke/test_launch_preview.py tests/smoke/test_cli.py tests/smoke/test_artifact_browser.py tests/unit/researcher_ui/test_launch_preview_commands.py -q
uv run python scripts/check_discovery_docs.py
```

**Acceptance checks:**

- Every Discovery Loop Console command has exactly one preview builder with
  schema-backed validation, typed `command_meta`, and tests, or is explicitly
  marked resolver-only with tests proving it is not launched as an
  artifact-producing subprocess.
- Existing `discover-run` previews no longer force `--max-candidates 100` or
  any other optional override when the user did not set it.
- `discover-promote` previews can include `--allow-blocked`, the audit
  metadata records `allow_blocked`, and `candidate_node_id == "auto"` is
  rejected at preview time with an explicit error so UI launches always carry
  a resolver-resolved node ID.
- `discover-plan-candidates` previews never launch the terminal
  `--interactive` prompt path from the UI. The block is enforced by the
  typed `interactive_allowed=False` metadata, and a focused test asserts the
  invariant for every command flagged as non-interactive.
- `discover-select-candidate` is not considered promotion-selection truth via
  captured stdout; the UI contract requires resolver-backed selection or a
  future durable output artifact.
- Every UI-launched batch command preview sets an explicit output flag.
  `evaluate` previews without `--output-dir` are rejected, and every new
  preview builder that writes under a UI-supplied path enforces
  `_validate_discovery_output_path` against the discovery config
  `artifact_root` with tests proving the rejection.
- Every command flagged `requires_promotion_redaction=True` renders a
  display `command_preview` that has been passed through `redact_for_ui` and
  the hidden-seed leak scan, persists a sealed `replay_command` in the
  reservation/audit payload, and fails closed when the leak scan rejects a
  token. Audit records expose `redaction_applied`, the redaction summary,
  and the leak-scan status.
- README, operations docs, UI contract, and preview code agree on CLI
  interactive use versus UI non-interactive selection.
- Phase 0 does not add UI-only CLI flags, discovery execution behavior, or
  preflight execution. NAT/OpenCode requirements are declared in
  `command_meta` only.
- The contract, browser audit reader, and code agree on `command_kind`
  values, `launch_kind`, `service_endpoint`, `allow_blocked`,
  `interactive_allowed`, redaction fields, and the rest of the audit schema.
- Focused preview, CLI, browser, and docs guardrail tests pass.

## Phase 1 - Artifact-Grounded Blueprint And Prerequisite Resolver

**Goal:** Define the Discovery Loop Console blueprint graph and make
prerequisites depend on real artifacts, not only UI audit status.

**Status:** pending

**Scope:**

- Add `discovery_console.py` with typed `StepBlueprint`, `StepContext`,
  `InputCheck`, `OutputCheck`, and `StepReadiness` models.
- Define the smoke, TS1 step-through, one-click runner, TS2 stress, and
  promotion review blueprints from README, `docs/researcher_ui_contract.md`, and
  this plan's self-contained launch contracts.
- Build an artifact-grounded resolver that inspects existing run directories,
  normalized artifact refs, schema-valid JSON, score/gate status, candidate
  IDs, task packets, idea catalog entries, baseline packs, promotion packages,
  and human decisions.
- Treat UI audit records as launch provenance only. Existing CLI-created runs
  should unlock steps when artifacts are valid.
- Add typed output validators for each artifact-writing command rather than
  relying on exists-and-non-empty checks. Include a typed
  `champion_review.json` validator that surfaces `package_status`
  (`needs_human_review` vs `blocked`) plus structured blocker findings so
  Phase 2 can fail closed when `--allow-blocked` is set and the package is
  blocked.
- Add NAT/OpenCode readiness checks to `StepReadiness` for every affected
  blueprint, using the named checks declared by Phase 0 `command_meta`:
  required credentials, `inf_key`, executable/tool availability, workflow
  config paths, trace expectations, output summaries, and required review
  artifacts. Each check is a typed function with deterministic inputs and
  outputs that can be exercised without invoking the external service. A
  failed preflight blocks launch.
- Add resolver-backed promotion candidate selection for
  `discover-select-candidate` semantics without treating stdout as a durable
  output artifact. The selector output is the authoritative source for the
  `discover-promote` `candidate_node_id`, so UI-launched promotion never
  passes the CLI's `"auto"` literal.
- Add a non-interactive UI idea-selection model that defines the explicit
  selection event payload and feeds selected `--idea-id` values to the preview
  builder. Persisting that event lands in Phase 2 with the durable runner.

**Phase-specific reads:**

- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/researcher_ui/launch_preview.py`
- `src/inventory_lab/discovery/artifacts.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/task_packets.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/human_interaction.py`
- `src/inventory_lab/discovery/nat_runner.py`
- `tests/smoke/test_artifact_browser.py`
- `tests/smoke/test_launch_preview.py`

**Expected write surfaces:**

- `src/inventory_lab/researcher_ui/discovery_console.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/researcher_ui/launch_preview.py`
- `tests/unit/researcher_ui/test_discovery_console.py`
- `tests/smoke/test_artifact_browser.py`
- `tests/smoke/test_launch_preview.py`
- `PLAN.md` phase bookkeeping only

**Implementation order:**

1. Define the blueprint and check dataclasses with no Dash callback dependency.
2. Implement artifact loaders and validators using existing browser loaders,
   discovery models, and normalized run-relative paths where possible.
3. Encode the dependency graph so artifacts can satisfy prerequisites even when
   no UI audit exists.
4. Add command-specific `OutputCheck` validators for baseline packs, reviews,
   scores, gates, ideas, selector decisions, task packets, implementation
   handoffs, analysis reports, runner summaries, promotion packages, and
   human decisions. The promotion-package validator must expose
   `package_status` and structured blocker findings so a successful exit code
   under `--allow-blocked` does not silently imply promotion readiness.
5. Add NAT/OpenCode preflight checks to blueprint readiness using the typed
   command-metadata identifiers declared in Phase 0, and prove affected steps
   remain blocked when the external contract is missing. Each check returns
   structured findings; none invoke remote services to determine readiness.
6. Add resolver-backed promotion selection and UI-side explicit idea-selection
   data models without invoking CLI interactive mode or persisting selection
   events before Phase 2.
7. Add tests with valid, missing, stale, wrong-gate, wrong-candidate, and
   CLI-created artifact fixtures.
8. Update phase bookkeeping after validation passes.

**Validation commands:**

```bash
uv run python -m pytest tests/unit/researcher_ui/test_discovery_console.py tests/smoke/test_artifact_browser.py tests/smoke/test_launch_preview.py -q
uv run python scripts/check_discovery_docs.py
```

**Acceptance checks:**

- A valid CLI-created smoke or TS1 run can unlock downstream console steps
  without any UI audit record.
- A `passed` UI audit cannot unlock a step when required artifacts are missing,
  stale, invalid, wrong-gate, or wrong-candidate.
- Expected-output status comes from typed validators with structured findings.
- `discover-plan-candidates` UI selection is explicit and non-interactive.
- NAT/OpenCode-backed cards are not launch-ready when credentials, `inf_key`,
  `opencode`, workflow configs, trace expectations, or required reviews are
  missing.
- Promotion candidate selection is resolver-backed and produces structured
  eligibility findings without relying on captured stdout. The resolver
  output is the only source for the `discover-promote` candidate node ID;
  the CLI's `"auto"` literal is never produced by Phase 1 selector outputs.
- The typed `champion_review.json` validator surfaces
  `package_status` and structured blocker findings that Phase 2 can use to
  override a successful exit code when `--allow-blocked` is set and the
  package is blocked.
- Promotion-aware artifact checks preserve hidden seed redaction.
- Focused console, browser, preview, and docs tests pass.

## Phase 2 - Persistent Step Runner And Audit Lifecycle

**Goal:** Add real launch execution with durable state, process control, output
tailing, artifact heartbeat, and redaction-safe audit records.

**Status:** pending

**Scope:**

- Add `step_runner.py` with a persistent execution registry rooted in a
  pre-spawn launch reservation under
  `<artifact_root>/ui_launches/<launch_id>/`. The reservation holds the
  intended output root supplied by the preview, which equals the produced
  output root for batch commands.
- The reservation layout must include append-only event records, a typed
  `reservation_status` lifecycle (`reserved -> spawning -> running ->
  {passed, failed, cancelled, abandoned}`), and a materialized latest-state
  record that the artifact browser can load. Legacy
  `launch_audits/ui_launch_*.json` files remain readable as non-reattachable
  provenance only.
- Spawn batch commands with `subprocess.Popen` using argv lists and process
  groups. Capture stdout/stderr incrementally without blocking. For
  `discover-promote`, the runner consumes the sealed `replay_command` from
  the reservation so the spawned argv matches the approved launch exactly;
  the display `command_preview` is only used for UI rendering.
- Reattach to running or completed executions from persisted records after a
  browser refresh or app restart. On reattach, any reservation in `reserved`
  or `spawning` past a configured threshold with no recorded PID is
  transitioned to `abandoned`, the axis-1 lock for the intended output root
  is released, and the abandon reason is recorded in the event log.
- Implement atomic audit writes, append-only transition events or hash-linked
  state updates, two-axis execution locking, and clear handling for stale
  PIDs.
  - Axis 1: the UI reservation lock under
    `<artifact_root>/ui_launches/<launch_id>/`, indexed by intended output
    root, blocks UI-vs-UI collisions for the same target.
  - Axis 2: a runner pre-spawn freshness probe against the intended output
    root inspects PID files, journal-tail mtime within a configured
    staleness window, and in-progress experiment-tree nodes to detect a
    concurrent CLI or prior UI runner. Either axis failing must block the
    launch before `subprocess.Popen` and write a structured `blocked_reason`
    to the reservation event log.
- Enforce Phase 1 launch readiness, including NAT/OpenCode preflight and the
  `discover-promote` `candidate_node_id == "auto"` rejection, in the runner
  immediately before spawn so callbacks cannot bypass blueprint gating.
- Persist `launch_id`, intended output root, produced output root, argv
  (sealed `replay_command` plus the redacted display `command_preview`),
  environment summary, approval event, process metadata, output offsets,
  redaction summary, leak-scan status, and `allow_blocked` before or
  immediately after the state transition that starts the subprocess.
- Persist explicit UI selection events for non-interactive idea and promotion
  candidate choices, with artifact refs and hashes, inside the same
  reservation event log used for process launches.
- Track artifact heartbeat by snapshotting and diffing run-dir files, but
  make pass/fail depend on Phase 1 typed output validators.
- For `discover-promote`, the runner must mark `execution_status=failed`
  whenever the reservation recorded `allow_blocked=true` and the typed
  `champion_review.json` validator reports `package_status="blocked"`,
  regardless of the process exit code.
- Tail `journal.jsonl` with offset tracking and detect shrink/rewind as a
  hard concurrency error that blocks new launches for that run dir.
- Implement cancel with SIGTERM and bounded SIGKILL escalation, recording
  the final state.
- For promotion-aware steps, redact stdout/stderr before UI buffering or
  UI-managed persistence and run a hidden-seed leak scan. The display
  `command_preview` rendered in the UI must also be redaction- and
  leak-scan-checked; the sealed `replay_command` is never displayed.

**Phase-specific reads:**

- `src/inventory_lab/researcher_ui/discovery_console.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/researcher_ui/launch_preview.py`
- `docs/researcher_ui_contract.md`
- `tests/unit/researcher_ui/test_discovery_console.py`

**Expected write surfaces:**

- `src/inventory_lab/researcher_ui/step_runner.py`
- `src/inventory_lab/researcher_ui/discovery_console.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/researcher_ui/launch_preview.py`
- `docs/researcher_ui_contract.md`
- `tests/unit/researcher_ui/test_step_runner.py`
- `tests/unit/researcher_ui/test_discovery_console.py`
- `PLAN.md` phase bookkeeping only

**Implementation order:**

1. Define the pre-spawn launch reservation layout, the `reservation_status`
   lifecycle, materialized latest-state record, append-only audit event
   schemas, and legacy launch-audit read model.
2. Implement atomic write helpers, the axis-1 UI reservation lock, the
   axis-2 runner pre-spawn freshness probe, and the abandoned-reservation
   reattach transition. The lock contract must prevent UI-vs-UI collisions
   for the same intended output root and detect CLI-vs-UI collisions before
   `subprocess.Popen`.
3. Persist the approved launch record (including sealed `replay_command`,
   redaction summary, leak-scan status, and `allow_blocked`) and enforce
   Phase 1 readiness immediately before `subprocess.Popen`. Then implement
   batch subprocess launch, streaming capture, journal tailing, artifact
   snapshot/diff, poll, cancel, stale-PID detection, produced-output
   linking (intended root == produced root for batch commands), and
   reattach.
4. Persist UI selection events through the reservation log without
   launching stdout-only helper commands as artifact producers.
5. Wire execution completion to Phase 1 typed output validators, not raw
   file existence. For `discover-promote` with `allow_blocked=true`, mark
   `execution_status=failed` when `package_status="blocked"` regardless of
   exit code.
6. Add redaction-safe stdout/stderr handling for promotion-aware launches
   and enforce the two-surface preview contract (display `command_preview`
   plus sealed `replay_command`) at runner entry.
7. Add tests using stub Python commands for success, failure, long-running
   output, cancellation, reattach, journal rewind, artifact diff, preflight
   block, selection events, legacy audit reading, redaction, the abandoned
   reservation transition (including a crash-during-reservation
   simulation), CLI-vs-UI collision detection, intended-root linking, and
   `allow_blocked` `package_status="blocked"` completion semantics.
8. Update phase bookkeeping after validation passes.

**Validation commands:**

```bash
uv run python -m pytest tests/unit/researcher_ui/test_step_runner.py tests/unit/researcher_ui/test_discovery_console.py -q
uv run python -m ruff check src/inventory_lab/researcher_ui tests/unit/researcher_ui
```

**Acceptance checks:**

- A running launch can be reloaded from persisted registry state without the
  original `StepRunHandle` object.
- A launch whose output directory does not exist yet has durable, reattachable
  registry state before the child process starts. For batch commands, the
  intended output root equals the produced output root, and a test proves
  the reservation and the produced run directory point at the same path for
  a smoke-tier launch.
- The reservation `reservation_status` lifecycle (`reserved -> spawning ->
  running -> {passed, failed, cancelled, abandoned}`) is enforced, and
  reattach transitions stuck reservations to `abandoned` with the axis-1
  lock released. Tests cover at least one crash-during-reservation
  simulation.
- The two-axis lock contract is exercised: axis 1 blocks a second UI launch
  for the same intended output root, axis 2 blocks a UI launch when a CLI
  runner sentinel (PID file, recent journal mtime, or in-progress
  experiment-tree node) is detected against the same target. Both failures
  record a structured `blocked_reason` and never call `subprocess.Popen`.
- The artifact browser ops view can read both new `ui_launches/<launch_id>/`
  latest-state records and legacy `launch_audits/ui_launch_*.json`
  provenance.
- NAT/OpenCode-backed launches and `discover-promote` previews with
  `candidate_node_id == "auto"` fail before spawn when Phase 1 readiness or
  the resolver-resolved ID is not satisfied.
- Explicit UI idea and promotion-candidate selections are persisted as
  reservation events with source artifact refs and hashes.
- Cancel terminates the process group and records
  `execution_status=cancelled`.
- Exit code 0 with missing or invalid typed outputs records `failed`, not
  `passed`. For `discover-promote` with `allow_blocked=true`, an exit code
  of 0 combined with `package_status="blocked"` records `failed` and
  surfaces the typed blocker findings.
- Journal shrink or rewind blocks subsequent launches in that run dir until
  the condition is surfaced.
- Promotion-aware stdout/stderr and the display `command_preview` are
  redacted and leak-scanned before display or UI persistence; the sealed
  `replay_command` is never rendered in the UI.
- Focused runner and console tests plus ruff pass.

## Phase 3 - Discovery Console UI Integration

**Goal:** Add the Dash Discovery Loop Console tab with approval, launch,
progress, and artifact-refresh workflows for smoke and TS1 step-through runs.

**Status:** pending

**Scope:**

- Add a top-level Discovery Loop Console tab to `artifact-browser` while keeping
  the existing run picker and run-detail layout intact.
- Render step cards from Phase 1 blueprints with prerequisite findings, command
  preview, dry-run issues, approval/deny controls, and Run/Cancel controls.
- Add `dcc.Interval` polling that refreshes execution state, stdout/stderr tail,
  last journal event, artifact heartbeat, and typed expected-output status.
- Auto-refresh browser state after artifact changes and deep-link expected
  outputs to existing artifact preview cards where possible.
- Wire smoke tier and TS1 step-through tier, including explicit idea and
  task-packet pickers. NAT/OpenCode-backed TS1 cards must remain disabled until
  Phase 1 readiness and Phase 2 runner preflight both pass.
- Keep dashboard launches visible only as previews or service-launch controls
  reserved for Phase 4.
- Preserve existing agent copilot, ops/throughput, promotion room, workbench,
  and artifact rendering behavior.

**Phase-specific reads:**

- `src/inventory_lab/researcher_ui/app.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/researcher_ui/discovery_console.py`
- `src/inventory_lab/researcher_ui/step_runner.py`
- `src/inventory_lab/researcher_ui/agent_copilot.py`
- `tests/smoke/test_artifact_browser.py`
- `tests/unit/researcher_ui/test_discovery_console.py`
- `tests/unit/researcher_ui/test_step_runner.py`

**Expected write surfaces:**

- `src/inventory_lab/researcher_ui/app.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/researcher_ui/discovery_console.py`
- `src/inventory_lab/researcher_ui/step_runner.py`
- `tests/unit/researcher_ui/test_discovery_console.py`
- `tests/unit/researcher_ui/test_step_runner.py`
- `tests/smoke/test_artifact_browser.py`
- `PLAN.md` phase bookkeeping only

**Implementation order:**

1. Refactor the app layout just enough to add tabs without changing existing
   run-detail rendering semantics.
2. Render blueprint-driven step cards and readiness findings as pure functions
   before adding callbacks.
3. Add approval, deny, run, cancel, and polling callbacks that call the
   persistent runner and surface pre-spawn readiness failures without starting a
   subprocess.
4. Add state refresh so new artifacts update the existing detail, workbench,
   ops, and promotion sections.
5. Wire smoke and TS1 step-through tiers, including non-interactive idea and
   task-packet pickers.
6. Add layout and callback tests for disabled/enabled controls, approval gates,
   output checklist state, refresh behavior, and existing browser regressions.
7. Update phase bookkeeping after validation passes.

**Validation commands:**

```bash
uv run python -m pytest tests/unit/researcher_ui/test_discovery_console.py tests/unit/researcher_ui/test_step_runner.py tests/smoke/test_artifact_browser.py -q
uv run python -m ruff check src/inventory_lab/researcher_ui tests/unit/researcher_ui tests/smoke/test_artifact_browser.py
```

**Acceptance checks:**

- The artifact browser starts with the existing run-detail behavior intact and a
  new Discovery Loop Console tab available.
- Run buttons remain disabled until preview validation, prerequisite artifacts,
  and explicit approval pass.
- Smoke and TS1 step-through cards launch only documented non-interactive CLI
  commands through `step_runner.py`.
- TS1 NAT/OpenCode-backed cards show actionable preflight blockers and cannot
  launch when credentials, `inf_key`, workflow configs, `opencode`, trace
  expectations, or required review artifacts are missing.
- Live stdout tail, journal event, artifact heartbeat, and typed output status
  update from persisted runner state.
- New artifacts refresh existing artifact-browser views without duplicating
  ranking or KPI logic.
- Focused UI, runner, artifact-browser, and ruff checks pass.

## Phase 4 - Runner, Dashboard Service, Promotion, And Hidden-Seed Safety

**Goal:** Complete the long-running runner, dashboard, TS2, and promotion UI
flows with correct service lifecycle and hidden-seed safeguards.

**Status:** pending

**Scope:**

- Wire `discover-run` as a long-running batch step with journal-tail UX,
  resume controls, gate selection, `--single-gate`, max-worker controls, and
  config-default-preserving optional overrides.
- Add the TS2 stress step card pinned to `--gate ts2_scaled_stress`.
- Add the held-out promotion runner card pinned to
  `--gate held_out_promotion --single-gate` with promotion-aware redaction.
- Add resolver-backed promotion candidate selection, `discover-promote
  --allow-blocked`, and `discover-human-decision` cards with deterministic
  blocker display and human accepted-decision confirmation. UI-launched
  `discover-promote` must always pass the resolver-resolved
  `candidate_node_id` (never the CLI `"auto"` literal), and the card must
  use the Phase 1 typed `champion_review.json` validator to render
  `package_status` so blocked packages stay visibly blocked even when the
  process exited zero under `--allow-blocked`. Do not launch
  `discover-select-candidate` as a stdout-only artifact producer unless a
  durable output artifact contract has been added and tested.
- Implement dashboard launches as service launches with port selection,
  health check, PID tracking, `service_endpoint` (host, port, URL) tracking,
  and explicit stop state. Dashboard records carry `service_endpoint`
  instead of `output_root` and never participate in the
  expected-output-checklist semantics used for batch steps.
- Extend Phase 1 NAT/model telemetry and OpenCode preflight coverage for runner,
  TS2, dashboard-adjacent, and promotion flows. Fail hard without retrying or
  silently degrading.
- Add integration coverage for the smoke tier through the real runner and unit
  coverage for promotion redaction, dashboard service launch state, and human
  action audit fields.

**Phase-specific reads:**

- `src/inventory_lab/researcher_ui/app.py`
- `src/inventory_lab/researcher_ui/discovery_console.py`
- `src/inventory_lab/researcher_ui/step_runner.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/dashboard/app.py`
- `src/inventory_lab/dashboard/data_loader.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/human_interaction.py`
- `docs/researcher_ui_contract.md`

**Expected write surfaces:**

- `src/inventory_lab/researcher_ui/app.py`
- `src/inventory_lab/researcher_ui/discovery_console.py`
- `src/inventory_lab/researcher_ui/step_runner.py`
- `src/inventory_lab/researcher_ui/artifact_browser.py`
- `src/inventory_lab/researcher_ui/launch_preview.py`
- `docs/researcher_ui_contract.md`
- `tests/unit/researcher_ui/test_discovery_console.py`
- `tests/unit/researcher_ui/test_step_runner.py`
- `tests/integration/test_discovery_console_smoke.py`
- `tests/smoke/test_launch_preview.py`
- `PLAN.md` phase bookkeeping only

**Implementation order:**

1. Add runner and TS2 blueprints to the rendered console and ensure optional
   overrides are omitted unless explicitly set.
2. Add promotion blueprints with resolver-backed candidate selection,
   hidden-seed redaction, deterministic blocker display, `--allow-blocked`
   semantics, and human-action audit fields.
3. Add dashboard service launch support separate from terminating batch steps.
4. Extend NAT/OpenCode environment preflight checks for the newly enabled
   runner, TS2, and promotion blueprints.
5. Add integration smoke coverage for `discover-review` and
   `discover-evaluate baseline_smoke` through the console runner.
6. Add unit coverage for held-out redaction, dashboard service health, stop
   state, promotion blocked package rendering, and accepted-decision gating.
7. Update phase bookkeeping after validation passes.

**Validation commands:**

```bash
uv run python -m pytest tests/integration/test_discovery_console_smoke.py tests/unit/researcher_ui/test_discovery_console.py tests/unit/researcher_ui/test_step_runner.py tests/smoke/test_launch_preview.py -q
uv run python scripts/check_discovery_docs.py
```

**Acceptance checks:**

- `discover-run` progress is driven by persisted runner state and
  `journal.jsonl` tailing, not by in-memory-only handles.
- Dashboard launches are recorded as services with `service_endpoint`,
  health, and stop state, not as discovery-step passes, and never
  participate in the batch expected-output checklist.
- Held-out promotion launch previews, output streams, and artifacts are
  redacted and leak-scanned before display. The display `command_preview`
  is redacted; the sealed `replay_command` is never rendered in the UI.
- Candidate selection for promotion is displayed from artifact-grounded
  eligibility findings and persisted UI selection events, not captured
  stdout. UI-launched `discover-promote` carries the resolver-resolved
  `candidate_node_id` and never the CLI `"auto"` literal.
- `discover-human-decision accepted` requires explicit reviewer
  confirmation, human action metadata, reviewer, and rationale.
- `discover-promote --allow-blocked` can write a blocked package without
  turning blocked evidence into promotion eligibility. The UI renders
  `package_status` from the typed `champion_review.json` validator, and the
  card surfaces `execution_status=failed` when `package_status="blocked"`
  even though the process exited zero.
- Integration smoke and focused unit/docs tests pass.

## Phase 5 - Documentation, Operations Runbook, And Final Validation

**Goal:** Align user documentation, operations guidance, and final validation
with the implemented launch-capable Discovery Loop Console.

**Status:** pending

**Scope:**

- Update `README.md` and `docs/discovery_operations.md` to describe the UI
  workflow for smoke, TS1 step-through, TS1 runner, TS2 stress, and promotion
  review tiers.
- Document the audit lifecycle, artifact-grounded prerequisites,
  config-default-preserving controls, dashboard service lifecycle, cancellation,
  resume, redaction, and failure triage behavior.
- Update `docs/researcher_ui_contract.md` with any final schema details that
  landed during implementation.
- Ensure docs do not imply the UI can approve candidates, hide blockers, edit
  configs, or establish promotion readiness without deterministic artifacts and
  human review.
- Run the full UI-focused validation suite and the standard non-GPU/ruff/docs
  checks.
- Record manual smoke evidence only when credentials, OpenCode, and
  GPU-visible hardware are actually available. If not available, document the
  missing contract and do not fake evidence.

**Phase-specific reads:**

- `README.md`
- `docs/discovery_operations.md`
- `docs/researcher_ui_contract.md`
- `scripts/check_discovery_docs.py`
- `tests/integration/test_discovery_console_smoke.py`
- `tests/unit/researcher_ui/`
- `tests/smoke/test_artifact_browser.py`
- `tests/smoke/test_launch_preview.py`

**Expected write surfaces:**

- `README.md`
- `docs/discovery_operations.md`
- `docs/researcher_ui_contract.md`
- `scripts/check_discovery_docs.py`
- `tests/integration/test_discovery_console_smoke.py`
- `tests/unit/researcher_ui/`
- `tests/smoke/test_artifact_browser.py`
- `tests/smoke/test_launch_preview.py`
- `PLAN.md` phase bookkeeping only

**Implementation order:**

1. Update README and operations docs with the implemented UI flow and launch
   boundaries.
2. Update the UI contract with final audit, service, redaction, and artifact
   prerequisite schema details.
3. Update documentation guardrails only for durable anchors that now exist.
4. Run UI-focused validation, non-GPU tests, ruff, and docs guardrails.
5. Run or explicitly document the availability blocker for manual UI smoke
   evidence that requires NAT/OpenCode credentials or GPU-visible hardware.
6. Verify no docs claim smoke evidence, UI audits, unattended automation, or
   dashboard launches establish promotion readiness.
7. Update phase bookkeeping after validation passes.

**Validation commands:**

```bash
uv run python -m pytest tests/unit/researcher_ui/ tests/integration/test_discovery_console_smoke.py tests/smoke/test_artifact_browser.py tests/smoke/test_launch_preview.py -q
uv run python -m pytest -m "not gpu and not slow"
uv run python -m ruff check src/ tests/
uv run python scripts/check_discovery_docs.py
```

**Acceptance checks:**

- README and operations docs describe the launch-capable console accurately and
  preserve simulator/evaluator/promotion authority boundaries.
- The UI contract matches the implemented audit and service schemas.
- Documentation guardrails pass.
- UI unit, integration smoke, non-GPU, and ruff checks pass, or the phase is
  blocked with an exact missing external contract.
- Manual evidence, if recorded, is labeled with the actual environment and does
  not expose hidden promotion seeds.

## Final Closeout Criteria

- Every artifact-writing or service command exposed by the UI has a preview
  builder, typed `command_meta`, approval gate, audit record, and typed
  output validation or service health validation.
- Stdout-only helper commands are either resolver-backed UI actions with
  explicit persisted selection events or have a durable CLI output artifact
  contract before exposure.
- Artifact-grounded prerequisites, not UI audit records alone, control step
  readiness.
- NAT/OpenCode-backed steps are blocked before spawn when credentials,
  `inf_key`, workflow configs, `opencode`, trace expectations, model
  telemetry, output summaries, or required reviews are missing. Preflight
  execution lives in Phase 1; Phase 0 only declares the metadata.
- Long-running batch commands survive refresh/restart through persisted
  execution registry state.
- Launch provenance is durable before process spawn, even for commands that
  create their output directory during execution. Reservations follow the
  `reserved -> spawning -> running -> {passed, failed, cancelled, abandoned}`
  lifecycle, and stuck `reserved`/`spawning` reservations transition to
  `abandoned` on reattach with their axis-1 lock released.
- Every batch command preview supplies an explicit output flag (including
  `evaluate --output-dir`); the intended output root in the reservation
  equals the produced output root for batch commands.
- New launch reservations and legacy `launch_audits` records are both
  visible in the ops/browser surfaces with clear reattachability semantics.
- Interactive CLI prompts are not launched from the web UI. The block is
  enforced through typed `interactive_allowed=False` metadata, not literal
  substring checks.
- UI-launched `discover-promote` always carries a resolver-resolved
  `candidate_node_id`. The CLI `"auto"` literal is rejected by the preview
  builder and the runner.
- `--allow-blocked` is recorded in the reservation, and completion marks
  `execution_status=failed` when the typed `champion_review.json` validator
  reports `package_status="blocked"`, regardless of process exit code.
- Dashboard launches are modeled as services with `service_endpoint`,
  health, and stop state, and never participate in the batch
  expected-output checklist.
- Two-axis execution locking is exercised: axis-1 reservation locks block
  UI-vs-UI collisions; the axis-2 runner pre-spawn freshness probe detects
  CLI-vs-UI collisions before `subprocess.Popen`.
- Promotion-aware streams, display `command_preview` tokens, and artifacts
  are redacted and hidden-seed leak scanned before display or UI-managed
  persistence. The sealed `replay_command` is never rendered in the UI.
- Expected-output checks validate schemas, gates, candidate IDs, source
  refs, package status, and hashes where available.
- The existing artifact browser, workbench, ops view, agent copilot, KPI
  dashboard integration, and promotion review room keep their current
  behavior unless explicitly extended by this plan.
- Existing simulator/evaluator semantics, seed boundaries, and GPU hot-path
  rules remain unchanged.
