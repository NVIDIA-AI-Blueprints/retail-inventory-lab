# Plan: Arena code cleanup

Status: proposed; no runtime changes implemented by this plan. The generic
stage pipeline ([judge-subagent-plan.md](judge-subagent-plan.md)) has since
removed the embedded judge, the judge inbox, and the remote-job monitoring
abstraction, which settles items A1, B1, and section D below.

## Goal and scope

Reduce unnecessary code throughout `inventory-arena/`, especially obsolete
migrations, backwards compatibility, unused backend capabilities, and duplicated
transport logic. Also make `services/subagents/service.py` and
`services/experiments/service.py` easier to understand by extracting cohesive
responsibilities. Keep each service the sole runtime owner of its private
registry and the entry point for other components.

Service extraction preserves behavior. Explicit legacy removals below may stop
accepting old records or routes; document those changes rather than carrying
silent conversion paths forward. Prefer the current supported contract and
clear validation errors. Do not build replacement migration infrastructure.
Do not delete or rewrite existing experiment artifacts as part of cleanup.

This cleanup does not implement the managed judge migration, which landed
separately as [the stage pipeline](judge-subagent-plan.md).
Keep simulator semantics and project-owned evaluation inputs outside Arena.

## Codebase inspection and cleanup candidates

Inspected the Arena package layout, runtime composition, config and helpers,
CLI/project setup, embedded judge and inbox, service registries and events,
worker runner/reconciliation/backends, REST/MCP adapters, dashboard modules,
and evaluation templates, with targeted test and caller searches. Findings
below distinguish observed legacy paths from simplifications that need a
contract check before removal. This is a planning review, not proof that every
public symbol without an internal caller is unused externally.

All paths in this section are relative to `inventory-arena/` unless stated
otherwise. The working tree contains ongoing changes to activity storage,
dashboard behavior, packaging, tests, and docs; recheck findings against the
implementation baseline and preserve that work.

### A. Remove obsolete compatibility paths

1. **Discarded structured judge-decision fields.** Done by removal: the stage
   pipeline deleted `services/inbox/` with these fields and their tests.
2. **Startup path migration.** `services/experiments/service.py::__init__`
   reads and potentially rewrites the entire experiment registry to normalize
   legacy absolute paths. Remove constructor-time rewrites and redundant read
   normalization after current relative-path persistence is enforced at write
   boundaries. Inspect all create/update/load paths first. Keep
   `resolve_project_path()` containment checks and runtime resolution of valid
   paths; those protect current operations. Unsupported historical persisted
   paths should produce a clear error without an implicit migration. Verify
   read-only CLI status no longer causes migration writes.
3. **Old response-cache placeholder reconstruction.**
   `ExperimentService._record_worker_message()` recognizes the literal
   `Subagent result saved to <path>.` and reads the cached file to reconstruct
   a response. The current runner persists full output in `job.response` even
   when it writes a cache. Remove that historical placeholder branch and its
   compatibility-only tests after checking current producers. Preserve normal
   worker-response recovery from persisted jobs and the configured response
   cache unless separately retired below.
4. **Retired skill-name deletion during every project update.**
   `cli/project_setup.py::reinstall_project_guidance()` explicitly removes
   `operate-inventory-agent`. Drop that historical upgrade step and its focused
   expectations. Retain refresh of current bundled skills and preservation of
   unrelated/custom files. Old user-owned files need not be found and deleted
   by the normal update command.
5. **Old dashboard route.** `services/api/service.py` serves `/cost-evolution`
   alongside `/metric-evolution`; dashboard routing also recognizes the older
   name. Keep the canonical metric route and remove the old alias from both
   sides and route-specific tests/docs after checking references. Do not
   introduce a redirect solely to retain compatibility.

### B. Remove unused execution abstractions

1. **Durable remote-job monitoring.** Done: the stage pipeline removed the
   remote-job protocol methods, the `MONITOR` action, runner remote polling,
   and `SubagentJob.remote_job_id`. The Dashboard job dialog still renders a
   "Remote job" row that now always shows "None"; remove it with other
   dashboard cleanup.
2. **Simplify reconciliation after that removal.** Mostly done: trivial
   status-only handlers are collapsed and the recovered-monitor capacity path
   is gone, keeping `REDISPATCH`, `INTERRUPT`, `CANCEL`, and `COMPLETE`. Review
   the backend `FAIL` outcome, which no backend emits, separately from service
   failures for missing backends or failed reconciliation.
3. **Consolidate evaluation process state into job records.** Replace
   `.arena/evaluation-processes/<thread-id>/state.json` with a typed optional
   process record on `SubagentJob`. Persist process phase, PID/boot/start-time
   identity, and exit code through service-owned lifecycle updates. Reuse the
   job's saved evaluation request rather than storing another copy. The backend
   reports execution facts; `SubagentService` remains the only job registry
   owner. Remove the backend's `_state_path()`, `_read_record()`,
   `_write_record()`, and separate directory machinery after reconciliation
   reads the job's process record.

   Preserve durable writes before launch, after acquiring process identity,
   and after exit, before reporting completion. An optional record must
   distinguish work not yet launched from uncertain launch ownership. Keep
   PID-reuse protection, safe orphan cleanup, refusal to replay submitted work,
   and recovery of captured stdout after a recorded successful exit. Process
   state remains distinct from scientific evaluation results. If lifecycle
   persistence cannot preserve these boundaries without introducing another
   coordinator, retain the existing sidecar until it can.

   Add focused crash-boundary tests for launch intent without a PID, a running
   process with saved identity, recorded exit before job finalization, and a
   mismatched/reused PID. Verify both request and thread identity before
   recovering output or signalling a process. Do not add a permanent dual
   reader or automatically delete historical sidecars. Document the cutover
   requirement to stop active evaluations and reconcile outstanding attempts
   with the old implementation before switching storage.
4. **Response cache as an optional second pass.** `runner.py` maintains Markdown
   cache naming/slug helpers, config, and `response_path` alongside the full
   durable response. Determine whether user workflows consume those exported
   files. If they do not, retire the cache feature and its configuration,
   path validation, helpers, and payload fields together. Otherwise retain it
   as an explicit export feature. Never confuse this with evaluation stdout
   capture, which is needed for process recovery.

### C. Reduce duplicated transport and presentation code

- `services/experiments/operations.py` and `services/api/service.py` independently
  assemble experiment summaries and artifact reads; both already share
  `experiment_flags()` and `stage_jobs()`. Share a small typed read/operation
  result where the semantics actually match. Preserve deliberately different
  payloads: MCP uses bounded conversation text and lean job summaries; REST
  serves the dashboard's structured messages and activity views.
- REST moves already build a typed receipt from the service result. The shared
  paginated-message response still passes the operation's serialized JSON;
  return a typed result internally and serialize at transport boundaries. Avoid
  a new repository or query-service layer for these transformations.
- Keep transport-specific error mapping in REST and MCP. Review repeated REST
  not-found/conflict handling for a small shared mapper only where status
  semantics agree; do not replace clear handlers with a generic action router.
- `services/api/service.py::_build_app()` combines route declaration, response
  projection, server lifecycle, and SSE. Extract cohesive route registration or
  response helpers after eliminating duplication; retain API service ownership
  of server lifecycle, subscriptions, and client queues.
- `services/api/static/dashboard.js` combines board state, lineage/metric
  charts, conversation rendering, activity pagination, dialogs, and requests.
  Extend the existing ES-module pattern (`board.js`, `move.js`,
  `metrics.js`, `confirmation.js`) for coherent view responsibilities, using
  explicit inputs/callbacks. Preserve the new activity pagination and stale
  response guards. Do not treat every optional field or empty collection as
  compatibility code: absent data, disconnected requests, and empty states
  occur in current operation. Remove old-schema rendering branches only when
  their current API contract guarantees the replacement.

### D. Coordinate large removals with the judge migration

Done. The stage pipeline removed the embedded `agent/` graph with its prompts
and middleware, `services/inbox/`, the root `JudgeConfig` and model settings,
the inbox recovery tools, routes, and UI, their startup wiring, the
DeepAgents, LangGraph, and LangChain dependencies, and `helpers.nested_get()`.
`/mcp-judge/` remains as the credential-gated endpoint of the ACP judge; the
FastMCP and ACP dependencies stay.

Project-local MCP and generated permission setup in `cli/project_setup.py` is
also active behavior today. Remove it in the migration that introduces runtime
worker configuration and documents external manager connectivity. Do not drop
working manager setup in an unrelated cleanup commit. The user preference for
avoiding old migration code favors a documented current-format cutover rather
than adding permanent dual readers or auto-converters; reconcile any required
one-time rollout tooling with the judge migration plan explicitly.

### E. Checked areas to retain

- Registry atomic replacement, deep-copy isolation, path encoding, and
  append-log partial-line recovery protect current persistence. The registry
  comment about ignoring old database files is not a migration implementation;
  do not add deletion or conversion of those files.
- Evaluator orphan cleanup, PID/start-time identity checks, cancellation
  shielding, and refusal to replay submitted work protect running processes.
  A test using an old sidecar does not by itself make the generic invalid-record
  handling obsolete. Replace obsolete fixtures with current malformed-record
  fixtures where appropriate, keeping the recovery boundary covered.
- ACP permission handling, unsupported client-callback responses, process-group
  isolation, and configuration capability failures remain required behavior.
  Do not remove them solely because normal runs avoid those branches.
- CLI process detection, health/readiness, lazy imports, validated config edits,
  logging shutdown, and project custom-file preservation have current purposes.
  No blanket simplification is proposed for these areas.
- Evaluation template containment/hashing and native receipt checks are current
  integrity checks. `bundle.json` support mirrors an Inventory Lab contract;
  calling it legacy in prose does not authorize an Arena-only removal. A
  contract change would require a separate Lab-scoped review. Keep installed
  evaluation scripts self-contained in consumer projects.
- Do not drop supported manager harnesses, simplify provider configuration, or
  remove tests merely because they increase line count. Prove an obsolete
  contract or a redundant implementation first.

## Cleanup order and completion criteria

1. Recheck callers, current tests, docs, package exports, and ongoing work for
   each candidate. Keep a dedicated branch per coherent change. Do not add a
   compatibility shim in response to a test that exists only for retired input.
2. Remove the remaining independent obsolete paths from section A. Add focused
   current-contract or rejection tests where behavior changes. Record
   unsupported historical state in release/workflow documentation without
   rewriting users' artifacts.
3. Finish section B: review the backend `FAIL` outcome, then consolidate
   evaluation process state into job records as a separate change, verifying
   crash boundaries before removing sidecar persistence. Preserve real process
   recovery and session resumption.
4. Perform the service extractions below on the reduced code. Retire duplicate
   activity capture after reviewing the status API change. Decide the optional
   response-cache retirement from actual consumers.
5. Consolidate shared transport results and extract API/dashboard responsibilities
   only where doing so reduces duplication or coupling.
6. Judge-dependent deletions are done (section D).

For every deletion, remove tests devoted solely to accepting obsolete inputs;
retain or replace tests protecting current behavior and failure boundaries.
Search again for retired names and check packaged project assets. Record which
candidates were removed, retained with a concrete consumer, or deferred to the
judge migration. No new dependency, generic framework, automatic data migration,
or reduction target by line count is required.

## Proposed boundaries

### Subagent service

| Module | Responsibility |
| --- | --- |
| `activity.py` | Internal run activity component: buffering, chunk merging, sequence allocation, append-log access, flush timers, and pending permission tracking. |
| `sessions.py` | Explicit-input helpers for selecting a previous resumable session and calculating the conversation replay slice. |
| `lifecycle.py` | Pure rules that produce an updated job and explicit effects from a lifecycle update. Extract only after activity and session work clarifies the remaining coupling. |
| `service.py` | Public methods, registry access, backend/session calls, dispatch locks, active thread/run association, lifecycle persistence and event publication. |

Retain the existing `runner.py`, `reconciler.py`, `task_manager.py`, and backend
boundaries. Do not introduce another scheduler, recovery coordinator, or public
service.

The activity component owns the activity append log and its associated caches,
timers, and live permission index. Give it a narrow interface for recording,
reading, flushing, closing a run, and querying pending permissions. It must not
receive the service or its registry. The service associates backend updates
with a run, applies permission-driven lifecycle updates, and resolves choices
through the backend. Preserve event ordering by making recording results
explicit and leaving service coordination visible.

Session helpers receive jobs, messages, and relevant identifiers; they do not
load registries or call backends. Keep busy checks and backend `new()`/`resume()`
under service coordination. Calculate replay against the actual returned
session ID so a backend that creates a fresh session receives the needed
history.

If lifecycle rules are extracted, return an updated model and explicit effects
rather than saving or publishing inside the helper. Keep late-result handling,
terminal-event deduplication, active-run cleanup, and activity flushing ordered
by the service. Avoid a generic state-machine framework.

### Experiment service

| Module | Responsibility |
| --- | --- |
| `evaluation.py` | Enforce configured metric definitions on a completed evaluation's metrics. The evaluation backend already parses the response and checks its request ID. |
| `conversation.py` | Extend existing message models and formatting with pure helpers for worker-message construction, deduplication, and evaluation response presentation where useful. |
| `service.py` | Public operations, experiment registry writes, the `STAGES` table and its completion handler, per-experiment locks, artifact access, conversation persistence, and coordination with `SubagentService`. |

The stage pipeline keeps stage rules in the `STAGES` table and one completion
handler in `service.py`, so no separate `workflow.py` is planned.

Evaluation helpers receive the experiment/evaluation context, relevant jobs,
metric definitions, and proposed metrics explicitly. The experiment service
fetches jobs through `SubagentService` and reads report artifacts itself.
Preserve existing error types and messages. Do not move evaluator process
execution, project provenance checks, or simulator-specific validation into
these helpers.

Conversation helpers return messages or updated message collections. Persist
them through the experiment service; do not create a separate conversation
registry or a second state owner. Keep worker session replay in the subagent
package because it depends on backend delivery and resumption semantics.

## Invariants to preserve

- Other components use owning-service methods, never extracted internals or
  another service's registry.
- After scheduling a job, subagent dispatch returns without yielding so the
  experiment service can save the run as the experiment's current run before
  execution begins. If that save fails, stop the accepted run.
- Dispatch locks, busy-session guards, move/message idempotency, and session
  resumption after interrupted turns retain their existing semantics.
- A successfully completed turn confirms input delivery. Failed, cancelled,
  or interrupted turns retain the current replay behavior; a fresh session
  receives the required history.
- Job state is saved before the corresponding lifecycle event is published.
  Preserve current start/terminal behavior, including late result retention
  and terminal notification deduplication. Changes required by the judge plan
  belong to that migration.
- Activity retains sequence identity when streamed entries grow. Flush pending
  entries at run completion and shutdown, including activity emitted while
  backends close. Preserve current log failure behavior and exclude raw
  private thoughts.
- Pending permissions remain live-process state and continue to control
  `WAITING`/`RUNNING`; closing a run clears its unresolved requests.
- Recording metrics still requires a matching completed evaluation, with
  unchanged metric bounds and completeness rules.
- Reconciliation, backend cancellation, and service startup/shutdown retain
  their existing owners and ordering.

## Service decomposition sequence

1. **Establish the baseline.** Work on a dedicated branch. Inspect current
   changes and preserve unrelated work. Map existing focused tests to the
   invariants above; add regression coverage only for gaps needed to protect
   the extractions.
2. **Extract subagent activity.** Move the log, buffering state, sequence logic,
   timers, and pending permission index together. Retain public service wrappers
   and the service's backend-to-run association and lifecycle coordination.
3. **Extract evaluation validation.** Move the checks in experiment
   `_record_result()` and `_validated_metrics()` into explicit-input helpers.
   Keep job lookup, persistence, and result/status events in the experiment
   service.
4. **Extract session decisions.** Move previous-session selection and message
   replay calculations out of subagent `dispatch()`. Keep asynchronous backend
   operations, locking, job creation, and scheduling in the service.
5. **Reassess the remaining code.** Extract conversation transformations and
   lifecycle rules only where they form a useful independent unit. Do not
   split ordinary CRUD or add pass-through classes merely to shorten files.
6. **Document and validate.** Update the code organization and ownership
   description in `docs/development/architecture.md`. Keep exports and public
   service signatures stable. Review the diff for accidental behavior changes.

The first extractions should be independently reviewable.

## Validation and acceptance

Use existing service tests as the main integration boundary. Focus coverage on
activity chunk merging and log reads, flush and shutdown behavior, permission
transitions, session replay after each terminal outcome, fresh-session fallback,
busy guards, dispatch save failure, and evaluation identity/metric rejection.
Retain API-facing coverage for activity and permission behavior. Add helper
tests for meaningful rule combinations rather than mirroring each moved method.

Run from the repository root while iterating:

```bash
uv run --directory inventory-arena python -m pytest tests/test_subagent_service.py tests/test_experiment_service.py tests/test_api_service.py
```

For cleanup changes also run the affected config, CLI, backend,
registry, MCP, and conversation tests. Dashboard changes must include
`tests/test_dashboard_metrics.py`, which runs the Node dashboard test files;
ensure Node is available so those checks actually execute.

After completing the refactor, run Arena's package checks:

```bash
uv run --directory inventory-arena python -m ruff check inventory_arena tests
uv run --directory inventory-arena python -m mypy inventory_arena
uv run --directory inventory-arena python -m pytest
```

Service decomposition acceptance requires unchanged externally observable
behavior and persisted formats. The explicit cleanup removals above may change
legacy acceptance and unused public fields, with updated tests and docs.
All work requires explicit ownership of each extracted component's state, no registry
access across service boundaries, and passing relevant checks. Document any
environment-dependent checks that cannot run. File length is an outcome, not an
acceptance target.
