# Live Subagent Activity Plan

## Goal

Show useful live Codex/ACP progress in the Dashboard job drawer without
persisting or exposing raw model reasoning. Preserve the final response as the
durable job output.

## Current Behavior

The ACP client already receives assistant message chunks, thought/activity
summaries, tool-call status updates, and permission decisions. It keeps the
latest 100 activity strings per active session in memory, but that state is
available only through aggregate subagent status. It is not keyed by job,
published on the event bus, exposed through the API, or rendered by the
Dashboard.

## Design

- Add a typed `SubagentActivity` event containing `run_id`, `thread_id`,
  timestamp, sequence, activity kind, safe display text, and optional tool
  status.
- Route ACP callbacks through a service-owned activity sink so the backend does
  not publish application events or access the job registry directly.
- Associate each active ACP session with its current run ID while a job is
  executing.
- Normalize updates into user-facing categories: progress, tool call,
  permission, and assistant output. Do not expose raw chain-of-thought.
- Keep a bounded per-job ring buffer in `SubagentService` for late drawer opens
  and transient reconnects. Start with 100 entries and a text-size limit.
- Treat the ring buffer as ephemeral monitoring state. Persisting an activity
  journal can be designed separately if restart-surviving audit history becomes
  necessary.
- Continue storing only the completed response and existing job lifecycle data
  in the durable registry.

## Implementation

### 1. Define and capture activity

- Add the typed event and a small activity model under the subagent service.
- Give ACP backends an injected callback for normalized activity updates.
- Convert `AgentMessageChunk`, `AgentThoughtChunk`, `ToolCallUpdate`, and
  permission outcomes into safe activity records.
- Coalesce adjacent assistant text chunks and repetitive tool updates so token
  streaming does not flood the event bus or browser.
- Drop late updates after a run reaches a terminal state.

### 2. Own buffering in `SubagentService`

- Maintain bounded activity deques keyed by `run_id`.
- Resolve session/thread updates to the currently executing job.
- Publish each accepted activity record through the existing event bus.
- Add `list_job_activity(run_id)` and clear buffers during normal retention
  cleanup, not immediately at job completion.

### 3. Expose live activity through the API

- Include the current bounded activity snapshot in the job-detail response, or
  add a narrow `/api/subagent-jobs/{run_id}/activity` endpoint if keeping the
  existing detail model smaller is preferable.
- Forward `subagents.activity` through the existing SSE endpoint.
- Keep lifecycle events authoritative for PENDING, RUNNING, and terminal job
  status; activity events must not mutate lifecycle state.

### 4. Render the running job drawer

- Add a compact chronological Activity section to the existing job drawer.
- Load the buffered snapshot when the drawer opens, then append matching SSE
  events for the selected run ID.
- Show timestamps, activity category, tool title/status, permission outcome,
  and concise assistant progress text.
- Make empty, disconnected, completed, and overflow/truncation states explicit.
- Keep the list bounded in the DOM, auto-scroll only when the user is already
  near the bottom, and preserve keyboard and screen-reader usability.

## Validation

- Unit-test ACP update normalization, redaction, coalescing, run association,
  bounds, and terminal-state handling.
- Service-test activity publication and job-scoped snapshots with concurrent
  ACP jobs.
- API-test the snapshot contract and SSE event payload.
- Dashboard-test run-ID filtering, snapshot-plus-stream deduplication, bounded
  rendering, and disconnected/completed states.
- Run a live Codex smoke job and verify tool activity appears while it runs,
  the final response appears after completion, and no raw reasoning or secrets
  are displayed.

## Out of Scope

- Full ACP transcript persistence or replay.
- Raw chain-of-thought display.
- Terminal byte streaming, interactive terminal attachment, or browser-side
  permission approval.
- Cross-process monitoring after the Inventory Agent process restarts; that
  belongs with the resilient service-daemon work.
