# Plan: experiment conversation and live steering

Make the experiment detail popup read like a chat conversation. Show user,
developer, and judge comments in chronological order, and let the user add a
comment that steers the active developer subagent. Keep status, metrics, plan,
report, and job diagnostics available without letting them dominate the thread.

## Current boundary

The dashboard's experiment drawer in `agent/src/services/api/static/dashboard.js`
currently shows experiment details and development-job cards. The job dialog
shows a prompt, output, activity, and judge state. `ExperimentActivity` in
`agent/src/services/api/models.py` has no conversation; `SubagentActivity` is
ephemeral and job-scoped. The backend `prompt(thread_id, message)` call awaits a
turn result, so the ability to inject a message into an active turn needs to be
verified before choosing a steering mechanism.

## Implementation

1. Define a durable, append-only conversation event owned by the Arena
   service. Include experiment ID, optional run/thread ID, role (`user`,
   `developer`, `judge`, or lifecycle), source, text, timestamp, stable ordering
   key, and delivery state for user comments. Derive developer and judge entries
   from their actual prompts, responses, decisions, and useful progress. Avoid
   presenting tool noise or synthetic summaries as comments. Preserve events
   across refreshes and service restarts; keep job diagnostics linked to their
   original run.
2. Add a read endpoint for the ordered conversation and a comment endpoint for
   the selected experiment. Validate content and length; bind the comment to
   the active developer run and thread; prevent client-supplied role or run ID
   spoofing. Return an event ID and explicit `queued`, `delivered`, or `failed`
   status. Make retries idempotent and reject or explain comments when no
   steerable developer job exists.
3. Prove what the current ACP backend supports for a message during an active
   turn. Add a backend/service steering operation that delivers to that same
   running subagent without starting an unrelated job or changing experiment
   lifecycle state. If the protocol can only accept input at a turn boundary,
   queue the comment for that boundary and display it as queued until the
   developer actually receives it. Surface unsupported or failed delivery
   plainly; never mark an undelivered comment as applied.
4. Render the conversation in the existing experiment drawer with distinct
   user, developer, and judge styling, timestamps, and visible delivery state.
   Put a multiline composer at the bottom with Send and keyboard support.
   Update via the existing event stream or a scoped refresh. Preserve the
   reader's scroll position while they view older messages; follow new
   messages only when already near the bottom. Show sending/error/retry states
   and keep the current job detail view accessible for raw activity.
5. Keep the service and storage ownership explicit: the dashboard calls Arena
   APIs, Arena coordinates subagent delivery, and the subagent backend owns
   protocol details. Document the comment lifecycle and any ACP limitation in
   the dashboard/API guidance.

## Acceptance checks

- One experiment with multiple developer runs and judge decisions displays a
  stable, correctly ordered thread with accurate author labels after reload
  and service restart.
- A user comment submitted while a developer is running reaches that run's
  context, and its delivery state changes only after acknowledgment. A queued
  comment is delivered at the next supported boundary or fails visibly if
  the run ends first.
- Concurrent experiments cannot exchange comments or steer each other's
  threads. Duplicate requests create one comment and one delivery attempt.
- The drawer remains usable by keyboard and at narrow widths; loading,
  empty, failed, and long-thread states are covered by focused UI/API tests.
