# Subagent Steering Plan

## Goal

Make steering an explicit asynchronous cancel-and-replace workflow with accurate job history and predictable behavior under concurrency.

## Intended UX

When the user asks to redirect active developer work, the manager calls `steer_subagent` with the active thread and new guidance. The tool returns promptly with the cancelled run and replacement run identifiers. The replacement executes asynchronously and produces the normal completion notification.

Ordinary same-thread follow-ups remain separate: they are rejected while a thread is busy and may be retried after completion or cancellation.

## Service Contract

1. Resolve the active `PENDING` or `RUNNING` job for the requested subagent thread.
2. Reject steering when the backend does not support it or the thread has no active job.
3. Serialize steering against dispatch, stop, and other steering requests for that thread.
4. Cancel the active backend turn.
5. Persist the original run as `CANCELLED` with a steering-specific reason.
6. Create a replacement run on the same thread with `parent_run_id` pointing to the cancelled run.
7. Return after the replacement is scheduled, not after it completes.

## Backend Behavior

- ACP: cancel the active turn, wait until cancellation is acknowledged, then submit the replacement prompt on the same session.
- AIQ: reject steering because the backend does not support it.
- A failed cancellation must not schedule the replacement turn.
- A failed replacement dispatch leaves the original run cancelled and records a failed replacement run or a clear scheduling error.

## Tool Response

Return structured JSON containing:

- `steered`: whether steering was scheduled.
- `thread_id`: targeted subagent thread.
- `cancelled_run_id`: interrupted active run.
- `replacement_run_id`: newly scheduled run.
- `message`: asynchronous completion guidance.

## Tests

- Steering an active ACP run cancels it and schedules one linked replacement.
- The tool returns before the replacement finishes.
- Steering an idle thread returns a clear error without creating a run.
- Steering AIQ returns an unsupported-capability error.
- Concurrent steer, dispatch, and stop calls cannot create overlapping turns.
- Cancellation or replacement failures leave consistent persisted records.
- Replacement completion publishes the standard job-end event.

## Deferred Refactoring

After steering behavior is stable, split `SubagentService` responsibilities into focused lifecycle, scheduling, and reconciliation components. Preserve the service as the public boundary while reducing its internal size and state coupling.
