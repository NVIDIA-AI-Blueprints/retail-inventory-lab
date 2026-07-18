# ACP Session Turn Queue Plan

## Goal

Serialize all manager-agent turns for each ACP session. When a user turn is
active, a subagent completion event may notify the client immediately, but its
automatic manager follow-up must wait until the active turn finishes.

The same rule should apply to overlapping user prompts and multiple completion
follow-ups: one LangGraph run at a time for a given assistant thread, processed
in arrival order. Different ACP sessions should remain concurrent.

## Current Behavior

`ThreadAgentServerACP` currently uses `_follow_up_locks` to prevent two
subagent-completion follow-ups from overlapping. The public `prompt()` path does
not acquire that lock. A completion event can therefore call `prompt()` while a
user prompt is already running on the same LangGraph thread.

The fix belongs in `agent/src/frontends/acp.py`, where user prompts and
completion-triggered prompts converge and where ACP session IDs are available.

## Behavior

- Permit only one active manager turn per ACP session ID.
- Queue a completion-triggered follow-up behind an active user turn.
- Queue a second user prompt behind the first prompt when an ACP client sends
  overlapping requests for the same session.
- Process queued turns in arrival order.
- Allow turns for different session IDs to run concurrently.
- Release the session gate when a turn succeeds, fails, or is cancelled.
- Treat cancellation as completion of the active turn so the next queued turn
  can proceed.
- Continue sending the best-effort ACP `session_update` for a completed
  subagent immediately. Only the manager follow-up run must wait.
- Preserve completion events that arrive before a session is loaded by using
  the existing pending-follow-up mechanism.

## Implementation

### 1. Replace the follow-up-only lock with a session turn gate

Rename `_follow_up_locks` to reflect its broader ownership, such as
`_session_turn_locks`.

Provide one `asyncio.Lock` per ACP session ID. Both public user prompts and
automatic follow-ups must acquire the same lock before invoking
`AgentServerACP.prompt()`.

Use the event loop's queued lock waiters rather than building a second generic
message broker. The requirement is per-process turn serialization, and ACP
already owns prompt delivery and response handling.

### 2. Split locked and unlocked prompt execution

Refactor `ThreadAgentServerACP.prompt()` into two layers:

- the public method acquires the session turn lock;
- a private method performs `assistant_thread_context`, calls
  `super().prompt()`, and logs failures.

The private method must be the only path that calls the parent ACP prompt
implementation. Give it a name that makes the lock requirement explicit, such
as `_prompt_with_session_lock_held()`.

Do not allow callers to bypass the public method casually. The private method
exists so a completion follow-up that already owns the session lock can execute
without attempting to acquire the same non-reentrant lock twice.

### 3. Run completion follow-ups through the same gate

Update `_run_subagent_follow_up()` to acquire the session turn lock, then:

1. establish an ephemeral session when required;
2. open the independent LangSmith trace context;
3. call the private unlocked prompt implementation;
4. terminate partial streamed output when appropriate;
5. release ephemeral session state in `finally`;
6. release the session turn lock.

Keep ephemeral setup and cleanup inside the locked region. Multiple completion
events for an inactive thread must not observe or remove each other's temporary
session state.

### 4. Preserve scheduling and notification behavior

`_handle_subagent_event()` should continue to:

- create the completion prompt;
- schedule the follow-up task without blocking the event bus;
- attempt the user-facing ACP update independently;
- cache updates and follow-ups for unloaded sessions.

The scheduled task may exist while a user turn is active, but it must remain
waiting on that session's turn lock and must not enter LangGraph early.

Keep `_follow_up_tasks` ownership and done-callback error logging. A queued
background task must remain observable and cancellable during server shutdown.

### 5. Define lock lifecycle

Do not remove a session lock while it is held or has queued waiters. Removing it
early could create a second lock for the same session and reintroduce
concurrent turns.

For the first implementation, retain session locks for the lifetime of the ACP
server process unless there is an existing session-close hook that can prove no
active or waiting turns remain. The small per-session lock object is safer than
fragile waiter introspection.

Ephemeral session cleanup should remove only ACP session metadata, not the
shared turn lock.

### 6. Keep frontend boundaries explicit

This queue protects turns entering through `ThreadAgentServerACP`. It should
not modify subagent execution, event publication, experiment state, or the
LangGraph frontend.

If other frontends later need the same guarantee, design a separate shared
thread-execution coordinator. Do not move ACP session concerns into the
subagent service as part of this change.

## Failure and Cancellation Semantics

- If the active prompt raises, log it through the existing ACP error path,
  release the lock, and allow the next queued turn to start.
- If the user cancels the active prompt, release the lock and allow queued
  completion follow-ups to proceed.
- If a queued follow-up is cancelled before acquiring the lock, it must never
  invoke the graph.
- If a completion follow-up fails after acquiring the lock, preserve the
  existing done-callback logging and allow later queued turns to proceed.
- Never hold a global lock while awaiting one session. Locking is strictly
  per-session.

## Tests

Update `agent/tests/test_acp.py` with focused asynchronous tests proving:

- a completion follow-up waits while a user prompt is active in the same
  session;
- the queued follow-up starts after the user prompt returns;
- two overlapping user prompts for one session do not overlap;
- multiple completion follow-ups remain serialized;
- queued turns preserve arrival order;
- prompts for different sessions can run concurrently;
- a failed active prompt releases the next queued turn;
- cancellation of an active prompt releases the next queued turn;
- cancellation of a waiting follow-up prevents graph invocation;
- immediate ACP completion updates are not delayed by the active manager turn;
- inactive-session follow-ups keep ephemeral setup and cleanup isolated;
- pending follow-ups flushed during `load_session()` use the same session gate;
- session locks are not removed during ephemeral cleanup.

Use events and active-call counters rather than sleeps wherever possible so the
concurrency tests remain deterministic.

## Validation

Run from the repository root:

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest tests/test_acp.py -q
uv run --directory agent python -m pytest
git diff --check
```

Manually verify through ACP Pro or the built-in TUI:

1. Start a user turn that remains active long enough for a subagent to finish.
2. Confirm the completion notification can appear during the user turn.
3. Confirm no completion-triggered manager run starts until the user turn ends.
4. Confirm the queued follow-up then runs on the same assistant thread.

## Non-Goals

- Persisting queued ACP messages across process restarts.
- Prioritizing automatic follow-ups over later user prompts, or vice versa;
  preserve arrival order.
- Combining multiple completion events into one manager prompt.
- Changing subagent backend concurrency or job scheduling.
- Serializing independent ACP sessions globally.
- Changing LangGraph Agent Server concurrency in this ACP-focused change.
