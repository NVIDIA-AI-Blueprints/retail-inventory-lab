# ACP Subagent Lifecycle Plan

## Goal

Make ACP subagents predictable across assistant restarts, optionally reuse selected subagent conversations, and provide reliable steering without conflating these behaviors.

## Design Principles

- Treat process recovery and thread continuation as separate capabilities.
- Do not claim recovery of an in-flight stdio turn after its subprocess exits.
- Keep persistent threads opt-in per subagent; isolated threads remain the default.
- Persist lifecycle state through the subagent service and registry.
- Keep logs out of this effort; durable logging is a later project.

## Phase 1: Restart Reconciliation

Define explicit outcomes for persisted ACP jobs after assistant restart:

- `PENDING` jobs that never received a thread ID may be safely redispatched.
- `RUNNING` jobs whose subprocess disappeared become interrupted, not silently failed or reported as still running.
- Completed results remain readable from the registry.
- Saved ACP thread IDs may be resumed for a later turn only when the adapter supports `load_session`.

Add a distinct interrupted/recoverable state or equivalent persisted reason. Reconciliation must not infer live remote work from an old thread ID.

Acceptance criteria:

- Restart tests cover pending, running, completed, and missing-adapter cases.
- No reconciled ACP job remains indefinitely pending.
- User-visible status explains whether work was interrupted or can be continued.

## Phase 2: Persistent Threads for Selected Subagents

Status: same-thread follow-up and interrupted-job continuation are implemented. Broader automatic persistence policies remain open.

Add an opt-in configuration field for subagents that should retain one conversation across jobs. Store the selected thread ID independently from individual job records, keyed by subagent identity and workspace scope.

Open decisions:

- Whether persistence is a boolean or a policy such as `isolated`, `workspace`, or `global`.
- Whether a failed `load_session` creates a fresh thread automatically or requires explicit approval.
- When users can reset a persistent thread.

Acceptance criteria:

- Isolated subagents continue creating a new thread per dispatch.
- Persistent subagents resume the correct workspace-scoped thread.
- Missing or invalid saved threads produce a clear, tested fallback.
- A command or service method can reset the saved thread.

## Phase 3: Steering Semantics

Separate cancellation from steering. Track the active prompt task, request cancellation, wait for the turn to reach a known terminal state, then submit the steering prompt as a new managed turn.

Open decisions:

- Whether `steer` returns after queuing or after the replacement turn completes.
- How multiple steering requests are ordered or coalesced.
- How the original and replacement turns appear in registry history.

Acceptance criteria:

- Steering cannot race an active prompt on the same thread.
- The replacement turn is tracked and its result is retrievable.
- Repeated steering and shutdown behavior are covered by concurrency tests.

## Deferred: Durable Logging

Add configurable rotating file logs for the assistant and ACP subprocess diagnostics in a separate effort.
