# Backend-Owned Subagent Reconciliation Plan

## Goal

Move restart-recovery decisions out of `SubagentService` and into each subagent
backend. The service remains responsible for registry mutation, event
publication, capacity, and task scheduling; each backend owns the meaning of
its persisted jobs and the recovery operations its runtime supports.

Apply the contract to every backend. ACP and AIQ need different policies, and
future backends must define reconciliation explicitly rather than inheriting
service assumptions based on backend type.

## Ownership Boundary

### Backend owns

- Validating whether persisted identifiers are sufficient for recovery.
- Determining whether work survived process restart.
- Querying backend-specific remote state.
- Restoring backend runtime handles.
- Deciding whether a job should be monitored, redispatched, interrupted,
  cancelled, completed, or failed.
- Producing a typed outcome with a stable user-visible reason.
- Returning or exposing the backend-specific result operation for recoverable
  remote work.

### Service owns

- Loading nonterminal jobs from the registry.
- Selecting the configured backend by subagent name.
- Handling the missing-backend case.
- Calling the backend reconciliation contract.
- Applying the returned outcome to the registry.
- Publishing queue, start, stop, and end events.
- Scheduling redispatched or monitored work under concurrency limits.
- Collecting aggregate reconciliation statistics.

Backends must not receive the registry or publish application events directly.

## Typed Reconciliation Contract

Add reconciliation types to `subagents/backends/protocol.py` rather than using
loosely shaped dictionaries.

Define an action enum or literal with these semantic outcomes:

- `MONITOR`: durable work is still active; restore runtime ownership and resume
  monitoring.
- `COMPLETE`: durable work reached a terminal state; retrieve and persist its
  result.
- `REDISPATCH`: no backend work started and the original prompt can safely be
  submitted again.
- `INTERRUPT`: local work was lost, but its saved thread can support an explicit
  continuation.
- `CANCEL`: work cannot continue and should be recorded as intentionally ended.
- `FAIL`: recovery is impossible or backend state is invalid.

The typed outcome should include:

- action;
- stable reason suitable for users and logs;
- effective thread ID and remote job ID when applicable;
- observed backend status when known;
- optional terminal `SubagentTurnResult` when already available.

Add `async def reconcile(job: SubagentJob) -> SubagentReconciliation` to the
backend protocol. Pass an immutable snapshot or model copy so a backend cannot
mutate persisted state accidentally.

Keep result retrieval and monitoring behind backend methods. Do not expose AIQ
HTTP concepts or ACP subprocess assumptions to the service.

## Backend Policies

### ACP

- A `RUNNING` local ACP turn cannot survive loss of its subprocess.
- Return `INTERRUPT` when the job has a resumable thread and originating
  assistant context needed to offer continuation.
- Return `CANCEL` or `FAIL` with a precise reason when continuation cannot be
  routed or the adapter is not resumable.
- For `PENDING`, distinguish a job persisted before prompt submission from a
  job whose submission state is ambiguous.
- Return `REDISPATCH` only when persisted state proves the prompt was never
  submitted. Do not infer safety solely from a missing thread ID.
- Treat a saved thread ID as resumable conversation state, not evidence that an
  in-flight turn survived.
- Validate `load_session` support before claiming a job is continuable.

### AIQ

- A job with a valid remote job ID may survive assistant restart.
- Restore the local thread-to-remote-job mapping and query the remote service.
- Return `MONITOR` for pending or running remote work.
- Return `COMPLETE` for remotely terminal work and retrieve its report/result.
- Return `FAIL` for an unknown, expired, malformed, or inaccessible remote job,
  with retryable transport failures distinguished from confirmed terminal
  failure where practical.
- A locally `PENDING` job without a remote job ID is ambiguous unless submission
  intent is persisted more precisely. Do not blindly redispatch because the
  remote request may have succeeded before the ID was saved.

### Future backends

- Reconciliation behavior is mandatory in the backend protocol.
- New backends must document durability, idempotency, identifier, continuation,
  cancellation, and result-retrieval guarantees.
- Contract tests must prove that no nonterminal persisted job is left without a
  defined outcome.

## Persisted State Improvements

The current `PENDING` and `RUNNING` statuses do not fully describe submission
boundaries. Review and, if necessary, persist an explicit execution phase such
as:

- created locally;
- backend session created;
- submission started;
- backend job acknowledged;
- actively monitored.

Alternatively, add timestamps or attempt records that provide the same
evidence. The chosen representation must make redispatch idempotency decisions
defensible for every backend.

Also consider persisting:

- backend configuration identity/version used for the run;
- last observed backend status and observation time;
- recovery attempt count and last recovery error;
- whether a thread is resumable independently from whether the turn is durable;
- a backend idempotency key when supported.

Add fields only when they support a concrete reconciliation decision. Keep the
registry backend-neutral.

## Service Refactor

Replace backend-type conditionals in `SubagentService.reconcile()` with a
single outcome dispatcher:

1. Load each nonterminal job.
2. Resolve its configured backend.
3. Terminally fail a job whose backend no longer exists, with a clear reason.
4. Call `backend.reconcile(job.model_copy(deep=True))`.
5. Apply the typed outcome through focused private service methods.
6. Publish events consistently with normal execution.
7. Schedule monitoring or redispatch through the same capacity and lifecycle
   machinery used for newly dispatched work.
8. Persist recovery failures rather than leaving jobs indefinitely nonterminal.

Make reconciliation idempotent. Repeated startup calls must not duplicate
prompts, monitors, result writes, events, or continuation records.

## Failure and Retry Policy

- Distinguish confirmed unrecoverable state from transient backend
  unavailability.
- Define bounded retry behavior for transient reconciliation failures.
- Persist the last recovery error and attempt count if retries cross process
  lifetimes.
- Never leave a job `PENDING` or `RUNNING` merely because reconciliation raised
  an exception.
- Never redispatch ambiguous work without an idempotency guarantee or explicit
  user decision.
- Ensure shutdown during reconciliation leaves state safe for the next startup.

## Events and User Experience

- Reused monitoring should emit at most one appropriate start/recovery event.
- Terminal reconciliation should emit the same job-end shape as normal
  completion.
- Interrupted work should remain discoverable by the originating manager thread
  and expose the supported continuation action.
- Reasons should state what was observed, what happened to the job, and whether
  the user can continue or retry it.
- Aggregate statistics should count outcomes by action and backend without
  being the only record of failure.

## Implementation Order

1. Capture current ACP and AIQ reconciliation behavior in characterization
   tests, including known stranded-job cases.
2. Define typed reconciliation actions and outcomes in the backend protocol.
3. Decide and implement any persisted execution-phase or recovery metadata
   needed to distinguish safe redispatch from ambiguous submission.
4. Implement ACP reconciliation and backend contract tests.
5. Implement AIQ reconciliation and backend contract tests.
6. Refactor the service into a backend-agnostic outcome dispatcher.
7. Add missing-backend, transient-failure, repeated-startup, concurrency, and
   shutdown tests at the service boundary.
8. Remove legacy remote-recovery methods from the protocol when their behavior
   is fully represented by the new contract.
9. Update architecture and lifecycle documentation.
10. Run complete validation and inspect persisted-state migration compatibility.

## Test Matrix

Test every applicable combination of:

- backend: ACP, AIQ, and protocol fake;
- persisted status: `PENDING`, `RUNNING`, and already terminal;
- identifiers: absent, partial, valid, malformed, stale, or mismatched;
- backend observation: pending, running, done, failed, unknown, unavailable;
- capability: resumable or non-resumable;
- routing context: present or absent;
- invocation: first startup, repeated startup, concurrent startup/shutdown;
- outcome: monitor, complete, redispatch, interrupt, cancel, or fail.

Required assertions:

- No reconciled job remains indefinitely nonterminal without an active monitor.
- No prompt is duplicated by repeated reconciliation.
- No remote job receives duplicate monitors.
- Registry transitions and emitted events agree.
- Completed results remain readable.
- Interrupted ACP work can be continued only when the backend supports it.
- Missing backends and invalid metadata produce explicit terminal records.

## Validation

- Run focused backend and service reconciliation tests after each slice.
- Run the complete agent test suite.
- Run Ruff, Mypy, and Pyright.
- Restart against fixture registries representing every supported persisted
  state.
- Smoke-test a live ACP interruption and continuation.
- Smoke-test a live AIQ job surviving assistant restart.
- Review the final service for backend-type checks; reconciliation policy should
  live behind the backend protocol.

## Completion Checklist

- [ ] Every backend implements the typed reconciliation contract.
- [ ] The service contains no ACP- or AIQ-specific reconciliation policy.
- [ ] Ambiguous submission is represented and never blindly redispatched.
- [ ] Missing or invalid backend state reaches an explicit persisted outcome.
- [ ] Reconciliation is idempotent across repeated restarts.
- [ ] Registry transitions and lifecycle events remain consistent.
- [ ] ACP interruption and continuation work after restart.
- [ ] AIQ remote jobs resume monitoring and return results after restart.
- [ ] No nonterminal job is stranded without active ownership.
- [ ] Tests, static checks, and live smoke tests pass.
