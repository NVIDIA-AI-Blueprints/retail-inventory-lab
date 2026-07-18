# Manager Polling Guard Plan

## Goal

Prevent the Inventory Agent manager from polling asynchronous research and
development jobs after dispatch. The manager should dispatch the work, return
control to the user, and wait for the runtime's existing job-completion
notification before retrieving the result.

This is runtime enforcement for manager-initiated tool calls. Existing prompt
guidance and asynchronous dispatch receipts remain useful, but the middleware
must stop repeated status requests when the model ignores them.

## Behavior

- Treat experiment research and development dispatches, including continued
  jobs, as fire-and-forget operations.
- After a successful asynchronous dispatch, suppress job-status reads for the
  remainder of that manager turn.
- On a later turn where the user explicitly asks for status, allow one status
  snapshot, then suppress repeated polling calls.
- Treat the runtime's completion follow-up as a new turn. Allow the manager to
  retrieve the completed job once and continue the experiment workflow.
- Return a structured tool result when a call is suppressed. Tell the manager
  that polling was skipped, the runtime will notify it when the job completes,
  and it should return control to the user.
- Do not invoke the wrapped status tool when suppressing a call. The guard must
  prevent API traffic and model/tool churn, not merely add a warning after the
  request has already executed.
- Keep ordinary tools, explicit cancellation, and the runtime's internal job
  monitoring unchanged.

## Implementation

### 1. Add focused manager-tool middleware

Add a narrowly owned polling-guard middleware under `agent/src/agent/` and wire
it into `build_agent_graph()`.

Maintain code-owned sets for:

- asynchronous experiment dispatch and continuation tools;
- manager-visible subagent and experiment status tools that can be used to poll;
- completion-result reads that are valid after a runtime wake-up.

Keep these sets close to the guard. Do not make the safety behavior a
user-disableable configuration option in the first implementation.

### 2. Detect polling from graph state

Implement the guard as an asynchronous tool-call wrapper. Inspect the current
tool call and the message history since the latest external input rather than
keeping mutable counters on the middleware instance.

The stateless approach must:

- isolate concurrent ACP sessions and LangGraph threads;
- reset naturally when a user message or runtime completion prompt starts a
  new turn;
- recognize a dispatch that occurred earlier in the current turn;
- recognize earlier status calls even when the model alternates between
  different status-tool names;
- avoid relying on process-local state that would be lost on restart.

Use the raw tool name and validated call arguments only. Do not query the
subagent backend merely to decide whether another query should be allowed.

### 3. Short-circuit prohibited calls

When the predicate identifies polling, return a `ToolMessage` for the original
tool-call ID without calling the downstream handler. Use a stable structured
payload such as:

```json
{
  "polling_suppressed": true,
  "message": "This asynchronous job will produce a completion notification. Do not poll; return control to the user."
}
```

Subsequent polling attempts in the same turn must receive the same result and
must remain side-effect free. Logging may record the tool name and stable job
identifier, but must not record prompts, arbitrary arguments, or secrets.

### 4. Preserve legitimate status workflows

Do not turn all status tools into forbidden tools.

- A fresh user request to inspect current work may perform one bounded status
  snapshot.
- A runtime completion follow-up may call `get_subagent_job` or the appropriate
  experiment activity tool to retrieve the result.
- Explicit stop or cancellation tools must continue to work.
- Status reads for multiple specifically requested jobs should be supported
  without permitting repeated reads of the same still-running work. Normalize
  targets by stable run or experiment ID where the tool arguments provide one;
  treat unscoped list/status calls as one shared snapshot.

Document the conservative fallback for status tools without a stable target:
after one snapshot in a turn, later calls are suppressed.

### 5. Keep service monitoring separate

The subagent runner and reconciliation service may continue their internal,
bounded backend status checks. They own job state transitions and completion
events. The new middleware applies only to tool calls selected by the manager
LLM and must not alter service polling intervals, persistence, or event
publication.

### 6. Update guidance and documentation

- Keep the system prompt and dispatch receipt concise: dispatch, return to the
  user, and wait for notification.
- Update the agent operations documentation to explain that manager polling is
  suppressed at runtime while user-requested status snapshots remain available.
- State that a completion notification, rather than repeated status checks, is
  the normal trigger for retrieving results.

## Tests

Add focused tests covering:

- a dispatch followed by any status tool in the same turn being suppressed;
- the suppressed call never reaching the underlying service or backend;
- repeated and alternating status tools being suppressed after the allowed
  snapshot;
- one status snapshot being allowed on a fresh user turn;
- distinct explicitly requested job IDs being readable once each;
- a new user message resetting the turn-local guard;
- a runtime completion follow-up allowing retrieval of the completed job;
- separate ACP sessions and LangGraph threads not sharing polling state;
- cancellation tools and unrelated local tools remaining unaffected;
- the subagent runner's internal status refresh remaining unaffected;
- malformed or unfamiliar tool calls passing through to their owning tool's
  existing validation rather than being misclassified.

Use call counters or fakes to prove that suppressed tools are not executed.

## Validation

Run from the repository root:

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest \
  tests/test_agent.py \
  tests/test_subagent_middleware.py \
  tests/test_experiment_middleware.py -q
uv run --directory agent python -m pytest
git diff --check
```

Manually verify one interactive flow:

1. Ask the manager to dispatch a developer or researcher job.
2. Confirm it returns to the user without a status call reaching the backend.
3. Confirm the runtime later wakes the same assistant thread.
4. Confirm the manager retrieves the finished result once and continues.

## Non-Goals

- Removing status tools that users need for explicit inspection.
- Disabling the subagent service's internal monitoring or reconciliation.
- Rate-limiting arbitrary HTTP or shell tools unrelated to asynchronous jobs.
- Governing polling performed inside external coding-agent or AIQ runtimes.
- Forcing graph termination with a custom control-flow command in the first
  implementation; a suppressed tool result should direct the manager to answer
  the user, while existing tool-call limits remain the final loop backstop.
