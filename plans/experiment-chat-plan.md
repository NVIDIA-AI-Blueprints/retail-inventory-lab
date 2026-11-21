# Plan: Experiment conversation and live agent steering

Status: partially implemented. The shared conversation and Dashboard chat view
are being added before the managed judge migration, following the updated user
request. The existing judge still reviews completed workers and chooses
transitions. Moving it into a managed subagent remains in
[Judge subagent and automatic experiment progression](judge-subagent-plan.md).

## Implemented baseline

- Each experiment stores an ordered conversation of user messages, worker final
  responses, and judge replies, labelled with their actual authors.
- `dispatch_experiment` accepts an optional `message` to append before dispatch.
  It passes a saved conversation snapshot and experiment paths to the worker.
  Both developer and judge receive the public experiment history.
- Evaluation accepts the same history and ignores it. The configured project
  scripts, fixed candidate, and shared settings continue to control execution.
- The Dashboard shows the conversation, lets users add messages, and represents
  running workers with labelled pending messages and spinners. Worker messages
  open the existing run detail view.
- ACP output preserves the last distinct assistant message when the adapter
  supplies message IDs, while keeping intermediate updates in run activity.
  Adapters that omit message IDs retain accumulated assistant text; no final
  boundary is inferred from prose. Response caching preserves the final text.

`ExperimentService` owns the conversation and board state. `SubagentService`
owns workers and their saved inputs and results. Messages are stored with the
experiment using the existing registry; no additional chat service or message
registry is required. A message has an ID, author, content, creation time, and
an optional linked run ID. Stable completion IDs prevent duplicate final replies.
Running placeholders come from job state rather than permanent chat messages.

The user can add a message while work is running, but that alone does not inject
it into the active ACP turn. Dispatch snapshots remain unchanged; the next
worker receives the updated history. Live steering is future work below.

## Remaining work and order

1. Finish the managed judge migration in its own plan. Preserve shared public
   history while keeping unrelated manager conversations and private run
   activity separate. The judge will review evaluated policies for reward
   hacking before promoting successful results.
2. Add durable run activity and paginated history when needed. The current
   activity buffer keeps at most 100 entries and truncates long updates; it
   does not provide a complete historical log after restart. Preserve raw
   private-thought exclusion, expose retention gaps, and reuse the existing
   run detail view.
3. Add capability-gated live steering after the judge migration. Retain the
   target run, delivery outcome, and original user text without changing the
   dispatch snapshot or creating an unowned turn.
4. Improve long-conversation and resumed-session handling as needed. Make
   context limits visible and avoid presenting repeated history as new user
   instructions. Do not add snapshot digests, extra registries, or delivery
   watermarks unless the implemented behavior needs them.

## Live steering through ACP (planned)

Add a sidebar composer for the currently running ACP agent. Identify the
recipient explicitly, for example, Send to Developer. Steering stays attached
to that run; it does not dispatch another job or move the experiment column.
The initial version supports text steering, with no attachment delivery implied.

Support the pre-standard `_session/steering` extension only when the active
adapter's initialization response advertises top-level
`_meta.steering.supported: true`. Keep this capability tied to that particular
ACP process/connection generation. Do not infer support from an adapter name
or assume a previous process's capabilities still apply.

Also require a compatible, contract-tested adapter build that honors the idle
behavior below; the capability flag alone does not certify that optional
behavior. Earlier builds can start an unowned turn instead. Disable live
steering for unverified builds while retaining the user's draft.

Send the extension while `session/prompt` remains active, using the existing
connection and this documented request shape:

```json
{
  "sessionId": "active-session-id",
  "prompt": [
    {
      "type": "text",
      "text": "Keep the existing public API while making this change."
    }
  ],
  "_meta": {
    "steering": {
      "idleBehavior": "promptRequired"
    }
  }
}
```

The idle behavior prevents a late steering request from silently starting a
new turn after the original job ended. Keep SDK method-name normalization in
one backend helper. For Python SDK 1.0, call
`connection.ext_method("session/steering", params)`; that helper adds the leading
underscore to produce the wire method. Its initialization response exposes
top-level `_meta` as `field_meta`. See the
[SDK connection API](https://github.com/agentclientprotocol/python-sdk/blob/1.0.0/src/acp/client/connection.py).

The upstream [Codex adapter steering contract](https://github.com/agentclientprotocol/codex-acp/blob/ad09e0ead18511a65a0761cac832aa3087219b10/docs/steering.md)
and [Claude adapter implementation](https://github.com/agentclientprotocol/claude-agent-acp/blob/80440d8b8294f9d4cd086d7cba39c716107657f0/src/v1/steering.ts)
are the integration references. Capability and behavior checks remain required
for the actual installed builds. Arena sends no cancellation to implement
steering; precise delivery timing remains adapter-defined.

### Delivery and concurrency

Persist the user message and a steering-delivery record before sending. Bind
it to experiment, run, session, workflow generation, and connection generation.
Return the same record for a repeated client request ID. Keep delivery order
for multiple messages sent to one active session.

| Adapter result or failure | Visible state and action |
| --- | --- |
| `injected` | Accepted by the running agent. Do not claim the model has already read or followed it. |
| `promptRequired` | The turn ended; show Not delivered to this run. Require an explicit follow-up dispatch. |
| `failed` or a definitive unsupported-method response | Show Not delivered with an actionable reason; preserve the draft/message. |
| Timeout, connection loss, or crash after sending | Delivery unconfirmed. Do not resend automatically. |
| Unexpected `startedNewTurn` | Surface the protocol mismatch, retain session ownership until the unexpected turn is reconciled, and block automatic progression. |

Validate the active run again at send time, and coordinate completion,
cancellation, and lifecycle changes through existing owning-service locks.
Do not hold the long-running prompt lock in a way that prevents concurrent
extension requests. If an old request races with a completed job or a new
stage, never redirect it to the new role or attach its acknowledgment to the
new run. Retain the actual target and outcome.

Do not silently fall back to `session/cancel` plus another prompt, or queue a
future turn without the user's choice. Unsupported adapters expose their
limitation clearly. The process evaluator has no ACP session and cannot
accept live steering; its composer is disabled with that explanation.

Steering must not change the role's permissions or success contract. A request
to modify an evaluated policy or evaluator requires development, a fresh
evaluation, and a fresh review; it cannot mutate official evaluation evidence
or bypass the judge's integrity checks through conversation.

## API and Dashboard follow-ups

Keep message and worker operations in their existing services, with thin REST
and MCP adapters. A future steering operation records the user message through
`ExperimentService` and asks `SubagentService` to deliver it to the specific
active run. Neither service accesses the other's registry.

Use existing SSE updates to refresh durable conversation and job state. Add
pagination for retained history and run logs together with their storage;
SSE is a notification mechanism, not historical storage. Preserve composer
drafts, keyboard access, safe text rendering, and scroll position. Only follow
new replies automatically when the user is already reading the latest message.

## Acceptance checks

For the current baseline:

- User, worker, and judge entries retain their actual author and original text.
- Developer and judge inputs include the experiment conversation; the evaluator
  accepts it without using its prose to construct execution arguments.
- Duplicate completion events do not duplicate final messages. Cached responses
  retain their content, and historical gaps are not filled with invented text.
- Running jobs show a pending message that resolves after completion, failure,
  cancellation, or interruption. Selecting a worker message opens that run.
- Adding a message during work preserves it for the next dispatch without
  claiming live delivery to the current turn.

For future steering and log work:

- Confirm capability and adapter behavior before enabling steering. Test missing
  support, unsupported methods, uncertain delivery, repeated requests, ordered
  messages, job-end races, reconnect, and stale session acknowledgments.
- Steering leaves the current job running and never silently cancels, starts
  another turn, changes recipients, or modifies official evaluation evidence.
- Retained run logs remain inspectable after restart, with pagination and clear
  truncation markers. Keep unavailable historical activity labelled honestly.
- Exercise safe text/JSON rendering, keyboard activation, reduced motion,
  composer draft retention, and scrolling during live updates.

Run focused backend, API/MCP, judge, and Dashboard checks followed by Arena
lint, type checking, and package tests. Conversation and steering validation
do not require running a real policy experiment.
