# Plan: Experiment conversation and live agent steering

Status: implemented on `feat/managed-judge-and-steering`; this document is the
design record. Shared conversations, worker history snapshots, the Dashboard
chat view, formatted evaluation replies, bounded history for fresh and resumed
sessions, and durable run activity were implemented first. Run activity is
saved per run under `.arena/subagents/activity/`, excludes raw agent thoughts,
and is paged in the existing job Activity panel with honest retention labels.
The managed judge and capability-gated live steering with Stop and send
completed the plan. Messages added while a run cannot be steered reach the
next invocation.

## Order of work

1. The [managed judge migration](judge-subagent-plan.md) came first. It
   preserves shared public history while keeping unrelated manager
   conversations and private run activity separate. The judge reviews
   evaluated policies for reward hacking before their results become official.
2. Capability-gated live steering followed. It retains the target run,
   delivery outcome, and original user text without changing the dispatch
   snapshot or creating an unowned turn.

## Live steering through ACP

Add a composer for the currently running ACP agent in the job detail view.
Identify the recipient explicitly: Send to Developer or Send to Judge. The
conversation message records that `recipient`, so agents see it in history as
`user (to judge):` and the Dashboard labels it User → Judge or User →
Developer. Steering stays attached to that run; it does not dispatch another
job or move the experiment column. The initial version supports text steering,
with no attachment delivery implied. The evaluator process cannot be steered.

Support the pre-standard `_session/steering` extension only when the active
adapter's initialization response advertises top-level
`_meta.steering.supported: true`. Keep this capability tied to that particular
ACP process/connection generation. Do not infer support from an adapter name
or assume a previous process's capabilities still apply.

The capability flag is the only gate. Builds that advertise it but ignore the
idle behavior below (codex-acp before 2.4.0, claude-agent-acp before 0.64.0)
can start an unowned turn; record that response as `startedNewTurn`, show the
mismatch, block the run's stage (Develop for a developer run, Judge for a judge
run), and keep the thread busy until `stop_subagent` stops it. The Arena
presets launch `@latest`, and the default judge pins codex-acp 2.9.0; both
support it.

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
| Unexpected `startedNewTurn` | Surface the protocol mismatch, block the run's stage (Develop for a developer run, Judge for a judge run), and keep the thread busy, refusing new runs on it, until `stop_subagent` stops it. Progression also waits while a delivery is still `pending`. |

Validate the active run again at send time, and coordinate completion,
cancellation, and lifecycle changes through existing owning-service locks.
Do not hold the long-running prompt lock in a way that prevents concurrent
extension requests. If an old request races with a completed job or a new
stage, never redirect it to the new role or attach its acknowledgment to the
new run. Retain the actual target and outcome.

Do not silently fall back to `session/cancel` plus another prompt, or queue a
future turn without the user's choice. When the running agent does not
advertise steering, offer an explicit Stop and send action instead: it stops
the run as superseded (not a user cancel, so no block follows) and dispatches
the same role with the message. A developer resumes its thread; a judge starts
a new run with a fresh allowance, and only if the stopped judge has not acted.
The process evaluator has no ACP session and cannot accept live steering.

Steering must not change the role's permissions or success contract. A request
to modify an evaluated policy or evaluator requires development, a fresh
evaluation, and a fresh review; it cannot mutate official evaluation evidence
or bypass the judge's integrity checks through conversation.

## API and Dashboard follow-ups

Keep message and worker operations in their existing services, with thin REST
and manager MCP adapters for steering and Stop and send. A steering operation
records the user message through `ExperimentService` and asks
`SubagentService` to deliver it to the specific active run. `SubagentService`
stores the delivery records on the job and excludes injected messages from the
next replay. Neither service accesses the other's registry. Developers inherit
the manager MCP connection, so they could also call these tools; this is
accepted.

Use existing SSE updates to refresh durable conversation and job state. SSE is
a notification mechanism, not historical storage; conversation and run activity
are read in pages from their durable stores. Preserve composer
drafts, keyboard access, safe text rendering, and scroll position. Only follow
new replies automatically when the user is already reading the latest message.

## Acceptance checks

- Confirm capability and adapter behavior before enabling steering. Test missing
  support, unsupported methods, uncertain delivery, repeated requests, ordered
  messages, job-end races, reconnect, and stale session acknowledgments.
- Steering leaves the current job running and never silently cancels, starts
  another turn, changes recipients, or modifies official evaluation evidence.
- Exercise safe text/JSON rendering, keyboard activation, reduced motion,
  composer draft retention, and scrolling during live updates.

Run focused backend, API/MCP, judge, and Dashboard checks followed by Arena
lint, type checking, and package tests. Conversation and steering validation
do not require running a real policy experiment.
