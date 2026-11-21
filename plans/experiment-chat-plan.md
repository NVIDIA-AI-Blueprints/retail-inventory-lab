# Plan: Experiment conversation and live agent steering

Status: proposed. Implement this after
[Judge subagent and automatic experiment progression](judge-subagent-plan.md).
That migration must supply managed judge jobs, canonical final messages,
structured evaluation results, and reliable automatic progression first.

## Intended experience

Make the experiment sidebar a shared conversation about that experiment. Show
the user's developer assignments and steering messages, followed by final
responses labelled Developer, Judge, or Evaluator. Give every subsequent agent
the same experiment conversation as context. Keep the existing board and
automatic Develop, Evaluation, Judge, and terminal stage transitions.

For each running job, show a message labelled with its role and a spinner.
Replace that pending presentation with the actual final response when the job
finishes. Clicking an agent message opens that run's detailed execution view,
including its available internal log. Support steering a running ACP agent
from the sidebar without cancelling its current turn.

This is an experiment conversation, rather than a new embedded manager agent.
Planning and initial approval still belong to the external manager/user flow.

## Sidebar behavior

- Present one ordered conversation instead of separate developer, judge, and
  evaluation job lists. Preserve compact experiment status, KPI, plan/report,
  and artifact access around the conversation.
- Label each entry with its actual author: User, Developer, Judge, or Evaluator.
  Include time, run identity/attempt, and delivery or execution status where
  applicable. Automatic judge feedback is never relabelled as user input.
- Show the exact user message submitted when dispatching development, before
  Arena adds role instructions, artifact paths, or other prompt scaffolding.
  Link the message to its resulting job, or show that dispatch failed.
- Show only each job's canonical final assistant message in the conversation.
  Intermediate commentary, tool events, and progress belong in run details.
  Render judge/evaluator JSON clearly, with a compact verdict or KPI view and
  access to the original JSON; preserve the underlying response exactly.
- While a job is running, project one pending message keyed by its run ID with
  a spinner and a concise status. Queued jobs show Queued; permission waits
  show Waiting with access to the permission controls. Cancelled, interrupted,
  and failed jobs stop spinning and show their actual status.
- A job without a final assistant response gets a service-authored status
  notice, not invented agent prose. Partial output stays in its run detail.
- Agent messages and running placeholders open the existing job-detail view.
  Provide keyboard activation, an accessible role/status label, and a return
  path to the same conversation position.
- Preserve drafts, focus, text selection, and scroll position during live
  updates. Follow new messages only while the user is already at the bottom;
  otherwise offer a new-messages indicator. Respect reduced-motion settings.

## Durable messages and service ownership

Keep conversation ownership in `ExperimentService`, with job execution and
run details owned by `SubagentService`. Add a private experiment-message
registry through the existing persistence APIs; do not add a chat orchestrator
or restore an inbox service.

A conversation entry needs an immutable message ID, experiment ID, monotonic
sequence, author, creation time, message kind, workflow generation, and any
linked job/run ID. User entries retain literal text and dispatch/steering
intent. Agent entries reference the job's canonical final message instead of
maintaining an independently editable copy. Steering entries retain delivery
references and the exact targeted run/session; delivery state is projected
from records owned by `SubagentService`.

Give user requests an idempotency key so repeated clicks or HTTP retries do
not duplicate messages or dispatches. A failed dispatch retains the user's
message with a clear unsent status; it is not presented as a delivered turn.
Persist that key in the job launch metadata as well, so a crash after job
creation but before linking the message can recover the same job. Reconcile
partial writes across the existing registries instead of claiming one atomic
transaction across them.

Use a stable final-message identity derived from the run ID. On completion,
append that reference once before scheduling the next pipeline stage or
building its conversation snapshot. Reconcile missing references from durable
jobs after restart. Repeated completion events must not duplicate replies.
Sequence messages through the owning service, not browser timestamps.

Running placeholders are projections of persisted job status, not permanent
assistant messages. They remain at the live end of the conversation while
user steering messages arrive. On completion, replace the placeholder with
the final message at its completion sequence. This keeps steering before the
response it influenced without duplicating the agent bubble.

## Canonical final messages and run details

The prerequisite judge migration must stop concatenating every ACP assistant
message into the final response. Retain message boundaries, distinguish final
answers from commentary, and reject ambiguous structured results rather than
searching a transcript for JSON.

Also preserve canonical final text when response caching is enabled. The
current runner replaces `job.response` with a cache-location notice after
writing the result. The conversation must display the actual final message,
with the cache treated as an artifact reference rather than message content.

Extend the current run-detail dialog and API instead of creating a second log
viewer. Include the assignment/context reference, final response, tool and
progress activity, permission requests, evaluator process log reference,
artifacts, timestamps, and steering delivery events for that run.

Persist the execution activity that Arena already exposes so completed runs
remain inspectable after restart. The current in-memory activity buffer holds
at most 100 entries and truncates individual messages; it is insufficient as a
historical log. Use append-only, bounded run-log storage with sequence IDs,
pagination, explicit truncation/retention markers, and a small live memory
buffer. Preserve the exclusion of raw private thought text. Do not claim to
recover activity the adapter never supplied or Arena never retained.

## Shared context at every stage

Before dispatch, freeze an ordered snapshot of the public experiment
conversation with message IDs, a sequence cutoff, and a digest. Persist its
reference with the job so the run detail can show exactly which context it
received. Include all conversation entries through that cutoff; pending
spinners and internal execution logs are not conversation content.

Developer and judge assignments receive that snapshot alongside their current
role instructions, the current assignment, and artifact references. On a new
session, provide the complete snapshot. On a resumed session, retain a
per-session delivered-message watermark and inject only unseen entries, with
their role labels. Reconcile history replay and accepted steering so those
messages are not sent twice as fresh instructions. Never silently truncate
history: retain the full archived snapshot and either provide supported
complete access or report a context-size limitation before dispatch.

Track acknowledged steering message IDs alongside the watermark. An
unconfirmed delivery cannot advance confirmed coverage or trigger automatic
replay; retain it as labelled history pending an explicit recovery decision.

Reference the current user assignment by its message ID when it already
appears in the snapshot; do not append the same text again as another user
turn. Preserve older generations and failed/unconfirmed deliveries as labelled
history, rather than replaying them as new assignments.

The judge still has its own ACP session, permissions, tools, and result
contract. The user's shared-history requirement changes the earlier plan's
conversation-isolation assumption: the judge sees public experiment history,
including developer finals, the evaluator's JSON result, and user instructions,
while remaining separate from unrelated external-manager conversations and
other runs' internal logs. Its assignment also includes the exact evaluated
candidate, receipt, effective settings, and hash-matching evaluator/protocol
source for the post-evaluation reward-hacking review. Missing required source
blocks review. History cannot grant new capabilities, rewrite frozen evidence, or
override required integrity checks.

Evaluation remains a code process. Give its job the same snapshot and make it
available as immutable execution metadata through an internal environment
path, while retaining the runner's sole run-directory argument. The native
evaluator may ignore conversational prose; shared history cannot override
frozen policy inputs, official settings, or provenance. Its JSON final message,
including provisional `kpis`, becomes part of the history before Judge starts.
Judge approval is required before successful results become official metrics.

Steering submitted after a snapshot cutoff is retained as a run-linked
conversation event. Record its delivery alongside the original snapshot so
the run's complete input history remains inspectable without rewriting the
immutable dispatch snapshot. Unsent or unconfirmed messages retain that label
when shown as history; they are not evidence that an agent acted on them.

## Live steering through ACP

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

## API, MCP, and frontend changes

Expose ordered conversation entries and active-run presentation through the
experiment-detail API, with cursor pagination and a stable sequence. Include
the linked run identity and steering capability/status needed by the composer.
Keep dispatch through the existing unified experiment dispatch operation.

Add a run-scoped steering operation on `SubagentService`, with thin REST and
manager MCP adapters using the same validation and idempotency rules.
`ExperimentService` first records and links the public user intent through its
own API, then requests delivery from `SubagentService`, which owns delivery
records and outcomes. Compose the conversation through service getters and
events; neither service accesses the other's registry. The API selects no
arbitrary backend method; it invokes the supported steering action for the
persisted target job. Runtime MCP configuration still follows the prerequisite
plan and stays outside project repositories.

Publish message, delivery-state, job-status, and log updates through the
existing SSE stream. On reconnect, refetch durable state from the last cursor;
SSE is a notification mechanism, not the source of conversation history.
Keep messages and parsed JSON escaped/safely rendered in the browser.

Main implementation areas are `services/experiments/` for conversation and
dispatch context; `services/subagents/` and the ACP backend for final messages,
run logs, and steering; API models/routes/MCP; and `services/api/static/` for
the conversation, composer, job-detail links, and live state.

## Migration and implementation order

1. **Finish the judge migration.** Verify automatic progression, canonical final
   answers, JSON evaluation responses, durable jobs, and recovery first. Do not
   build new chat behavior around judge inbox records.
2. **Persist conversation and logs.** Add ordered user/final-message references,
   literal dispatch input, canonical cached-response handling, run-log storage,
   and idempotent completion projection before any new UI depends on them.
3. **Provide shared context.** Capture and deliver snapshots, resumed-session
   watermarks, and evaluator execution metadata before automatic successors
   start. Keep live steering distinct from an immutable dispatch snapshot.
4. **Build the sidebar conversation.** Replace grouped job cards, reuse run
   details, add running placeholders and the composer, then connect SSE updates
   and reconnection. Preserve keyboard access and conversation position.
5. **Enable capability-gated steering.** Implement the backend extension helper,
   delivery persistence, run-scoped API/MCP operation, race handling, and UI
   outcome labels. Verify supported adapter builds with contract tests.
6. **Migrate and document.** Backfill final messages from persisted jobs and
   validated cache artifacts when available. Mark unavailable historical logs
   and uncertain historical user text honestly; never label an augmented
   system prompt as an exact user message. Update architecture, API, scoped
   `AGENTS.md`, template guidance, and matching example skills as needed.

Keep earlier workflow generations visible and labelled without injecting old
messages again as fresh commands. No policy training, evaluation artifacts,
example experiment records, or live jobs need to change to write this plan.

## Acceptance checks

- One initial dispatch produces a User entry and ordered Developer, Evaluator,
  and Judge final messages as the pipeline advances automatically. Judge sees
  the evaluator's final JSON and matching artifacts before reviewing for reward
  hacking; official KPI promotion waits for its approval.
- Labels identify the actual role/run; final messages exactly match canonical
  job outputs, including structured verdicts and evaluator JSON KPIs.
- Running jobs show one pending bubble with a spinner; it resolves correctly
  on completion, waiting permission, failure, cancellation, and interruption.
- Selecting any agent message or placeholder opens that exact run's details
  and retained log. Logs remain inspectable after restart, with retention or
  historical gaps stated explicitly.
- Each new agent receives the experiment conversation through its dispatch
  cutoff; resumed agents and accepted steering do not receive duplicate fresh
  instructions. Run details retain the exact snapshot and later deliveries.
- Steering leaves the current prompt/job running, uses the advertised
  capability and documented wire payload, and reports acknowledgment
  accurately. No automatic cancel, hidden next turn, or recipient change occurs.
- Test absent/false/malformed capability flags, unsupported methods, timeout,
  uncertain delivery, repeated requests, multiple ordered messages, job-end
  races, cancellation, reconnect, and stale connection/session acknowledgments.
- Browser refresh, SSE replay/loss, duplicate completion events, and partial
  persistence cannot duplicate messages, final replies, steering, or jobs.
- Tests cover cached finals, commentary before a final response, incomplete
  outputs, safe Markdown/JSON rendering, pagination, keyboard activation,
  reduced motion, composer draft retention, and scroll behavior.
- Run focused backend, ACP, API/MCP, and dashboard tests, followed by Arena
  lint, type checking, and relevant package checks. No real policy run is
  required for conversation or steering validation.
