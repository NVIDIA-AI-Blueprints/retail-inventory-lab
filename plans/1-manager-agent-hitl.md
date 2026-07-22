# P1 Manager Agent Human-in-the-Loop Plan

## Goal

Add durable human approval and feedback checkpoints to manager-selected
mutations. A manager turn may propose an action, pause before executing it, show
the user exactly what would happen, and continue the same LangGraph thread after
the user approves, rejects, or responds with corrective guidance.

This governs the manager only. It does not replace Codex/Claude sandbox
permissions, judge blocks, or service-owned validation.

## Dependency on the P0 Manager Cleanup

Implement this after the manager tool surface is simplified. Define approval
policy against the final manager operations rather than today's role-specific
dispatch tools.

The expected first protected operations are:

- starting an experiment pipeline;
- resuming a blocked judge item;
- stopping or cancelling active work;
- destructive or externally consequential operations that remain available to
  the manager after cleanup.

Planning, brainstorming, state reads, and ordinary plan edits should remain
uninterrupted. Judge-applied pipeline actions should not ask the interactive
manager for approval; they follow their own typed decision and blocking rules.

## 1. Add Manager HITL Middleware

Use LangChain's `HumanInTheLoopMiddleware` with an explicit mapping of protected
manager tool names. Do not interrupt every tool call.

For each protected operation:

- provide a concise user-facing description built from validated arguments;
- allow `approve`, `reject`, and `respond` initially;
- allow argument editing only for operations whose complete edited input can be
  revalidated safely before execution;
- redact prompts, secrets, environment values, and arbitrary metadata from the
  approval display;
- preserve the owning tool's validation and idempotency after approval.

Keep the mapping near manager graph construction and cover it with a contract
test so renamed or removed tools cannot silently lose their checkpoint.

## 2. Persist and Resume Interrupts

Use the existing manager checkpointer and ACP session/thread ID as the durable
boundary. An approval request must survive frontend reconnects and process
restarts without executing the proposed tool.

- Store pending interrupts in LangGraph checkpoint state, not a process-local
  callback map.
- Resume the exact interrupted thread with a LangGraph `Command(resume=...)`
  decision.
- Give every request a stable interrupt/tool-call ID and accept one terminal
  decision only.
- Make duplicate approve/reject submissions idempotent.
- Revalidate current service state immediately before executing an approved
  action; approval must not bypass a newly active, blocked, or terminal state.
- Show stale requests as expired/rejected rather than applying them to changed
  state.

## 3. Normalize Frontend Decisions

Introduce one internal approval-decision model shared by all manager
frontends:

- request ID and assistant thread ID;
- tool name and safe display summary;
- allowed decisions;
- approved, rejected, edited, or responded outcome;
- optional user feedback;
- created and resolved timestamps.

Keep transport adapters thin:

- **ACP clients:** use ACP `request_permission` and map supported client options
  to the internal decision model. Do not offer `always allow` for manager
  workflow mutations.
- **TUI:** reuse its interactive permission prompt, adding clear action details
  and rejection/feedback entry.
- **LangGraph Agent Server:** preserve native interrupt/resume semantics.
- **One-shot/headless:** fail closed by leaving a durable pending interrupt and
  returning a concise request ID plus instructions for resuming interactively.
  Do not silently approve.

If an ACP client cannot express `respond` or edited arguments, expose only the
decisions that transport can faithfully return. Capability differences must not
weaken the protected boundary.

## 4. User Experience

An approval request should answer four questions without exposing internal
reasoning:

1. What action is proposed?
2. Which experiment or job will it affect?
3. Why is user confirmation required?
4. What will approve, reject, or respond do?

On rejection or response, return the feedback to the manager as tool-context so
it can revise the plan or explain alternatives. Do not automatically retry the
same rejected action. On approval, execute once and report the owning service's
actual result.

Avoid approval fatigue. One approval covers one exact manager tool call, not an
entire model turn and not future calls. Do not interrupt read-only status work
or routine judge-driven pipeline progress.

## 5. Configuration and Observability

Add typed manager HITL configuration only where deployment behavior genuinely
varies, such as enabling fail-closed headless operation. Keep the protected
operation set code-owned for the first implementation so safety cannot drift
through casual configuration.

Log request ID, thread ID, tool name, outcome, and timing. Do not log secrets,
full prompts, raw tool arguments, or user feedback. Expose pending approval
state through manager session/status diagnostics so abandoned interrupts are
discoverable.

## Tests

Add focused tests proving:

- read-only tools and plan edits execute without interruption;
- each protected manager operation pauses before its service method runs;
- approval executes the exact validated action once;
- rejection never calls the owning service and gives feedback to the manager;
- response/edited input is accepted only when supported and fully revalidated;
- duplicate decisions are idempotent;
- stale approvals cannot bypass current experiment or job state;
- pending interrupts survive checkpoint reload and ACP session reload;
- ACP and TUI decisions map to the same internal model;
- one-shot/headless runs fail closed with a recoverable pending request;
- judge-applied actions and external developer sandbox approvals are unaffected;
- sensitive arguments are absent from displays and logs.

## Validation

Run focused manager, ACP, TUI, one-shot, checkpoint, and service tests followed
by the full Agent suite. Manually verify one pipeline-start approval, one
rejection with feedback, one reconnect before approval, and one headless run
that pauses safely.

## Non-Goals

- Reintroducing the removed protected shell-command approval plan.
- Asking the user to approve every judge action or pipeline stage.
- Replacing service validation, judge blocks, or subagent sandbox policy.
- Building Dashboard approval controls in the first implementation.
- Persisting raw manager reasoning or secret-bearing tool arguments.
