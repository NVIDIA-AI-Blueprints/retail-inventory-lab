# Plan: Managed ACP judge and automatic experiment progression

Status: implemented on `feat/managed-judge-and-steering`, together with live
steering from [experiment-chat-plan.md](experiment-chat-plan.md). This document
is the design record; it replaced the earlier intent-plus-final-JSON design,
and the decisions below are the user's and take precedence over older drafts.
User-facing behavior is documented in `docs/arena/` and
`docs/development/architecture.md`.

## Behavior

The judge is a normal Arena-managed ACP subagent that runs only after a
successful evaluation. Arena advances experiments automatically between
stages, and evaluation metrics are recorded without anyone copying them.

```mermaid
flowchart LR
    Draft -->|Developer dispatch| Develop
    Develop -->|Developer DONE| Evaluate
    Evaluate -->|Failed or invalid result, up to 3 times| Develop
    Evaluate -->|Valid result: provisional metrics| Judge
    Judge -->|finish_experiment| Success
    Judge -->|dispatch developer with feedback, up to 3 times| Develop
    Judge -->|cancel_experiment| Fail
    Judge -->|block_experiment| Judge
```

## Removed

- The embedded DeepAgents judge (`inventory_arena/agent/`), its prompts,
  middleware, and the root `judge:` model configuration. Old configuration
  files fail validation; there is no compatibility path.
- `JudgeInboxService` (`services/inbox/`), its registry and `.arena/judge_inbox`
  store, the `/api/judge-inbox` routes, the inbox MCP recovery tools, and the
  Dashboard "Rerun judge" banner. Old inbox files are simply no longer read.
- The DeepAgents, LangGraph, and LangChain dependencies, which nothing else used.

## Experiment state

Add a `JUDGE` status between `EVALUATE` and `SUCCESS`. New experiment fields
default so existing records load unchanged:

- `generation`: incremented by restart; completions from older generations are
  ignored.
- `current_run_id`: the job the experiment waits on. Progression acts only on
  completions of this run.
- `block`: stage, reason, and the role a retry dispatches. A block suppresses
  automatic progression until a retry, dispatch, restart, cancel, or finish
  clears it.
- `provisional_metrics`: catalog metrics from the latest valid evaluation,
  pending review. `metrics` remains the official set used by the leaderboard.
- `evaluation_send_backs`, `review_send_backs`, `judge_reruns`: per-generation
  counters (limits 3, 3, and 1). Restart resets them.
- `judge_action`: the run ID, tool, time, and `outcome` (`finished`,
  `cancelled`, `blocked`, `sent_back`, or `failed`) of the last applied judge
  action, written in the same registry save as the transition it caused.
  Experiment listings add `is_review_queued` while the current review is
  still pending.

The public `ExperimentSubagent` stays `developer | evaluator`; `judge` is an
internal job role.

## Progression

`ExperimentService` handles `JobEnd` and `JobCancelled` for its current run,
under the per-experiment dispatch lock, after re-reading the record. Stale
generations, superseded runs, blocked or terminal experiments are ignored.

| Completion | Arena action |
| --- | --- |
| Developer `DONE` | Dispatch the evaluator. A dispatch error blocks Evaluate with a retry. |
| Developer `FAIL` or user `CANCELLED` | Block Develop with the job's error and a developer retry. |
| Developer or evaluator `INTERRUPTED` | Block the stage; retry uses the existing continue flow for developers. |
| Evaluator `DONE` with `status: complete` and every catalog metric present and in bounds | Store the catalog metrics as provisional, move to Judge, dispatch a judge run. |
| Evaluator `FAIL`, or `DONE` with an invalid result | Send back to the developer with the evaluator's error (resumes its session), up to 3 times per generation; then finish Fail with the reason. |
| Evaluator user `CANCELLED` | Block Evaluate with an evaluator retry. |
| Judge `DONE` after an applied action | Nothing further. |
| Judge `DONE` without an action | Start one new judge run automatically; if that run also takes no action, block Judge. |
| Judge `FAIL`, `INTERRUPTED`, or user `CANCELLED` | Block Judge with the reason; retry starts a new judge run with a fresh allowance. |

Stops caused by Arena itself (Stop and send, a manual action replacing a
running judge, a superseded run) are recorded as superseded and never trigger
these rules. Max-token, refusal, and turn-limit stop reasons keep today's
mapping.

Manual actions remain available. Dispatching the developer or evaluator,
deleting, cancelling, pausing, restarting, or finishing an experiment while a
judge runs first stops that judge. Manual dispatch clears a block.

## Metrics

When evaluation produces a valid result, Arena writes its catalog metrics to
`provisional_metrics`. The Dashboard shows them as pending review and excludes
them from the leaderboard and metric evolution. `finish_experiment` no longer
takes metrics: finishing promotes the provisional metrics of the current
generation to `metrics` and marks the experiment Success. Developer dispatch
and restart clear both sets, as dispatch clears metrics today. Cancel and Fail
keep provisional metrics visible but never official.

The manager may call `finish_experiment` after a valid evaluation without a
judge review; this is the user's override and stops any running judge.

## Judge runtime

Configuration lives under `subagents.judge` and uses the same ACP
configuration types as `subagents.developer`. The default is a custom ACP
configuration that launches `@agentclientprotocol/codex-acp@2.9.0`, pinned to
the release whose permission options were verified, in its read-only session
mode with the `deny` permission policy. Judges share `subagents.max_concurrent`.

- The judge backend has its own adapter process. Each judge run gets a fresh
  ACP session whose working directory is a unique private directory under
  `<AGENT_ROOT>/judge-sessions` (mode `0700`; Arena warns when that root lies
  inside the project, `/tmp`, or `$TMPDIR`), created before `session/new` and
  deleted when the job reaches a terminal state, on shutdown, and during
  reconciliation. The agent therefore does not load the project's `AGENTS.md`
  or project MCP configuration, and the assignment treats instruction files
  found in that directory as untrusted.
- The judge reads project evidence in place through absolute paths given in its
  assignment: plan, report, run directory and policy bundle, the evaluation
  receipt and settings, and the project's `evaluation/` sources.
- Arena injects the `/mcp-judge` endpoint into `session/new` as an HTTP MCP
  server named `arena_judge`, with a per-run secret header. Tokens live only in
  memory and are revoked at the run's terminal state.
- Permission requests: approve calls to the injected `arena_judge` tools and
  decline everything else without aborting the turn, as verified against the
  live adapter. When a decline still ends the turn, Arena asks the judge to
  continue with read-only access at most twice, then fails the run. The judge job is persisted before its session is created so the
  token is valid during MCP startup.
- The assignment asks for an integrity review (leaked seeds or simulator state,
  altered evaluation or costs, exploited simulator bugs, fabricated or
  mismatched results) and a check that the plan's requested evidence exists.
  It does not grade code quality. It states the remaining send-backs and that
  exactly one lifecycle tool must be called.
- The judge's final message is recorded in the experiment conversation.

## Judge tools and allowance

`/mcp-judge` exposes, scoped to the bound experiment: `get_experiment`,
`get_experiment_messages`, `get_subagent_job`, `list_experiment_metrics`, and
the lifecycle tools `finish_experiment`, `cancel_experiment(reason)`,
`dispatch_experiment(subagent="developer", message)`, and
`block_experiment(message)`. The judge cannot dispatch the evaluator.

FastMCP middleware authenticates the per-run header, binds the run through a
context variable, and requires that run to be the experiment's current judge
run. Lifecycle tools apply immediately. One successful action is allowed per
run: the owning service records `judge_action` in the same write as the
transition, and the middleware rejects a second call. A judge action never
stops its own run; the run ends after its turn. A send-back beyond the limit
finishes the experiment as Fail with the reason. A judge cancel keeps the
developer report.

After each judge run ends, `ExperimentService` checks `judge_action` against
that run and applies the rerun or block rule above.

## Startup and shutdown

Start subagents and reconcile jobs, start experiments, start the API, then
enable progression and schedule a scan of persisted experiments whose current
run already ended. Readiness does not wait for agent processes. On shutdown,
disable progression before stopping services.

## Acceptance checks

- One developer dispatch progresses through Develop, Evaluate, Judge, and
  Success with no manual stage dispatch and the browser closed.
- Failed evaluations return to the developer at most 3 times; judge
  send-backs at most 3 times; both then fail with a recorded reason.
- A judge run that ends without a lifecycle call is automatically rerun once
  per generation, then blocks; a crash blocks with a retry, and a manual action
  that stops a running review but cannot start its own run blocks Judge with a
  review retry.
- Only the current judge run can act, once, for its bound experiment; stale or
  replayed tokens are rejected.
- Provisional metrics never reach the leaderboard before finish.
- Judge sessions run in removable private directories under
  `<AGENT_ROOT>/judge-sessions`, whose instruction files the assignment treats
  as untrusted, with only the injected `arena_judge` server added by Arena.
- Duplicate or reordered events and restarts cannot dispatch twice or skip a
  stage.
- Run focused service, ACP, config, API, MCP, CLI, and Dashboard tests, then
  Arena lint, type checking, and the package test suite.
