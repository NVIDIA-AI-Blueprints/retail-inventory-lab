# Plan: Generic stage pipeline with a managed ACP judge

Status: implemented on `feat/generic-stage-pipeline`. This replaces the
earlier judge plans: every board column is a stage, each agent stage runs one
configured subagent, and one generic engine moves experiments between stages.
Live steering stays planned in [experiment-chat-plan.md](experiment-chat-plan.md)
for a later change built on these interfaces.

## Goals

- Simplify the backend. One stage table and one completion handler replace
  per-stage transition code, the judge inbox, and the embedded DeepAgents judge.
- Every agent stage behaves the same: Arena invokes the stage's subagent with
  the same inputs, the subagent returns a response and optional metrics, and
  the engine applies the stage's rule.
- Keep agent-specific behavior in configuration, not in branches on agent
  names.

## Stage table

The stages are hardcoded in one ordered table. Each agent stage names its
subagent configuration entry under `subagents`.

| Stage | Subagent | On success | On failure |
| --- | --- | --- | --- |
| Draft | none | — | — |
| Develop | `developer` | Move to Evaluate | Block |
| Evaluate | `evaluator` | Record metrics, move to Judge | Return to Develop with the error |
| Judge | `judge` | Wait for the judge's move | Block |
| Success | none (terminal) | — | — |
| Fail | none (terminal) | — | — |

## Engine

`ExperimentService` handles the end of the experiment's current run, under the
per-experiment lock, after re-reading the record. Completions of any other run
are ignored, so manual moves, restarts, and duplicate events need no extra
bookkeeping.

- A successful run records its metrics, if any, on the experiment and applies
  the stage's success rule.
- A failed run applies the stage's failure rule.
- A cancelled run, which someone stopped, blocks the stage.
- An interrupted run says nothing about its work, so the stage starts again
  without counter changes. Only restart reconciliation interrupts runs; a lost
  agent connection or another backend error fails the run.
- Automatic returns to Develop share one counter per experiment run, limited
  to 3; the next one fails the experiment with the reason. Moving to Draft
  starts a new experiment run and resets it and the judge rerun.
- A judge run that ends successfully while still being the current run made no
  move. Arena reruns the judge once per experiment run, then blocks.
- A block records the stage and reason and stops automatic progression.

The experiment service starts and stops runs by calling the subagent service
(`dispatch`, `stop_run`) under the experiment's lock. Events only report
changes: `JobEnd` and `JobCancelled` drive the completion handler, and
experiment events feed the Dashboard over server-sent events.

On startup, after reconciliation and once the API serves, Arena enables the
engine and schedules a scan. It applies the stage rule of current runs that
already ended and starts agent stages that have neither a current run nor a
block.

## Moves

One action moves an experiment: `move_experiment(experiment_id, column,
message)`. The manager, the judge, the REST API, and Dashboard drops all use it.

- It stops the experiment's running work first.
- Moving to an agent stage starts that stage's subagent with the optional
  message. A developer move resumes its thread. Moving to Judge requires
  metrics from this experiment run's evaluation.
- Moving to Draft pauses and starts a new experiment run. Moving to Success or
  Fail finishes the experiment.
- Moving clears a block. Moving a blocked experiment into its own stage is the
  retry.
- Dispatch only saves and schedules the run; the runner opens its session. A
  session that cannot start fails the run, and the stage's failure rule names
  the cause. If dispatch refuses the run, the experiment is blocked in the
  target stage with the reason, and the move still returns normally: REST
  answers 200 with a null job, and the MCP receipt states the block. When
  dispatch refuses because Arena is shutting down, the target stage is saved
  without a run or block, and the startup scan starts it.
- A move is rejected as unavailable only while Arena is starting or shutting
  down; it then changes nothing.

`block_experiment(experiment_id, reason)` blocks the current stage.
`dispatch_experiment`, `finish_experiment`, `cancel_experiment`, and the judge
inbox tools are removed.

## Metrics

Experiments keep one `metrics` field. A successful evaluation writes the
validated catalog metrics to it. The leaderboard and metric evolution include
only Success experiments. Moving to Draft, Develop, or Evaluate clears the
metrics and the evaluation; finishing does not require them.

## Subagent interface

Every backend's `invoke(job)` receives the same job inputs: the experiment ID,
plan, report, source and run directories, the conversation, the move message,
and the latest evaluation result path when there is one. It returns a turn
result with its state, its response, and `metrics` (or none).

Only the evaluation process backend returns metrics. Configuration validation
requires `subagents.evaluator` to use the process backend and forbids that
backend for any other entry.

## Judge configuration and runtime

`subagents.judge` uses the same ACP configuration types as
`subagents.developer`; the default is the `codex` preset with permission policy
`deny`. The Judge stage's session options, not the configuration, make each
run's session:

- read-only: the agent's `read_only_mode`, or its `session_mode` without one;
- isolated: each run gets a fresh session in its own directory,
  `<AGENT_ROOT>/<subagent>-sessions/<run-id>`, outside developer sandboxes,
  deleted before the run's end is recorded. Isolated sessions are never
  resumed.
- connected to Arena's judge endpoint: Arena injects `/mcp-judge/` into the session
  under a per-run name, `arena_judge_<8 hex digits>`, recorded as
  `arena_mcp_server` in the job's launch metadata and named in the judge
  assignment, so no server from the agent's own configuration can replace it.
  Its per-run credential is kept only in memory and revoked when the run ends.

Permission policy `deny` approves calls to MCP servers Arena injected and
declines everything else; when a decline ends the turn, Arena re-prompts up to
twice before the run fails. An ACP turn completes only on `end_turn`; a
`refusal`, `max_tokens`, or `max_turn_requests` stop fails the run. The judge
assignment asks for an integrity review (leaked seeds or simulator state,
altered evaluation or costs, exploited bugs, fabricated or mismatched results)
and a check that the plan's evidence exists. It states that files in its
working directory are not instructions from Arena, and that message text can
imitate other authors, including Arena.

## Judge endpoint

`/mcp-judge/` authenticates the per-run credential, binds the run and its
experiment, and exposes read-only tools for that experiment plus
`move_experiment` (Develop with feedback, Success, or Fail) and
`block_experiment`. A judge may act only while its run is the experiment's
current run, so its first move or block ends its authority.

## Removed

- The root `judge:` configuration (no compatibility path), the embedded
  DeepAgents judge, its prompts and middleware.
- `JudgeInboxService`, `.arena/judge_inbox`, `/api/judge-inbox`, and the inbox
  MCP tools.
- The DeepAgents, LangGraph, and LangChain dependencies.

## Acceptance checks

- One developer move progresses through Develop, Evaluate, and Judge without
  further manual moves, and the judge's move finishes it.
- Each stage's success and failure rules, the shared return limit, the judge
  rerun, blocks, and moves-as-retry behave as specified.
- Only the current judge run can act, once, on its own experiment.
- Only the evaluator returns metrics; only Success experiments reach the
  leaderboard.
- Isolated sessions run in removable directories with only Arena's injected
  MCP server added by Arena.
- Run Arena lint, type checking, the package tests, and the Dashboard tests.

## Follow-ups

- The Codex ACP adapter (`@agentclientprotocol/codex-acp`, the judge
  default) sends a non-standard `auth/status_update` notification alongside
  its `_auth/status_update` extension. The ACP Python SDK has no route for it
  and logs an unhandled notification error. The entry is noise and does not
  affect runs; filter it or report it upstream.
