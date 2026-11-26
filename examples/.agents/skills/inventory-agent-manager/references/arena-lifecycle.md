# Arena Experiment Lifecycle

Use Arena tool schemas and responses as the source of truth for identifiers,
configured workers, capabilities, status, resumability, and errors.
Use `list_subagents` when worker availability matters. Never infer runtime state
from this reference or edit persisted state directly.

## States and Inspection

Each experiment status is a Board column and a pipeline stage:

- `DRAFT`: planning and approval;
- `DEVELOP`: the developer subagent implements, trains, and validates;
- `EVALUATE`: official evaluation by managed code over frozen project inputs;
- `JUDGE`: a read-only judge subagent reviews the evaluated candidate;
- `SUCCESS`: terminal success with a final report;
- `FAIL`: terminal failure with a final report.

Develop, Evaluate, and Judge can carry a `block` with its `stage`, `reason`,
and `created_at`. A block holds the experiment in that stage until it is moved.
Listings report `is_blocked`, `is_running` for any live run of the experiment,
including a judge review, and `is_awaiting_approval` for a pending permission
request. `current_run_id` names the run of the current stage.

Subagent job statuses are `PENDING`, `RUNNING`, `WAITING`, `INTERRUPTED`, `CANCELLED`,
`DONE`, and `FAIL`.

- Use `list_experiments` to establish existing work and lineage.
- Use `list_experiment_metrics` to discover the configured result keys, bounds,
  display formats, optimization directions, and leaderboard priorities.
- Use `get_experiment` for one persisted experiment record.
- Use `get_experiment_activity` when linked worker jobs or results matter; it
  lists all of the experiment's jobs, oldest first.
- Review relevant plans and reports before proposing related work.

If any experiment exists, a new experiment must have an existing `parent_id`.
Use `create_experiment` to create its DRAFT record and standard artifact paths.
Use `update_experiment` only for editable metadata such as name or parent.

## Delegation

Experiments are for policy work: every completed Develop run goes to official
evaluation of the experiment's candidate. Do not create an experiment for Slurm
setup or other work that hands off no candidate; the manager skill covers
Slurm setup.

After the plan is approved, call `move_experiment` once with
`column="DEVELOP"` to start the developer, then return control to the user. Use
the optional `message` to add the assignment to the experiment conversation,
with a stable `message_id` so a repeated request returns the experiment's
current state instead of moving again. If Arena refuses to dispatch the
developer, the move still takes effect, and its response states that Arena
blocked the experiment in Develop and why; report that reason to the user. A
developer that fails to start fails its run, and Develop is blocked with the
cause. Workers and the judge
receive the conversation's user messages, worker final responses, judge
replies, and Arena notices as shared history. Include the approved plan path,
experiment source directory, and report path from the experiment record.
Request the full experiment report at `report_md_path`,
normally `src/<slug>/README.md`. For Inventory Lab projects, direct the developer
to the installed final-report guidance in
[inventory-policy-development](../../inventory-policy-development/references/experiment-report.md).
That reference owns the Lab report layout and evidence requirements. Other
projects use their own report guidance.

The developer assignment must include native development evaluation, not just
implementation or training. Require smoke checks and, where applicable under
project guidance, a comparison against a matched parent or baseline at an
appropriate development budget.
Development seeds must be separate from the official protocol; reports must
identify bounded checks and their limits. The developer runs those checks,
freezes candidate inputs, and writes the report before completing its job.

The developer must publish the final candidate at
`<experiment.run_dir_path>/policy-bundle`, normally `runs/<slug>/policy-bundle`.
The Inventory Lab adapter needs `policy.py` defining `load_policy(bundle_dir)`
and all inference assets; `bundle.json` is optional and legacy manifests remain
supported. The handoff and directories in its project-relative path must be real
directories; its files must be regular files. Symlinks are rejected throughout
the path and contents, even when targets stay inside the project. Export or
copy final files into this portable folder and use the project's Git LFS rules
when tracking binary assets. The root `evaluation/` directory owns shared
settings, scripts, and protocols; keep settings as constants in `evaluation/run.sh` and
pass them to the adapter as CLI flags. Do not create a separate evaluator config
or pass shared settings per experiment.

After the developer finishes, Arena moves the experiment to EVALUATE and
launches a managed code process through its built-in evaluation backend. The
default runner selects the fixed policy folder; evaluation takes no input paths,
and it ignores the conversation. Arena invokes the configured runner from
the project root with absolute run and source directory arguments, also exposed
as `ARENA_RUN_DIR` and `ARENA_SRC_DIR`. The project script owns validation,
hashing, and output layout. The default adapter rejects linked candidates and
excludes generated results and caches from its hashes.

The default `evaluation/run.sh` delegates to the project's tool adapter without
an agent, model, or developer backend. The process writes evaluation artifacts
and a generic receipt with independently computed input hashes; it does not edit
the developer's report. The runner can use SSH, transfers, or Slurm and must
collect complete output before returning success. It does not inherit the
developer's execution settings. See
[configuration-and-scope.md](configuration-and-scope.md#evaluation-runner).
Work that changes the frozen candidate or evaluation files returns to DEVELOP.

After a valid evaluation, the experiment's `metrics` and `evaluation` fields
record the result and the request that produced it. Read the completed
evaluator job's JSON final response. Its `result_path`
points to the saved receipt, by default
`runs/<slug>/policy-bundle/eval/<request-id>/evaluation.json`. Beside it, the
default Inventory Lab adapter retains `native/` and `settings.json`. Its receipt's
`metadata.settings` records effective settings and the protocol hash; input
hashes identify the policy and evaluation files. Repeated attempts preserve
previous results. The runner saves and prints its receipt, while progress and
diagnostics go to stderr.

The receipt binds metrics and provenance to that attempt; a worker's successful
job status or report prose does not replace it. Only this official receipt
supplies final Arena metrics; development measurements stay labeled as
development evidence. A receipt left by a failed runner is insufficient.

Use Arena's experiment tools so every worker job remains linked to its
experiment. Never call a worker backend directly. Requested follow-up work moves
the experiment to `DEVELOP` again with a message; the developer continues the
experiment's thread.

## Automatic Progression

Arena advances an experiment when the run of its current stage ends. Do not
start the next stage yourself after a run completes, and do not poll for
progress.

- Develop: a completed developer run moves the experiment to Evaluate. A failed
  run blocks Develop.
- Evaluate: a `DONE` job whose JSON response has `status: complete`, the
  attempt's `request_id`, and every configured metric within its bounds records
  those metrics in `metrics` and moves the experiment to Judge. A failed run or
  a rejected result returns the experiment to Develop with the error; a stopped
  evaluation blocks Evaluate, and one that an Arena restart interrupted runs
  again without using a return.
- Judge: the judge checks integrity and the evidence the plan requests, then
  moves the experiment once, to `SUCCESS`, back to `DEVELOP` with feedback, or
  to `FAIL`, or blocks it. A judge run that ends without acting is repeated
  once, then Judge is blocked. A failed judge run blocks Judge.
- Returns to Develop, from failed evaluations and the judge's feedback, are
  limited to 3 per experiment run; the next one fails the experiment.
- A run that someone stopped, for example with `stop_subagent`, blocks its
  stage with the reason that it was stopped.
- A run that an Arena restart interrupted starts its stage again, without using
  a return or a judge rerun; an Arena note in the conversation records it.
- A run whose agent cannot start fails, and the stage's failure rule names the
  cause. A run that Arena refuses to dispatch blocks its stage with the reason;
  the move that entered the stage still succeeds, and its response states the
  block.

## Status and Recovery

For an explicit status, result, or recovery request:

- Use `list_subagent_jobs`, optionally with `alive_only=true`, for a job list.
- Use `get_subagent_job` for one persisted job and its result.
- Use `get_subagent_status` for a configured backend's runtime status, its
  active run ID, and that run's latest activity.
- Use `stop_subagent` only when the user asks to stop active work. Stopping the
  current stage's run blocks that stage; to pause instead, move the experiment
  to `DRAFT`.
- After a restart, Arena interrupts experiment runs that were pending or in
  progress and starts their stages again; an evaluation that had already
  exited is recovered from its saved output instead. Arena never replays a
  submitted command: an interrupted evaluation gets a new attempt. Arena stops
  its local process group; a custom runner owns cancellation and cleanup of
  remote work. Arena does not reconnect to remote jobs after interruption.

Do not repeatedly query a running job.

Change columns only when the user asks, with
`move_experiment(experiment_id, column, message, message_id)`. Every move first
stops the experiment's running work and clears its block:

- `DEVELOP`, `EVALUATE`, and `JUDGE` start that stage's subagent with the
  optional message. Moving to `DEVELOP` or `EVALUATE` clears the recorded
  metrics. Moving to `JUDGE` requires metrics from this experiment run's
  evaluation.
- `DRAFT` pauses the experiment and starts a new experiment run: it clears
  the metrics, current evaluation, and block, and resets the return and judge
  rerun limits. Implementation, run, and report artifacts are preserved.
- `SUCCESS` and `FAIL` finish the experiment. `SUCCESS` requires metrics from
  this experiment run's evaluation, like `JUDGE`; `FAIL` does not. Only
  successful experiments reach the leaderboard.
- Moving into the experiment's current column retries that stage. Retry a
  blocked stage only after the reported cause is resolved. Repeating a move
  with the same message and `message_id` returns the current state even when
  the first move was blocked, so retry with a new `message_id` or without a
  message.
- A move rejected with a tool error, such as one made while Arena is starting
  or shutting down or a move to `JUDGE` without this run's evaluation, changes
  nothing.

For a requested re-evaluation of a `SUCCESS` or `FAIL` experiment, move it to
`EVALUATE`. This creates a fresh attempt, clears its metrics, and preserves old
receipts and job history. A valid result goes to the judge again, and a failed
one returns the experiment to Develop. Do not move it to Develop solely to
re-evaluate it.

- Use `block_experiment` only when the user asks to hold the current Develop,
  Evaluate, or Judge stage, with an actionable reason. It stops the stage's
  running work.
- A block does not mean the experiment failed. Help the user identify the
  intervention its reason requires, but do not perform that remediation unless
  requested.
- Use `delete_experiment` only when the user asks to remove an idle experiment
  from Arena. It removes only the experiment record; project artifacts and job
  history remain available.

The Dashboard provides a visual overview, comparisons, activity, and the same
moves by drag and drop. Manager agents use Arena tools for mutations.
