# Arena Experiment Lifecycle

Use Arena tool schemas and responses as the source of truth for identifiers,
configured workers, capabilities, status, resumability, and errors.
Use `list_subagents` when worker availability matters. Never infer runtime state
from this reference or edit persisted state directly.

## States and Inspection

Experiment statuses are:

- `DRAFT`: planning and approval;
- `DEVELOP`: implementation, training, and development validation;
- `EVALUATE`: official evaluation by managed code over frozen project inputs;
- `JUDGE`: a read-only judge's integrity review of a valid evaluation, whose
  metrics wait in `provisional_metrics`;
- `SUCCESS`: terminal success with a final report and official `metrics`;
- `FAIL`: terminal failure with a final report.

A Develop, Evaluate, or Judge stage can also carry a `block` with its reason
and the role a retry dispatches; listings report it as `is_blocked`. Listings
report `is_judging` while a review runs and `is_review_queued` while it waits
for a free subagent slot. `judge_action` records the lifecycle tool the review
applied and its `outcome`: `finished`, `cancelled`, `blocked`, `sent_back`, or
`failed` when a send-back with no allowance left failed the experiment.

Subagent job statuses are `PENDING`, `RUNNING`, `WAITING`, `INTERRUPTED`, `CANCELLED`,
`DONE`, and `FAIL`.

- Use `list_experiments` to establish existing work and lineage.
- Use `list_experiment_metrics` to discover the configured result keys, bounds,
  display formats, optimization directions, and leaderboard priorities.
- Use `get_experiment` for one persisted experiment record.
- Use `get_experiment_activity` when linked worker jobs or results matter.
- Review relevant plans and reports before proposing related work.

If any experiment exists, a new experiment must have an existing `parent_id`.
Use `create_experiment` to create its DRAFT record and standard artifact paths.
Use `update_experiment` only for editable metadata such as name or parent.

## Delegation

After the plan is approved, use `dispatch_experiment` with
`subagent="developer"` for exactly one initial developer job, then return control
to the user. Use the optional `message` to add the assignment to the experiment
conversation. Workers and the judge receive its user messages, worker final
responses, and judge replies as shared history. Include the approved plan path,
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

After the developer finishes, Arena dispatches the evaluator itself; do not
dispatch it after a completed developer job. A requested manual evaluation uses
`dispatch_experiment(experiment_id=..., subagent="evaluator")`. The default runner selects the
fixed policy folder; do not supply input paths or `thread_id`. An optional
`message` adds to the conversation; the evaluation backend ignores that history.
Dispatch moves the experiment to EVALUATE and launches a managed code process through
Arena's built-in evaluator backend. Arena invokes the configured runner from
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

The experiment's `evaluation` field records its evaluation specification.
Read the completed evaluator job's JSON final response. Its `result_path`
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
experiment. Never call a worker backend directly. For requested follow-up work,
pass the developer's `thread_id` to `dispatch_experiment` with
`subagent="developer"` when continuing the same context is
appropriate; otherwise start a new thread. Pass a stable `message_id` with a
dispatch message so a repeated request returns the job it started instead of
dispatching again.

## Automatic Progression

Arena advances an experiment when its current run ends:

- A completed developer job dispatches the evaluator.
- A valid evaluation, a `DONE` job whose JSON response has `status: complete`,
  the attempt's `request_id`, and every configured metric within its bounds,
  stores those metrics as `provisional_metrics`, moves to JUDGE, and starts a
  judge review.
- A failed or invalid evaluation resumes the developer with the error, up to
  3 times per generation; the next failure finishes the experiment as FAIL.
- The judge checks integrity and the plan's requested evidence, then calls one
  lifecycle tool: finish (Arena promotes the provisional metrics), send back to
  the developer with feedback (up to 3 times per generation, then FAIL), cancel
  as FAIL, or block.
- When a judge run ends without a lifecycle tool, Arena automatically reruns
  the review once per generation; after that, Judge is blocked.
- A failed, interrupted, or user-cancelled run, or a next stage that cannot
  start, blocks its stage until a retry or another manual action. A manual
  dispatch or continue that stops a running review but cannot start its own
  run blocks Judge with a review retry.
- Progression waits while a message sent to the ended run is still `pending`.
  A `startedNewTurn` delivery blocks the run's stage instead (Develop for a
  developer run, Judge for a judge run).

Restart starts a new generation and resets these limits. Runs that Arena stops
for a lifecycle action are superseded and never advance or block an experiment;
any manual dispatch, retry, continue, pause, restart, cancel, delete, or finish
first stops a running judge review this way. Do not dispatch the next stage
yourself after a run completes, and do not poll for progress.

## Status and Recovery

For an explicit status, result, or recovery request:

- Use `list_subagent_jobs`, optionally with `alive_only=true`, for a job list.
- Use `get_subagent_job` for one persisted job and its result.
- Use `get_subagent_status` for a configured backend's runtime status, its
  active run ID, and that run's latest activity.
- Use `stop_subagent` only when the user asks to stop active work. A user stop
  blocks the stage.
- Use `continue_experiment_job` only for an `INTERRUPTED` linked developer job.
  Preserve the experiment and worker continuity reported by Arena. Interrupted
  evaluation processes and legacy evaluator-agent jobs require a fresh
  evaluation dispatch, normally through `retry_experiment`. After a restart,
  Arena interrupts experiment runs that were pending or in progress and blocks
  their stages; submitted work is never replayed automatically. Arena stops its
  local process group; a custom runner owns cancellation and cleanup of remote
  work. Arena does not reconnect to remote jobs after interruption.

Do not repeatedly query a running job.

To send a message to a running developer or judge when the user asks:

- Use `steer_subagent(run_id, message, message_id)` only while
  `get_subagent_job` reports `steering_status.supported`. Report the returned
  `outcome` exactly: `injected` means the agent accepted the message, not that
  it has read or followed it; `promptRequired` and `failed` mean it was not
  delivered to that run; `unconfirmed` means delivery is unknown. Arena never
  resends; undelivered messages stay in the experiment conversation and reach
  the next run. A rejection saying the message was added to the experiment
  conversation means the run ended after Arena recorded it; do not send it
  again.
- `startedNewTurn` means the agent started a turn of its own for the message, a
  protocol mismatch. Arena blocks the stage and keeps that agent's thread busy.
  Report the block reason; with the user's agreement, stop the thread it names
  with `stop_subagent(subagent_name, thread_id)`, then retry.
- Otherwise, with the user's agreement, use `stop_and_send_subagent(run_id,
  message, message_id)`. It stops the run and sends the message to a new run of
  the same role: the developer resumes its thread, and a judge that has not
  acted is replaced by a new review. The evaluation process accepts neither.

For a requested re-evaluation of a `SUCCESS` or `FAIL` experiment, call
`dispatch_experiment` with the experiment ID and `subagent="evaluator"`
directly. This creates a fresh attempt, clears the official and provisional
metrics, and preserves old receipts and job history. A valid result is reviewed
again before its metrics become official, and a failed one returns to
development automatically. Do not launch development or restart the
experiment solely to re-evaluate it.

- Use `pause_experiment` only when the user asks. It stops active workers and
  returns the experiment to DRAFT.
- Use `restart_experiment` only when the user asks to return a non-DRAFT
  experiment to DRAFT. It stops active workers and starts a new generation,
  clearing its metrics, current evaluation, block, and send-back counters,
  restores its plan path, and preserves implementation, run, and report
  artifacts.
- Use `delete_experiment` only when the user asks to remove an idle experiment
  from Arena. It removes only the experiment record; project artifacts and job
  history remain available.
- Use `cancel_experiment` only when the user asks. It stops active workers and
  terminates the experiment as FAIL.
- Use `finish_experiment(experiment_id)` only when the user asks to accept a
  valid evaluation without waiting for the judge's decision, for example after
  a blocked review. It takes no metrics: Arena promotes the provisional metrics
  of the evaluation pending review in JUDGE, requires a nonempty report and no
  other active developer or evaluator job, and stops a running review. Read
  `list_experiment_metrics` when reporting the promoted values; do not assume
  the default Inventory Lab catalog or copy metrics yourself.
- Use `block_experiment` only when the user asks to hold the current Develop,
  Evaluate, or Judge stage, with an actionable reason. It does not stop running
  work; it suspends automatic progression.
- A block does not mean the experiment failed. Help the user identify the
  intervention its reason requires, but do not perform that remediation unless
  requested.
- Use `retry_experiment` only after the reported cause is resolved. It clears
  the block and dispatches the stage's role: an interrupted developer continues
  its thread, other developer retries resume its session, an evaluation retry
  runs a new attempt, and a Judge retry starts a new review. Pass the reviewed
  block's `created_at` as `expected_block_created_at` so the retry is rejected
  if the block changed; then read the new block before deciding again. If the
  new run cannot start, the block's reason is replaced with that failure.
  Dispatch, restart, pause, cancel, and finish also clear a block.
- Arena no longer has judge inbox tools. Harness approvals in older projects
  that name `list_blocked_judge_items` or `resume_judge_item` are stale.

The Dashboard provides a visual overview, comparisons, activity, retry and
message controls, and explicit recovery controls. Manager agents use Arena
tools for mutations.
