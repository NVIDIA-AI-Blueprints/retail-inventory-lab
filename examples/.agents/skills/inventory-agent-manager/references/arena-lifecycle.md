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
- `SUCCESS`: terminal success with a final report;
- `FAIL`: terminal failure with a final report.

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

After the developer finishes, the judge calls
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
job status or report prose does not replace it. `finish_experiment` requires
completed evaluation evidence and a matching runner job in `DONE`, then validates
submitted metrics against the receipt. Only this official receipt supplies final
Arena metrics; development measurements stay labeled as development evidence.
A receipt left by a failed runner is insufficient.

Use Arena's experiment tools so every worker job remains linked to its
experiment. Never call a worker backend directly. For requested follow-up work,
pass the developer's `thread_id` to `dispatch_experiment` with
`subagent="developer"` when continuing the same context is
appropriate; otherwise start a new thread.

## Status and Recovery

For an explicit status, result, or recovery request:

- Use `list_subagent_jobs`, optionally with `alive_only=true`, for a job list.
- Use `get_subagent_job` for one persisted job and its result.
- Use `get_subagent_status` for a configured backend's runtime status, its
  active run ID, and that run's latest activity.
- Use `stop_subagent` only when the user asks to stop active work.
- Use `continue_experiment_job` only for an `INTERRUPTED` linked developer job.
  Preserve the experiment and worker continuity reported by Arena. Interrupted
  evaluation processes and legacy evaluator-agent jobs require a fresh
  evaluation dispatch. During startup, Arena can dispatch a pending evaluation
  only when submission never began and no process launch record exists;
  submitted work is never replayed automatically. Arena stops its local process
  group; a custom runner owns cancellation and cleanup of remote work. Arena
  does not reconnect to remote jobs after interruption.

Do not repeatedly query a running job.

For a requested re-evaluation of a `SUCCESS` or `FAIL` experiment, call
`dispatch_experiment` with the experiment ID and `subagent="evaluator"`
directly. This creates a fresh attempt, clears displayed metrics, and preserves
old receipts and job history. Do not launch development or restart the
experiment solely to re-evaluate it.

- Use `pause_experiment` only when the user asks. It stops active workers and
  returns the experiment to DRAFT.
- Use `restart_experiment` only when the user asks to return a non-DRAFT
  experiment to DRAFT. It stops active workers, clears its metrics and current
  evaluation, restores its plan path, and preserves implementation, run, and
  report artifacts.
- Use `delete_experiment` only when the user asks to remove an idle experiment
  from Arena. It removes only the experiment record; project artifacts and job
  history remain available.
- Use `cancel_experiment` only when the user asks. It stops active workers and
  terminates the experiment as FAIL.
- Discover the completion tool from the active Arena schema (`finish_experiment`
  in this version). Before calling it, use `list_experiment_metrics`; do not assume the
  default Inventory Lab catalog. Submit exactly the configured metric keys with
  finite JSON numbers read from the completed evaluator job's JSON response. Read the developer's
  report independently; it must exist, but may leave final evaluation pending
  without copying the receipt's final numbers. Respect the configured bounds
  and percentage-point units.
- Use `block_experiment` to attach an actionable intervention reason to an
  experiment's pending judge item.
- Use `list_blocked_judge_items` to inspect judge-requested blocks and judge
  processing errors. A blocked item does not necessarily mean the whole
  experiment failed.
- Help the user identify the intervention required by a blocked item, but do
  not perform that remediation unless requested.
- Use `resume_judge_item` only after the reported cause is resolved. Error
  blocks retry the interrupted boundary; judge-requested blocks return to the
  judge for a fresh decision.

The Dashboard provides a visual overview, comparisons, activity, and explicit
recovery controls. Manager agents use Arena tools for mutations.
