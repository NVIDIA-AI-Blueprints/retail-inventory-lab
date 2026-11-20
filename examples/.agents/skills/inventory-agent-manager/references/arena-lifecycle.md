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
`subagent="developer"` and a required `prompt` for exactly one initial developer
job, then return control to the user. Omit `inputs` for development. Include the
approved plan path, experiment source directory, and report path from the
experiment record. Request the full lab report at `report_md_path`, normally
`src/<slug>/README.md`.
Direct the developer to the final-report guidance in
[inventory-policy-development](../../inventory-policy-development/references/experiment-report.md).
That reference owns the report layout and evidence requirements.

The developer assignment must include native development evaluation, not just
implementation or training. Require smoke checks and, where applicable under
project guidance, a comparison against a matched parent or baseline at an
appropriate development budget.
Use development seeds separate from `evaluation/protocol.yaml` and label
bounded checks and their limits in the report. The developer runs those checks,
freezes candidate inputs, and writes its report before completing the job.

Development identifies `inputs`, a mapping from runner-defined names to
project-relative files or directories. The Inventory Lab adapter requires
`policy_bundle` and accepts optional `catalog`. The root `evaluation/` directory
owns shared settings, scripts, and the protocol. Keep settings as constants in
`evaluation/run.sh`, passed to the adapter as CLI flags. Do not create a
separate evaluator config or pass scenario, protocol, or runtime settings per
experiment. Arena hashes the whole evaluation directory and declared inputs,
excluding `__pycache__` directories.

After the developer job completes, the judge dispatches
`dispatch_experiment` with `subagent="evaluator"`, the experiment ID, and named
`inputs`. Omit `prompt` and `thread_id` for evaluation. Arena
starts the official shared runner as managed code with a persisted request and
output directory. No evaluator agent, model, or developer backend participates.
The runner writes artifacts and a generic receipt without editing the report;
it can implement remote execution, but must collect the complete output locally
before returning zero. Developer execution settings are not inherited. See
[configuration-and-scope.md](configuration-and-scope.md#evaluation-runner).

The experiment's `evaluation.result_path` locates the official receipt at
`runs/<slug>/evaluation-<request-id>/evaluation.json`. Only that receipt may
populate final Arena metrics. Development measurements and report prose cannot
replace it. Finalization also requires a matching runner job in `DONE` and
unchanged frozen inputs; a receipt left by a failed runner is insufficient.
Changes to the frozen bundle or evaluation settings return to development.

Use Arena's experiment tools so every worker job remains linked to its
experiment. Never call a worker backend directly. For requested follow-up work,
pass the developer's `thread_id` to `dispatch_experiment` with
`subagent="developer"` when continuing the same context is
appropriate; otherwise start a new thread.

## Status and Recovery

For an explicit status, result, or recovery request:

- Use `list_subagent_jobs`, optionally with `alive_only=true`, for a job list.
- Use `get_subagent_job` for one persisted job and its result.
- Use `get_subagent_status` for a configured backend's runtime status.
- Use `stop_subagent` only when the user asks to stop active work.
- Use `continue_experiment_job` only for an `INTERRUPTED` linked developer job.
  Preserve the experiment and worker continuity reported by Arena. Interrupted
  evaluation processes and legacy evaluator-agent jobs require a fresh
  evaluation dispatch. During startup, Arena may dispatch a pending evaluation
  only when submission never began and no launch record exists. Submitted
  evaluations are never replayed automatically. Arena stops the local process
  group; custom runners own cancellation and cleanup of remote work.

Do not repeatedly query a running job.

For a requested re-evaluation of a `SUCCESS` or `FAIL` experiment, call
`dispatch_experiment` with `subagent="evaluator"` and the frozen input paths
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
  finite JSON numbers read from the official receipt at `evaluation.result_path`.
  Read the developer's report independently; it must exist, but may leave final
  evaluation pending without copying the receipt's final numbers. Respect the
  configured bounds and percentage-point units.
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
