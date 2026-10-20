# Agent Experiment Process

Inventory Agent runs policy discovery experiments as stateful records.
Each experiment has a lightweight workflow status. The manager works with the
user during drafting and dispatches one initial developer job.
After that, the judge evaluates completed work and the experiment pipeline
applies the next action.

The experiment service persists status, lineage, and artifact paths. Statuses
organize the Dashboard; they do not restrict the next status. Each Dashboard
column separately shows whether an experiment is idle, running, or being judged.

```mermaid
flowchart LR
    manager --> developer

    subgraph automation[Experiment pipeline]
        developer --> judge
        judge -- Select next action --> pipeline
        pipeline -- More development --> developer
    end

    pipeline -- Complete --> SUCCESS & FAIL
    pipeline -- Intervention needed --> blocked
    blocked -. Manager coordinates recovery .-> judge
```

## Experiment Record

An experiment tracks identity, lifecycle state, lineage, and local artifact
paths. Job history remains authoritative in the subagent service:

- `id`: stable experiment identifier.
- `name`: human-readable experiment name.
- `status`: current lifecycle status.
- `created_at`: UTC record creation time.
- `updated_at`: UTC time of the latest lifecycle update.
- `parent_id`: parent experiment for lineage; omitted only for the first
  experiment and required thereafter.
- `plan_md_path`: Markdown plan for the experiment.
- `src_dir_path`: source directory containing experiment code.
- `run_dir_path`: run directory containing generated outputs.
- `report_md_path`: final lab report markdown path.
- `metrics`: promoted numeric results from the authoritative evaluation. Keys,
  bounds, formatting, display order, and ranking behavior come from the
  configured metric catalog.

Creation accepts a human-readable name, a one-segment slug, and a parent
experiment ID. The first experiment may omit its parent; every subsequent
experiment must reference an existing parent. The service always creates
artifacts under the repository root selected when Arena starts:

```text
src_dir_path    = repo_root / "src" / slug
plan_md_path    = repo_root / "plans" / f"{slug}.md"
run_dir_path    = repo_root / "runs" / slug
report_md_path  = src_dir_path / "README.md"
```

The slug must be unique. Creation fails before writing anything if any of these
standard paths already exists.

## Manager Tool Contract

The manager uses experiment tools rather than registries or direct state edits:

- `list_experiments`: list tracked experiments.
- `list_experiment_metrics`: list configured metric definitions and ranking
  metadata.
- `get_experiment`: inspect one experiment record.
- `get_experiment_activity`: inspect an experiment and its development jobs.
- `create_experiment`: create a `DRAFT` and its standard artifact paths.
- `update_experiment`: update an experiment's name or parent. Parent changes
  must reference an existing experiment and cannot create a lineage cycle.
- `pause_experiment`: stop all active linked subagents and return the
  experiment to `DRAFT`.
- `cancel_experiment`: stop all active linked subagents and finish the
  experiment as `FAIL`.
- `finish_experiment`: validate the persisted report, promote the configured
  metrics, and mark the experiment `SUCCESS`.
- `block_experiment`: block the pending judge item with an actionable reason.
- `dispatch_experiment_development`: delegate `DEVELOP` to a developer subagent.
- `continue_experiment_job`: continue an `INTERRUPTED` experiment job only.

Successful mutation tools return the text `success`, except creation and job
dispatch/continuation, which return records containing the new IDs and dispatch
guidance. Query tools return records, and rejected operations retain their
error details and return MCP tool errors (`isError: true`).

The manager normally creates and updates the plan, dispatches exactly one
initial job, and returns control to the user. It uses pause or cancellation only
at the user's request and continuation only during explicit recovery.
The judge calls the same dispatch, finish, cancel, and block operations
directly. The judge inbox queues evaluations and preserves retry or
intervention boundaries.

Leave `PENDING` or `RUNNING` jobs alone and do not poll after dispatch. Inspect
persisted activity when the user asks. A failed job does not by itself make the
experiment `FAIL`; the judge evaluates whether to retry, block, replan, or end
the experiment.

## Lifecycle

`DRAFT` is the starting point. The manager registers the experiment so the
service creates its standard artifacts, then the user and manager agent work
together to build the plan file. The plan records the goal, constraints,
proposed approach, evaluation criteria, expected artifacts, and any open
questions. The manager first inspects existing experiments and their reports.
It keeps the experiment in `DRAFT` until the user explicitly or implicitly
approves proceeding, then calls `dispatch_experiment_development` for one
developer job. A draft should not claim implementation or evaluation progress.

`DEVELOP` performs the planned implementation work. The developer loops over the
plan until it reaches a useful stopping point. The judge may request more
development, replanning, cancellation, or finalization from the resulting evidence.

`get_experiment_activity` joins the experiment record with every linked
developer job, including status, thread, response, and response
path. Jobs record UTC creation, update, execution-start, and completion times.
`continue_experiment_job` continues interrupted experiment work.

In the Dashboard experiment drawer, each linked job opens a detail dialog with
its full prompt, launch metadata, execution identifiers and timestamps,
response, response path, and parent or resolution run. Completed jobs also show
the durable judge lifecycle timestamps, block details, and completion event.
The same joined view is available from
`GET /api/subagent-jobs/{run_id}`.

When judge processing blocks an experiment, the experiment drawer shows the
failure and a **Rerun judge** button. Resolve the underlying cause first; the
button clears the durable block and requeues the experiment with the judge.
Successful pause, stop, and reset actions clear the relevant judge blocks without
rerunning the failed evaluation.

For a nonterminal experiment, **Stop experiment** in the experiment drawer
cancels every active linked subagent and moves the experiment to `FAIL` after
confirmation.

The judge evaluates completed experiment-linked subagent jobs except cancelled
jobs. Judging is
runtime activity, not a persisted experiment status. The judge reviews the
plan, experiment report, implementation results, and evaluation evidence with
fresh eyes. Evaluation should use the simulator and repository workflows as the
source of truth for behavior, metrics, and artifacts.

Each judge evaluation must successfully call exactly one lifecycle tool. It may
dispatch development, finish the experiment successfully, cancel it as failed,
or block for intervention.

All workflow status changes remain available to internal pipeline services.
`ALLOWED_TRANSITIONS` is an explicit service contract so restrictions can be
reintroduced later without changing consumers. The manager has semantic pause
and cancellation operations instead of a general status setter.

The judge calls `list_experiment_metrics`, verifies the persisted report, reads
every configured result value from it, and then uses `finish_experiment`. User
cancellation records a short cancellation report and finishes the experiment
as `FAIL`.

## Operational Rules

The simulator remains the source of truth for inventory behavior. Agent
experiments should call into the simulator, environment adapters, and supported
example workflows rather than duplicating simulator semantics.

Plan updates should be durable. During drafting, the manager collaborates with
the user and does not launch work until approval is explicit or reasonably
implied.

Experiment work must use the experiment tools so workflow rules and history
remain consistent.

Experiment plans belong under `plans/`, implementation and lab reports under
`src/`, and generated evaluation artifacts under `runs/`.

Reports are written for both success and failure, and finalization preserves the
plan file. A failed experiment is still complete when it records what was
tried, why the goal is unlikely, and what evidence supports that conclusion.

The `inventory-policy-development` skill owns final report authoring through its
[experiment report reference](../../agent/src/project_template/.agents/skills/inventory-policy-development/references/experiment-report.md).
Reports use Abstract, Method, Results (KPIs), Learnings, Conclusions, and
References, in that order. The guidance covers reproducibility, comparable KPI
tables with evidence links, missing results, and supported next decisions.
It is installed with the skill during `project init` and refreshed by `project update`.
