# Agent Experiment Process

Inventory Agent runs policy discovery experiments as stateful records.
Each experiment has a lightweight workflow status. The manager works with the
user during drafting and dispatches one initial researcher or developer job.
After that, the judge evaluates completed work and the experiment pipeline
applies the next action.

The experiment service persists status, lineage, and artifact paths. Statuses
organize the Dashboard; they do not restrict the next status. Each Dashboard
column separately shows whether an experiment is idle, running, or being judged.

```mermaid
flowchart LR
    manager --> gate{Research needed?}
    gate -- Yes --> researcher
    gate -- No --> developer

    subgraph automation[Experiment pipeline]
        researcher --> judge
        developer --> judge
        judge -- Select next action --> pipeline
        pipeline -- More research --> researcher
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
- `kpis`: promoted results from the authoritative evaluation:
  - `mean_total_cost`
  - `mean_fill_rate_percentage`
  - `mean_service_level_percentage`
  - `total_cost_std`
  - `cvar_95_total_cost`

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

The project also uses `research/` for shared researcher reports. Before drafting
a new experiment, the manager reviews relevant reports there and accounts for
their evidence in the plan. Experiment-specific implementation and evaluation
artifacts remain under the paths stored on the experiment record.

## Manager Tool Contract

The manager uses experiment tools rather than registries or direct state edits:

- `list_experiments`: list tracked experiments.
- `get_experiment`: inspect one experiment record.
- `get_experiment_activity`: inspect an experiment and its research and
  development jobs.
- `create_experiment`: create a `DRAFT` and its standard artifact paths.
- `update_experiment`: update an experiment's name or parent. Parent changes
  must reference an existing experiment and cannot create a lineage cycle.
- `pause_experiment`: stop all active linked subagents and return the
  experiment to `DRAFT`.
- `cancel_experiment`: stop all active linked subagents and finish the
  experiment as `FAIL`.
- `finalize_experiment`: write the report, promote evaluation KPIs, remove the
  plan, and apply `SUCCESS` or `FAIL` in one service operation.
- `dispatch_experiment_research`: delegate `RESEARCH` to a researcher subagent,
  or return continuation guidance when research is disabled.
- `dispatch_experiment_development`: delegate `DEVELOP` to a developer subagent.
- `continue_experiment_job`: continue an `INTERRUPTED` experiment job only.

The manager normally creates and updates the plan, dispatches exactly one
initial job, and returns control to the user. It uses pause or cancellation only
at the user's request and continuation only during explicit recovery.
`finalize_experiment` remains available, but ordinary finalization is selected
by the judge and applied by the judge inbox.

Leave `PENDING` or `RUNNING` jobs alone and do not poll after dispatch. Inspect
persisted activity when the user asks. A failed job does not by itself make the
experiment `FAIL`; the judge evaluates whether to retry, block, replan, or end
the experiment.

## Lifecycle

`DRAFT` is the starting point. The manager registers the experiment so the
service creates its standard artifacts, then the user and manager agent work
together to build the plan file. The plan records the goal, constraints,
proposed approach, evaluation criteria, expected artifacts, and any open
questions. The manager first inspects existing experiments and relevant reports
in `research/`. It keeps the experiment in `DRAFT` until the user explicitly or
implicitly approves proceeding, then dispatches one researcher job or one
developer job. A draft should not claim implementation or evaluation progress.

The researcher defaults to `type: disabled`. In that mode, research dispatch
returns a structured disabled result, creates no job, and leaves the experiment
in its current lifecycle state. The manager follows the returned guidance and
continues without research. Configure an active researcher backend to enable
the `RESEARCH` stage.

`RESEARCH` gathers information needed to make the next plan credible. The
manager may select this as the initial stage with
`dispatch_experiment_research`. Later research stages are selected by the judge
and applied by the pipeline.

Researchers complete their assigned topics and return reports. The judge reviews
the result with the current plan and selects the next pipeline action.

When no research is needed, the manager starts with
`dispatch_experiment_development`. When research finishes first, the judge
decides whether development, more research, replanning, or intervention comes
next.

`DEVELOP` performs the planned implementation work. The developer loops over the
plan until it reaches a useful stopping point. The judge may request more
development, research, replanning, or finalization from the resulting evidence.

`get_experiment_activity` joins the experiment record with every linked
researcher and developer job, including status, thread, response, and response
path. Jobs record UTC creation, update, execution-start, and completion times.
`continue_experiment_job` continues interrupted experiment work.

In the Dashboard experiment drawer, each linked job opens a detail dialog with
its full prompt, launch metadata, execution identifiers and timestamps,
response, response path, and parent or resolution run. Completed jobs also show
the durable judge rationale, proposed actions, action-application progress, and
the completion event given to the judge. The same joined view is available from
`GET /api/subagent-jobs/{run_id}`.

When judge processing blocks an experiment, the experiment drawer shows the
failure and a **Rerun judge** button. Resolve the underlying cause first; the
button clears the durable block and requeues the experiment with the judge.

For a nonterminal experiment, **Stop experiment** in the experiment drawer
cancels every active linked subagent and moves the experiment to `FAIL` after
confirmation.

The judge evaluates every completed experiment-linked subagent job. Judging is
runtime activity, not a persisted experiment status. The judge reviews the
plan, research reports, implementation results, and evaluation evidence with
fresh eyes. Evaluation should use the simulator and repository workflows as the
source of truth for behavior, metrics, and artifacts.

A judge decision may dispatch one worker role. Decisions that contain both
research and development dispatches are rejected before any action is applied
and the complete decision is returned to the judge for correction. Experiment
dispatch uses a per-experiment guard so even concurrent requests cannot start
research while development is active or development while research is active.
Multiple jobs of the selected role remain permitted.

Evaluation has five outcomes:

- `yes`: finalize the experiment as `SUCCESS` with all five KPIs.
- `not likely`: finalize the experiment as `FAIL`, preserving any available
  KPIs.
- `no, update plan`: revise `plan.md` and continue in `DEVELOP`.
- `no, more research needed`: dispatch more researcher subagents and move to
  `RESEARCH`.
- `replan from draft`: move to `DRAFT` when the experiment direction or
  evaluation criteria need broader revision.

All workflow status changes remain available to internal pipeline services.
`ALLOWED_TRANSITIONS` is an explicit service contract so restrictions can be
reintroduced later without changing consumers. The manager has semantic pause
and cancellation operations instead of a general status setter.

Both evaluated terminal states, `SUCCESS` and `FAIL`, produce a final experiment
report. The judge selects finalization and the judge inbox applies it through
the experiment service. User cancellation records a short cancellation report
and also finishes the experiment as `FAIL`.

## Operational Rules

The simulator remains the source of truth for inventory behavior. Agent
experiments should call into the simulator, environment adapters, and supported
example workflows rather than duplicating simulator semantics.

Plan updates should be durable. During drafting, the manager collaborates with
the user and does not launch work until approval is explicit or reasonably
implied. Later pipeline changes are applied from judge decisions.

Experiment work must use the experiment tools so workflow rules and history
remain consistent.

Research assistants write shared findings under `research/`; experiment plans
belong under `plans/`, implementation under `src/`, and generated evaluation
artifacts under `runs/`.

Reports are written for both success and failure, and the plan file is removed
by finalization. A failed experiment is still complete when it records what was
tried, why the goal is unlikely, and what evidence supports that conclusion.
