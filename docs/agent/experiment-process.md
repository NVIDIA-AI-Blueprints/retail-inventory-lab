# Agent Experiment Process

Inventory Agent runs policy discovery experiments as stateful records.
Each experiment has a lightweight workflow status coordinated by the manager
agent. The manager works with the user during drafting, optionally dispatches a
researcher, dispatches developer subagents, reviews their outputs, and decides
when to continue, redirect, succeed, or fail.

The experiment service persists status, lineage, and artifact paths. Statuses
organize the Dashboard; they do not restrict the next status. Each Dashboard
column separately shows whether an experiment is idle, running, or being judged.

```mermaid
flowchart LR
    DRAFT <--> RESEARCH
    DRAFT -- research not needed --> DEVELOP
    RESEARCH <--> DEVELOP
    DEVELOP <--> DRAFT
    DRAFT & RESEARCH & DEVELOP --> judge{judge every<br />completed job}
    judge -- continue development --> DEVELOP
    judge -- more research --> RESEARCH
    judge -- replan --> DRAFT
    judge -- goal met --> finalize_success([finalize report<br />and KPIs]) --> SUCCESS
    judge -- stop --> finalize_fail([finalize report<br />and available KPIs]) --> FAIL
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
artifacts under the repository root selected when the assistant process starts:

```text
src_dir_path    = repo_root / "src" / slug
plan_md_path    = repo_root / "plans" / f"{slug}.md"
run_dir_path    = repo_root / "runs" / slug
report_md_path  = src_dir_path / "README.md"
```

The slug must be unique. Creation fails before writing anything if any of these
standard paths already exists.

## Manager Tool Contract

The manager uses only the experiment tools for experiment workflow and state:

- `list_experiments`: list tracked experiments.
- `get_experiment`: inspect one experiment record.
- `get_experiment_activity`: inspect an experiment and its research and
  development jobs.
- `create_experiment`: create a `DRAFT` and its standard artifact paths.
- `update_experiment`: update an experiment's name or parent. Parent changes
  must reference an existing experiment and cannot create a lineage cycle.
- `set_experiment_status`: move the experiment to any nonterminal workflow
  status.
- `finalize_experiment`: write the report, promote evaluation KPIs, remove the
  plan, and apply `SUCCESS` or `FAIL` in one service operation.
- `dispatch_experiment_research`: delegate `RESEARCH` to a researcher subagent,
  or return continuation guidance when research is disabled.
- `dispatch_experiment_development`: delegate `DEVELOP` to a developer subagent.
- `continue_experiment_job`: continue an `INTERRUPTED` experiment job only.

Leave `PENDING` or `RUNNING` jobs alone. Inspect `DONE` results with
`get_experiment_activity`. Continue only `INTERRUPTED` jobs. For `FAIL` or
`CANCELLED`, start a new run with the matching dispatch tool. A failed job does
not by itself make the experiment `FAIL`.

## Lifecycle

`DRAFT` is the starting point. The manager registers the experiment so the
service creates its standard artifacts, then the user and manager agent work
together to build the plan file. The plan records the goal, constraints,
proposed approach, evaluation criteria, expected artifacts, and any open
questions. When the draft is ready, the manager either dispatches researcher
subagents or proceeds directly to development when research is unnecessary. A
draft should not claim implementation or evaluation progress.

The researcher defaults to `type: disabled`. In that mode, research dispatch
returns a structured disabled result, creates no job, and leaves the experiment
in its current lifecycle state. The manager follows the returned guidance and
continues without research. Configure an active researcher backend to enable
the `RESEARCH` stage.

`RESEARCH` gathers information needed to make the next plan credible. The
manager delegates this stage with `dispatch_experiment_research`. It may return
the experiment to `DRAFT` when the research requires replanning.

Researchers complete their assigned topics and return reports. The manager saves
those reports to disk, then creates or resumes a manager-agent thread to review
the research with the current plan. The manager may update `plan.md`, request
more research, or decide the plan is ready for development.

When the plan is ready, with or without research, the manager delegates the
`DEVELOP` stage with `dispatch_experiment_development`.

`DEVELOP` performs the planned implementation work. The developer loops over the
plan until it concludes that the implementation has reached a useful stopping
point, either because the planned work is complete, the approach appears blocked,
or the available evidence supports evaluation. The manager may return the
experiment to `DRAFT` when the implementation invalidates the plan.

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

The judge evaluates every completed experiment-linked subagent job. Judging is
runtime activity, not a persisted experiment status. The judge reviews the
plan, research reports, implementation results, and evaluation evidence with
fresh eyes. Evaluation should use the simulator and repository workflows as the
source of truth for behavior, metrics, and artifacts.

Evaluation has five outcomes:

- `yes`: finalize the experiment as `SUCCESS` with all five KPIs.
- `not likely`: finalize the experiment as `FAIL`, preserving any available
  KPIs.
- `no, update plan`: revise `plan.md` and continue in `DEVELOP`.
- `no, more research needed`: dispatch more researcher subagents and move to
  `RESEARCH`.
- `replan from draft`: move to `DRAFT` when the experiment direction or
  evaluation criteria need broader revision.

All workflow status changes are allowed. `ALLOWED_TRANSITIONS` remains as an
explicit service contract so restrictions can be reintroduced later without
changing consumers. Finalization still uses `finalize_experiment` rather than
`set_experiment_status` because it atomically writes the report and results.

Both terminal states, `SUCCESS` and `FAIL`, produce a final research report.
When the manager decides the experiment is done, it calls
`finalize_experiment` with the report, terminal status, and authoritative
evaluation KPIs. The service writes the report and removes `plan.md`. The
report should describe the goal, plan, research context, implementation,
evaluation evidence, result, and any follow-up work.

## Operational Rules

The simulator remains the source of truth for inventory behavior. Agent
experiments should call into the simulator, environment adapters, and supported
example workflows rather than duplicating simulator semantics.

Plan updates should be durable. When research or evaluation changes the
approach, the manager updates `plan.md` before launching more research or the
next development job.

Experiment work must use the experiment tools so workflow rules and history
remain consistent.

Reports are written for both success and failure, and the plan file is removed
by `finalize_experiment`. A failed experiment is still complete when it records
what was tried, why the goal is unlikely, and what evidence supports that
conclusion.
