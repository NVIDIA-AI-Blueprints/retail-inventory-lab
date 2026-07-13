# Agent Experiment Process

The inventory-lab assistant runs policy discovery experiments as stateful records.
Each experiment moves through a small lifecycle coordinated by the manager
agent. The manager works with the user during drafting, dispatches researcher
and developer subagents, reviews their outputs, and decides when to continue,
redirect, succeed, or fail.

The experiment service enforces these transitions and persists all lifecycle,
lineage, job-link, and artifact-path updates through its registry boundary.

```mermaid
flowchart LR
    DRAFT --> RESEARCH -- update plan --> DEVELOP

    subgraph EVALUATE
        goal_met{is goal met}
    end

    DEVELOP --> goal_met -- yes --> SUCCESS
    goal_met -- not likely --> FAIL
    goal_met -- no, update plan --> DEVELOP
    goal_met -- no, more research needed --> RESEARCH
    FAIL & SUCCESS --> write_report([write lab<br />report])
```

## Experiment Record

An experiment tracks identity, lifecycle state, lineage, job history, and local
artifact paths:

- `id`: stable experiment identifier.
- `name`: human-readable experiment name.
- `status`: current lifecycle status.
- `parent_id`: optional parent experiment for forks or follow-up runs.
- `researcher_jobs`: research tasks that informed the plan.
- `developer_job`: current or most recent implementation task.
- `plan_md_path`: Markdown plan for the experiment.
- `src_dir_path`: source directory containing experiment code.
- `run_dir_path`: run directory containing generated outputs.
- `report_md_path`: final lab report markdown path.

Creation accepts a human-readable name, a one-segment slug, an optional
repository root that defaults to the current directory, and an optional parent
experiment ID. The service creates and records these fixed paths:

```text
src_dir_path    = repo_root / "src" / slug
plan_md_path    = repo_root / "plans" / f"{slug}.md"
run_dir_path    = repo_root / "runs" / slug
report_md_path  = src_dir_path / "README.md"
```

The slug must be unique. Creation fails before writing anything if any of these
standard paths already exists.

## Lifecycle

`DRAFT` is the starting point. The manager registers the experiment so the
service creates its standard artifacts, then the user and manager agent work
together to build the plan file. The plan records the goal, constraints,
proposed approach, evaluation criteria, expected artifacts, and any open
questions. When the draft is ready, the manager dispatches researcher
subagents. A draft should not claim implementation or evaluation progress.

`RESEARCH` gathers information needed to make the next plan credible. Research
jobs are tracked separately so the experiment can preserve topic-level context
and job status.

Researchers complete their assigned topics and return reports. The manager saves
those reports to disk, then creates or resumes a manager-agent thread to review
the research with the current plan. The manager may update `plan.md`, request
more research, or decide the plan is ready for development.

When the manager is satisfied with the research-backed plan, the experiment
moves to `DEVELOP` and the manager dispatches the developer subagent.

`DEVELOP` performs the planned implementation work. The developer loops over the
plan until it concludes that the implementation has reached a useful stopping
point, either because the planned work is complete, the approach appears blocked,
or the available evidence supports evaluation. The developer job tracks the
execution thread, last run, job status, and result so the manager can resume or
audit what happened.

`EVALUATE` answers one question: is the goal met? The manager reviews the plan,
research reports, implementation results, and evaluation evidence with fresh
eyes. Evaluation should use the simulator and repository workflows as the source
of truth for behavior, metrics, and artifacts.

Evaluation has four outcomes:

- `yes`: mark the experiment `SUCCESS`.
- `not likely`: mark the experiment `FAIL`.
- `no, update plan`: revise `plan.md` and return to `DEVELOP`.
- `no, more research needed`: dispatch more researcher subagents and return to
  `RESEARCH`.

Both terminal states, `SUCCESS` and `FAIL`, produce a final research report.
When the manager decides the experiment is done, it writes the report file and
removes `plan.md`. The report should describe the goal, plan, research context,
implementation, evaluation evidence, result, and any follow-up work.

## Operational Rules

The simulator remains the source of truth for inventory behavior. Agent
experiments should call into the simulator, environment adapters, and supported
example workflows rather than duplicating simulator semantics.

Plan updates should be durable. When research or evaluation changes the
approach, the manager updates `plan.md` before launching more research or the
next development job.

Reports are written for both success and failure, and the plan file is removed
after the final report is written. A failed experiment is still a completed
experiment when it records what was tried, why the goal is unlikely, and what
evidence supports that conclusion.
