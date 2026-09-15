# Agent Experiment Process

The inventory-lab assistant runs policy discovery experiments as stateful records.
Each experiment moves through a small lifecycle coordinated by the manager
agent. The manager works with the user during drafting, optionally dispatches a
researcher, dispatches developer subagents, reviews their outputs, and decides
when to continue, redirect, succeed, or fail.

The experiment service enforces these transitions and persists lifecycle,
lineage, and artifact paths.

`inventory-lab-assistant` depends one way on `inventory-lab[mlflow]==0.2.0` (and
`inventory-lab[torchrl]==0.2.0` through its `torchrl` extra) so managed RunSpecs
reuse Inventory Lab's public models and retain managed MLflow support. Inventory
Lab never imports the assistant, and no legacy run-document converter or
compatibility loader is provided.

```mermaid
flowchart LR
    DRAFT --> RESEARCH -- update plan --> DEVELOP
    DRAFT -- research not needed --> DEVELOP

    subgraph EVALUATE
        goal_met{is goal met}
    end

    DEVELOP --> goal_met -- yes --> finalize_success([finalize report<br />and metrics]) --> SUCCESS
    goal_met -- not likely --> finalize_fail([finalize report<br />and available metrics]) --> FAIL
    goal_met -- no, update plan --> DEVELOP
    goal_met -- no, more research needed --> RESEARCH
```

## Experiment Record

An experiment tracks identity, lifecycle state, lineage, and local artifact
paths. Job history remains authoritative in the subagent service:

- `id`: stable experiment identifier.
- `name`: human-readable experiment name.
- `status`: current lifecycle status.
- `created_at`: UTC record creation time.
- `updated_at`: UTC time of the latest lifecycle update.
- `parent_id`: optional parent experiment for forks or follow-up runs.
- `plan_md_path`: Markdown plan for the experiment.
- `src_dir_path`: source directory containing experiment code.
- `run_dir_path`: run directory containing generated outputs.
- `report_md_path`: final lab report markdown path.
- `workspace_path`: agent-owned run-intent and output workspace for new records.
- `run_spec_path`: mutable `run.yaml` draft for new records.
- `run_claims`: immutable canonical snapshots keyed by run ID.
- `run_receipts`: minimal completed-run receipts keyed by run ID.
- `metrics`: a flat mapping of configured metric keys to finite numbers, initially empty.
  The default catalog includes `mean_total_cost`, `mean_fill_rate_percentage`,
  `mean_service_level_percentage`, `total_cost_std`, and `cvar_95_total_cost`.
  Catalog definitions come from `experiments.metric_catalog.metrics`, not the record.

The old `kpis` field and `ExperimentKPIs` model are removed without a compatibility
loader. Existing experiment stores require separate manual handling before use;
this change does not migrate or delete them.

Creation accepts a human-readable name, a one-segment slug, and an optional
parent experiment ID. The service always creates artifacts under the repository
root selected when the assistant process starts:

```text
src_dir_path    = repo_root / "src" / slug
plan_md_path    = repo_root / "plans" / f"{slug}.md"
workspace_path  = EXPERIMENT_WORKSPACE_ROOT / slug
run_spec_path   = workspace_path / "run.yaml"
run_dir_path    = workspace_path / "runs"
report_md_path  = workspace_path / "reports" / "final-report.md"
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
- `set_experiment_status`: apply a valid lifecycle transition.
- `write_experiment_run_spec`: validate every bound input and atomically replace
  the complete mutable `run.yaml` draft.
- `claim_experiment_run`: freeze one exclusive canonical
  `runs/<run-id>/run-spec.json` snapshot and capture the approved-plan digest.
- `finalize_experiment`: write the workspace report, promote configured metrics,
  preserve the repository plan path, and apply `SUCCESS` or `FAIL`; `SUCCESS`
  requires the immutable claimed run ID and its registered matching receipt.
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
manager delegates this stage with `dispatch_experiment_research`.

Researchers complete their assigned topics and return reports. The manager saves
those reports to disk, then creates or resumes a manager-agent thread to review
the research with the current plan. The manager may update `plan.md`, request
more research, or decide the plan is ready for development.

When the plan is ready, with or without research, the manager delegates the
`DEVELOP` stage with `dispatch_experiment_development`.

`DEVELOP` performs the planned implementation work. The developer loops over the
plan until it concludes that the implementation has reached a useful stopping
point, either because the planned work is complete, the approach appears blocked,
or the available evidence supports evaluation.

`get_experiment_activity` joins the experiment record with every linked
researcher and developer job, including status, thread, response, and response
path. Jobs record UTC creation, update, execution-start, and completion times.
`continue_experiment_job` continues interrupted experiment work.

`EVALUATE` answers one question: is the goal met? The manager reviews the plan,
research reports, implementation results, and evaluation evidence with fresh
eyes. Evaluation should use the simulator and repository workflows as the source
of truth for behavior, metrics, and artifacts.

Evaluation has four outcomes:

- `yes`: finalize the experiment as `SUCCESS` with all configured metrics.
- `not likely`: finalize the experiment as `FAIL`, preserving any available
  metrics.
- `no, update plan`: revise `plan.md` and return to `DEVELOP`.
- `no, more research needed`: dispatch more researcher subagents and return to
  `RESEARCH`.

Before trusted execution, the manager writes a complete schema-version-1
RunSpec draft and claims a new run ID. Claiming revalidates every digest-bound
input and freezes canonical JSON once. Later draft edits require a new run ID
and cannot alter a claimed snapshot. Ordinary development dispatch remains
available before a claim. The RunSpec metadata contains only the experiment ID;
human-readable names remain on the experiment record and tracking labels remain
in tracking configuration. Treatment and tracking configuration must remain
nonsecret. The workspace is trusted local assistant
state: operations validate paths and reject symlinks when entered, but do not
promise protection from adversarial directory replacement or a transaction
spanning independent assistant processes and the registry.

Workspace-local scenarios are complete bundles authored by callers. The
experiment service validates their digest-bound contents; it does not install,
copy, patch, or derive scenario semantics.

The assistant package ships exactly two source-faithful reference RunSpecs:
baseline MLP training with post-training evaluation and TS1 dynamic `(s, S)`
evaluation. Both use CPU runtime, an explicit no-treatment selection, and 1,000
explicit per-episode seeds. Scaling a future managed run changes only the
assistant-owned runtime and launcher inputs; it never changes scenario truth or
adds rank-local fields to the RunSpec. Standalone terminal examples instead take
separate caller-owned scenario, policy, runtime, and protocol inputs and write an
Inventory Lab manifest, not an assistant receipt.

The trusted local worker accepts only the experiment ID and claimed run ID. It
loads the immutable snapshot through the experiment service, revalidates every
bound input before simulator allocation, and writes only to the snapshot's
artifact routes. After execution it validates the produced files and
exclusively creates `runs/<run-id>/receipt.json`. The strict receipt contains
only experiment and run IDs, RunSpec, scenario, and approved-plan digests,
Inventory Lab version, and produced-file paths with SHA-256 digests.

Both terminal states, `SUCCESS` and `FAIL`, produce a final research report.
When the manager decides the experiment is done, it calls
`finalize_experiment` with the report, terminal status, and authoritative
evaluation `metrics` mapping. A successful call also supplies the immutable claimed run ID;
failure finalization may omit it. `SUCCESS` also requires a registered receipt
that still matches its claim, receipt file, and produced artifacts. The service writes the report inside the experiment workspace
and preserves `plan.md` and its record path. The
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

Reports are written for both success and failure, and the plan file is preserved
by `finalize_experiment`. A failed experiment is still complete when it records
what was tried, why the goal is unlikely, and what evidence supports that
conclusion.


## Configured result validation

Finalization merges supplied `metrics` keys over recorded values. Omitted or
empty mappings preserve existing values; there is no deletion sentinel. The
service validates the entire merged mapping against its configured catalog.
Values must be finite JSON numbers; integers normalize to floats. Booleans,
numeric strings, nulls, unknown keys, NaN, infinity, and values outside inclusive
bounds are rejected before any report or record changes. Zero is a recorded value.
Percentages are percentage points: 98.7 means 98.7%.

SUCCESS requires every configured metric and the verified claimed-run receipt.
FAIL permits partial or empty values and its existing optional claim rules still
apply. An empty catalog removes metric completeness requirements but never the
SUCCESS receipt requirement. SUCCESS and FAIL remain terminal and cannot be
finalized again.

The service validates a detached replacement record, atomically replaces the
report, persists the record, then publishes the existing results-changed and
status-changed events with `metrics`. A registry-write failure restores the prior
report and leaves record state and emitted events unchanged.

`GET /api/experiment-metrics` returns typed definitions in display order.
Experiment list and detail responses expose the flat `metrics` mapping. Manager
guidance uses the same service-owned definitions, including bounds, format,
direction, and required keys; it does not hardcode the Inventory Lab defaults.

## Dashboard comparison

The Dashboard uses the configured metric definitions for every card, detail,
and leaderboard column. Display order controls presentation; leaderboard
priority controls comparison, with each ranked metric's direction applied in
priority order. Missing values sort last in either direction, followed by
experiment ID for otherwise tied records. Only experiments with at least one
configured ranked value appear in the leaderboard. Display-only metrics do
not establish a winner, and changing table sorting preserves the overall rank.

The canonical `/metric-evolution` view plots the primary metric by lineage
generation and chooses the smallest or largest value according to its direction.
`/cost-evolution` serves the same view as a legacy URL alias. Missing values omit
points and their connecting links without collapsing generations. The chart
uses configured labels and units, including percentage-point formatting; empty
catalogs and missing results show an unranked or no-results explanation.

Initial loads and SSE-triggered refreshes fetch definitions, statuses, and
experiment values together. A failed catalog request displays a refresh error;
the Dashboard does not substitute a built-in domain catalog.
