---
name: experiment-management
description: "Manage Inventory Lab Assistant experiments through the experiment tools. Use when creating or inspecting experiments, choosing lifecycle transitions, dispatching research or development, handling job outcomes, continuing interrupted work, evaluating results, or finalizing experiment reports."
---

# Experiment Management

Use the experiment tools as the only interface for experiment workflow and
state.

## Workflow

1. Inspect existing work with `list_experiments`, `get_experiment`, or
   `get_experiment_activity`.
2. Use `create_experiment` to create a `DRAFT`, then write the plan at its
   returned path with the goal, constraints, approach, evaluation criteria,
   expected artifacts, and open questions.
3. Delegate `RESEARCH` with `dispatch_experiment_research`. Save useful results
   and update the plan before development.
4. Delegate `DEVELOP` with `dispatch_experiment_development`.
5. Evaluate the evidence and use `set_experiment_status` for the next valid
   transition. Evaluation may return to `RESEARCH` or `DEVELOP`.
6. For `SUCCESS` or `FAIL`, write the final report and remove `plan.md`.

The lifecycle is `DRAFT -> RESEARCH -> DEVELOP -> EVALUATE -> SUCCESS or FAIL`.
The user and manager own drafting. Delegate research to researcher subagents and
development to developer subagents. The manager owns evaluation and final
reporting.

## Job Decisions

- Leave `PENDING` and `RUNNING` jobs alone.
- Inspect `DONE` results with `get_experiment_activity`.
- Continue only `INTERRUPTED` jobs with `continue_experiment_job`.
- For `FAIL` or `CANCELLED`, start a new run with the matching dispatch tool.
- Do not mark an experiment `FAIL` solely because one job failed.

Always write artifacts to the paths returned by `create_experiment`.
