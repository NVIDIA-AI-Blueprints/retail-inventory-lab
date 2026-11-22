# Run Policy Discovery Experiments

An external manager agent turns your inventory strategy into an experiment plan
and dispatches a developer through Arena’s MCP tools. Developers implement
policy code, validate it, and train models when needed. A separate evaluation
process runs the frozen policy through Inventory Lab before finalization. Arena
manages experiment state, worker execution, permissions, and artifacts.

## Draft Your First Experiment

Start from an [initialized project with Arena running](getting-started.md).
Ask your manager to inspect existing experiments and reports, then draft a
falsifiable experiment. For example:

> Draft an experiment comparing a new replenishment policy with the baseline
> on the same scenario and evaluation protocol. Define the cost and service
> criteria, compute budget, and artifacts before starting development.

Review the goal, constraints, proposed approach, evaluation criteria, expected
artifacts, and open questions. The experiment stays in **Draft** until you
approve proceeding. The manager dispatches one initial developer job through
Arena and returns control to you. The judge reviews completed jobs and requests
follow-up development, dispatches evaluation, records success or failure, or
pauses for human intervention.

The developer must run its own native development evaluation: smoke checks and
a comparison with a matched parent or heuristic baseline, at a budget
appropriate to the assignment. Development uses seeds separate from the
reserved official protocol and labels bounded checks with their limits. The
developer completes this evidence, publishes the final candidate at
`runs/<slug>/policy-bundle/`, and writes its report before handing off. Official
evaluation runs separately after that job. A new training run must update this
fixed handoff; Arena does not search training directories for the latest model.

The project's root `evaluation/` directory owns settings shared across its
experiments. For the Inventory Lab adapter, `evaluation/run.sh` defines
the scenario, horizon, device, environment count, policy seed, and protocol.
Read that project's script and protocol for its actual settings.

For the Inventory Lab adapter, the final policy folder contains `policy.py`
exposing `load_policy(bundle_dir)` and all code, weights, and data needed to load
the candidate. An authored `bundle.json` manifest is optional. The handoff
and directories in its project-relative path must be real directories, with
regular files throughout its contents. Symlinks are rejected, including links
inside the project. Export or copy the final inference files into this portable
folder and use the project's Git LFS rules when staging binary assets.

Once the handoff is ready, the judge dispatches evaluation as a managed process.
Evaluation consumes the final candidate without training, tuning, or changing
it. It writes results and a receipt without editing the developer's report.
Candidate changes return to development before another evaluation. Customize
the runner to use SSH, transfers, or Slurm; developer execution settings are not
inherited. The [evaluation runners guide](evaluation-runners.md) covers these
options and replacing Inventory Lab with another tool. For programmatic
dispatch, see the [MCP reference](reference.md#dispatch-experiment-work).

## Follow Activity in the Dashboard

Open the [Dashboard](http://127.0.0.1:57341/) at your configured address.

| View | Use it to |
| --- | --- |
| **Board** | Track experiments across Draft, Develop, Evaluation, Success, and Fail |
| **Leaderboard** | Compare promoted evaluation results |
| **Lineage** | Follow parent/child experiment history |
| **Metrics** | Explore experiment performance over time |

Cards show current activity and the configured evaluation metrics. The default
catalog covers mean total cost, fill rate, service level, cost variability, and
conditional value at risk (CVaR). Workflow status and activity are separate:
judging is activity, rather than an additional Board column.

Open an experiment to read its conversation, plan, and report. The conversation
contains user messages, worker final responses, and judge replies, labelled by
author with distinct avatars and colors. Add a message to guide the next worker;
each agent receives the shared history when it starts. Evaluation keeps using
the project scripts and settings.
Evaluation replies show the process outcome, with formatted JSON on success or
the exit code and stderr on failure.
Running workers show a pending message with a spinner. Select a worker message
to open that run's execution details and activity. The conversation
has a bounded height; long messages show a ten-line preview with **More** and
**Less** controls.
Arena saves each run's activity, so it remains available after a restart. The
job dialog shows the latest updates and follows new ones only while you are
reading the end. Choose **Show earlier rows** to reveal updates already loaded,
then **Load earlier** for older ones. The activity notes updates that were not
retained, an interrupted run may be missing its last second of updates, and a
job that never started says so.
A **WAITING** job may need your permission decision; unanswered requests appear
under **Waiting for approval** with their choices, even when the request is
older than the updates shown. Once a job ends, they are marked not resolved.
See [permissions and recovery](operations.md#permissions-and-recovery).

## Review Results

Shared scenarios, deterministic seeds, and consistent KPI definitions support
reproducible comparisons. Compare policies with the same evaluation protocol,
batching, execution topology, and runtime. Read the evaluation report and its
provenance before interpreting a lower cost as an improvement.

The judge discovers the configured metric catalog and reads the persisted
evaluation receipt and developer's report independently before promoting
results. Final metrics come from the receipt; the report may leave final
evaluation pending without copying its final numbers. Development smoke results
and worker prose cannot replace the receipt. The matching runner job must also
have finished successfully; a receipt written before runner failure is insufficient.
A failed developer or evaluator job does not automatically make an experiment
**Fail**: the judge decides whether to request more work,
block for intervention, or end it. Reports record both successful and failed
experiments, including what was tried and the supporting evidence.

Final report authoring is defined by the policy-development skill's
[experiment report reference](../../inventory-arena/inventory_arena/project_template/.agents/skills/inventory-policy-development/references/experiment-report.md).
Reports use Abstract, Method, Results (KPIs), Learnings, Conclusions, and
References, in that order. The reference covers reproducibility, comparable
KPI tables, evidence links, and missing results. It is installed by `project init`
and refreshed by `project update`.

## Find Experiment Artifacts

Project initialization installs shared evaluation files. Arena creates an
experiment's paths beneath the same project:

```text
evaluation/run.sh        # Shared settings and execution entry point
evaluation/protocol.yaml # Shared Inventory Lab protocol
plans/<slug>.md           # Goal, constraints, approach, and evaluation criteria
src/<slug>/              # Policy code and reproduction scripts
src/<slug>/README.md     # Final experiment report
runs/<slug>/
  evaluation-<request-id>.log          # Runner stderr
  evaluation-<request-id>.response.txt # Final JSON from stdout
  policy-bundle/              # Final policy handoff
    policy.py                 # load_policy(bundle_dir)
    weights.pt                # Optional model assets
    eval/<request-id>/        # One official attempt; older attempts remain
      evaluation.json         # Generic receipt and final metrics
      settings.json           # Effective shared settings
      native/                 # Inventory Lab receipt and detailed results
```

Slugs must be unique; creation rejects existing artifact paths. The first
experiment may omit its parent; subsequent experiments reference an existing
parent so lineage remains traceable. Finalization preserves the plan.

Each attempt gets a fresh output directory, preserving earlier results. The
receipt records metrics and hashes identifying the policy and evaluation code.
Read `settings.json` for the effective settings and use the receipt's hashes to
identify the policy and evaluation files that produced each result.

Development simulation and training jobs can run locally, remotely, or on Slurm.
The installed policy-development and Slurm skills guide agents through those
workflows. Customize the project's evaluation runner when final evaluation needs
remote execution. The simulator remains the source of truth for transitions, feasibility,
costs, rewards, and KPIs.

For cluster access requirements and a setup prompt to give your manager, see
[Configure Slurm connections](slurm.md).

Use the [operations guide](operations.md) for stopping work and recovering
blocked experiments. Agent procedures belong to the
[manager skill](../../inventory-arena/inventory_arena/project_template/.agents/skills/inventory-agent-manager/SKILL.md).
