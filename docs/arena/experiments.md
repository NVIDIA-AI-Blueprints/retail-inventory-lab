# Run Policy Discovery Experiments

An external manager agent turns your inventory strategy into an experiment plan
and starts a developer through Arena’s MCP tools. Developers implement policy
code, validate it, and train models when needed. Arena then runs the frozen
policy through the project's official evaluation and has a read-only judge
review the result. Arena manages experiment state, worker execution,
permissions, and artifacts.

## Draft Your First Experiment

Start from an [initialized project with Arena running](getting-started.md).
Ask your manager to inspect existing experiments and reports, then draft a
falsifiable experiment. For example:

> Draft an experiment comparing a new replenishment policy with the baseline
> on the same scenario and evaluation protocol. Define the cost and service
> criteria, compute budget, and artifacts before starting development.

Review the goal, constraints, proposed approach, evaluation criteria, expected
artifacts, and open questions. The experiment stays in **Draft** until you
approve proceeding. The manager then moves it to **Develop** once and returns
control to you. From there, Arena advances the experiment itself:

| Column | Runs | When the run completes | When the run fails |
| --- | --- | --- | --- |
| **Draft** | Nothing | — | — |
| **Develop** | The developer agent | Moves to Evaluate | Blocks Develop |
| **Evaluate** | The project's evaluation script | Records the metrics and moves to Judge | Returns to Develop with the error |
| **Judge** | The read-only judge agent | Waits for the judge's move | Blocks Judge |
| **Success**, **Fail** | Nothing; the experiment is finished | — | — |

The judge checks the evaluated candidate's integrity and the evidence the plan
requests. It then moves the experiment to **Success**, back to **Develop** with
what to fix, or to **Fail**, or blocks it for human intervention. A judge run
that ends without a decision is repeated once before Judge is blocked. Returns to
Develop, from failed evaluations and the judge's feedback, are limited to three
per experiment run; the next one fails the experiment. A run that someone
stops blocks its column, and a run that an Arena restart interrupts starts
again in the same column.

Experiments are for policy work: every completed developer run goes to official
evaluation. Your manager sets up Slurm access itself, without an experiment;
see [Configure Slurm connections](slurm.md).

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

Evaluation runs as a managed process. It consumes the final candidate without
training, tuning, or changing it, and writes results and a receipt without
editing the developer's report. Candidate changes return to development before
another evaluation. Customize the runner to use SSH, transfers, or Slurm;
developer execution settings are not inherited. The
[evaluation runners guide](evaluation-runners.md) covers these options and
replacing Inventory Lab with another tool. For programmatic moves, see the
[MCP reference](reference.md#move-experiments).

## Follow Activity in the Dashboard

Open the [Dashboard](http://127.0.0.1:57341/) at your configured address.

| View | Use it to |
| --- | --- |
| **Board** | Track experiments across Draft, Develop, Evaluate, Judge, Success, and Fail |
| **Leaderboard** | Compare successful experiments by their evaluation results |
| **Lineage** | Follow parent/child experiment history |
| **Metrics** | Explore the primary metric of successful experiments over time |

Cards show current activity and the configured evaluation metrics. The default
catalog covers mean total cost, fill rate, service level, cost variability, and
conditional value at risk (CVaR). Only experiments that finish in **Success**
with recorded metrics are ranked and plotted. A blocked card shows its stage
and reason, and Arena raises a notification when an experiment is blocked.

An indicator to the left of **Live** in the header shows where the developer and
judge run when
[OpenShell sandboxes](https://docs.nvidia.com/openshell/latest/how-it-works/sandboxes/overview)
are involved. Select it to see each agent's mode, the image and gateway of its
sandbox, the reason behind a warning, the OpenShell version, and when Arena last
checked. Evaluation always runs on the host, and the panel says so.

| Indicator | What it means |
| --- | --- |
| None | OpenShell is not involved: `openshell` is `false`, or it is `auto`, the default, and OpenShell is not installed. Agents run on the host. Nothing is shown either until Arena has reported, or when an older Arena cannot report. |
| **Sandboxed**, green dot | The developer and judge run in OpenShell sandboxes. |
| **Partly sandboxed**, amber pill | Some agents run in sandboxes and the rest run on the host **without a sandbox**. The developer and judge follow the one `openshell` setting, so Arena reports this only when something unexpected makes them differ. The panel shows which agent runs where. |
| **Sandbox unavailable**, amber pill | `openshell` is `auto`, the default, and OpenShell is installed but unusable, for example because its gateway is down. Agents run on the host **without a sandbox**. |
| **Sandbox required**, red pill | `openshell` is `true`, and a sandbox cannot be provided, for example because OpenShell is not installed or its gateway is down. Arena refuses agent runs, and their stage blocks with the reason. |

Fix the reason in the panel to restore sandboxing, or set the top-level
`openshell` option in Arena's configuration to `false` to run on the host on
purpose. After a refusal, retry the stage as described in
[permissions and recovery](operations.md#permissions-and-recovery).
In windows narrower than 960 pixels the indicator shows only its dot or
triangle, and its words stay in the panel and for screen readers. Below 768
pixels the header hides **Live**, the theme switch, and **Refresh**, but keeps
the indicator, until the window is about 400 pixels wide and the navigation
leaves no room for it.

Drag a card to another column, or onto its own column to retry a blocked stage.
Moves to Develop, Evaluate, and Judge start that column's subagent and accept an
optional message; moves to Draft, Success, and Fail ask for confirmation. Every
move first stops the experiment's active work. If the column's subagent cannot
start, the card still moves, is blocked there, and the board shows the reason.

Open an experiment to read its conversation, plan, and report. The conversation
contains user messages, worker final responses, judge replies, and Arena
notices, such as automatic returns and blocks, labelled by author with distinct
avatars and colors. **Save message** adds a message for the next run.
**Send to developer**, available while no work is active, moves the experiment
to Develop with the message; each agent receives the shared history when it
starts. Evaluation keeps using the project
scripts and settings.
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

Arena records an experiment's metrics only from a successful evaluation whose
JSON result matches the attempt and supplies every configured metric within
its bounds. Development smoke results and worker prose cannot replace that
result, and the report may leave final evaluation pending without copying its
numbers. The judge reads the receipt, report, and project files independently
before deciding. A failed developer or judge run blocks its stage rather than
failing the experiment, so you can resolve the cause and retry. Reports record
both successful and failed experiments, including what was tried and the
supporting evidence.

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
parent so lineage remains traceable. Finishing an experiment preserves the plan.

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
