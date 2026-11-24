# Run Policy Discovery Experiments

An external manager agent turns your inventory strategy into an experiment plan
and dispatches a developer through Arena’s MCP tools. Developers implement
policy code, validate it, and train models when needed. A separate evaluation
process runs the frozen policy through Inventory Lab, and a read-only judge
reviews each valid evaluation before its metrics become official. Arena manages
experiment state, worker execution, permissions, and artifacts, and moves each
experiment between these stages automatically.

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
Arena and returns control to you. Arena then advances the experiment without
further dispatches, even while the Dashboard is closed:

```mermaid
flowchart LR
    Draft -->|Developer dispatch| Develop
    Develop -->|Developer completes| Evaluate
    Evaluate -->|Failed or invalid, up to 3 times| Develop
    Evaluate -->|Valid result: provisional metrics| Judge
    Judge -->|Finish| Success
    Judge -->|Send back with feedback, up to 3 times| Develop
    Judge -->|Cancel| Fail
```

A stage that cannot continue is blocked for a person instead; see
[blocks and retries](#blocks-and-retries).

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

When the developer job completes, Arena dispatches evaluation as a managed
process. Evaluation consumes the final candidate without training, tuning, or
changing it. It writes results and a receipt without editing the developer's
report. A failed or invalid evaluation returns to the developer with the error,
and Arena evaluates the revised candidate again. After three such returns in a
generation, the next failure finishes the experiment as **Fail** with the
reason. Candidate changes return to development before another evaluation. Customize
the runner to use SSH, transfers, or Slurm; developer execution settings are not
inherited. The [evaluation runners guide](evaluation-runners.md) covers these
options and replacing Inventory Lab with another tool. For programmatic
dispatch, see the [MCP reference](reference.md#dispatch-experiment-work).

## Follow Activity in the Dashboard

Open the [Dashboard](http://127.0.0.1:57341/) at your configured address.

| View | Use it to |
| --- | --- |
| **Board** | Track experiments across Draft, Develop, Evaluate, Judge, Success, and Fail |
| **Leaderboard** | Compare the official metrics of successful experiments |
| **Lineage** | Follow parent/child experiment history |
| **Metrics** | Explore official experiment performance over time |

Cards show current activity and the configured evaluation metrics. The default
catalog covers mean total cost, fill rate, service level, cost variability, and
conditional value at risk (CVaR). Metrics from a valid evaluation that the
judge has not approved stay off the Leaderboard and Metrics views. They are
marked **Pending review** while the experiment is in Judge, **Not approved**
when it failed, and **Not reviewed** otherwise. Cards also show a running
review, **Review queued** while a review waits for a free subagent slot, and a
blocked stage with its reason. Drag a card to Draft to restart, to Develop or
Evaluate to dispatch that stage, or to Fail to cancel; the evaluation dialog
notes that a valid evaluation is followed by a judge review. Judge and Success
follow automatic progression.

Open an experiment to read its conversation, plan, and report. The conversation
contains user messages, worker final responses, judge replies, and Arena notes,
such as an evaluation error sent back to development, labelled by author with
distinct avatars and colors. A message sent to a running agent also names its
recipient, for example **User → Judge** or **User → Developer**. Add a message to guide the next worker; each agent
receives the shared history when it starts. Evaluation keeps using the project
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

While a developer or judge runs, its job dialog offers a composer addressed to
that run: **Send to Developer** or **Send to Judge**. When the agent's
connection supports live steering, the message joins the running turn without
stopping it. The dialog reports only what Arena knows: **Accepted by the
running agent** means the agent accepted the message, not that it has read or
followed it; **Not delivered to this run** means the turn had already ended;
**Delivery unconfirmed** means the agent did not answer. A failed delivery
shows its reason. Arena never resends a message; undelivered messages stay in
the experiment conversation, and the next run receives them. If the run ends
before your message is sent, the dialog keeps it under **Unsent message**;
choose **Add to experiment conversation** so the next run receives it, or
**Discard**. Automatic progression waits while a delivery is still unanswered.
If the agent starts a turn of its own for the message instead of adding it to
the running turn, a protocol mismatch, Arena blocks the run's stage (Develop
for a developer, Judge for a judge) and refuses new runs on that agent's thread
until it is stopped with `stop_subagent`; then retry. When live messages are
unavailable,
**Stop and send** stops the run and sends the message to a new run of the same
role: the developer resumes its session, and a judge that has not acted yet is
replaced by a new review. The evaluation process cannot receive messages.

## Review Results

Shared scenarios, deterministic seeds, and consistent KPI definitions support
reproducible comparisons. Compare policies with the same evaluation protocol,
batching, execution topology, and runtime. Read the evaluation report and its
provenance before interpreting a lower cost as an improvement.

After a valid evaluation, Arena records the configured metrics as provisional
and starts a judge review. The judge runs read-only in a new private
directory under `<AGENT_ROOT>/judge-sessions` and reads the plan, report,
policy bundle, evaluation receipt and log, and the project's `evaluation/`
sources. It checks integrity: the policy must not use
hidden evaluation seeds or simulator state, alter the evaluation, scenario, or
cost logic, or exploit simulator bugs, and the results must match the
evaluated files and the report. It also checks that the evidence the plan
requests exists. It does not grade code quality, approach, or writing. The
judge then calls exactly one lifecycle tool:

- **Finish**: Arena promotes the provisional metrics and marks the experiment
  **Success**.
- **Send back**: the developer resumes with the judge's feedback, and Arena
  evaluates and reviews the revised candidate again. After three send-backs in
  a generation, another one fails the experiment with the feedback as reason.
- **Cancel**: the experiment fails for an integrity violation or a problem that
  development cannot fix. The developer's report is kept.
- **Block**: the review waits for a person, for example to fix infrastructure
  or a credential.

When a judge ends without calling a lifecycle tool, Arena automatically reruns
the review once per generation; after that, Judge is blocked. Your manager may also finish the
experiment after a valid evaluation without waiting for the judge, which stops
a running review.

Final metrics come only from the receipt; the report may leave final
evaluation pending without copying its final numbers. Development smoke results
and worker prose cannot replace the receipt. The matching runner job must also
have finished successfully; a receipt written before runner failure is insufficient.
Reports record both successful and failed experiments, including what was
tried and the supporting evidence.

Final report authoring is defined by the policy-development skill's
[experiment report reference](../../inventory-arena/inventory_arena/project_template/.agents/skills/inventory-policy-development/references/experiment-report.md).
Reports use Abstract, Method, Results (KPIs), Learnings, Conclusions, and
References, in that order. The reference covers reproducibility, comparable
KPI tables, evidence links, and missing results. It is installed by `project init`
and refreshed by `project update`.

### Blocks and Retries

Some outcomes block their stage for a person instead of failing the
experiment: a developer job that fails, is interrupted, or is stopped; an
evaluation that is interrupted or stopped; a judge review that fails, cannot
start, or again ends without an action; a next stage that cannot start; a
manual dispatch or continue that stops a running review but cannot start its
own run, which blocks Judge with a review retry; and a block requested by the
judge or your manager. A blocked card shows the stage
and reason, and Arena advances nothing until the block clears. Resolve the
cause, then open the experiment and choose **Retry development**, **Retry
evaluation**, or **Retry review**, or ask your manager to retry. A developer
retry resumes the same session, and a review retry starts a new judge with a
fresh action allowance. If the retry cannot start its run, the block's reason
is replaced with that failure. If the block changed after you opened it, the
Dashboard reports **The block changed. Review it before retrying.** Dispatching
work, restarting, pausing, cancelling, or
finishing also clears a block. See
[permissions and recovery](operations.md#permissions-and-recovery).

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
