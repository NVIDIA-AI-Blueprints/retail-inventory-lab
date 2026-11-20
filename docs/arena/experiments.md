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
`SCENARIO`, `HORIZON`, `DEVICE`, `NUM_ENVS`, `POLICY_SEED`, and `PROTOCOL` as
constants passed to the adapter as CLI flags. Read that project's script and
protocol for its actual settings; newly initialized Lab projects default to 90
warmup days and 365 measurement days, for a 455-day horizon. Historical projects
keep their existing settings; read their actual script and protocol.

For the Inventory Lab adapter, the final policy folder contains `policy.py`
exposing `load_policy(bundle_dir)` and all code, weights, and data needed to load
the candidate. A hand-authored
manifest is unnecessary; existing staged bundles remain supported. The handoff
and directories in its project-relative path must be real directories, with
regular files throughout its contents. Symlinks are rejected, including links
inside the project. Export or copy the final inference files into this portable
folder and use the project's Git LFS rules when staging binary assets.

Once the handoff is ready, the judge dispatches evaluation as a managed process.
Arena passes the experiment's absolute run directory to the configured runner,
without an evaluator agent, model, or external request JSON file. The adapter
infers `policy-bundle/` from that directory. Arena hashes the evaluation program
and policy files, retaining logical project-relative names and the actual file
bytes. Generated top-level `policy-bundle/eval/` output, cache directories, and
Python bytecode are excluded.
Evaluation consumes the final candidate without training, tuning, or changing
it. It writes results and a receipt without editing the developer's report.
Candidate changes return to development before another evaluation. Customize
the runner to use SSH, transfers, or Slurm; developer execution settings are not
inherited. See the [runner contract](reference.md#evaluation-runner).
To use another tool, edit the project's `evaluation/` files after initialization;
[evaluation runners](evaluation-runners.md) shows a complete example.

Both stages use `dispatch_experiment`: `subagent="developer"` requires a `prompt`
and may reuse `thread_id`; evaluation needs only the experiment ID and
`subagent="evaluator"`. Evaluation does not accept input paths, a prompt, or a
thread ID. Only the official evaluator receipt can populate final Arena metrics.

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

Open an experiment to read its plan, linked jobs, and report. Each linked job
opens a detail dialog with its prompt, execution identifiers, timestamps,
response, and judge outcome. A **WAITING** job may need your permission decision;
see [permissions and recovery](operations.md#permissions-and-recovery).

Move a card to a Board column to choose the corresponding action:

| Destination | Action |
| --- | --- |
| **Draft** | Restart from any state: stop active jobs and clear the current evaluation request and metrics. Policy code, reports, run artifacts, and job history remain. |
| **Develop** | Enter a developer prompt and dispatch development, including its own validation. |
| **Evaluation** | Dispatch the shared evaluator against the experiment's fixed `policy-bundle/` handoff. |
| **Fail** | Cancel active jobs and mark the experiment failed. |

Drag with the pointer, or focus a card and press **Space** to pick it up.
Use **Left/Right** to choose a destination, then **Enter** or **Space** to drop;
**Escape** cancels. Collapsed columns also accept drops. Clicking a card or
pressing **Enter** without picking it up opens its details.

Dropping a card opens the corresponding action. Develop asks for a prompt;
Evaluation uses the fixed policy handoff without asking for paths. Canceling
leaves the experiment unchanged. **Success** has no manual drop action: successful official
evaluation and review determine completion. **Delete** remains a separate
control in the experiment drawer for idle experiments and removes the record while retaining
its project artifacts and job history.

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
  evaluation-<request-id>.log  # Runner stdout and stderr
  policy-bundle/              # Final policy handoff
    policy.py                 # load_policy(bundle_dir)
    weights.pt                # Optional model assets
    eval/<request-id>/        # One official attempt; older attempts remain
      evaluation.json         # Generic receipt and final metrics
      settings.json           # Effective shared settings
      evaluator/              # Evaluator source, raw run.sh, and protocol snapshot
      native/                 # Inventory Lab receipt and detailed results
```

Slugs must be unique; creation rejects existing artifact paths. The first
experiment may omit its parent; subsequent experiments reference an existing
parent so lineage remains traceable. Finalization preserves the plan.

The experiment record's `evaluation` field preserves the attempt specification;
`evaluation.result_path` is resolved to its canonical project-relative location
at dispatch. Historical receipts from older linked handoffs remain readable at
their stored canonical paths; new exports must be real folders. Each new attempt
gets a fresh ID and output directory. The receipt records metrics and
independently computed hashes for the evaluation program and policy assets.
The default adapter also records
effective settings in `settings.json` and receipt metadata, plus the exact
`run.sh`, protocol, and evaluator code in `evaluator/`. Use these artifacts to
check which candidate and shared settings produced a result.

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
