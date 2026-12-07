# Explore inventory experiments with Arena

This walkthrough uses the four recorded experiments in this project to show
how you work with agents through Arena: understand an existing policy, inspect
its evidence, and ask your manager to plan and run a reproduction or a new idea.
Start by reading the experiments; running them again is a separate step.

The inventory problem is to keep stores supplied without paying too much to
hold and move stock. Goods travel through suppliers → distribution centers
(DCs) → stores. Those stages make the problem **multi-echelon**. Each distinct
product is a **SKU** (stock-keeping unit); tracking many products makes it
**multi-SKU**. Deliveries take time, customer demand varies, and products compete
for shared shipment capacity.

All four experiments use the packaged `constrained_economic_sku_classes`
scenario: four suppliers, two DCs, four stores, and 2,000 SKUs. **Constrained**
means that daily dispatch is limited, with a repeating weekly schedule.
**Economic SKU classes** means products have different holding costs and
penalties for unfilled demand. See the [scenario introduction](../inventory-lab/inventory_lab/scenarios/constrained_economic_sku_classes/README.md#the-problem-in-plain-language)
and [inventory glossary](../docs/lab/getting-started.md#inventory-concepts) as
new terms come up.

## First run

### Open this project in Arena

[Install Arena and configure your manager and subagents](../docs/arena/getting-started.md#option-a-use-the-examples)
using the **examples** path. Complete the agent configuration and sign-in steps
in that guide. Use this existing project; do not initialize a new project over
it.

From the repository root, enter `examples/` and prepare its Python environment:

```bash
cd examples
uv sync --python 3.13 --frozen
```

Stay in `examples/` for Arena commands and your manager session. If Arena is
not already running for this project:

```bash
inventory-arena start
inventory-arena status
```

Open the Dashboard URL reported by `status`. Launch your configured manager
from the same directory, choosing one:

```bash
# Codex manager
codex
```

```bash
# Claude Code manager
claude
```

Your **manager** is the agent you talk to. It uses Arena's MCP tools to inspect
and organize experiments. A **developer** agent implements or reproduces a
policy; Arena then runs official evaluation as a script, and a **judge** agent
reviews the candidate and its evidence. You can browse retained reports without
starting any simulation or training.

Start the conversation with:

> Read AGENTS.md and follow the inventory-agent-manager skill. Give me a tour
> of the four recorded experiments in this project. Show their parent/child
> relationships, explain what each tried, and identify its plan, report, and
> latest evaluation receipt. Don't start or rerun any work yet.

### Follow the experiment lineage

In the Dashboard, open **Lineage**, then use the **Board** to open each
experiment's conversation, plan, and report. Follow this order:

| Experiment | Question it explores | Plan | Report |
| --- | --- | --- | --- |
| Native baseline `(s,S)` | How does the built-in reorder rule perform? | [Plan](plans/baseline-ss-policy.md) | [Report](src/baseline-ss-policy/README.md) |
| Tuned `(s,S)` thresholds | Can different reorder settings improve the same rule? | [Plan](plans/tuned-ss-thresholds.md) | [Report](src/tuned-ss-thresholds/README.md) |
| cuOpt multi-echelon optimization | Can coordinating routes and products improve on the tuned rule? | [Plan](plans/cuopt-multiechelon-optimization.md) | [Report](src/cuopt-multiechelon-optimization/README.md) |
| PPO cohort/refill refinement | Can a learned controller improve on the reported optimization result? | [Plan](plans/ppo-graph-cuopt-refinement.md) | [Report](src/ppo-graph-cuopt-refinement/README.md) |

A **parent** is the experiment a new experiment builds on or compares against.
Lineage records that relationship; it does not by itself prove that two results
used matching evaluation conditions. The historical conversations are curated;
private worker logs are not included, so some old messages have no run details.

## Walk through the experiments

### 1. Native baseline: learn the reorder rule

Open the baseline's plan and report. A **baseline** is the reference policy
against which later ideas are compared. This one uses the native `(s,S)` rule:
when a location's **inventory position** falls to or below `s`, it requests
enough stock to bring it toward `S`. Inventory position here is stock on hand
plus goods already in transit. The thresholds come from forecasts and costs;
there are no trained model weights.

The rule uses **primary routes**, the preferred supplier or DC for a product.
It does not automatically switch to an alternate source. A request is not a
guaranteed shipment: the simulator still applies source-stock and shared
capacity limits. **Lead time** is the delay from dispatch to arrival.

Ask your manager:

> Walk me through the native baseline experiment. Explain how forecasts and
> costs determine its reorder levels, what it can observe, and why a store can
> still lose sales. Show me the evidence that the saved policy reloads and
> reproduces its behavior. Distinguish the historical report from the latest
> official evaluation receipt.

For a rerun, start with the selected baseline unchanged. Ask the manager to
[draft a reproduction child](#rerun-an-experiment-through-arena), with no
threshold tuning or alternate routing. This establishes a current reference
before testing a new policy.

### 2. Tuned thresholds: change when and how much to order

Open the tuned experiment and compare its plan with the baseline's. **Tuning**
means searching policy settings rather than changing the simulator. This
policy adjusts reorder levels using six offsets and six lot-size multipliers,
organized by supply-chain stage and product economic class. A **lot size** is
an order quantity. It retains the baseline's primary routing.

The tradeoff is concrete: ordering earlier or in larger amounts can prevent
**stockouts**, when a store cannot meet all demand, but it can increase holding
cost. Unfilled demand is **lost sales** in this scenario, rather than a customer
backorder waiting to be fulfilled later.

Ask your manager:

> Compare the tuned-threshold experiment with its baseline parent. Explain
> the twelve parameters in plain language, how candidates were screened and
> selected, and which results are comparable. Show the selected settings and
> separate search evidence from official evaluation evidence.

For a rerun, specify whether you want to **evaluate the selected settings again**
or **repeat the search**. The former reuses the saved policy; the latter needs
a new child experiment, fresh development seeds, and an agreed search budget.
**Seeds** label simulation randomness. Development seeds support tuning;
reserved official seeds are kept separate for final evaluation.

### 3. cuOpt: coordinate competing shipments

Open the cuOpt experiment and its tuned parent. A **linear program (LP)** is an
optimization model that chooses quantities subject to constraints. Here it
considers shipment routes and products together, rather than treating each
reorder decision independently. **Shared dispatch pools** limit total units
shipped across several products and routes in a day; they are not storage limits.

The selected policy solves an LP, applies its retained rounding and allocation
rules, and falls back to the tuned parent when the solution does not meet its
acceptance checks. The model's approximate objective is distinct from the
actual costs charged by Inventory Lab. The retained formulation is also
different from the standalone `cuopt-lp` starter workflow.

Ask your manager:

> Explain what the selected a1-15 cuOpt policy adds to the tuned parent. Show
> how it handles alternate routes, shared dispatch capacity, and solver
> failures. Identify which costs the optimization approximates and which
> native simulator metrics evaluate it. Explain the historical early closure
> and which evidence was waived.

The historical report used validation results to close early; that lifecycle
outcome does not imply the originally planned final test was completed. Check
whether a later official receipt exists before interpreting Dashboard numbers.
A **validation** result supports development and selection; it is not a
substitute for an independent final evaluation.

For a rerun, name the **selected a1-15 policy**, not the generic LP example.
Have the manager verify the separate cuOpt solver environment and a compatible
NVIDIA GPU before proposing execution. The solver needs a GPU even when the
simulator runs on CPU. Follow the [report's prerequisites](src/cuopt-multiechelon-optimization/README.md#method).

### 4. PPO: learn replenishment controls from simulation

Open the PPO refinement experiment. **Reinforcement learning** updates a policy
from outcomes of its actions. **PPO** (Proximal Policy Optimization) is the
training method used here. A **cohort** groups products for the controller's
decisions; a fixed refill allocator turns its controls into shipment requests.

The selected policy is a multilayer perceptron (**MLP**, a feed-forward neural
network). Despite its historical `ppo-graph-cuopt-refinement` directory name,
it is not a graph neural network and does not call cuOpt during deployment.
Evaluating a saved checkpoint, continuing training, and repeating the historical
research campaign are three different scopes.

Ask your manager:

> Walk me through the selected PPO controller, its observation features, and
> the refill allocator. Explain how its training reward relates to native
> cost. Did it meet the plan's 5% improvement target? Check whether the parent
> and child results form a matched comparison, and distinguish recorded
> Success status from achievement of the research goal.

The historical result missed the 5% target, and the parent comparison used
different evaluation conditions. Preserve those findings rather than reading a
lower headline cost or **Success** card as proof that the target was met.

For a first rerun, ask to **evaluate the saved controller**, without retraining.
If you want PPO continuation, ask for a new child plan naming the starting
checkpoint, training budget, development comparison, and final handoff. The
[report](src/ppo-graph-cuopt-refinement/README.md) describes the supported
continuation; it does not preserve every historical exploration branch.

## Read the Results

Use **Leaderboard** to find results, then inspect each experiment's report and
receipt with your manager. **Monte Carlo evaluation** runs multiple simulated
operating periods, or **episodes**, with varying demand and shipment delays.
**Warmup** evolves stock before the measured period; its costs are excluded
from the reported measurement window.

| Arena metric | What it tells you |
| --- | --- |
| Mean total cost | Average measured cost per episode: holding, ordering, shipping, and lost-sale penalties, in synthetic currency units (CU). Lower is better for the configured objective. |
| Fill rate | Percentage of demanded units supplied. Higher means more demand was fulfilled. |
| Service level | Percentage of store/product/day combinations with no unfilled demand, including zero-demand combinations. Supplying 9 of 10 demanded units has 90% fill but still has a stockout. |
| Cost standard deviation | How much episode costs vary across simulated futures. |
| CVaR95 | Average cost in the most expensive 5% of simulated outcomes, with fractional weighting at the boundary: a measure of costly tail outcomes. |

Ask your manager to check the scenario, objective, warmup/measurement window,
seeds, device, and rollout grouping before comparing two policies. Matching
**random streams** means using the same actual demand and lead-time draws;
matching seed labels alone does not guarantee that after runtime changes.
A short **smoke check** verifies execution and artifacts, not policy quality.

Each selected policy lives in `runs/<slug>/policy-bundle/`. Its official
attempts retain `evaluation.json`, `settings.json`, and native results under
`policy-bundle/eval/<request-id>/`. A **receipt** records the evaluated inputs,
settings, and metrics. The report can contain older historical measurements;
the Dashboard uses the experiment's recorded evaluation metrics. Have the
manager identify which evidence supports each claim. Only successful
experiments with recorded metrics appear on the leaderboard.

## Rerun an experiment through Arena

### Re-evaluate an existing selected policy

This uses the saved `policy-bundle` without repeating training or search. Ask:

> I want to re-evaluate the selected policy for <experiment>. Inspect its
> bundle and the shared evaluation runner. Explain the required hardware,
> protocol, compute scope, and what will change in the Dashboard. Check that
> the inputs are available, then wait for me to confirm before moving it to
> Evaluate.

The checked-in `evaluation/run.sh` uses CUDA, 32 environments, and a 545-day
horizon: 180 warmup days plus 365 measured days over 1,000 reserved episodes.
This is a full official evaluation, not the short smoke command in each report.
The seed protocol is in `evaluation/secrets/protocol.yaml`; the
public `evaluation/protocol.sample.yaml` is only an example. OpenShell worker
sandbox mounts exclude both the secrets directory and `.git`. Read the actual runner and
protocol with your manager before approving a run;
see [evaluation runners](../docs/arena/evaluation-runners.md) for execution setup.

When ready, tell your manager to move that experiment to **Evaluate**, or move
its card in the Dashboard. The move clears its recorded metrics while the new
attempt runs. Previous attempt files remain, but the original leaderboard
values are replaced by the new result. Arena then runs the judge; the entry
returns to the leaderboard after **Success**. A failed evaluation returns to
**Develop**, where a developer may act on the failure.

### Reproduce or extend the work in a new child

Use a child when you want to preserve the existing experiment's metrics,
rebuild a policy, repeat a search, continue training, or test a new idea. For
example:

> Draft a reproduction child of <experiment> with a fresh slug and new source
> and run directories. Preserve the original experiment and artifacts. Use
> the selected policy as the starting point, and state whether we are only
> reproducing it or changing the method. Plan native development smoke and
> matched reference checks on separate development seeds, a portable final
> policy bundle, and the official evaluation. Explain the hardware and compute
> budget. Keep the child in Draft until we agree on the plan.

For the four examples, name the unchanged baseline, selected tuned settings,
selected a1-15 cuOpt formulation, or saved PPO controller explicitly. A request
to repeat a search or training run should name that larger scope instead.

Review the plan with your manager, then say:

> Proceed with the approved plan. Move the child experiment to Develop.

The manager dispatches the developer through Arena and returns control to you.
The developer performs its development checks, writes the report, and publishes
the candidate in the new experiment's `policy-bundle`. Arena automatically
continues through **Evaluate → Judge**. Completing Develop starts official
evaluation; include its full budget in the plan even if development checks are
small. The evaluation script measures the frozen candidate; it does not train
or tune it. See the [experiment lifecycle](../docs/arena/experiments.md).

### Follow the agents and discuss the result

Open the experiment conversation to follow developer replies, evaluation
results, and judge feedback. **WAITING** can mean an agent needs a tool
permission decision. A blocked card gives the reason; ask your manager to
explain it before requesting a retry. Use **Save message** for clarifications;
when the active agent supports steering it can receive the message live,
otherwise it sees it on a later run. Prose in a message does not change the
official evaluation settings.

After the experiment finishes, ask:

> Compare this result with its parent using the reports and receipts. Did it
> meet the approved criteria? Separate measured findings from explanations
> we have not tested, and suggest one next experiment without starting it.

Use `inventory-arena logs --tail 100` for service diagnostics,
`inventory-arena restart` after runtime configuration changes, and
`inventory-arena stop` to stop the service. Closing the manager does not stop
Arena. See [operations and recovery](../docs/arena/operations.md).

## Supported workflows

The four experiments above are the Arena walkthrough. These additional
standalone workflows are implementation references if you or your developer
need to build a new policy; their results are separate from the recorded
experiments.

| Workflow | What it demonstrates | Guide |
| --- | --- | --- |
| Native `(s,S)` | Evaluate the built-in reorder rule. | [Commands](src/s-s/README.md) |
| MLP imitation | Train a feed-forward model to copy teacher requests. | [Commands](src/imitation/README.md) |
| MLP PPO | Refine an imitation checkpoint through simulation. | [Commands](src/ppo/README.md) |
| GNN imitation/PPO | Combine information along shipment routes with a graph neural network. | [Commands](src/gnn/README.md) |
| Deterministic cuOpt LP | Coordinate products in an optimization model using a separate GPU solver. | [Commands](src/cuopt-lp/README.md) |

## Train and reload a policy

For direct script work outside the Arena workflow, follow the guides above.
Run commands from `examples/`, use fresh output paths, and start with each
guide's smoke recipe. The learning workflows need teacher data before
imitation and a matching imitation checkpoint before PPO. Smoke training uses
short eight-day rollouts and two optimizer updates/epochs as appropriate,
while retaining all 2,000 SKUs. It establishes execution, not policy quality.

Non-smoke recipes use 91-day episodes, two CPU environments, eight training/two
validation episodes, and 20 imitation epochs. PPO uses 28-step rollouts and 20
updates after two critic warmups. Both use 8,000-SKU minibatches. Match the
imitation and PPO episode horizons. One-epoch CPU validation peaked at about
6.3 GiB; reassess memory and time for larger budgets or GNNs. The simulator
enforces capacity, but the per-SKU learning examples omit shared-pool state
and calendar phase from their features.

## Optional diagnostics

Each recorded experiment's report has bounded evaluation/reload commands.
For example, to smoke-test the selected recorded baseline directly, outside
Arena, run from `examples/`:

```bash
uv run --frozen python src/baseline-ss-policy/evaluate.py \
  --evaluation configs/evaluation/research_smoke.yaml \
  --output runs/arena-tour/baseline-smoke
```

That protocol uses two CPU episodes, two warmup days, and two measured days.
It writes new artifacts to a fresh path; it does not update Arena's metrics.
The other reports give the selected tuned, cuOpt, and PPO rerun commands and
prerequisites. Such direct checks are an alternative for users doing script
work; an Arena manager delegates policy testing and artifact production through
Arena rather than running those commands itself.

## Custom scenarios

The examples default to the packaged scenario; custom scenarios are a separate
research input. See [scenario authoring](../docs/lab/scenarios.md) and the
optional [economic variant generator](../docs/lab/constrained-retail-benchmark.md).
Keep scenario, policy, runtime, and evaluation protocol separate. A different
scenario or objective needs its own comparison evidence.
