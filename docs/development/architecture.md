# Architecture

The [Inventory Simulation and Optimization Blueprint](../../README.md) consists
of two components: Arena owns agent orchestration and experiment state;
Inventory Lab owns simulation and evaluation. The overview shows the simulator
stack and agent workflow with architecture diagrams.

Arena consumes Inventory Lab’s simulation and evaluation contracts. Simulator
semantics remain in Inventory Lab; Arena owns agent orchestration and experiment
state.

## Arena Service Architecture

```mermaid
---
config:
  theme: neo
  look: neo
  layout: elk
---
flowchart LR
    User(["User"])
    ManagerAgent(("Manager Agent"))

    subgraph ArenaApplication["Arena Application"]
        APIService["API Service<br>Dashboard · REST · MCP"]
        ExperimentService["Experiment Service"] --> ExperimentRegistry[("Experiment Registry")]
        SubAgentService["Subagent Service"] --> SubAgentRegistry[("Subagent Registry")]
        JudgeInbox["Judge Inbox Service"]
        InboxRegistry[("Judge State Registry")]
        JudgeAgent(("Judge Agent"))
        EventBus@{ shape: das, label: "Event Bus" }
    end

    subgraph ExternalSubAgents["External Subagents"]
        Developers(("Developer<br>Agents"))
    end

    User --> ManagerAgent
    User -->|Dashboard| APIService
    ManagerAgent -->|MCP| APIService

    APIService --> JudgeInbox & ExperimentService & SubAgentService
    ExperimentService --> SubAgentService

    ExperimentService & SubAgentService -. publish .-> EventBus
    EventBus -. completed jobs .-> JudgeInbox
    EventBus -. activity updates .-> APIService

    JudgeInbox --> InboxRegistry
    JudgeInbox -->|Invoke| JudgeAgent
    JudgeAgent -->|MCP| APIService

    Developers <-->|ACP| SubAgentService
```

The diagram shows service and registry ownership, durable judge processing, and
the MCP and ACP connections between agents and Arena.

### Code Organization

| Package area | Responsibility |
| --- | --- |
| `inventory-arena/inventory_arena/services/` | Experiments, workers, judge inbox, API, MCP, registries, and events |
| `inventory-arena/inventory_arena/agent/` | Embedded judge, model, prompt, and middleware |
| `inventory-arena/inventory_arena/cli/` | Installation-facing configuration and project/service commands |
| `inventory-arena/inventory_arena/project_template/` | Consumer project guidance, agent skills, and manager configuration |

Project skills own agent operating instructions; user documentation explains
workflows without duplicating those instructions.

### Runtime Ownership

`Application` constructs and owns the event bus, experiment service, subagent
service, judge inbox, and API service. `inventory-arena run` serves that
application in the foreground; `inventory-arena start`, `restart`, `logs`, and
`stop` manage the project-scoped detached process. `inventory-arena status`
checks the running API's health and readiness.

The API service serves the Dashboard, REST views, health and readiness checks,
server-sent events, permission decisions, and the Streamable HTTP MCP endpoint
at `/mcp`. MCP receives constructed services and never opens registries or
worker backends directly.

The experiment service owns experiment state and artifact paths. The subagent
service owns worker launch, reconciliation, permissions, results, and job
state. Each service is the only runtime owner of its private registry.

The event bus carries lifecycle notifications without becoming durable state.
The judge inbox consumes completed experiment-job events, persists work FIFO by
experiment, and invokes the judge. The judge discovers and calls lifecycle tools
through Arena's restricted `/mcp-judge/` endpoint. Manager and judge tools share
the same owning services; the judge endpoint permits one successful lifecycle
action per active review. Durable blocks wait for explicit manager recovery
through Arena.

### Manager and Worker Boundary

Project initialization installs an Arena MCP configuration plus repository
instructions and skills. The external manager plans with the user, dispatches
one initial worker through Arena, and returns control. The judge and services
advance subsequent work. The manager contract lives in
`.agents/skills/inventory-agent-manager/`, not in this package's runtime.

Developer workers are ACP-compatible subprocesses such as Codex or Claude
Code. Evaluation jobs use a built-in process backend that launches the configured
runner from a persisted, typed request. It uses `asyncio.create_subprocess_exec`
with explicit arguments; the project adapter owns its evaluator CLI and shared
settings. Arena hashes the entire root `evaluation/` directory and the fixed
`<experiment.run_dir_path>/policy-bundle` folder, excluding prior `eval/`
outputs and caches, then validates a generic result receipt. Inventory Lab is the
default project adapter.
The default runner is `bash evaluation/run.sh`. Shared settings are constants
in that script, passed to its adapter as CLI flags. Evaluation dispatch selects
`subagent="evaluator"` and supplies only the experiment ID. The runner receives
one absolute run-directory argument and internal attempt ID, input digest, and
output-directory environment values. It infers the fixed policy folder; no
external request JSON file is passed. There are no per-experiment input paths,
scenario, protocol, or runtime settings and no separate evaluator config file.
Evaluation does not invoke a model,
agent, or ACP session. The subagent service owns execution, logs, cancellation,
and recovery for both kinds of jobs.
The runner starts locally on the Arena host and may implement SSH, file
transfers, or Slurm execution. It owns remote cleanup and result collection;
developer ACP execution settings do not apply to it.
Pending ACP permissions appear in the Dashboard and through MCP; jobs report
`WAITING` until the request is resolved.

### Judge Boundary

The judge is the only embedded agent. It uses DeepAgents for one lifecycle tool
call at a time, has no checkpointer or subagents, and does not share manager
history. Its filesystem backend supplies repository access, while tool-boundary
middleware limits the model to read-only filesystem tools (`read_file`, `ls`,
`glob`, and `grep`), metric definitions, and lifecycle tools discovered from
the restricted Arena MCP catalog. The judge inbox owns the per-review action
allowance, enforced by MCP middleware for both developer and evaluator dispatch.
Failed actions remain retryable; a second successful action is rejected. The
MCP client and judge graph are created when the application starts so their
sessions remain on Arena's serving event loop.

### Persistence

Global configuration, secrets, and logs live under `$AGENT_ROOT`, which
defaults to `~/.inventory-agent`. Repository-specific state lives under:

```text
<repo-root>/.arena/
├── experiments/
├── judge_inbox/
└── subagents/
```

Artifact references are project-relative, so moving a checkout preserves its
local state and artifact relationships. Machine-local PID metadata remains in
`$AGENT_ROOT/projects/<repo-key>/arena.pid`, keyed by the checkout path. Do not edit
registry files directly; use Arena services, MCP tools, or supported CLI
commands.

### Experiment Progression

The manager creates a `DRAFT`, develops a falsifiable plan with the user, and
dispatches one initial developer after approval with `dispatch_experiment` and
`subagent="developer"`, moving to `DEVELOP`. That job must run its own native
development evaluation, including smoke checks and, where applicable, a matched
baseline comparison at an appropriate budget, on seeds separate from the official protocol. It
labels bounded checks and hands off the final candidate at
`<experiment.run_dir_path>/policy-bundle` and a report. For the Inventory Lab
adapter, a plain `policy.py` with `load_policy(bundle_dir)` is sufficient; legacy
manifests remain supported. Other tools define their candidate folder contents.
The handoff and directories along its project-relative path must be real
directories with regular files and real subdirectories, without symlinks even
inside the project. Export or copy the final inference assets into that portable
folder so Git and Git LFS can track their contents. After
the developer completes, the judge calls `dispatch_experiment` with
`subagent="evaluator"`, moving to
`EVALUATE`. Arena persists the typed request and invokes the configured runner
with the experiment's absolute run directory. The runner executes the project's
evaluation tool and collects its results and generic receipt at
`evaluation.result_path` without editing the developer's report. Each Lab attempt
retains `evaluation.json`, `native/`, `settings.json`, and an `evaluator/`
snapshot under `policy-bundle/eval/<request-id>/`. The Lab receipt's
`metadata.settings` records effective settings and the protocol hash; the
snapshot retains all launcher constants and protocol bytes. Repeated attempts
preserve previous results. Receipts from historical linked handoffs remain
accessible at their persisted canonical paths; new handoffs must be real folders.

Each completed job enters the judge inbox. The judge may request development or
evaluation work, finish the experiment successfully once the evaluation receipt
and report are complete, cancel it as failed, or block for human intervention.
Finalization validates submitted metrics against the receipt. The judge reads
the developer's report independently; copying final metrics into it is optional.
Arena owns the request, lifecycle, and generic receipt validation. Project
adapters own tool-specific commands and schemas; Inventory Lab owns policy
loading, simulation, and metric calculation for its adapter. Each lifecycle action
is performed directly through Arena MCP.

Services publish lifecycle events, expose typed models, and reconcile owned
external state before accepting new work. Startup and shutdown remain
centralized in `Application`; callers never depend on service startup order or
bypass service ownership.

## Simulator Architecture

Both execution paths share the same simulator core. Arrows show calls or
dependencies. Training loops and Monte Carlo evaluation are callers of the core;
the Monte Carlo evaluation implementation belongs to `inventory-lab/inventory_lab/evaluation/`.

```mermaid
---
config:
  theme: neo
  look: neo
  layout: elk
---
flowchart LR
    Evaluation["Monte Carlo Evaluation"]
    Training["Training Loop<br>TorchRL or Custom"]
    Policy(("Policy"))

    ScenarioBundle[("Scenario Bundle<br>Graph · Demand · Lead Times<br>Costs · Suppliers · Initial State")]
    Runtime["Runtime Configuration<br>Device · Batch Size · Horizon · Seeds"]
    Artifacts[("Evaluation Artifacts<br>Metrics · Reports · Trajectories")]

    subgraph InventoryLab["Inventory Lab"]
        ScenarioLoader["Scenario Loader<br>Validation and Identity"]
        GraphCompiler["Graph Compiler"]
        CompiledGraph["Compiled Graph<br>Topology · Eligibility · Constraints"]

        subgraph Execution["Execution Interfaces"]
            Rollout["Batched Rollout Runner"]
            TorchRL["TorchRL Adapter"]
            GymEnv["Gymnasium Vector Environment"]
            Observation["Observation Builder"]
            ActionDecoder["Action Decoder"]
        end

        subgraph Simulator["Simulator Core · PyTorch · CPU / GPU"]
            Transition["Transition Kernel"]
            State[("Batched Simulation State<br>Inventory · Pipeline · Episode Totals")]
            Rationing["Constraint Enforcement<br>Inventory · Lane Bounds · Capacity"]
            Demand["Demand Sampler"]
            LeadTime["Lead-Time Module"]
            Costs["Cost Module<br>Reward = Negative Total Cost"]
            Randomness["Seeded Random Streams"]
            KPIs["Episode KPI Computation"]
        end
    end

    ScenarioLoader -->|read and validate| ScenarioBundle
    ScenarioLoader --> GraphCompiler
    GraphCompiler --> CompiledGraph

    Evaluation --> ScenarioLoader & Rollout
    Evaluation -->|write| Artifacts
    Training --> TorchRL
    TorchRL --> GymEnv

    Rollout & GymEnv --> Runtime
    Rollout & GymEnv --> Transition
    Rollout & GymEnv --> State
    Rollout & GymEnv --> KPIs

    Rollout -->|request shipments| Policy
    Training -->|optimize| Policy
    GymEnv --> Observation & ActionDecoder
    Observation --> State & CompiledGraph
    ActionDecoder --> CompiledGraph

    Transition -->|update| State
    Transition --> CompiledGraph
    Transition --> Rationing & Demand & LeadTime & Costs
    Demand & LeadTime --> Randomness
    KPIs --> State & CompiledGraph
```

Policies supply shipment requests; the transition kernel owns feasibility,
inventory evolution, costs, and rewards. Scenario configuration stays separate
from runtime and evaluation settings. The core modules map to `inventory_lab/sim/`,
the environment adapters to `inventory_lab/envs/`, and scenario loading and graph
compilation to `inventory_lab/config/` and `inventory_lab/graph/`.

### Code Organization

| Package area | Responsibility |
| --- | --- |
| `inventory-lab/inventory_lab/sim/` | State, demand, lead times, feasibility, transitions, costs, rewards, and KPIs |
| `inventory-lab/inventory_lab/graph/` and `inventory-lab/inventory_lab/config/` | Compiled topology and validated scenario/caller inputs |
| `inventory-lab/inventory_lab/envs/` | Thin Gymnasium and TorchRL adapters |
| `inventory-lab/inventory_lab/evaluation/` | Monte Carlo execution, provenance, and result persistence |
| `inventory-lab/inventory_lab/training/` | Reusable policy networks, transforms, and adapters |
