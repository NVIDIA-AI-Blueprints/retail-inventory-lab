# Architecture

The workspace has two packages. Inventory Lab owns simulation and evaluation;
Inventory Agent provides Arena, the service runtime for external manager agents.
The [project overview](../../README.md) shows the simulator stack and agent
workflow with architecture diagrams.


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
| `agent/src/services/` | Experiments, workers, judge inbox, API, MCP, registries, and events |
| `agent/src/agent/` | Embedded judge, model, prompt, and middleware |
| `agent/src/cli/` | Installation-facing configuration and project/service commands |
| `agent/src/project_template/` | Consumer project guidance, agent skills, and manager configuration |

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
through Arena's MCP server, so manager and judge mutations use the same
transport contract. Durable blocks wait for explicit manager recovery through
Arena.

### Manager and Worker Boundary

Project initialization installs an Arena MCP configuration plus repository
instructions and skills. The external manager plans with the user, dispatches
one initial worker through Arena, and returns control. The judge and services
advance subsequent work. The manager contract lives in
`.agents/skills/inventory-agent-manager/`, not in this package's runtime.

Developer workers are ACP-compatible subprocesses such as Codex or Claude
Code. The subagent service is the only component that communicates directly
with those backends.
Pending ACP permissions appear in the Dashboard and through MCP; jobs report
`WAITING` until the request is resolved.

### Judge Boundary

By default (`judge.type: acp`), each review runs in a fresh ACP session of the
Codex or Claude Code developer harness whose only MCP server is `/mcp-judge/`,
which exposes the lifecycle tools and `list_experiment_metrics` and accepts one
successful lifecycle action per experiment under review; a review without one
blocks its item with `judge_error`. Codex runs outside the repository and Claude
Code uses a strict MCP configuration, so neither loads the manager MCP
configuration. `judge.type: deepagents` selects the embedded judge below.

The judge is the only embedded agent. It uses DeepAgents for one lifecycle tool
call at a time, has no checkpointer or subagents, and does not share manager
history. Its filesystem backend supplies repository access, while tool-boundary
middleware limits the model to read-only filesystem tools (`read_file`, `ls`,
`glob`, and `grep`), metric definitions, and lifecycle tools discovered from
Arena MCP. The MCP client and judge graph are created when the application
starts so their sessions remain on Arena's serving event loop.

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
dispatches one initial developer after approval. Each completed job enters the
judge inbox. The judge may request one next worker, finish the experiment
successfully, cancel it as failed, or block for human intervention. Each action
is performed directly through Arena MCP.

Services publish lifecycle events, expose typed models, and reconcile owned
external state before accepting new work. Startup and shutdown remain
centralized in `Application`; callers never depend on service startup order or
bypass service ownership.

## Simulator Architecture

Both execution paths share the same simulator core. Arrows show calls or
dependencies. Training loops and Monte Carlo evaluation are callers of the core;
the Monte Carlo evaluation implementation belongs to `inventory-lab/src/evaluation/`.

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
from runtime and evaluation settings. The core modules map to `src/sim/`, the
environment adapters to `src/envs/`, and scenario loading and graph compilation
to `src/config/` and `src/graph/` within `inventory-lab/`.

### Code Organization

| Package area | Responsibility |
| --- | --- |
| `inventory-lab/src/sim/` | State, demand, lead times, feasibility, transitions, costs, rewards, and KPIs |
| `inventory-lab/src/graph/` and `src/config/` | Compiled topology and validated scenario/caller inputs |
| `inventory-lab/src/envs/` | Thin Gymnasium and TorchRL adapters |
| `inventory-lab/src/evaluation/` | Monte Carlo execution, provenance, and result persistence |
| `inventory-lab/src/training/` and `src/tracking/` | Reusable policy utilities, transforms, and tracking |
