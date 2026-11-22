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
        SubAgentService --> ActivityLog[("Run Activity Log")]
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

Arena service packages generally use `errors.py` for exceptions, `events.py`
for notifications, `models.py` for data structures, `service.py` for behavior
and state ownership, `reconciler.py` for recovering external work after a
restart, and `operations.py` for adapting service calls for API or MCP callers.
Each file is optional: a service includes only the pieces it needs and may add
other files, such as prompt builders or backend implementations.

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

### Subagent Execution

The service selects a backend from its dictionary and passes it into the
scheduled runner coroutine. The three runner boxes below are concurrent calls
on one `SubagentJobRunner` instance. Each ACP backend instance has its own
client and server subprocess.

```mermaid
flowchart TB
    Service["service.SubagentService"]
    Registry[("registry.Registry")]
    ActivityLog[("registry.AppendLog")]
    Backends["backend dict"]
    Tasks["task_manager.RunTaskManager"]

    Runner1["runner.SubagentJobRunner<br/>task 1"]
    Runner2["runner.SubagentJobRunner<br/>task 2"]
    Runner3["runner.SubagentJobRunner<br/>task 3"]

    ACP1["acp.backend.ACPSubagentBackend<br/>#1"]
    ACP2["acp.backend.ACPSubagentBackend<br/>#2"]
    Eval["evaluation.backend.EvaluationProcessBackend"]

    Client1["acp.client._ACPBackendClient<br/>#1"]
    Client2["acp.client._ACPBackendClient<br/>#2"]
    Server1["ACP server subprocess #1"]
    Server2["ACP server subprocess #2"]
    EvalProcess["External subprocess<br/>evaluation/run.sh"]

    Service -->|reads and saves jobs| Registry
    Service -->|appends and reads run activity| ActivityLog
    Service -->|owns and selects from| Backends
    Service -->|schedules work with selected backend| Tasks

    Tasks -->|runs coroutine| Runner1
    Tasks -->|runs coroutine| Runner2
    Tasks -->|runs coroutine| Runner3

    Backends -->|contains| ACP1
    Backends -->|contains| ACP2
    Backends -->|contains| Eval

    Runner1 -->|invokes and monitors| ACP1
    Runner2 -->|invokes and monitors| ACP2
    Runner3 -->|invokes and monitors| Eval

    ACP1 -->|owns| Client1
    ACP2 -->|owns| Client2
    Client1 <-->|via ACP connection| Server1
    Client2 <-->|via ACP connection| Server2
    Eval -->|launches and monitors| EvalProcess
```

### Manager and Worker Boundary

Project initialization installs an Arena MCP configuration plus repository
instructions and skills. The external manager plans with the user, dispatches
one initial worker through Arena, and returns control. The judge and services
advance subsequent work. The manager contract lives in
`.agents/skills/inventory-agent-manager/`, not in this package's runtime.

Developer workers are ACP-compatible subprocesses such as Codex or Claude
Code. Evaluation jobs use a built-in process backend to launch the configured
runner with explicit arguments from a persisted, typed request. The default is
`bash evaluation/run.sh` with the experiment's absolute run and source
directories. Project scripts own input validation, hashing, settings, and result
files. Stdout becomes the final job response; stderr is retained in the log.
Inventory Lab is the default adapter, using the `policy-bundle/` convention. See
the [runner contract](../arena/reference.md#evaluation-runner).

The implementation lives in `services/subagents/backends/evaluation/`:
`backend.py` manages execution, while `contract.py` defines the saved invocation
request. Agent prompt builders live in `services/subagents/prompts.py`. Experiment
models validate only the response's `status`, `request_id`, and finite numeric
`metrics`; other JSON fields remain project-owned.

Evaluation uses no model or ACP session. The subagent service owns execution,
logs, cancellation, and recovery for both kinds of jobs. The runner starts
locally and owns any SSH/Slurm execution, remote cleanup, and result collection;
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
    └── activity/
```

Each registry directory holds one JSON file per record. The subagent service
also appends each run's activity (assistant commentary, tool updates, and
permission requests, never raw agent thoughts) to
`subagents/activity/<run-id>.jsonl`. These logs are read on demand rather than
held in memory, so activity survives restarts; a run without a log has no
recorded activity. Project initialization creates the folder, and the service
creates it at startup when it is missing. The folder's own `.gitignore` keeps
these logs out of Git, so the rest of `.arena/` can still be committed with
experiment state.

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
baseline comparison at an appropriate budget, on seeds separate from the
official protocol. It labels bounded checks, publishes a portable final
candidate at `<experiment.run_dir_path>/policy-bundle`, and writes a report.
The default project runner requires real directories and regular files throughout
the handoff's project-relative path and contents. Project adapters define
candidate contents; the [Inventory Lab contract](../lab/evaluation.md#bundle-contract)
uses `policy.py`.

After development completes, the judge dispatches `subagent="evaluator"`,
moving to `EVALUATE`. Arena persists the request and collects a generic receipt
without editing the developer's report. Each Inventory Lab attempt has a
separate directory under `policy-bundle/eval/<request-id>/`, retaining metrics,
input hashes, effective settings, and native results.
Previous attempt artifacts remain available.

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
