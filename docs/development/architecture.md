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
        ExperimentService["Experiment Service<br>Progression"] --> ExperimentRegistry[("Experiment Registry")]
        SubAgentService["Subagent Service"] --> SubAgentRegistry[("Subagent Registry")]
        SubAgentService --> ActivityLog[("Run Activity Log")]
        EventBus@{ shape: das, label: "Event Bus" }
    end

    subgraph ExternalSubAgents["Managed ACP Subagents"]
        Developers(("Developer<br>Agents"))
        Judge(("Judge<br>Agent"))
    end

    User --> ManagerAgent
    User -->|Dashboard| APIService
    ManagerAgent -->|MCP /mcp| APIService

    APIService --> ExperimentService & SubAgentService
    ExperimentService --> SubAgentService

    ExperimentService & SubAgentService -. publish .-> EventBus
    EventBus -. completed jobs .-> ExperimentService
    EventBus -. activity updates .-> APIService

    Developers & Judge <-->|ACP| SubAgentService
    Judge -->|MCP /mcp-judge| APIService
```

The diagram shows service and registry ownership, automatic progression, and
the MCP and ACP connections between agents and Arena.

### Code Organization

| Package area | Responsibility |
| --- | --- |
| `inventory-arena/inventory_arena/services/` | Experiments and their progression, workers including the judge, API, MCP, registries, and events |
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
service, and API service. `inventory-arena run` serves that
application in the foreground; `inventory-arena start`, `restart`, `logs`, and
`stop` manage the project-scoped detached process. `inventory-arena status`
checks the running API's health and readiness.

Startup runs in dependency order: the subagent service reconciles saved jobs
and starts, then the experiment service, then the API service. Only after the
API serves `/mcp` and `/mcp-judge/` does `Application` enable progression and
schedule a scan of experiments whose current run already ended; the scan is
not awaited, so readiness never waits for agent processes. `/ready` reports
ready once progression is enabled. Shutdown disables progression before it
stops the services; the next startup scan handles runs that ended meanwhile.

The API service serves the Dashboard, REST views, health and readiness checks,
server-sent events, permission decisions, steering requests, the Streamable
HTTP manager MCP endpoint at `/mcp`, and the judge endpoint at `/mcp-judge/`.
MCP receives constructed services and never opens registries or worker
backends directly.

The experiment service owns experiment state, artifact paths, conversations,
and automatic progression. The subagent service owns worker launch,
reconciliation, permissions, results, steering deliveries, isolated judge
sessions, and job state. Each service is the only runtime owner of its private
registry.

The event bus carries lifecycle notifications without becoming durable state.
The experiment service consumes job end and cancellation events. It records the
worker's final response, then, for the experiment's current run only, re-reads
the record under that experiment's lock and applies the next step: evaluate
completed development, review a valid evaluation, send failures back to the
developer, or block the stage. Superseded runs, older generations, blocked or
terminal experiments, and repeated events change nothing, so duplicate events
and the startup scan advance an experiment once. Manager and judge tools share
the same owning services.

### Subagent Execution

The service selects a backend from its dictionary and passes it into the
scheduled runner coroutine. The three runner boxes below are concurrent calls
on one `SubagentJobRunner` instance, which limits running jobs of every role to
`subagents.max_concurrent`. The developer and judge use separate ACP backend
instances, each with its own client and adapter subprocess.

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

    ACP1["acp.backend.ACPSubagentBackend<br/>developer"]
    ACP2["acp.backend.ACPSubagentBackend<br/>judge"]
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
one initial worker through Arena, and returns control. The experiment service
advances subsequent work, and the judge decides the outcome of each review. The
manager contract lives in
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

The judge is a managed ACP subagent configured under `subagents.judge`; by
default it runs the Codex adapter in its `read-only` session mode with the
`deny` permission policy. The experiment service starts a review only after a
valid evaluation and builds its assignment in `services/subagents/prompts.py`.
The judge does not share manager history beyond the experiment conversation.

Judge runs are isolated. Before `session/new`, the subagent service creates a
private working directory under `<AGENT_ROOT>/judge-sessions` and a random
per-run credential and saves the job, so the credential already resolves while
the agent connects. The session root has mode `0700` and is meant to lie
outside the project, `/tmp`, and `$TMPDIR`, which agents' sandboxes can usually
write; Arena logs a warning at startup when it does not. The judge assignment
treats instruction files found in the working directory, such as `AGENTS.md`,
as untrusted. It adds Arena's
`/mcp-judge/` endpoint to the session as the HTTP MCP server `arena_judge`,
with the credential in an `X-Arena-Judge-Token` header. The session never
loads project guidance or project MCP configuration, and its assignment names
the evidence by absolute path. The ACP client approves calls to `arena_judge`
tools and declines other permission requests, re-prompting at most twice when
a decline ends the turn. The credential, session, and directory end with the
run, at shutdown, or during the next reconciliation.

At `/mcp-judge/`, an ASGI gate rejects HTTP requests without a live credential,
and FastMCP middleware binds the authenticated run for the tool handlers. The
tools are limited to the bound experiment. `ExperimentService` accepts a
lifecycle action only from the experiment's current, running review, once, and
records `judge_action` in the same registry write as the transition. A judge
never stops its own run; after the run ends, the experiment service
automatically reruns a review that took no action once per generation, then
blocks Judge. `judge_action.outcome` records what the action did: `finished`,
`cancelled`, `blocked`, `sent_back`, or `failed`. A manual action that stops a
running review but cannot start its own run blocks Judge with a review retry.

### Live Steering

`ExperimentService.steer` records the user's message in the experiment
conversation and asks `SubagentService` to deliver it to the specific active
run. The subagent service saves a delivery record on the job, then sends the
pre-standard `_session/steering` request on the run's existing ACP connection
when that connection advertised support at initialization. Deliveries to one
session are ordered by a lock separate from dispatch and stop, outcomes that
arrive after the bounded wait update the record, and accepted messages are
excluded from the next replay of that thread. The conversation message names
the run's role as its `recipient`, which agent history renders as, for
example, `user (to judge):`. Automatic progression after a run waits while one
of its deliveries is `pending`. A `startedNewTurn` outcome means the agent
began a turn that Arena does not own: the subagent service marks the thread
busy and refuses dispatches to it until `stop_thread` cancels it, and the
experiment service blocks the run's stage (Develop or Judge). `stop_and_send`
stops the run as superseded and dispatches the same role instead. Neither
service reads the other's registry.

### Persistence

Global configuration, secrets, and logs live under `$AGENT_ROOT`, which
defaults to `~/.inventory-agent`. Repository-specific state lives under:

```text
<repo-root>/.arena/
├── experiments/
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

After development completes, Arena dispatches `subagent="evaluator"`,
moving to `EVALUATE`. Arena persists the request and collects a generic receipt
without editing the developer's report. Each Inventory Lab attempt has a
separate directory under `policy-bundle/eval/<request-id>/`, retaining metrics,
input hashes, effective settings, and native results.
Previous attempt artifacts remain available.

A valid evaluation records its catalog metrics as provisional, moves the
experiment to `JUDGE`, and starts a review. The judge may finish the experiment,
which promotes the provisional metrics to the official set; send it back to the
developer with feedback; cancel it as failed; or block it for a person. A
manager may also finish after a valid evaluation. Failed evaluations and judge
send-backs return to development within per-generation limits, and a stage that
cannot continue is blocked until a retry or manual action. The judge reads the
developer's report independently; copying final metrics into it is optional.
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
