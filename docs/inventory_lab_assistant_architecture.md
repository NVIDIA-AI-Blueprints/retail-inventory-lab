# Inventory Lab Assistant Architecture

Inventory Lab Assistant is the agent system formerly referred to as
`inventory-lab-agent` or the inventory-lab manager. It coordinates experiment
planning, research, development, evaluation, reporting, and self-improvement
through a DeepAgents-based assistant loop backed by services and registries.

```mermaid
---
config:
  layout: dagre
---
flowchart LR
    subgraph thirdparty["Third Party Interfaces"]
        LangGraphServe@{ shape: manual-input, label: "LangGraph<br>Agent Server" }
        ACPx@{ shape: manual-input, label: "ACPx" }
        Terminal@{ shape: manual-input, label: "Terminal" }
        Cron@{ shape: manual-input, label: "cron" }
        VSCode@{ shape: manual-input, label: "VSCode" }
    end

    subgraph Frontends["Frontends"]
        Exec
        TUI["TUI"]
        ACP["ACP"]
        LangGraph
        Dashboard@{ shape: manual-input, label: "Dashboard" }
        Web["Web"]
    end

    AgentJunction@{ shape: f-circ }
    Bus@{ shape: das, label: "Event Bus" }

    subgraph Agent["Assistant"]
        direction LR
        Skills([Skills]) ~~~ Memory([Memory])
        Checkpointer([Checkpointer]) ~~~ Tools([Tools])
    end

    ToolJunction@{ shape: f-circ }

    subgraph saService["Sub Agent Service"]
        SubAgentService["Sub Agent<br>Service"]
        SubAgentRunner["Sub Agent<br>Runner"]
        SubAgent[("Sub Agent<br>Registry")]
    end

    subgraph expService["Experiment Service"]
        ExperimentService["Experiment<br>Service"]
        ExperimentRegistry[("Experiment<br>Registry")]
    end

    subgraph core["Core Application"]
        AgentJunction
        Agent
        ToolJunction
        saService
        expService
        Bus
    end

    subgraph s1["Inventory Lab Assistant"]
        FEJunction@{ shape: junction }
        Dashboard
        Frontends
        core
    end

    subgraph subagents["External Sub-Agents"]
        Researchers@{ shape: procs, label: "Deep Researchers<br>- AIQ" }
        Developers@{ shape: procs, label: "Coding Agents<br>- codex<br>- claude<br>- dcode<br>- cursor<br>- opencode<br>- ..." }
    end

    AgentJunction --> Agent
    Dashboard --> Web --> ExperimentService
    Exec --- AgentJunction
    Terminal --> TUI --> ACP
    Cron --> Exec
    VSCode --> ACP
    ACPx --> ACP
    ACP --- AgentJunction
    LangGraphServe --> LangGraph
    Agent -- Tool Calls --- ToolJunction --> SubAgentService & ExperimentService
    SubAgentService --> SubAgentRunner
    SubAgentService --> SubAgent
    SubAgentRunner -.-> Researchers & Developers
    ExperimentService --> ExperimentRegistry

    FEJunction -.-> ACP & LangGraph
    FEJunction -. Subscribers .- Bus
    Bus <-.-> saService & expService

    LangGraph --- AgentJunction

    classDef junction fill:#000
    classDef done fill:#d1fae5,stroke:#047857,color:#064e3b,stroke-width:2px
    classDef inProgress fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px
    classDef notStarted fill:#e5e7eb,stroke:#6b7280,color:#374151,stroke-width:2px

    class Terminal,VSCode,ACPx,LangGraphServe,Exec,ACP,TUI,LangGraph done
    class ToolJunction,AgentJunction,FEJunction junction
    class Memory,Skills,Checkpointer,Tools done
    class SubAgentService,SubAgent,SubAgentRunner,Bus,Researchers,Developers,Cron done
    class ExperimentService,ExperimentRegistry inProgress
    class Web notStarted
```

Status reflects repository implementation as of July 13, 2026. The experiment
service and experiment registry are in progress. Web has no implementation in
the repository yet.

## Components

The user interacts with Inventory Lab Assistant through first-party frontends or
third-party interfaces. VS Code and ACPx connect through the ACP frontend. The
ACP frontend is responsible for connecting the LangGraph assistant agent to ACP
clients. The TUI frontend is a shell chat interface for direct terminal use and
currently talks to the assistant through ACP. External schedulers such as cron
invoke the one-shot Exec frontend. The LangGraph frontend exposes the same
manager graph to LangGraph Agent Server. The Web frontend provides a simple API
and a dashboard for experiment state, job status, and reports.

The assistant agent loop is the manager logic of the system. It is implemented
with DeepAgents and includes the memory, skills, and tools needed to orchestrate
work and manage the experiment workflow. It interacts directly with the user,
acts on the user's behalf when coordinating subagents, writes experiment plans,
and writes final experiment reports. The manager agent receives relevant event
bus updates so it can resume or react to asynchronous service work.

The assistant is designed to be self-evolving. It can capture reusable lessons
from completed experiments, failures, tool usage, and user feedback as skills
under `agent/src/skills/`. This follows the same broad pattern used by Hermes
Agent: persistent skills are treated as durable agent knowledge that can be
created, refined, and reused across future tasks. See the
[Hermes Agent Self-Evolution](https://github.com/NousResearch/hermes-agent-self-evolution)
project and the
[Hermes skills documentation](https://hermes-agent.nousresearch.com/docs/user-guide/features/skills)
for the reference pattern.

The sub-agent service manages external workers through their full lifecycle,
from spawn to termination. It dispatches work to other agents and supports two
subagent APIs: the AIQ API and ACP stdio. In the default configuration, the
assistant can use a `researcher`, typically backed by AIQ deep research, and a
`developer`, typically backed by an ACP-compatible coding agent such as Codex,
Claude, dcode, Cursor, or OpenCode.

The sub-agent runner owns execution after dispatch. It submits prompts, monitors
backend state, enforces concurrency limits, caches configured responses, and
reports typed lifecycle updates to the sub-agent service.

The sub-agent service alone uses the sub-agent registry. It applies lifecycle
updates from the runner and reconciler, persists them before publishing job
events, and exposes job state through its service API. The registry stores job
identifiers, status, backend type, launch metadata, task context, and returned
results or cached response paths.

The experiment service maintains all active and historical experiments. It owns
experiment status, parentage, plan paths, research and developer job links,
source directories, run directories, and final report paths. The experiment
service is backed by the experiment registry, coordinates with the sub-agent
service when work needs to be dispatched, and exposes experiment state to the
Web frontend.

## Agent Code Architecture

The agent application code is organized around four high-level layers:

- **Agent loop**: the central DeepAgents manager loop. This is where the
  manager reasons about user requests, plans work, calls tools, delegates to
  services, evaluates evidence, and writes user-facing responses.
- **Frontends**: app-provided interfaces that bridge users or clients to the
  agent loop. Current frontends include ACP, TUI, one-shot execution, and
  LangGraph Agent Server support. ACP is the protocol bridge used by VS Code,
  ACPx, and the TUI process. LangGraph exposes the manager graph through
  `langgraph.json`.
- **Services**: application logic available to the agent for managing durable
  workflows such as subagent jobs and experiments.
- **Event bus**: an application-level event stream used for lifecycle and
  status events such as startup, shutdown, async job status, and subagent job
  completion.

Most application logic should live either in the agent loop itself or in the
service/registry architecture. The agent loop decides what should happen. A
service owns how that operation is performed, persisted, and reported.

Services are backed by registries for persistence. A registry is a service's
private persistence boundary, currently backed by diskcache. Only the owning
service class talks directly to its registry. Internal runners and reconcilers,
frontends, middleware, the agent loop, other services, and backends must route
through service methods or callbacks rather than reading or writing registry
state directly.
Do not expose registry objects from services as public properties. If another
component needs persisted state, add a narrow service method that returns the
specific model or operation that component needs.

The event bus is used for decoupled application-level notifications. Services
publish events such as `subagents.job-start` and `subagents.job-end`. Frontends
or other services can listen for those events and decide how to react. The ACP
frontend listens for subagent job events and sends model-thinking session
updates to the user. The LangGraph frontend listens for completed subagent jobs
and resumes the manager graph thread that launched the job, using event routing
metadata from the subagent job launch.

Services that own durable or external work must provide explicit startup and
shutdown hooks. Startup must reconcile the service's own persisted state before
the service accepts new work. The subagent service passes immutable
nonterminal-job snapshots to each configured backend when it starts. Backends
own durability and recovery policy: ACP classifies lost local turns for safe
redispatch, explicit continuation, or cancellation, while AIQ restores durable
remote handles and returns monitoring or terminal-result outcomes. The
reconciler routes typed outcomes through service-owned lifecycle callbacks, and
the runner monitors or redispatches work under its capacity limit. A persisted
submission-started flag distinguishes
provably unsubmitted prompts from ambiguous submission, which is never blindly
redispatched. Startup
code cannot assume other services or frontends are already running; any
cross-service reaction should happen through events emitted later in normal
operation or through explicit orchestration in `Application`. Shutdown must
close external connections, cancel local tasks, and leave persisted state in a
recoverable form.

Every service must provide a `from_config` constructor that builds the service
from its validated configuration elements. `Application` should use these
constructors during bootstrap so service wiring stays centralized and config
shape changes do not leak into frontends, middleware, or the agent loop.

Service modules commonly use the following internal structure:

- `service`: implementation of the service's application logic.
- `registry`: the private persistent data store for the service. Only the
  service's internal implementation components call the registry at runtime.
- `runner`: execution, monitoring, capacity, response caching, and typed
  lifecycle updates for subagent jobs.
- `models`: standard service data structures, backed by Pydantic when
  validation and serialization matter.
- `middleware`: the adapter that exposes the service to the agent loop as
  tools, context, or prompt additions.
- `backends`: integrations used by the service to perform work. Not every
  service needs backends, but the subagent service uses them to talk to AIQ and
  ACP-compatible agents.

The subagent service is responsible for delegating work and managing subagent
job status. It is the only component that should talk directly to configured
subagents. Other code routes subagent work through the subagent service. This
keeps coding delegation to ACP-compatible agents such as Codex, Claude Code,
dcode, Cursor, or OpenCode behind one durable service boundary, and keeps
research delegation to AIQ servers behind the same service API.

## Data Boundaries

The sub-agent registry stores execution-oriented state for subagent work,
including job identifiers, status, topic or task metadata, backend type, process
or API handles, and results.

The experiment registry stores experiment-oriented state, including experiment
identity, status, parentage, plan path, research jobs, developer job, source
directory, run directory, and final report path.

The assistant agent may read and write experiment state through the experiment
service. It should not bypass the service boundary when registering
experiments, changing lifecycle status, or recording job outputs.

## Naming

Use **Inventory Lab Assistant** for the overall system and user-facing product.
Use **manager agent** for the central agent loop that coordinates experiment
work. Use **developer subagent** or **coding agent developer** for external
ACP-compatible coding agents.
