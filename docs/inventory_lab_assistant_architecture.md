# Inventory Lab Assistant Architecture

Inventory Lab Assistant is the agent system formerly referred to as
`inventory-lab-agent` or the inventory-lab manager. It coordinates experiment
planning, research, development, evaluation, reporting, and self-improvement
through a DeepAgents-based assistant loop backed by services and registries.

```mermaid
---
config:
  theme: neo
  look: neo
  layout: elk
---
flowchart LR
    User@{ shape: manual-input, label: "CLI" }
    subgraph thirdparty["Third Party Interfaces"]
        VSCode@{ shape: manual-input, label: "ACP Cients<i><br>VScode<br>Zed<br>etc...</i>" }
        LangGraphServe@{ shape: manual-input, label: "LangGraph<br>Agent Server" }
    end

    subgraph Frontends["Frontends"]
        Exec["One Shot<br>Prompts"]
        TUI["TUI"]
        ACP["ACP<br>Server"]
        LangGraph["LangGraph<br>Agent Graph"]
    end

    Bus@{ shape: das, label: "Event Bus" }

    subgraph Agent["Deep Agent Assistant"]
        direction LR
        Skills([Skills]) ~~~ Memory([Memory])
        Nemotron((Nemotron))
        Checkpointer([Checkpointer]) ~~~ Tools([Tools])
        Skills & Checkpointer ~~~ Nemotron ~~~ Memory & Tools
    end

    subgraph saService["Sub Agent Service"]
        SubAgentService["Sub Agent<br>Service"]
        SubAgentRunner["Sub Agent<br>Runner"]
        SubAgent[("Sub Agent<br>Registry")]
    end

    subgraph expService["Experiment Service"]
        ExperimentService["Experiment<br>Service"]
        ExperimentRegistry[("Experiment<br>Registry")]
    end

    subgraph apiService["API Service"]
        Dashboard@{ shape: manual-input, label: "Dashboard" }
        Web["APIService"]
    end

    subgraph core["Core Application"]
        Agent
        apiService
        saService
        expService
        Bus
    end

    subgraph s1["Inventory Lab Assistant"]
        User
        FEJunction@{ shape: junction }
        Dashboard
        Frontends
        core
    end

    subgraph subagents["External Sub-Agents"]
        Researchers@{ shape: procs, label: "Deep Researchers<br>- AIQ" }
        Developers@{ shape: procs, label: "Coding Agents<br>- codex<br>- claude<br>- dcode<br>- cursor<br>- opencode<br>- ..." }
    end

    %% user interfaces to agent
    User --> Exec
    User --> TUI
    VSCode --> User --> ACP
    Dashboard --> Web --> ExperimentService
    Exec --> Agent
    TUI --> ACP --> Agent
    LangGraphServe --> LangGraph --> Agent

    Tools --> ExperimentService & SubAgentService
    SubAgentService --> SubAgentRunner
    SubAgentService --> SubAgent
    SubAgentRunner -.-> Researchers & Developers
    ExperimentService --> ExperimentRegistry & SubAgentService

    FEJunction -.-> Frontends
    FEJunction -.Subscribers.- Bus
    Bus <-.Pub/Sub.-> saService & apiService & expService

    classDef junction fill:#000
    class FEJunction junction
```

Status reflects repository implementation as of July 13, 2026.

## Components

The user interacts with Inventory Lab Assistant through the CLI, Dashboard, or
third-party interfaces. ACP clients such as VS Code and Zed connect through the
ACP frontend. The TUI frontend is a shell chat interface that also talks to the
assistant through ACP. The LangGraph frontend exposes the same manager graph to
LangGraph Agent Server.

The API service is a core `AssistantService`, not a frontend. It owns the
FastAPI application and Uvicorn lifecycle. It serves the static Dashboard at
the server root, queries experiment state through the experiment service, and
streams application events from the event bus over SSE. Its health endpoint
reports process availability; readiness becomes successful after its dependent
services start and Uvicorn accepts requests.

The assistant agent loop is the manager logic of the system. It is implemented
with DeepAgents and includes the memory, skills, and tools needed to orchestrate
work and manage the experiment workflow. It interacts directly with the user,
acts on the user's behalf when coordinating subagents, writes experiment plans,
and writes final experiment reports. The manager agent receives relevant event
bus updates so it can resume or react to asynchronous service work.

The assistant is designed to be self-evolving. It can capture validated lessons
from completed experiments, failures, tool usage, and user feedback. It writes
project-scoped workflows under `.agents/skills/` and concise project rules to
the repository-root `AGENTS.md`. Lessons that apply outside the project go under
`~/.inventory-lab-assistant/skills/` or
`~/.inventory-lab-assistant/AGENTS.md`. These writable locations are loaded by
the harness; bundled skills under `agent/src/skills/` are application source and
must not be modified at runtime. This follows the same broad pattern used by
Hermes Agent: persistent skills are treated as durable agent knowledge that can
be created, refined, and reused across future tasks. See the
[Hermes Agent Self-Evolution](https://github.com/NousResearch/hermes-agent-self-evolution)
project and the
[Hermes skills documentation](https://hermes-agent.nousresearch.com/docs/user-guide/features/skills)
for the reference pattern.

The sub-agent service provides the persistent database and process-management
boundary for subagent jobs. It tracks subagents and their jobs durably through
their full lifecycle, from spawn to termination, and manages the processes or
remote jobs that perform the work. It supports two subagent APIs: the AIQ API
and ACP stdio. In the default configuration, the assistant can use a
`researcher`, typically backed by AIQ deep research, and a `developer`,
typically backed by an ACP-compatible coding agent such as Codex, Claude,
dcode, Cursor, or OpenCode.

The sub-agent runner owns execution after dispatch. It submits prompts, monitors
backend state, enforces concurrency limits, caches configured responses, and
reports typed lifecycle updates to the sub-agent service.

The sub-agent service alone uses the sub-agent registry. It applies lifecycle
updates from the runner and reconciler, persists them before publishing job
events, and exposes job state through its service API. The registry stores job
identifiers, status, launch metadata, task context, returned results or cached
response paths, and lifecycle timestamps.

The experiment service provides the persistent database of experiment work and
codifies the basic experiment workflow rules. It maintains all active and
historical experiments and owns their lifecycle transitions, status, parentage,
plan paths, source directories, run directories, and final report paths. It is
backed by the experiment registry and exposes experiment state through its
service API. Experiment-owned dispatch delegates execution to the sub-agent
service and records experiment and role metadata on the authoritative job
record. The joined activity query derives experiment job history from those
sub-agent records.

## Agent Code Architecture

The agent application code is organized around four high-level layers:

- **Agent loop**: the central DeepAgents manager loop. This is where the
  manager reasons about user requests, plans work, calls tools, delegates to
  services, evaluates evidence, and writes user-facing responses.
- **Frontends**: app-provided interfaces that bridge users or clients to the
  agent loop. Current frontends include ACP, TUI, one-shot execution, and
  LangGraph Agent Server support. ACP is the protocol bridge used by VS Code,
  Zed, other ACP clients, and the TUI process. LangGraph exposes the manager graph through
  `langgraph.json`.
- **Services**: application logic for durable workflows and long-lived runtime
  capabilities. These include subagent jobs, experiments, and the API server.
- **Event bus**: an application-level event stream used for lifecycle and
  status events such as startup, shutdown, async job status, and subagent job
  completion.

Most application logic should live either in the agent loop itself or in the
service/registry architecture. The agent loop decides what should happen. A
service owns how that operation is performed, persisted, and reported.

Manager middleware appends a fresh local, timezone-aware date and time before
each model invocation. The timestamp is runtime context only and is not stored
in configuration, agent state, or checkpoints.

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
metadata from the subagent job launch. The API service forwards all event topics
to connected SSE clients without treating events as persisted state.

The API service exposes:

- `/`: static experiment Dashboard.
- `/metric-evolution`: configured primary metric by lineage generation; `/cost-evolution` is a legacy alias.
- `/api/experiment-statuses`: lifecycle presentation metadata.
- `/api/experiment-metrics`: configured typed metric definitions in display order.
- `/api/experiments`: current experiment records with flat `metrics` mappings from `ExperimentService`.
- `/api/experiments/{experiment_id}`: one experiment with resolved subagent job activity.
- `/health`: API process health.
- `/ready`: dependency and HTTP-server readiness.
- `/events`: server-sent stream of all application bus events.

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

Inventory Lab 0.2.0 exposes immutable `baseline`, `retail_18n_100sku_v1`, and `retail_10n_2000sku_v1` scenario bundles and
separate runtime, policy, training, evaluation, and tracking models. The
assistant depends on those public models and composes managed intent in its own
strict RunSpec. Inventory Lab never imports the assistant or accepts a RunSpec.
The removed composite experiment configuration has no alias or migration tool.

The sub-agent registry stores execution-oriented state for subagent work,
including job identifiers, status, topic or task metadata, backend type, process
or API handles, and results.

The experiment registry stores experiment-oriented state, including experiment
identity, status, parentage, plan path, research jobs, developer job, source
directory, run directory, final report path, and a flat numeric `metrics` mapping.
The service owns catalog validation and result finalization; manager middleware
and API consume its definitions. The catalog is fixed for the service lifetime
and is not persisted per experiment. The previous `kpis`/`ExperimentKPIs` schema
is removed without a compatibility loader; existing stores require separate
manual handling.

The assistant agent may read and write experiment state through the experiment
service. It should not bypass the service boundary when registering
experiments, changing lifecycle status, or recording job outputs.

## Naming

Use **Inventory Lab Assistant** for the overall system and user-facing product.
Use **manager agent** for the central agent loop that coordinates experiment
work. Use **developer subagent** or **coding agent developer** for external
ACP-compatible coding agents.

## Remaining domain boundaries

Configurable result metrics do not make the whole assistant domain-neutral.
Bundled policy-development and analytics skills, the Inventory Lab manager
prompt, experiment artifact paths, product branding, and runtime identity remain
Inventory Lab specific. Generalizing those boundaries requires separate work;
metric configuration does not change simulator KPI semantics, managed RunSpecs,
or evaluation outputs.
