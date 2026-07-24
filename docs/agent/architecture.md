# Inventory Agent Architecture

Inventory Agent coordinates experiment planning, research, development,
evaluation, reporting, and self-improvement through a DeepAgents-based manager
loop backed by services and registries.

```mermaid
---
config:
  theme: neo
  look: neo
  layout: elk
---
flowchart LR
    subgraph ThirdPartyInterfaces["Third Party Interfaces"]
        ACPClients@{ shape: manual-input, label: "ACP Clients<i><br>VS Code<br>Zed<br>etc...</i>" }
        LangGraphServer@{ shape: manual-input, label: "LangGraph<br>Agent Server" }
    end

    subgraph InventoryAgent["Inventory Agent"]
        CLI@{ shape: manual-input, label: "CLI" }

        subgraph Frontends["Frontends"]
            OneShotPrompts["One Shot<br>Prompts"]
            TUI["TUI"]
            ACPServer["ACP<br>Server"]
            LangGraphAgentGraph["LangGraph<br>Agent Graph"]
        end

        feJunction@{ shape: junction }

        subgraph CoreApplication["Core Application"]
            subgraph agents["Agents"]
                ManagerAgent(("Manager Agent"))
                JudgeAgent(("Judge Agent"))
            end

            EventBus@{ shape: das, label: "Event Bus" }

            subgraph JudgeInboxBoundary["Judge Inbox Service"]
                JudgeInboxCoordinator["Judge Inbox<br>Coordinator"]
                JudgeInboxRegistry[("Judge Inbox<br>Registry")]
            end

            subgraph SubAgentBoundary["Sub Agent Service"]
                SubAgentService["Sub Agent<br>Service"]
                SubAgentRunner["Sub Agent<br>Runner"]
                SubAgentRegistry[("Sub Agent<br>Registry")]
            end

            subgraph ExperimentBoundary["Experiment Service"]
                ExperimentService["Experiment<br>Service"]
                ExperimentRegistry[("Experiment<br>Registry")]
            end

            subgraph APIBoundary["API Service"]
                Dashboard@{ shape: manual-input, label: "Dashboard" }
                APIService["APIService"]
            end
        end
    end

    subgraph ExternalSubAgents["External Sub-Agents"]
        DeepResearchers@{ shape: procs, label: "Deep Researchers" }
        CodingAgents@{ shape: procs, label: "Coding Agents<br>- codex<br>- claude<br>- dcode<br>- cursor<br>- opencode<br>- ..." }
    end

    %% Frontend entrypoints
    CLI --> OneShotPrompts & TUI
    ACPClients --> CLI --> ACPServer
    LangGraphServer --> LangGraphAgentGraph
    Dashboard --> APIService

    %% Serialized manager turns
    OneShotPrompts --> feJunction --> ManagerAgent
    TUI --> ACPServer --> feJunction
    LangGraphAgentGraph --> feJunction

    %% Agent tools use owning services directly
    ManagerAgent --> ExperimentService & SubAgentService
    ManagerAgent -- inspect / resume blocked work --> JudgeInboxCoordinator
    JudgeAgent -- read only --> ExperimentService & SubAgentService

    %% Dashboard read aggregation
    APIService -- read experiment state --> ExperimentService
    APIService -- read job state --> SubAgentService
    APIService -- read judging / blocked state --> JudgeInboxCoordinator

    %% Durable ownership
    SubAgentService --> SubAgentRunner & SubAgentRegistry
    SubAgentRunner --> DeepResearchers & CodingAgents
    ExperimentService --> ExperimentRegistry & SubAgentService

    JudgeInboxCoordinator --> JudgeInboxRegistry
    JudgeInboxCoordinator --> JudgeAgent
    JudgeInboxCoordinator -- apply decisions --> ExperimentService

    %% Event flow
    APIService -. subscribe events .-> EventBus
    JudgeInboxCoordinator -. subscribe JobEnd .-> EventBus
    SubAgentService -- publish Job Events --> EventBus
    ExperimentService -- publish state changes --> EventBus
    JudgeInboxCoordinator -- publish blocked / resumed --> EventBus

    click DeepResearchers href "https://build.nvidia.com/nvidia/aiq" "NVIDIA research backend"
```

Status reflects repository implementation as of July 22, 2026.

## Components

The user interacts with Inventory Agent through the CLI, Dashboard, or
third-party interfaces. ACP clients such as VS Code and Zed connect through the
ACP frontend. The TUI frontend is a shell chat interface that also talks to the
assistant through ACP. The LangGraph frontend exposes the same manager graph to
LangGraph Agent Server.

The API service is a core `AssistantService`, not a frontend. It owns the
FastAPI application and Uvicorn lifecycle. It serves the static Dashboard at
the server root, composes Dashboard views from the experiment, subagent, and
judge inbox services, and streams application events from the event bus over
SSE. It also mounts a FastMCP Streamable HTTP application backed by the same
transport-neutral experiment and subagent operations used by the manager's
LangChain tools. FastMCP receives already-constructed owning services and does
not open registries or subagent backends. Its health endpoint reports process
availability; readiness becomes successful after its dependent services start
and Uvicorn accepts requests.

The assistant agent loop is the manager logic of the system. It is implemented
with DeepAgents and includes the memory, skills, and tools needed to help the
user plan experiments, start the single appropriate initial worker, explain
persisted state, and coordinate recovery. After that initial dispatch, the
manager returns control to the user while the judge and experiment pipeline
advance the experiment.

Manager shell commands run through a platform sandbox: bubblewrap on Linux and
WSL2, and Seatbelt through `/usr/bin/sandbox-exec` on macOS. Both backends keep
the repository, running uv environment, and reviewed tool paths unchanged
inside the sandbox. Reads are limited to reviewed runtime, profile, skill, and
configured roots; writes are limited to the repository, isolated sandbox
scratch, and configured read/write mounts. Native Windows and WSL1 are
rejected.

### Experiment Workflow

```mermaid
flowchart LR
    manager --> gate{Research needed?}
    gate -- Yes --> researcher
    gate -- No --> developer

    subgraph workflow_automation[Workflow automation]
        researcher
        developer
        judge
        pipeline[Experiment pipeline]

        researcher --> judge
        developer --> judge
        judge -- Select next action --> pipeline

        pipeline -- More research --> researcher
        pipeline -- More development --> developer
    end

    pipeline -- Complete --> pass & fail
    pipeline -- Intervention needed --> blocked
    blocked -. Manager coordinates recovery .-> judge
```

The manager chooses only the initial worker. Each completed worker job returns
to the judge, which selects the next action. The experiment pipeline applies
that action until the experiment completes or requires user intervention.

Experiment and subagent middleware expose read tools directly from their
owning services. The manager also receives mutation tools; the judge receives
only the read-only middleware variants. Judge inbox middleware gives the
manager narrow tools to inspect blocked judge work and resume it after the
reported cause is fixed. Dashboard-specific
`ExperimentSummary` and `ExperimentActivity` views belong to the API service
and are not an application-wide service boundary.

The isolated judge agent evaluates experiment-linked subagent completions. The
judge inbox durably queues `JobEnd` events FIFO per experiment, limits global
judge concurrency, and stores structured decisions before applying their
remaining actions through the experiment and subagent services. Each event uses
its own judge thread and separate checkpoint database. Judge work never enters
manager history or sends unsolicited ACP messages. The judge can return a
`block` action when infrastructure or another external condition requires human
attention. Typed decision rejections return to the judge for correction.
Uncaught judge execution errors, unexpected action-application errors, and
exhausted correction attempts become durable blocks. A block holds the
experiment's FIFO queue until the manager explicitly resumes it. Resume reruns
a failed judge invocation, retries a failed apply action, or returns a
judge-requested block to the judge for a fresh decision.
The coordinator supplies Dashboard `is_judging` and `is_blocked` state; the
experiment record does not persist activity flags that could become stale after
a process restart.

The assistant is designed to be self-evolving. It can capture validated lessons
from completed experiments, failures, tool usage, and user feedback. It writes
project-scoped workflows under `.agents/skills/` and concise project rules to
the repository-root `AGENTS.md`. Lessons that apply outside the project go under
`~/.inventory-agent/skills/` or
`~/.inventory-agent/AGENTS.md`. These writable locations are loaded by
the harness. Manager-facing bundled skills under `agent/src/skills/` are
application source and must not be modified at runtime. Developer skills are
packaged under `agent/src/project_template/.agents/skills/` and copied into each
new project's writable `.agents/skills/` directory. This follows the same broad
pattern used by Hermes Agent: persistent skills are treated as durable agent
knowledge that can be created, refined, and reused across future tasks. See the
[Hermes Agent Self-Evolution](https://github.com/NousResearch/hermes-agent-self-evolution)
project and the
[Hermes skills documentation](https://hermes-agent.nousresearch.com/docs/user-guide/features/skills)
for the reference pattern.

The sub-agent service provides the persistent database and process-management
boundary for subagent jobs. It tracks subagents and their jobs durably through
their full lifecycle, from spawn to termination, and manages the processes or
remote jobs that perform the work. It supports two subagent APIs: the
[AIQ](https://build.nvidia.com/nvidia/aiq) API
and ACP stdio. In the default configuration, the assistant can use a
`researcher`, typically backed by [AIQ](https://build.nvidia.com/nvidia/aiq)
deep research, and a `developer`,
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
historical experiments and owns their workflow status changes, parentage,
plan paths, source directories, run directories, and final report paths. It is
backed by the experiment registry and exposes experiment state through its
service API. Experiment-owned dispatch delegates execution to the sub-agent
service and records experiment and role metadata on the authoritative job
record. Consumers compose joined activity from those service APIs when needed.

## Agent Code Architecture

The agent application code is organized around four high-level layers:

- **Agent loops**: the interactive DeepAgents manager and isolated judge. The
  manager reasons about user requests, plans work, calls tools, delegates to
  services, evaluates evidence, and writes user-facing responses. The judge
  reads persisted evidence and returns structured experiment decisions.
- **Frontends**: app-provided interfaces that bridge users or clients to the
  agent loop. Current frontends include ACP, TUI, one-shot execution, and
  LangGraph Agent Server support. ACP is the protocol bridge used by VS Code,
  Zed, other ACP clients, and the TUI process. LangGraph exposes the manager graph through
  `langgraph.json`.
- **Services**: application logic for durable workflows and long-lived runtime
  capabilities. These include subagent jobs, experiments, the judge inbox,
  and the API server.
- **Event bus**: an application-level event stream used for lifecycle and
  status events such as startup, shutdown, async job status, and subagent job
  completion.

Most application logic should live either in an agent loop or in the
service/registry architecture. An agent decides what should happen. A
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
publish events such as `subagents.job-start` and `subagents.job-end`. The
judge inbox service consumes experiment-linked terminal job events and owns
judge execution and action application. It publishes blocked and resumed events
so the Dashboard can refresh its service-composed state. Frontends do not inject
synthetic prompts or subscribe to judge output. The API service continues
forwarding all event topics to connected SSE clients without treating events as
persisted state.

The API service exposes:

- `/`: static experiment Dashboard.
- `/api/experiments`: experiment records composed from the experiment, subagent,
  and judge inbox services, including running, judging, and blocked activity.
- `/api/experiments/{experiment_id}`: one experiment with resolved subagent job
  activity and any blocked judge items with their recovery reasons.
- `/api/subagent-jobs/{run_id}`: one persisted job with its judge decision and action progress.
- `/health`: API process health.
- `/ready`: dependency and HTTP-server readiness.
- `/events`: server-sent stream of all application bus events.
- `/mcp`: loopback-only FastMCP Streamable HTTP endpoint for the 16
  manager-facing experiment and subagent tools.

Services that own durable or external work must provide explicit startup and
shutdown hooks. Startup must reconcile the service's own persisted state before
the service accepts new work. The subagent service passes immutable
nonterminal-job snapshots to each configured backend when it starts. Backends
own durability and recovery policy: ACP classifies lost local turns for safe
redispatch, explicit continuation, or cancellation, while
[AIQ](https://build.nvidia.com/nvidia/aiq) restores durable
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
  service needs backends, but the subagent service uses them to talk to
  [AIQ](https://build.nvidia.com/nvidia/aiq) and
  ACP-compatible agents.

The subagent service is responsible for delegating work and managing subagent
job status. It is the only component that should talk directly to configured
subagents. Other code routes subagent work through the subagent service. This
keeps coding delegation to ACP-compatible agents such as Codex, Claude Code,
dcode, Cursor, or OpenCode behind one durable service boundary, and keeps
research delegation to [AIQ](https://build.nvidia.com/nvidia/aiq) servers behind
the same service API.

## Data Boundaries

The sub-agent registry stores execution-oriented state for subagent work,
including job identifiers, status, topic or task metadata, backend type, process
or API handles, and results.

The experiment registry stores experiment-oriented state, including experiment
identity, status, parentage, plan path, source directory, run directory, and
final report path. Job relationships remain authoritative in the sub-agent
registry through experiment launch metadata.

The judge inbox registry stores pending completion events, structured decisions,
applied-action progress, and structured block reasons. It provides durable,
idempotent FIFO delivery per experiment; only the judge inbox service reads or
writes it.

The manager and judge read experiment and job state through the owning
experiment and sub-agent services. Manager actions and judge decisions use the
same boundaries. The manager can inspect and resume blocked work through the
judge inbox service, while the judge remains read-only. Neither agent accesses a
registry directly.

## Naming

Use **Inventory Agent** for the overall system and user-facing product.
Use **manager agent** for the central agent loop that coordinates experiment
work. Use **developer subagent** or **coding agent developer** for external
ACP-compatible coding agents.
