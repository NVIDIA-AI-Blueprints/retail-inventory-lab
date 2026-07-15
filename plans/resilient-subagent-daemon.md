# Resilient Subagent Service Daemon Plan

## Goal

Separate the DeepAgents/ACP runtime from the experiment and subagent services.
Run the services, registries, runners, and internal event bus in a durable daemon
so subagent work survives agent, ACP, editor, and TUI process restarts.

This is a future architecture option, not part of the current implementation.

## Target Architecture

### Inventory Assistant Process

```mermaid
---
config:
  theme: neo
  look: neo
  layout: elk
---
flowchart LR
    subgraph thirdparty["Third Party Interfaces"]
        VSCode@{ shape: manual-input, label: "ACP Cients<i><br>VScode<br>Zed<br>etc...</i>" }
        LangGraphServe@{ shape: manual-input, label: "LangGraph<br>Agent Server" }
    end

    subgraph assistant["Inventory Assistant"]
        CLI@{ shape: manual-input, label: "CLI" }
        BusMirror@{ shape: das, label: "Event Bus Mirror" }

        subgraph Frontends["Frontends"]
            Exec["One Shot<br>Prompts"]
            TUI["TUI"]
            ACP["ACP<br>Server"]
            LangGraph["LangGraph<br>Agent Graph"]
        end

        subgraph Agent["Deep Agent Assistant"]
            direction LR
            Skills([Skills]) ~~~ Memory([Memory])
            Nemotron((Nemotron))
            Checkpointer([Checkpointer]) ~~~ Tools([Tools])
            Skills & Checkpointer ~~~ Nemotron ~~~ Memory & Tools
        end
    end

    CoreEvents(["Events<br>from Core Application"])
    CoreMCP(["MCP<br>to Core Application"])

    CLI --> Exec
    CLI --> TUI
    VSCode --> CLI --> ACP
    Exec --> Agent
    TUI --> ACP --> Agent
    LangGraphServe --> LangGraph --> Agent
    CoreEvents -.Sub.-> BusMirror -.Sub.-> Frontends
    Tools --> CoreMCP
```

### Core Application Process

```mermaid
---
config:
  theme: neo
  look: neo
  layout: elk
---
flowchart LR
    AssistantMCP(["MCP<br>from Inventory Assistant"])
    AssistantEvents(["Events<br>to Inventory Assistant"])

    subgraph core["Core Application"]
        Bus@{ shape: das, label: "Event Bus" }

        subgraph apiService["API Service"]
            Dashboard@{ shape: manual-input, label: "Dashboard" }
            EventBridge([Events])
            MCPBridge([MCP])
            Web["APIService"]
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
    end

    subgraph subagents["External Sub-Agents"]
        Researchers@{ shape: procs, label: "Deep Researchers<br>- AIQ" }
        Developers@{ shape: procs, label: "Coding Agents<br>- codex<br>- claude<br>- dcode<br>- cursor<br>- opencode<br>- ..." }
    end

    Web --> ExperimentService
    EventBridge --> Web
    AssistantMCP --> MCPBridge
    MCPBridge --> Web & ExperimentService & SubAgentService
    EventBridge -.Events.-> AssistantEvents
    SubAgentService --> SubAgentRunner
    SubAgentService --> SubAgent
    SubAgentRunner -.-> Developers & Researchers
    ExperimentService --> ExperimentRegistry & SubAgentService
    apiService <-.Pub/Sub.-> Bus
    Bus <-.Pub/Sub.-> saService & expService
```

The Inventory Assistant process owns the model, DeepAgents graph, checkpointing,
prompts, skills, ACP sessions, and user interaction. The daemon owns durable workflow
state and external subagent execution. `MCPBridge` carries remote commands and
queries into the core services. `EventBridge` exposes daemon events, while the
Inventory Assistant `BusMirror` reconnects, replays, and distributes them to
the assistant and its frontends.

## Transport Decisions

- Use MCP for agent-to-daemon commands and queries.
- Use SSE for daemon-to-agent lifecycle events because this path is
  subscriber-only.
- Keep the existing `EventBus` inside the daemon as the local event dispatcher.
- Add a network event bridge rather than teaching the in-memory bus about HTTP.
- Do not introduce WebSockets unless the event connection later needs its own
  bidirectional commands; MCP already provides that path.
- Do not introduce Kafka, NATS, or Redis until multiple daemon replicas or
  materially higher event volume requires an external broker.

## Reliability Contract

Use at-least-once delivery with idempotent consumers. Do not claim exactly-once
delivery.

Every network event has a stable envelope:

```json
{
  "id": "event-id",
  "topic": "subagents.job.end",
  "occurred_at": "timestamp",
  "schema_version": 1,
  "payload": {}
}
```

Required behavior:

- Persist an outbox event before exposing the corresponding state change as
  complete.
- Stream outbox records in stable order through SSE.
- Support `Last-Event-ID` so clients can resume after disconnecting.
- Retain events long enough for expected ACP/editor downtime.
- Deduplicate events by ID in the agent-side subscriber.
- Reconcile authoritative experiment and job state when a cursor is missing,
  expired, or invalid.
- Send heartbeats so dead connections are detected promptly.
- Apply bounded reconnect backoff with jitter.

## Event Routing

Preserve these fields on dispatch and completion events:

- `assistant_thread_id`
- `assistant_workspace_root`
- stable agent consumer/runtime ID
- experiment ID and role
- subagent run ID and thread ID

The consumer/runtime ID must identify the intended agent runtime independently
of a process ID. Without it, multiple ACP processes could receive the same
completion and wake the same manager thread more than once.

The daemon may filter `/events` by authenticated consumer ID. The agent process
must still validate thread ownership and deduplicate event IDs before scheduling
a manager follow-up.

## Implementation Phases

### 1. Extract process-independent contracts

- Define protocols for experiment commands, subagent commands, and event
  subscription.
- Keep local in-process adapters so behavior remains unchanged during migration.
- Harden the event model before adding a network bridge: add stable event IDs,
  UTC occurrence timestamps, schema versions, deterministic per-consumer
  ordering, bounded listener queues, and explicit listener-error handling.
- Keep the current lightweight in-process `EventBus` unchanged until this phase;
  event hardening is daemon work, not a dashboard prerequisite.
- Define versioned Pydantic request, response, and event-envelope models.
- Keep experiment workflow rules in `ExperimentService` and job/process rules in
  `SubagentService`.

### 2. Add the service daemon

- Add one async daemon entrypoint that constructs the event bus, registries,
  services, runners, and reconcilers.
- Move service startup, reconciliation, and shutdown ownership into the daemon.
- Ensure only one daemon instance opens a given writable registry directory.
- Add health and readiness checks.

### 3. Expose service operations through MCP

- Map the current experiment and subagent service operations to MCP tools.
- Keep tool schemas and manager-facing errors equivalent to the current
  middleware tools.
- Add an MCP client adapter used by DeepAgents instead of concrete local service
  instances.
- Keep experiment prompt injection and agent policy in the agent process.

### 4. Add a durable event outbox and SSE endpoint

- Serialize typed `AssistantEvent` instances into the versioned envelope.
- Persist events with monotonic ordering and a stable ID.
- Expose topic and consumer filters without leaking registry implementation.
- Implement cursor replay, retention, heartbeat, authentication, and backpressure
  limits.
- Publish to the in-process bus and outbox through one daemon-owned path.

### 5. Bridge events into ACP

- Add an agent-side SSE subscriber with reconnect and cursor persistence.
- Deserialize known topics into typed events.
- Route `JobEnd` into the existing ACP completion handler and manager wake-up
  path.
- Preserve pending updates for unloaded sessions.
- Confirm one completion event schedules at most one follow-up per consumer.

### 6. Cut over safely

- Run contract tests against both local and remote adapters.
- Support an explicit configuration switch between in-process and daemon modes
  during rollout.
- Compare experiment records, job records, emitted events, and follow-up behavior
  across both modes.
- Remove direct service construction from the agent process only after parity is
  demonstrated.

### 7. Harden recovery

- Restart the ACP process during `PENDING`, `RUNNING`, and completed jobs.
- Restart the daemon while local and remote subagents are active.
- Test expired cursors, duplicate delivery, reordered reconnects, corrupted
  events, and unavailable MCP/SSE endpoints.
- Verify daemon reconciliation emits or exposes any completion the agent missed.
- Add observability for consumer lag, reconnects, replay count, duplicate count,
  outbox depth, and failed event handling.

## Validation

- Unit-test event envelope serialization and schema-version rejection.
- Contract-test local and MCP service adapters with the same test cases.
- Integration-test SSE reconnect using `Last-Event-ID`.
- Test duplicate event delivery produces one manager wake-up.
- Test two consumers do not both claim a targeted completion.
- Test ACP restart and daemon restart during active jobs.
- Test startup reconciliation after outbox retention has expired.
- Run the complete agent tests, Ruff, focused Mypy, and `git diff --check`.

## Non-Goals

- Web frontend or Dashboard implementation.
- Multiple writable service-daemon replicas.
- An external message broker in the first version.
- Exactly-once delivery.
- Moving the DeepAgents checkpointer or ACP session state into the service daemon.
- Changing experiment lifecycle semantics or subagent backend behavior.

## Open Decisions

- Is there one daemon per user, repository, or machine?
- What stable identity should represent an ACP/agent consumer across restarts?
- How long should outbox events be retained?
- Should offline completions wake a headless agent immediately or wait for an ACP
  client to reconnect?
- What authentication mechanism protects MCP and SSE on localhost and remote
  deployments?
- Should event cursor state live beside the agent checkpointer or in a separate
  consumer-state store?

## Completion Checklist

- [ ] Agent process contains no direct registry, runner, or reconciler ownership.
- [ ] Service daemon owns service lifecycle and external work.
- [ ] All service commands and queries work through MCP.
- [ ] SSE supports heartbeats, reconnect, cursor replay, and authentication.
- [ ] Durable outbox prevents completion loss during agent downtime.
- [ ] Events carry stable consumer, assistant thread, workspace, experiment, and
      job routing metadata.
- [ ] Duplicate delivery cannot produce duplicate manager follow-ups.
- [ ] Startup reconciliation recovers events outside the retention window.
- [ ] In-process and daemon contract tests demonstrate behavior parity.
- [ ] Restart integration tests pass for both ACP and daemon processes.
