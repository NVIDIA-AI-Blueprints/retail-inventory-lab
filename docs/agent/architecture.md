# Inventory Agent Architecture

Inventory Agent provides Arena, a project-scoped service runtime for external
manager agents. Arena owns durable experiment workflow state, managed workers,
judge automation, the Dashboard, API, and MCP tools. The manager itself runs in
Codex, Claude Code, Zed, or another supported client.

```mermaid
flowchart LR
    User([User]) --> Manager((External manager))
    User --> Dashboard

    subgraph Arena
        MCP[MCP endpoint]
        API[API and Dashboard]
        Experiments[Experiment service]
        Subagents[Subagent service]
        Inbox[Judge inbox]
        Judge((Judge))
        Bus[Event bus]
    end

    Manager --> MCP
    MCP --> Experiments & Subagents & Inbox
    Dashboard --> API
    API --> Experiments & Subagents & Inbox
    Experiments --> Subagents
    Experiments & Subagents --> Bus
    Bus --> Inbox & API
    Inbox --> Judge
    Judge --> MCP
    Subagents --> Developers((Developers))
```

## Runtime Ownership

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

## Manager and Worker Boundary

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

## Judge Boundary

Arena supports two judge implementations: ACP and embedded DeepAgents.

By default, ACP reviews use a fresh session of the configured
developer harness, model, authentication, and permission policy. They use the
shared judge prompt, Arena MCP lifecycle tools, and native artifact-reading
tools. ACP tool restrictions are prompt instructions; the harness controls
enforcement.

With `judge.type: deepagents`, the embedded judge makes one lifecycle tool
call at a time, has no checkpointer or subagents, and does not share manager
history. Its filesystem backend supplies repository access, while tool-boundary
middleware limits the model to read-only filesystem tools (`read_file`, `ls`,
`glob`, and `grep`), metric definitions, and lifecycle tools discovered from
Arena MCP. The MCP client and judge graph are created when the application
starts so their sessions remain on Arena's serving event loop.

## Persistence

Global configuration, secrets, and logs live under `$AGENT_ROOT`, which
defaults to `~/.inventory-agent`. Repository-specific state lives under:

```text
$AGENT_ROOT/projects/<repo-key>/
├── experiments/
├── judge_inbox/
└── subagents/
```

The repository key combines the nearest Git root's name with a hash of its
resolved path. Moving a checkout creates a different state root. Do not edit
registry files directly; use Arena services, MCP tools, or supported CLI
commands.

## Experiment Progression

The manager creates a `DRAFT`, develops a falsifiable plan with the user, and
dispatches one initial developer after approval. Each completed job enters the
judge inbox. The judge may request one next worker, finish the experiment
successfully, cancel it as failed, or block for human intervention. Each action
is performed directly through Arena MCP.

Services publish lifecycle events, expose typed models, and reconcile owned
external state before accepting new work. Startup and shutdown remain
centralized in `Application`; callers never depend on service startup order or
bypass service ownership.
