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
        ExperimentService["Experiment Service<br>Stage Pipeline"] --> ExperimentRegistry[("Experiment Registry")]
        SubAgentService["Subagent Service"] --> SubAgentRegistry[("Subagent Registry")]
        SubAgentService --> ActivityLog[("Run Activity Log")]
        SandboxService["Sandbox Service"]
        EventBus@{ shape: das, label: "Event Bus" }
    end

    subgraph ExternalSubAgents["External Subagents"]
        subgraph Sandboxes["OpenShell Sandboxes (optional)"]
            Developers(("Developer<br>Agents"))
            Judge(("Judge<br>Agent"))
        end
        Evaluation["Evaluation<br>Process"]
    end

    User --> ManagerAgent
    User -->|Dashboard| APIService
    ManagerAgent -->|MCP /mcp| APIService

    APIService --> ExperimentService & SubAgentService
    APIService -->|where agents run| SandboxService
    ExperimentService -->|dispatch and stop_run| SubAgentService
    SandboxService -->|process executors| SubAgentService
    SandboxService -->|creates and deletes| Sandboxes

    ExperimentService & SubAgentService -. publish .-> EventBus
    EventBus -. JobEnd and JobCancelled .-> ExperimentService
    EventBus -. all events for SSE .-> APIService

    Developers <-->|ACP| SubAgentService
    Judge <-->|ACP| SubAgentService
    Judge -->|MCP /mcp-judge/ with run credential| APIService
    SubAgentService -->|launches| Evaluation
```

Solid arrows are calls and connections; dotted arrows are events on the
in-memory event bus. The diagram shows service and registry ownership, the
stage pipeline that reacts to ended runs, and the MCP and ACP connections
between agents and Arena. When OpenShell is used, the developer and judge run
in sandboxes that the sandbox service owns; without it they run on the host.
Evaluation always runs on the host.

### Code Organization

- [`inventory-arena/inventory_arena/`](../../inventory-arena/inventory_arena/)
  - [`core.py`](../../inventory-arena/inventory_arena/core.py): `Application`: builds the services from the configuration, starts them in order (sandboxes first), and stops them in reverse.
  - [`config.py`](../../inventory-arena/inventory_arena/config.py): The configuration schema: subagent presets and custom ACP agents, the evaluator, sandbox settings, the API, logging, and the metric catalog; also the Arena home and per-project state paths.
  - [`helpers.py`](../../inventory-arena/inventory_arena/helpers.py): Small helpers shared across services, such as project-relative path checks and conversation formatting for prompts.
  - [`logging.py`](../../inventory-arena/inventory_arena/logging.py): File and stdout logging for Arena processes.
  - [`services/`](../../inventory-arena/inventory_arena/services/): Arena's services, with the registry and event bus they share.
    - [`experiments/`](../../inventory-arena/inventory_arena/services/experiments/): Experiment records and their conversation, the stage definitions, and the stage pipeline that reacts to ended runs by moving, retrying, or blocking an experiment.
    - [`subagents/`](../../inventory-arena/inventory_arena/services/subagents/): Subagent jobs: queuing, the runner, live activity, prompts, restart reconciliation, and the `backends/` that start ACP agents and the evaluation process.
    - [`sandbox/`](../../inventory-arena/inventory_arena/services/sandbox/): OpenShell sandboxes for the developer and judge: creation and cleanup through the `openshell` CLI, their network and file policies, mounts, home volumes, GPUs, image refresh, and the executors that start agents inside them.
    - [`api/`](../../inventory-arena/inventory_arena/services/api/): The FastAPI server, the Dashboard's static files, and the MCP endpoints for the manager and the judge.
    - [`registry.py`](../../inventory-arena/inventory_arena/services/registry.py): Records persisted as one JSON file each, or as append-only JSON Lines logs.
    - [`eventbus.py`](../../inventory-arena/inventory_arena/services/eventbus.py): The in-memory event bus that services publish to and subscribe on, and service lifecycle helpers.
  - [`cli/`](../../inventory-arena/inventory_arena/cli/): The `inventory-arena` commands: `start`, `stop`, `status`, configuration editors, project setup and update, and `sandbox` login and pull.
  - [`project_template/`](../../inventory-arena/inventory_arena/project_template/): Files copied into a new project: its `AGENTS.md` guidance, agent skills in `.agents/skills/`, the `evaluation/` runner and protocol, and empty experiment folders.

Arena service packages generally use `errors.py` for exceptions, `events.py`
for notifications, `models.py` for data structures, `service.py` for behavior
and state ownership, `reconciler.py` for recovering external work after a
restart, and `operations.py` for adapting service calls for API or MCP callers.
Each file is optional: a service includes only the pieces it needs and may add
other files, such as prompt builders or backend implementations.

Project skills own agent operating instructions; user documentation explains
workflows without duplicating those instructions.

### Runtime Ownership

`Application` constructs and owns the event bus, sandbox service, experiment
service, subagent service, and API service. `inventory-arena run` serves that application in the
foreground; `inventory-arena start`, `restart`, `logs`, and `stop` manage the
project-scoped detached process. `inventory-arena status` checks the running
API's health and readiness.

The sandbox service starts first, while `Application.bootstrap` builds the
other services, because whether a subagent runs in a sandbox decides how its
backend starts processes; it closes last, after the other services stopped.
`Application` then starts services in dependency order: the subagent service, which
reconciles runs left by an earlier process, the experiment service, and the API.
Only once the API serves both MCP endpoints does it enable the stage pipeline,
so every agent session the pipeline starts can reach its tools, and schedule a
scan. The scan records the final responses of runs that ended while Arena was
stopped, applies the stage rule of every current run that already ended, and
starts each agent stage that has neither a current run nor a block. On
shutdown it stops the pipeline first and then publishes `core.shutdown`, which
each service answers by stopping its own work. Runs that end during shutdown
start no new work; the next startup scan applies their stage rules. Runs still
active keep their unfinished status, so the next startup's reconciliation
interrupts them and its scan starts their stages again.

The API service serves the Dashboard, REST views, health and readiness checks,
server-sent events, permission decisions, the manager MCP endpoint at `/mcp`,
and the credential-gated judge MCP endpoint at `/mcp-judge/`. MCP receives
constructed services and never opens registries or worker backends directly.

The experiment service owns experiment state, artifact paths, the shared
conversation, and the stage pipeline. The subagent service owns worker launch,
isolated sessions and their credentials, reconciliation, permissions, results,
and job state. Each service is the only runtime owner of its private registry.
The event bus carries lifecycle notifications without becoming durable state.

### Service Communication

Services act through direct calls and report changes through events:

- **Starting and stopping runs.** The experiment service starts a column's run
  with `SubagentService.dispatch` and stops runs with `stop_run`, both while it
  holds that experiment's lock. Dispatch only saves the job and schedules its
  run, without awaiting anything, so the experiment saves the run as its
  current run before the run starts; if that save fails, Arena stops the run.
- **Live messages.** `ExperimentService.send_message` saves a user message and,
  in the same synchronous step, picks the experiment's current run. It asks
  `SubagentService.steer_run` to deliver the message, which re-checks the run
  and calls `SubagentBackend.steer` with the run's thread. Only an ACP backend
  whose connection advertised steering takes it; the evaluation backend
  declines. No lock is held while waiting for the agent, and a message saved
  while a move or block holds the experiment's lock is left to the next run.
- **Reporting changes.** Everything that reports a change travels on the
  in-memory event bus. The subagent service publishes job events, such as
  `subagents.job-end`, `subagents.job-cancelled`, and live
  `subagents.activity`; its `JobEnd` and `JobCancelled` events drive the
  experiment service's completion handler. The experiment service publishes
  `experiments.created`, `updated`, `deleted`, `status-changed`,
  `results-changed`, and `blocked`. The API service forwards every event to
  the Dashboard as server-sent events at `/events`, and the Dashboard refreshes
  its views from them. Events are not stored; the startup scan covers runs that
  ended while Arena was stopped.
- **Requests.** REST routes and both MCP endpoints call service methods. Every
  column change, whether from the manager, the judge, REST, or a Dashboard
  drop, goes through `ExperimentService.move`.
- **The judge endpoint.** `/mcp-judge/` asks the subagent service to resolve
  each request's `X-Arena-Token` credential to a live run, then binds that run
  and its experiment for the tool handlers. It keeps no experiment state. When
  the judge moves or blocks, the experiment service's current-run check decides
  whether that run may still act.

### Stage Pipeline

Every Board column is a stage in one ordered table, `STAGES` in
`services/experiments/models.py`. Each agent stage names the `subagents`
configuration entry it runs, and one completion handler applies the stage's
rule when the experiment's current run ends:

| Stage | Subagent | On success | On failure |
| --- | --- | --- | --- |
| Draft | none | — | — |
| Develop | `developer` | Move to Evaluate | Block |
| Evaluate | `evaluator` | Record metrics, move to Judge | Return to Develop with the error |
| Judge | `judge` | Wait for the judge's move | Block |
| Success | none (terminal) | — | — |
| Fail | none (terminal) | — | — |

The handler runs under the per-experiment lock after re-reading the record and
acts only on the run named by `current_run_id`, so completions of any other run,
manual moves, restarts, and duplicate events need no extra bookkeeping. How the
current run ended decides what happens:

| Run ended | Effect |
| --- | --- |
| `DONE` | Records the run's metrics, if any, and applies the success rule. A rejected result, or an unmet entry requirement of the next stage, applies the failure rule instead. |
| `FAIL` | Applies the failure rule. The reason ends with the first line of the run's response, which names the cause, such as a session that could not start. |
| `CANCELLED`: someone stopped the run | Blocks the stage with the reason that the run was stopped. |
| `INTERRUPTED`: an Arena restart ended the run | Adds an Arena note and starts the stage again without changing any counter. |

A rule adds its Arena note and saves the stage change without awaiting anything
in between. If Arena crashes between the two, the next startup scan applies the
rule again; the note is keyed to the ended run, so it appears once.

Automatic returns to Develop share one counter per experiment run, limited to
3; the next one fails the experiment. A judge run that ends `DONE` while still
current made no move, so Arena reruns the judge once per experiment run, then
blocks. A block records the stage and reason and stops automatic progression
until someone moves the experiment.

`ExperimentService.move` is the only way to change columns. It stops the
experiment's running work, applies the target stage's entry rules (Draft starts
a new experiment run and resets the return and rerun counts; Draft,
Develop, and Evaluate clear the metrics and evaluation; Judge requires this
run's evaluation), and starts the stage's subagent. Moving into the current
column retries it. A run whose session cannot start, for example because its
agent cannot connect, fails like any other run, and the stage's failure rule
names the cause. A run that dispatch refuses, such as one with an invalid path,
blocks its stage, and the move still succeeds and reports the block. Repeating
a move with the same message and `message_id` returns the current state without
moving again, even when the first move's run was refused. When shutdown refuses
a dispatch, Arena saves the stage without a run or block, and the next startup
scan starts it. A move while Arena is starting or shutting down is rejected as
unavailable and changes nothing.

### Subagent Execution

Every subagent is dispatched the same way: it receives the experiment ID,
paths, conversation, and stage, and its backend prepares the saved prompt from
them. Agent backends save an empty prompt and build their instructions from the
saved job; the evaluation backend saves a request built from the run and source
directories. Dispatch saves the job and schedules its run; the runner then
opens the run's session, invokes the backend, releases the session, and only
then records how the run ended. A resumable agent continues the experiment's
latest thread and receives only the history that thread has not seen. When the
agent cannot load that thread, because it does not support loading sessions or
rejects the load, a new session that receives the bounded history takes its
place. Each backend's `invoke(job)` returns a turn result with its state,
response, and metrics, which only the evaluation process backend returns.
Isolation and MCP injection come from each subagent's configuration, never from
its name.

`stop_run` stops a submitted turn in its backend, cancels the run's task, waits
for it to end, and only then records the run as cancelled. A run that has
ended therefore no longer uses its thread, so the next run of that thread can
resume it at once. Shutdown instead cancels every run's task without stopping
its turn first, then closes the backends. Each cancelled run still releases its
isolated session, but nothing is recorded, so the next startup's reconciliation
ends those runs.

An ACP turn completes only when the agent ends it normally (`end_turn`). A
refused or truncated turn (`refusal`, `max_tokens`, `max_turn_requests`) fails,
with a response that names the stop reason followed by the agent's last text,
and a cancelled turn is cancelled. Any backend error, such as a lost agent
connection, fails the run. Only restart reconciliation marks runs
`INTERRUPTED`. It ends every run that was alive when Arena stopped as
interrupted, except an evaluation whose process had already exited, whose
recorded result it recovers; a run whose reconciliation raises an error fails.

Each backend reports its agents' activity, by thread, to `RunActivity` in
`services/subagents/activity.py`. It attributes each report to the run linked
to that thread when the run's session opened, merges streamed text, saves and
publishes changed entries once a second, and tracks unanswered permission
requests; a permission request makes the job `WAITING` through the subagent
service. When a run ends, closing it saves its remaining activity and unlinks
its thread.

The service selects a backend from its dictionary and asks the runner to start
the run with it. The runner starts one asyncio task per run, tracks it until it
ends, and cancels it for `stop_run` or shutdown; each run holds one of the
shared capacity slots for its whole length. The three task boxes below are
concurrent runs on one `SubagentJobRunner` instance. Each ACP backend instance
has its own client, shared by its sessions, and starts one adapter subprocess
for each session: a resumable session's adapter stops after its turn, and the
next run loads the thread in a new one; an isolated session's adapter stops
when the runner releases the session. Each adapter leads its own process group.
Arena bounds an adapter's start (300 seconds,
enough for a first `npx -y` download) and each request that creates, loads, or
configures a session (60 seconds), and reports failures with the adapter's
stderr; a prompt has no time limit. When an adapter exits or its connection is
lost, the run it was serving fails, and the next run starts a new adapter.
A new session whose ID repeats an open session's is refused. Closing an adapter,
including at shutdown, closes its input, waits up to two seconds for its process
group to exit, then sends SIGTERM and finally SIGKILL to the whole group, so
processes that stay in the adapter's group cannot outlive Arena. A process that
left the group can keep stderr open; Arena stops reading it after two seconds.

```mermaid
flowchart TB
    Service["service.SubagentService"]
    Activity["activity.RunActivity"]
    Registry[("registry.Registry")]
    ActivityLog[("registry.AppendLog")]
    Backends["backend dict"]
    Runner["runner.SubagentJobRunner"]

    Run1["run task 1"]
    Run2["run task 2"]
    Run3["run task 3"]

    ACP1["acp.backend.ACPSubagentBackend<br/>developer"]
    ACP2["acp.backend.ACPSubagentBackend<br/>judge"]
    Eval["evaluation.backend.EvaluationProcessBackend<br/>evaluator"]

    Client1["acp.client._ACPBackendClient<br/>developer"]
    Client2["acp.client._ACPBackendClient<br/>judge"]
    Server1["ACP adapter subprocess<br/>developer run 1's session"]
    Server2["ACP adapter subprocess<br/>judge run 2's session"]
    EvalProcess["External subprocess<br/>evaluation/run.sh"]

    Service -->|reads and saves jobs| Registry
    Service -->|links threads, closes runs, reads pages| Activity
    Activity -->|appends and reads run activity| ActivityLog
    Activity -->|reports permission waiting| Service
    Service -->|owns and selects from| Backends
    Service -->|starts and cancels runs with the selected backend| Runner

    Runner -->|tracks| Run1
    Runner -->|tracks| Run2
    Runner -->|tracks| Run3

    Backends -->|contains| ACP1
    Backends -->|contains| ACP2
    Backends -->|contains| Eval

    Run1 -->|opens session, invokes, releases| ACP1
    Run2 -->|opens session, invokes, releases| ACP2
    Run3 -->|opens session, invokes, releases| Eval

    ACP1 & ACP2 & Eval -->|report activity by thread| Activity

    ACP1 -->|owns| Client1
    ACP2 -->|owns| Client2
    Client1 <-->|"ACP connection, on the host or through openshell sandbox exec"| Server1
    Client2 <-->|"ACP connection, on the host or through openshell sandbox exec"| Server2
    Eval -->|launches and monitors| EvalProcess
```

### OpenShell Sandboxes

```mermaid
flowchart TB
    Core["core.Application"]

    subgraph SandboxSvc["sandbox service"]
        Sandbox["SandboxService"]
        Executors["executors (one per subagent)"]
    end

    subgraph SubagentSvc["subagents service"]
        Subagents["SubagentService"]
        Backends["ACP backends"]
        Subagents -->|"runs sessions on"| Backends
    end

    subgraph APISvc["api service"]
        API["APIService"]
        JudgeMCP["/mcp-judge/"]
        API --- JudgeMCP
    end

    subgraph OpenShell
        CLI(["openshell CLI"])
        Gateway[("gateway")]
        DevBox["developer sandbox"]
        JudgeBox["judge sandbox"]
        CLI --> Gateway
        Gateway --> DevBox & JudgeBox
    end

    Host["host process"]

    Core -->|"1. starts: creates sandboxes, waits until ready"| SandboxSvc
    Core -->|"2. builds with the executors"| SubagentSvc
    Core -->|"3. starts"| APISvc

    Backends --->|"start each session's ACP adapter through"| Executors
    Executors -->|"sandboxed: openshell sandbox exec"| CLI
    Sandbox -->|"create, get, delete"| CLI

    Sandbox -->|"provides"| Executors
    
    Executors -.->|"on the host"| Host
    API -->|"reads worker placement and readiness"| Sandbox
    JudgeBox -->|"via host.openshell.internal"| JudgeMCP
```

`services/sandbox/` runs ACP subagents in OpenShell sandboxes, one
long-lived sandbox per subagent. `SandboxService` starts before the other
services: it creates the sandboxes, waits until they are ready, and decides
where each subagent runs for the life of the process. A subagent whose sandbox
is ready gets an executor, a stand-in for `asyncio.create_subprocess_exec` that
runs the command with `openshell sandbox exec`; under `sandbox.enable: true`, a
subagent without a sandbox gets one that refuses. `SubagentService` passes the
executors to the backend factory. Before dispatch saves a job, the experiment
service asks `SubagentService` to check worker readiness. For a missing or
stopped sandbox, the sandbox service shares one replacement attempt per
worker. If the worker is still unavailable after a short wait, the experiment
holds in its stage with the reason. Every ACP backend starts one adapter process
per session, on the host or through its executor, so no process outlives its
run and one `exec` never carries more than its 4 MiB input limit. The backends
never know where their processes run. `host.py` finds the mounts;
`openshell.py`, `policy.py`, `volume.py`, and `gpus.py` build CLI calls,
policies, the home volume, and GPU flags; `models.py` and `errors.py` hold the
package's data types and exceptions. A subagent's stage session options
decide its sandbox's mounts: a writable stage gets `src/`, `configs/`, `runs/`,
and the uv environment, and a stage with the judge endpoint may reach
`/mcp-judge/` on the API through `host.openshell.internal`, OpenShell's name for
the host's loopback address. The application closes the sandbox service
after the other services stopped, which deletes the sandboxes; each agent's
home volume, with its logins, stays. The API's `GET /api/subagent-execution`
reports each worker's location and probes its sandbox without starting recovery.
`inventory-arena status` and the Dashboard show this worker readiness signal.

### Manager and Worker Boundary

Project initialization installs an Arena MCP configuration plus repository
instructions and skills. The external manager plans with the user, moves the
experiment to Develop once, and returns control. The stage pipeline advances
subsequent work. The manager contract lives in
`.agents/skills/inventory-agent-manager/`, not in this package's runtime.
Experiments are for policy work, since every completed Develop run goes to
official evaluation. The manager therefore performs Slurm onboarding and
evaluation launcher setup itself with the installed `run-slurm-cluster` skill
and never registers that setup as an experiment. Developers use the same skill
for an experiment's own cluster training and development evaluation.

Developer and judge workers are ACP-compatible subprocesses such as Codex or
Claude Code. Evaluation jobs use a built-in process backend to launch the
configured runner with explicit arguments from a persisted, typed request. The
default is `bash evaluation/run.sh` with the experiment's absolute run and
source directories. Project scripts own input validation, hashing, settings,
and result files. Stdout becomes the final job response; stderr is retained in
the log. Inventory Lab is the default adapter, using the `policy-bundle/`
convention. See the [runner contract](../arena/reference.md#evaluation-runner).

The implementation lives in `services/subagents/backends/evaluation/`:
`backend.py` manages execution, and `contract.py` reads the final response. The
saved invocation request and the result fields Arena reads (`status`,
`request_id`, and finite numeric `metrics`) are `EvaluationRequest` and
`EvaluationResult` in `services/subagents/models.py`. Other JSON fields remain project-owned. The experiment
service checks metric keys and bounds against the configured catalog. Agent
prompt builders, including each stage's instructions, live in
`services/subagents/prompts.py`.

Evaluation uses no model or ACP session. The subagent service owns execution,
logs, cancellation, and recovery for every kind of job. The runner starts
locally and owns any SSH/Slurm execution, remote cleanup, and result collection;
developer ACP execution settings do not apply to it.
Pending ACP permissions appear in the Dashboard and through MCP; jobs report
`WAITING` until the request is resolved.

### Judge Boundary

The judge is an external ACP agent configured under `subagents.judge`, by
default the `codex` preset with the `deny` permission policy. Which agent runs
it is configuration; how its sessions open is the Judge stage's `session` in
`STAGES`, which the job records and the runner in `services/subagents/runner.py`
applies when it opens a run's session, whatever agent is configured:

- read-only: the session runs in the agent's `read_only_mode` (`read-only` for
  Codex, `plan` for Claude Code), or its `session_mode` when it has none.
- isolated: each run starts a fresh session in its own directory,
  `$AGENT_ROOT/projects/<repo-key>/sessions/<subagent>/<run-id>/`, outside the
  project and the developer's sandbox, so project guidance and agent
  configuration do not load. Each project has its own session root, which
  `Application.bootstrap` passes to the subagent and sandbox services. Arena
  releases the session and deletes the directory before it records the run's
  end, and never resumes it.
- Arena's judge endpoint: Arena adds `/mcp-judge/` to the session under a name
  unique to the run, `arena_judge_<8 hex digits>`, so no server from the
  agent's own configuration can take its place. The job records the name in
  its launch metadata as `arena_mcp_server`, and the judge assignment names
  it. The run's credential travels in the server's `X-Arena-Token` header;
  Arena keeps only its hash, in memory, and revokes it when the run ends.

Credential lifetime is independent of isolation. The assistant in Success and
Fail uses the same experiment-bound endpoint in a read-only project session,
resuming its conversation thread with a fresh credential for each run. Failed
setup attempts revoke their credentials before retrying, and every run revokes
its credential on completion, failure, cancellation, or shutdown. Only isolated
sessions have their thread and directory deleted. OpenShell allows the assistant
to reach only `/mcp-judge/`; host sessions can still load project or user MCP
configuration independently of Arena's injected server.
The endpoint URL is selected for each worker's execution location, so a host
fallback uses loopback even when another worker uses the same endpoint through
OpenShell's host alias.
Every Arena-injected MCP endpoint receives a token header, including the full
manager endpoint, which ignores it and does not enforce authentication.

The judge endpoint's HTTP gate rejects requests without a live credential, and
FastMCP middleware binds the run and its experiment for the tool handlers. The
experiment service accepts a judge's move or block only while its run is the
experiment's current run, so the first one ends its authority. The assignment
tells the judge that message text can imitate other authors, including Arena,
so only Arena's records and the files themselves count as evidence.

Under every permission policy, the ACP client approves once each call to a tool
of an MCP server that Arena injected, identified from the approval request's
metadata and the reported tool call. Under `deny`, it declines other requests
and re-prompts the agent up to twice when a decline ends its turn.

### Persistence

Each kind of state has one storage target:

| State | Stored in |
| --- | --- |
| Experiment records, with their conversation, block, counters, metrics, and current run | `<repo-root>/.arena/experiments/<experiment-id>.json` |
| Subagent job records, with their saved prompt, history snapshot, response, and evaluation exit code | `<repo-root>/.arena/subagents/<run-id>.json` |
| Run activity | `<repo-root>/.arena/subagents/activity/<run-id>.jsonl` |
| Evaluation logs and captured stdout | `<run-dir>/evaluation-<request-id>.log` and `.response.txt` |
| Configuration, secrets, and logs | `$AGENT_ROOT/config.yaml`, `$AGENT_ROOT/.env`, and `$AGENT_ROOT/logs/` |
| Isolated session directories, while their runs last | `$AGENT_ROOT/projects/<repo-key>/sessions/<subagent>/<run-id>/` |
| Machine-local PID metadata, keyed by the checkout path | `$AGENT_ROOT/projects/<repo-key>/arena.pid` |
| OpenShell sandbox homes (agent logins and session state) and generated policies | `$AGENT_ROOT/projects/<repo-key>/homes/<subagent>/` and `sandbox-policies/<subagent>.yaml` |
| Credential hashes, pending permission requests, unsaved activity, and events | Process memory only |

`$AGENT_ROOT` defaults to `~/.inventory-agent`; the `AGENT_*`
[path variables](../arena/reference.md#paths-and-environment-variables) can
move the global files and both registries. Each registry directory holds one
JSON file per record. Arena loads and validates every record at startup, and a
record that fails validation stops startup. An evaluation process's exit code is saved on its job
as the process exits, which lets a restart recover the recorded result instead
of running the evaluation again. An
evaluation process that outlived a crashed Arena is left to finish on its own;
its attempt writes only to its own request's files, and the stage starts a new
attempt. Run activity covers assistant commentary, tool updates, and
permission requests, never raw agent thoughts. Activity logs are read on demand
rather than held in memory, so activity survives restarts; a run without a log
has no recorded activity. Project initialization creates the activity folder,
and the service creates it at startup when it is missing. The folder's own
`.gitignore` keeps these logs out of Git, so the rest of `.arena/` can still be
committed with experiment state.

Arena stores artifact references relative to the project root, so moving a
checkout preserves its local state and artifact relationships. Do not edit
registry files directly; use Arena services, MCP tools, or supported CLI
commands.

### Experiment Progression

The manager creates a `DRAFT`, develops a falsifiable plan with the user, and
moves it to `DEVELOP` after approval. That job must run its own native
development evaluation, including smoke checks and, where applicable, a matched
baseline comparison at an appropriate budget, on seeds separate from the
official protocol. It labels bounded checks, publishes a portable final
candidate at `<experiment.run_dir_path>/policy-bundle`, and writes a report.
The default project runner requires real directories and regular files throughout
the handoff's project-relative path and contents. Project adapters define
candidate contents; the [Inventory Lab contract](../lab/evaluation.md#bundle-contract)
uses `policy.py`.

When the developer run completes, Arena moves the experiment to `EVALUATE` and
launches the project runner. Arena persists the request and collects a generic
receipt without editing the developer's report. Each Inventory Lab attempt has
a separate directory under `policy-bundle/eval/<request-id>/`, retaining
metrics, input hashes, effective settings, and native results. Previous attempt
artifacts remain available.

A valid result records the experiment's metrics and moves it to `JUDGE`. The
judge reviews the candidate's integrity and the evidence the plan requests, then
moves the experiment to `SUCCESS`, back to `DEVELOP` with feedback, or to
`FAIL`, or blocks it. Only `SUCCESS` experiments appear on the leaderboard and
in metric evolution. Arena owns the request, lifecycle, and generic result
validation. Project adapters own tool-specific commands and schemas; Inventory
Lab owns policy loading, simulation, and metric calculation for its adapter.

Services publish lifecycle events, expose typed models, and reconcile owned
external state before accepting new work. Startup and shutdown remain
centralized in `Application`; callers never bypass service ownership.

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

Paths are relative to `inventory-arena/inventory_arena/`.

| Package area | Responsibility |
| --- | --- |
| `inventory-lab/inventory_lab/sim/` | State, demand, lead times, feasibility, transitions, costs, rewards, and KPIs |
| `inventory-lab/inventory_lab/graph/` and `inventory-lab/inventory_lab/config/` | Compiled topology and validated scenario/caller inputs |
| `inventory-lab/inventory_lab/envs/` | Thin Gymnasium and TorchRL adapters |
| `inventory-lab/inventory_lab/evaluation/` | Monte Carlo execution, provenance, and result persistence |
| `inventory-lab/inventory_lab/training/` | Reusable policy networks, transforms, and adapters |
