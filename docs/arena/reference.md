# Arena Reference

## CLI Commands

| Command | Purpose |
| --- | --- |
| `inventory-arena run` | Start services, the stage pipeline, Dashboard, and MCP in the foreground. |
| `inventory-arena start` | Start Arena as a detached process, reporting startup phases and elapsed time until ready. |
| `inventory-arena restart` | Stop and replace the project's detached Arena process, or start it when stopped; report startup progress until ready. |
| `inventory-arena stop` | Stop the project's detached Arena process. |
| `inventory-arena logs [--tail N] [-f]` | Show recent Arena entries from `arena.log`, or follow new entries. |
| `inventory-arena edit config` | Create, edit, and validate the active YAML configuration. |
| `inventory-arena edit secrets` | Create, edit, and validate the active dotenv file. |
| `inventory-arena project init AGENT_TYPE... [PATH]` | Initialize a project with selected manager MCP configurations and Inventory Lab evaluation scripts. |
| `inventory-arena project update` | Reinstall bundled guidance, add a missing evaluation runner, and verify detected harness MCP configuration. |
| `inventory-arena project status [--json]` | Print a static experiment kanban snapshot. |
| `inventory-arena status [--json]` | Report API and worker readiness, agent locations, and Dashboard and log paths. |
| `inventory-arena sandbox login [SUBAGENTS]...` | Sign the named agents in inside their [OpenShell sandboxes](#openshell-sandboxes), one after another, or every sandboxed agent without names. |
| `inventory-arena sandbox pull` | Pull the newest [OpenShell sandbox](#openshell-sandboxes) image. |

Use `inventory-arena COMMAND --help` for command-specific options.

`inventory-arena status` exits with status 1 when the API is unhealthy, the
API is unready, or an ACP worker is reported unavailable. In JSON, `ready`
reports API readiness and `execution.ready` reports worker readiness when
the server supplies it.

## Configuration

Configuration is strictly validated. Unknown fields and missing required fields
are errors. Use `inventory-arena edit config` to edit the active YAML safely.
The following example uses a custom two-metric catalog and spells out the
default evaluator and judge. Omit `experiments`, `subagents.evaluator`, or
`subagents.judge` to use their defaults.

```yaml
experiments:
  metric_catalog:
    metrics:
      - key: mean_total_cost
        label: Mean total cost
        format: number
        minimum: 0
        direction: minimize
        display_order: 0
        leaderboard_priority: 1
      - key: mean_fill_rate_percentage
        label: Mean fill rate
        format: percentage
        minimum: 0
        maximum: 100
        direction: maximize
        display_order: 1
        leaderboard_priority: 2
api:
  host: 127.0.0.1
  port: 57341
logging:
  max_bytes: 10485760
  backup_count: 5
subagents:
  max_concurrent: 4
  developer:
    type: codex
  evaluator:
    type: process
    runner: [bash, evaluation/run.sh]
  judge:
    type: codex
    permission_policy: deny
```

### Configuration fields

- `experiments` (optional): configures the metric catalog used to validate,
  persist, rank, and display experiment results. `metric_catalog.metrics` is an
  ordered list of definitions. Omitting `experiments` uses the five Inventory
  Lab metrics; set `metrics: []` to disable result metrics. Configured keys must
  be present in the evaluator receipt; configuring a key does not add a metric
  calculation to the project's evaluation tool.
- Each metric requires a lowercase underscore-separated `key`, human-readable
  `label`, `format` (`number` or `percentage`), `direction` (`minimize`,
  `maximize`, or `none`), and unique nonnegative `display_order`. Optional
  fields are `description`, `unit`, `minimum`, `maximum`, and a unique positive
  `leaderboard_priority`. A nonempty catalog requires exactly one priority `1`
  metric. Percentage metrics require bounds within `0` through `100`, cannot
  specify a unit, and store percentage points rather than fractions.
- `api` (optional): `host` defaults to `127.0.0.1` and `port` defaults to
  `57341`. The service hosts the Dashboard, experiment API, health and readiness
  checks, SSE event stream, manager MCP tools at `/mcp`, and judge MCP tools at
  `/mcp-judge/`. Keep the configured port and your manager's MCP URL aligned.
  Binding a non-loopback host such as `0.0.0.0` also exposes unauthenticated
  manager tools, so restrict access at the network boundary.
- `logging` (optional): `max_bytes` defaults to 10 MiB per active file and
  `backup_count` defaults to `5`. Rotation uses a process-safe file lock.
- `subagents` (required): one entry for each agent stage, plus
  `max_concurrent`, the maximum number of subagent runs across all stages
  (default `4`).
  - `developer` (required) runs Develop with a `codex`, `claude-code`, or
    custom `acp` backend.
  - `evaluator` (optional) runs Evaluate with Arena's built-in `process`
    backend. `runner` is a nonempty command argument list that defaults to
    `[bash, evaluation/run.sh]`. Arena appends the absolute experiment run and
    source directory paths, in that order. Shared evaluation settings are
    constants in that script, passed to its adapter as CLI flags; no separate
    evaluator config file is needed. See the [runner contract](#evaluation-runner).
  - `judge` (optional) runs Judge with the same backend types as `developer`.
    It defaults to the read-only Codex judge shown above; see
    [judge subagent](#judge-subagent).
  - `assistant` (optional, defaults to Codex) answers messages in Success and Fail.
    Its project session is read-only and resumable, with the experiment-bound
    tools at `/mcp-judge/`. Every run receives a fresh credential, including when
    it resumes its previous thread. It answers in place or sends work to Develop.
  - `evaluator` must use the `process` type, and no other entry may use it.
- `sandbox` (optional): [OpenShell sandbox](#openshell-sandboxes) settings, each
  with a default.
  - `enable`: `auto` (default) runs the ACP agents in sandboxes when the
    `openshell` CLI is installed, `true` requires them, and `false` never uses
    them. Evaluation always runs on the host.
  - `image`: the sandbox image, which needs Node with `npx`; omitted,
    OpenShell's community base image.
  - `providers`: OpenShell providers to attach, which supply model credentials.
  - `gpus`: `all` (default), `none`, or a count from 1 to 64.
  - `gateway`: the OpenShell gateway; omitted, the CLI's current gateway.
  - `hosts`: endpoints every sandbox may reach, each a hostname for HTTPS or
    OpenShell's `host:port[:access[:protocol[:enforcement]]]`; see
    [network access](sandboxes.md#network-access).

The executable schema and defaults live in
[`inventory-arena/inventory_arena/config.py`](../../inventory-arena/inventory_arena/config.py).

## Subagents

Develop runs `developer`, Evaluate runs `evaluator`, and Judge runs `judge`.
Success and Fail start `assistant` only when a message arrives while idle. Every run
receives the same inputs: the experiment ID, project root, plan, report, run
and source directories, the experiment conversation including any move
message, and the latest evaluation result when there is one. Agents also
receive their stage's instructions. A run ends with a response; only the evaluator also returns
metrics.

An ACP run completes only when the agent ends its turn normally (`end_turn`).
A turn that ends with `refusal`, `max_tokens`, or `max_turn_requests` fails
the run, and its response names the stop reason followed by the agent's last
text. A turn the agent ends as `cancelled` cancels the run. A lost agent
connection or another backend error fails the run. Each run starts its own
agent process, which stops when the run ends; a later run of a resumable agent
loads its thread in a new process. Arena allows 300 seconds for an agent process
to start, 60 seconds to create, load, or
configure a session, and 10 seconds for the answer to a steering request; a turn
has no time limit.

Arena can retry a temporary session setup failure before submitting an ACP
turn. It allows up to three setup attempts with increasing delays. When setup
fails for an unclassified or permanent reason, or all attempts fail, the
experiment's block reason tells you what to check before retrying the stage.
The job details list sanitized failures in attempt order, including any
available ACP error code, HTTP status, transport cause, or correlation ID.

### ACP options

A custom ACP subagent requires `type: acp` and `command`. An optional
`setup_command` runs once at startup before any sessions launch. It can use npm,
Python tooling, or another installer and chooses its own installation location.
`command` is then launched directly, using the normal `PATH` or an explicit path.
For example, a Python ACP package can install a command with uv:

```yaml
type: acp
setup_command: uv tool install /path/to/agent-package
command: my-agent
```

Replace the package path and executable with your agent's values. The package
must be accessible and the installed command must be on `PATH` in the agent's
host or sandbox environment.

Optional fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `setup_command` | `null` | Optional shell command run once at startup, on the host or in the agent’s sandbox. |
| `args` | `[]` | Command arguments. |
| `env` | `[]` | Environment variable names passed to an agent on the host in addition to `PATH`, `HOME`, `SHELL`, `USER`, `TMPDIR`, and `AGENT_ROOT`. In an [OpenShell sandbox](#openshell-sandboxes), only these names are passed. |
| `model` | `null` | Model selected for each session. |
| `model_config_id` | `model` | Session configuration option used to select the model. |
| `session_mode` | `null` | Agent-advertised mode selected for each session, also passed to the agent as `INITIAL_AGENT_MODE`. |
| `read_only_mode` | `null` | Agent-advertised mode selected for sessions of stages that must be read-only, such as Judge. Without one, those sessions use `session_mode`. |
| `sandbox_mode` | `null` | Agent-advertised mode for every session, read-only ones included, while the agent runs in an [OpenShell sandbox](#openshell-sandboxes). Without one, sandboxed sessions use the modes above. |
| `permission_policy` | `allow_once` | How Arena answers the agent's permission requests. |
| `resumable` | `true` | Whether later runs of an experiment resume its session. |
| `model_hosts` | `[]` | Endpoints the agent may reach from an [OpenShell sandbox](#openshell-sandboxes), beyond its preset's model service: a hostname for HTTPS or OpenShell's `host:port[:access[:protocol[:enforcement]]]`; see [network access](sandboxes.md#network-access). |

The `codex` and `claude-code` presets fix the setup command, command, arguments, environment,
model option ID, session mode, read-only mode (`read-only` for Codex,
`plan` for Claude Code), and sandbox mode (`agent-full-access` for Codex,
`bypassPermissions` for Claude Code), and are resumable. They may set `type`, `model`,
`model_hosts`, and `permission_policy` (default `ask`).

Permission policies:

- `ask`: the run reports `WAITING` until the user selects one of the adapter's
  options in the Dashboard job dialog or through `resolve_subagent_permission`,
  then returns to `RUNNING`.
- `allow_once`: Arena approves each request once.
- `deny`: Arena declines each request, choosing the option that lets the agent
  continue without the action when the agent offers one. If a decline ends the
  agent's turn, Arena asks it on the same session to continue with read-only
  access, at most twice; a turn that still ends that way fails.

Under every policy, Arena approves once each call to a tool of an MCP server
that Arena added to the session. Arena never selects a persistent option.

### Stage session requirements

A stage, not an agent's configuration, decides how its runs open their
sessions, so any agent configured for it meets the same requirements. Judge
uses all three settings below. The assistant uses read-only mode and the
credentialed judge endpoint while retaining a resumable project session.

- Read-only: the session runs in the agent's `read_only_mode`, or in its
  `session_mode` when it has none.
- Isolated: each run starts a fresh session whose working directory is a new
  private directory, `<AGENT_ROOT>/projects/<repo-key>/sessions/<subagent>/<run-id>/`,
  outside the project. Before Arena records how the run ended, it releases the session,
  deleting it where the agent supports that, and removes the directory;
  startup removes directories left by a crash. Isolated sessions are never
  resumed. The agent reads the project through the absolute paths in its
  prompt.
- Arena's judge endpoint: Arena adds `/mcp-judge/` with a credential for the current run.

The judge endpoint is added as an HTTP MCP server with a name unique to the run,
`arena_judge_<8 hex digits>`, so no server from the agent's own configuration
can take its place. The job records that name in its `launch_metadata` as
`arena_mcp_server`, and the judge assignment names it. The server carries an
`X-Arena-Token` credential that is valid only for that run. Arena keeps only the
credential's SHA-256 hash, in memory, and revokes it when the run ends,
whether or not its thread is retained. The agent must advertise HTTP MCP support; otherwise its session
cannot start, the run fails, and the stage is blocked with that reason. For a wildcard `api.host`, the endpoint URL uses the
loopback address of the same family: `127.0.0.1` for `0.0.0.0`, `[::1]` for `::`.

### Judge subagent

The default `subagents.judge` is the `codex` preset with
`permission_policy: deny`, since nobody watches a review to answer permission
requests. The Judge stage runs it in Codex's `read-only` mode, in an isolated
session with Arena's judge endpoint. On the host, it receives `OPENAI_API_KEY`
when that variable is set in Arena's environment or secrets file; otherwise the
adapter can use an existing Codex login in `~/.codex`, since Arena passes `HOME`
but not `CODEX_HOME`. In an OpenShell sandbox it receives `OPENAI_API_KEY` the
same way, but host logins do not reach it; see [OpenShell sandboxes](#openshell-sandboxes).
A `judge` entry replaces the whole default, so repeat the fields
you keep, for example to add a `model`.

Each judge run receives an integrity review assignment. It checks for leaked
seeds or simulator state, altered evaluation or costs, exploited simulator or
evaluator bugs, and fabricated or mismatched results, and checks that the
evidence the plan requests exists. The assignment states that its working
directory is not the project and that files there are not instructions from
Arena. It also warns that message text can imitate other authors, including
Arena, so only Arena's records and the files themselves count. The judge then
makes one call through the Arena MCP server that the assignment names:
`move_experiment` to `SUCCESS`, to `DEVELOP` with what to fix, or to `FAIL`, or
`block_experiment` when progress needs a person.

To use another agent as the judge, configure it as `subagents.judge`, for
example `type: claude-code`. The Judge stage still gives it an isolated
session with the judge endpoint; a custom `acp` agent should set
`read_only_mode` to its read-only session mode.

### OpenShell sandboxes

To set up OpenShell for Arena, see [Run agents in sandboxes](sandboxes.md).

When the [`openshell` CLI](https://docs.nvidia.com/openshell/latest/about/installation/)
is installed and `sandbox.enable` is not `false`, ACP agents each
run in their own long-lived OpenShell sandbox. Arena, the evaluator, and the
stage pipeline stay on the host.

```yaml
sandbox:
  enable: auto
  providers: [arena-model]   # optional; or sign in inside the sandbox
```

Without `sandbox.image`, the sandboxes run OpenShell's community base image,
`ghcr.io/nvidia/openshell-community/sandboxes/base:latest`, which has Node, `npx`,
`uv`, `git`, and the Codex and Claude Code CLIs. OpenShell adds its own sandbox
runtime to the image, so the image does not depend on the OpenShell version.
OpenShell pulls the image when a sandbox first needs it and keeps that copy;
`inventory-arena sandbox pull` fetches the newest one, and Arena uses it after a
restart. ACP subagents with `setup_command` run that shell command once during
Arena startup, on the host or inside their sandbox. Codex and Claude Code use
`npm install --global` and launch their installed adapter from `PATH`. In
sandboxes, npm’s global prefix is `~/.local`, whose `bin` directory is added to
`PATH`, because `/usr` is read-only. On the host, installers use their normal
locations. Arena does not create a private installation or pin the executable path. Setup has a ten-minute timeout and a failure fails startup.
Sessions launch `command` directly without repeating setup, so OpenShell's
pinned executable is not replaced by a per-session `npx` install. Restart Arena
to run setup again and resolve new package versions. Arena creates the sandboxes
when it starts and reports ready only once they are, so the first start can take several minutes
while the image downloads. Each run starts its own adapter in the sandbox with
`openshell sandbox exec`, and the adapter stops when the run ends. Arena deletes
the sandboxes at shutdown, replaces one that an earlier Arena left, and never
deletes a sandbox without this project's labels. If a sandbox disappears while
Arena runs, that agent's runs fail until Arena restarts.

| | Developer | Judge |
| --- | --- | --- |
| The project's worktree files, except `.git` and `evaluation/secrets/` | read-only | read-only |
| `src/`, `configs/`, and `runs/` | read and write | read-only |
| `pyproject.toml`, `uv.lock`, and `.venv` | read and write | read-only |
| The venv's interpreter installation under your home directory | read-only | read-only |
| Its isolated session directories | — | read and write |
| Its home, `/sandbox/.arena-home` | read and write | read and write |
| Network | npm, PyPI, its model service (for Codex, also its streaming WebSocket paths), its `model_hosts`, `sandbox.hosts`, providers | the same, plus Arena's judge endpoint |

The assistant has the judge’s read-only project mounts and access to the same
judge endpoint, with no isolated session directory. Its conversation thread is
resumable, and its endpoint credential is renewed for every run.

In a sandbox, an agent runs every session in its `sandbox_mode`, its
unrestricted mode for the presets, and the sandbox confines it instead of the
agent's own command sandbox. Codex's command sandbox needs user namespaces,
which an OpenShell sandbox does not allow. A read-only stage, such as Judge,
stays read-only because its sandbox mounts the project read-only and lets it
write only its session directory, `/tmp`, and its home.

Directories keep their host paths. Arena splits mounts around `.git` and
`evaluation/secrets/`, so neither the private protocol nor repository history
is visible inside the sandbox, even when the protocol is committed. The search
for the work tree stops below your home directory, a project that is or contains
your home directory is never mounted, and only a real Python installation is
mounted for the interpreter, never your home directory or `~/.local`. The
developer can change the project's dependencies with `uv add`, which evaluation
on the host then uses. Agent processes run as your user.

Each home is a Docker volume, `arena-<project digest>-<subagent>`, backed by
`~/.inventory-agent/projects/<project>/homes/<subagent>`. Arena creates it on
first use and never deletes it, so logins and session state persist.
A sandboxed agent gets its credentials in one of three ways:

- **Its `env` variables.** Each agent receives the variables its configuration
  names, such as the `codex` preset's `OPENAI_API_KEY`, from Arena's environment
  or secrets file. Arena writes them to `.arena/env` in the agent's home, which
  only you can read, and the agent's command loads that file when it starts. They
  never appear on a command line.
- **OpenShell providers.** `sandbox.providers` attaches OpenShell providers,
  which supply credentials without Arena seeing them.
- **A login inside the sandbox.** Host logins such as `~/.codex` do not reach a
  sandbox. While Arena runs, `inventory-arena sandbox login [SUBAGENTS]...` runs the
  agent's own sign-in in its sandbox (`codex login --device-auth`, or
  `claude auth login`) or opens a shell there for other agents. The login is
  saved in the agent's home, so it is needed once per project.

When an agent has neither providers nor `env` values, Arena logs the sign-in
command at startup.

Arena decides at startup where each agent runs:

| `sandbox.enable` | CLI not installed | Sandbox cannot be created |
| --- | --- | --- |
| `false` | host | host |
| `auto` | host | host, with a warning and the Board's column icon |
| `true` | runs are refused | runs are refused |

A refused dispatch holds the experiment in its stage and reports the reason.
A sandbox cannot be created when OpenShell fails to create it or make it ready,
when Arena runs as root, when the project is or contains your home directory,
when Docker cannot create or check the agent's home volume, for the judge when
the API does not listen on `127.0.0.1` (`api.host` other than `127.0.0.1`,
`localhost`, or `0.0.0.0`), or when a sandbox with its name
but without this project's labels exists.

Landlock is required. With `gpus: all`, a host without NVIDIA devices gets no
GPUs; with a count, the policy lists only the GPU control devices, which is
unverified.

A sandbox has no network of its own: its traffic goes through OpenShell's
supervisor, which runs on the host's network, and `host.openshell.internal`
names the host's `127.0.0.1`. So a sandboxed judge reaches Arena's API at
`http://host.openshell.internal:<api port>/mcp-judge/`, and its policy allows
only that path, with the same per-run credential as on the host. The API stays
on `127.0.0.1`; nothing listens on Docker's bridge.

**What the sandbox does not contain.** Evaluation runs on the host and executes
the code the developer wrote with your user's access, so that code can still
change anything, including the evaluation code. The same holds for code in
`src/`, `configs/`, or `runs/` that the project's Python environment imports,
for example through an editable `src`-layout install. Processes an agent starts
in the background can outlive its run until the sandbox is deleted. Every
sandbox may download any package from npm and PyPI.

**Gateway prerequisites.** The Docker driver must allow driver configuration
and bind mounts, and OpenShell 0.1.8 also needs resource admission off for
them, which leaves Arena's own mount checks as the only guard. The `docker`
command must reach the gateway's Docker engine. `install.sh` offers to install
OpenShell when it is missing. When OpenShell is installed, `install.sh` offers
to add these settings to `~/.config/openshell/gateway.toml`
and then, separately, to restart the `openshell-gateway` user service; it asks
before each step.

```toml
[openshell.drivers.docker]
allow_driver_config = true
enable_bind_mounts = true

[openshell.drivers.docker.resource_admission]
enabled = false
```

**Verified on OpenShell 0.1.8.** Arena's sandbox service created both sandboxes
from the community base image on a real gateway. Agent processes ran as the host
user with the home volume; the developer wrote `src/` and ran `uv add`, while
`evaluation/` and, for the judge, the whole project stayed read-only; GPUs were
visible; both presets' adapters started with `npx` and answered `initialize`; the
judge reached `/mcp-judge/` and got 403 on other paths; and a process stopped
when its `exec` was killed. Not yet run: a model turn, which needs credentials in
the sandbox.

## Paths and Environment Variables

| Variable | Default or purpose |
| --- | --- |
| `AGENT_ROOT` | `~/.inventory-agent`; global configuration, secrets, logs, isolated session directories, and machine-local PID metadata |
| `AGENT_CONFIG` | `$AGENT_ROOT/config.yaml` |
| `AGENT_ENV_FILE` | `$AGENT_ROOT/.env` |
| `AGENT_LOGS` | `$AGENT_ROOT/logs` |
| `AGENT_EXPERIMENT_STORE` | Override experiment registry location |
| `AGENT_SUBAGENT_STORE` | Override subagent registry location |

Project state lives in `<project-root>/.arena/`, with `experiments/` and
`subagents/` directories. Arena searches the
current directory and its parents for the nearest `.arena/`; the containing
directory is the project root. Commands run inside a project's subdirectories
use that same project. Discovery never searches child directories. Arena no
longer reads `.arena/judge_inbox/` or `AGENT_JUDGE_INBOX_STORE`.

Judge session directories live at
`$AGENT_ROOT/projects/<repo-key>/sessions/judge/<run-id>/` while their runs
last, and machine-local PID metadata at
`$AGENT_ROOT/projects/<repo-key>/arena.pid`. The key combines the checkout name
with a hash of its resolved absolute path. Moving a checkout preserves its
`.arena/` state and relative artifact references, but changes its PID key.

Arena stores experiment artifact paths relative to the project root and
interprets relative paths from the project root, not the process working
directory. Every access resolves the path and rejects traversal and symlinks
that leave the root. Free-form prompt and response text is not rewritten.

## Project Initialization

```text
inventory-arena project init AGENT_TYPE... [PATH]
```

Leading arguments select one or more coding-agent MCP configurations. Supported values
are `codex`, `claude-code`, `dcode`, `opencode`, `zed`, `cursor`, `gemini-cli`,
and `vscode-copilot`. The path defaults to `.`. The command requires uv, Git,
and Node.js/npm (`npx`). It creates a standalone, non-package Python project with
`pyproject.toml`. Dependency installation creates `.venv` and `uv.lock`.
It also creates `.arena/.gitkeep`, so an initialized project stays discoverable
after committing and cloning it, even before it has experiment records.
Initialization installs `inventory-lab` from the
canonical remote Git repository without installing the generated project,
parent workspace members, or local folders.
Run project Python commands through `uv run` and keep shared dependencies in
the generated `pyproject.toml`. Projects include the
`inventory-agent-manager`, `inventory-policy-development`, `python-development`,
`run-slurm-cluster`, and `sequential-decision-analytics` skills under
`.agents/skills/`. The manager contract and its Arena lifecycle reference live
in `inventory-agent-manager`; the generated `AGENTS.md` defaults unspecified
sessions to that manager skill while keeping the detailed contract out of
always-loaded guidance.

Initialization installs `evaluation/run.sh`, the Inventory Lab adapter,
and `evaluation/evaluation_contract.py`. The adapter is
`evaluation/evaluate_inventory_lab.py`, with a private
`evaluation/secrets/protocol.yaml` and a public `evaluation/protocol.sample.yaml`.
The installed private default has 90 warmup days and 365 measurement days, for
a 455-day horizon. Replace its seeds for the project; the public sample is an
example for creating another protocol. To use another tool, edit the installed `evaluation/` files and
configure an appropriate metric catalog afterward.
See [evaluation runners](evaluation-runners.md) for the installed files and customization guidance.
Customize the runner for your execution environment, or configure
`subagents.evaluator.runner` to invoke another command. Init
preserves existing evaluation files. `project update` adds missing files under
`evaluation/` and preserves existing scripts and settings.

Initialization also installs six NVIDIA cuOpt workflow skills directly from
[NVIDIA/cuopt](https://github.com/NVIDIA/cuopt/tree/main/skills) using
`npx --yes skills@latest add NVIDIA/cuopt --skill ... --agent universal --yes`.
The skills cover installation, multi-objective exploration, numerical optimization
APIs and formulation, routing, and server APIs. Installation always targets the
shared `.agents/skills/` directory, regardless of the selected manager. Only
`claude-code` gets `.claude/skills -> ../.agents/skills` for native discovery;
`dcode` needs no Claude mapping. Existing conflicting paths are preserved and
reported as errors. No cuOpt skill contents are bundled in Inventory Agent.
Network access to npm and GitHub is required. An installer failure stops init
before staging or committing files. Run `npx skills update` from the generated
project to refresh installed upstream skills.

Initialization is additive and idempotent. It preserves existing files, merges
missing entries into valid JSON client configuration, appends a missing Arena
server to Codex TOML, and skips `uv init` when `pyproject.toml` already exists.
It also runs `uv add` to ensure the remote `inventory-lab`
dependency is present and reruns the upstream cuOpt skills installer. An existing `.gitignore`
is left unchanged; when absent, the packaged default is created.
An existing `AGENTS.md` is also left unchanged; when absent,
the packaged shared project guidance is created. Existing conflicting values are
preserved.

Without an existing `.git`, the command creates the project folders and selected
manager configuration and initializes a `main` branch. For a new or empty directory, it
stages the generated files and creates the first commit when Git user name and
email are configured; otherwise, it warns and leaves the files staged without
changing Git configuration. The
warning includes project-scoped commands for setting the missing values and
creating the commit. In a populated directory without `.git`, it preserves and
leaves all files unstaged for review. With an existing `.git`, it merges the
project files but runs no Git commands. Open the project with the selected
manager; the generated repository configuration points that manager
at Arena's MCP endpoint.

## MCP Tools

Managers connect through the project-installed MCP configuration.
Arena must be running before the manager calls its tools. A typical client
entry is:

```json
{
  "mcpServers": {
    "arena": {
      "url": "http://127.0.0.1:57341/mcp"
    }
  }
}
```

The endpoint's query tools are `list_experiments`, `list_experiment_metrics`,
`get_experiment`, `get_experiment_activity`, `get_experiment_messages`,
`list_subagents`, `get_subagent_status`, `get_subagent_job`,
`list_subagent_jobs`, and `list_pending_subagent_permissions`. Its mutation
tools are `create_experiment`, `update_experiment`, `delete_experiment`,
`add_experiment_message`, `move_experiment`, `block_experiment`,
`resolve_subagent_permission`, and `stop_subagent`. Call
`list_experiment_metrics` to discover the configured catalog. Use
`resolve_subagent_permission` only for the user's selected permission option.
Query and mutation tools retain `query` and `mutation` tags. Expected domain
errors return MCP tool errors.

### Move experiments

`move_experiment(experiment_id, column, message=None, message_id=None)` is the
only action that changes an experiment's column. It stops the experiment's
running work, adds the optional message to the conversation, clears any block,
and enters the column. Moving into the current column retries it. Arena then
advances the experiment when the run of its current column ends:

| Column | On entry | When its run completes | When its run fails |
| --- | --- | --- | --- |
| `DRAFT` | Starts a new experiment run: clears metrics, evaluation, and the return and rerun counts | — | — |
| `DEVELOP` | Clears metrics and evaluation, then starts the developer | Moves to Evaluate | Blocks Develop |
| `EVALUATE` | Clears metrics and evaluation, then starts a new evaluation attempt | Records the metrics and moves to Judge | Returns to Develop with the error |
| `JUDGE` | Requires metrics from this experiment run's evaluation, then starts the judge | Waits for the judge's move; reruns the judge once, then blocks Judge | Blocks Judge |
| `SUCCESS` | Requires metrics from this experiment run's evaluation, then finishes the experiment and keeps them | — | — |
| `FAIL` | Finishes the experiment and keeps its metrics | — | — |

A run that someone stopped, for example with `stop_subagent`, blocks its column
with the reason that it was stopped. A run that an Arena restart interrupted
says nothing about its work: Arena notes the restart in the conversation and
starts the column again, without using a return or a judge rerun. Automatic
returns to Develop, from failed evaluations and from the judge's feedback,
share one count per experiment run. After 3 returns, the next one fails the
experiment.

If a column's run fails before its turn, for example because its agent cannot
connect, the run ends as `FAIL` and the column's failure rule applies with the
cause: Develop and Judge are blocked, and Evaluate returns to Develop. If Arena
refuses to dispatch a column's run, for example because a path is invalid, it
blocks the experiment in that column with the reason, and the move still
succeeds. The response contains the experiment summary, the started job or
null, and a `message`: a reminder that Arena advances the experiment itself,
or, after a block, the blocked column and its reason. Repeating a move with the
same `message` and `message_id` returns the current state without moving
again, including after a block. To retry the column once the cause is
resolved, move it again with a new `message_id` or without a message. A move
while Arena is starting or shutting down returns a tool error and changes
nothing.

`block_experiment(experiment_id, reason)` stops the running work and holds
Develop, Evaluate, or Judge with the reason until the experiment is moved. To
stop one run, use `stop_subagent` with its run ID; stopping an experiment's current run blocks
its column. Arena notices, such as automatic returns, reruns, and blocks,
appear in the conversation with the author `arena`.

`add_experiment_message(experiment_id, content, message_id=None)`, like
`POST /api/experiments/{experiment_id}/messages`, adds a user message without
moving the experiment or stopping its work. The message always joins the
conversation. When the experiment's current run is live on an ACP agent whose
connection advertised `_meta.steering.supported`, Arena also sends the first
40,000 characters of the message into that run through the pre-standard
`_session/steering` extension with `idleBehavior: promptRequired`, and waits up
to 10 seconds for the answer. An accepted message means the adapter took it,
not that the agent has read it, so the agent also reads it with its history on
its next run. Arena never repeats a live message: a repeated `message_id`
returns the saved message without sending it again, and an unconfirmed delivery
is not retried. Steering never cancels the turn, starts a run, or moves the
experiment. A message saved while a move or block replaces or ends the run, or
before the run's turn starts, is not sent, and neither is one for an agent that
cannot be steered, such as the evaluation process. Judge runs are steered like
any ACP run. A message that was not delivered, whose delivery is unconfirmed,
or that made the agent start a turn Arena does not track adds an Arena notice;
an accepted or unsent message adds none. Arena checks the advertised
capability, not the adapter build, so an agent process that answers by starting
a turn is not steered again; the next run starts a new process.

The saved conversation contains user messages, worker final responses, judge
replies, and Arena notices. Each experiment keeps the same thread for the
developer, including after cancellation, interruption, or failure, and moving
it to Develop resumes that thread. When the agent cannot load the thread,
because it does not support loading sessions or rejects the load, Arena starts
a new session that receives recent history, and that session becomes the
experiment's developer thread. A resumed developer receives only messages
not already supplied to that thread, excluding its own previous final response.
Messages saved while the developer was running are included in its next turn,
including one that was also steered into that run.
After cancellation, interruption, or failure, Arena also replays that turn's
input because delivery may not have completed. Fresh threads, including every
judge run, receive recent history. Arena supplies at most 40,000 conversation
characters per invocation, preserving the latest user instruction and recent
whole messages where possible. An oversized instruction is explicitly
truncated. The full conversation remains available in the Dashboard.
Evaluation ignores conversation history and executes the configured project
runner.

Use the read-only `get_experiment_messages(experiment_id, offset=0, limit=40000)`
tool to read omitted text. `offset` and `limit` count characters in the complete
attributed transcript, from oldest to newest; `limit` must be between 1 and
40,000. Responses contain `text`, `offset`, `next_offset`, and
`total_characters`. Follow `next_offset` until it is null. Character pages allow
reading even a single oversized message in full. The HTTP equivalent is
`GET /api/experiments/{experiment_id}/messages?offset=0&limit=40000`.
MCP experiment detail queries return bounded `conversation` text. Experiment
and job listings omit saved histories; activity queries omit duplicate job
histories and raw responses. Use `get_subagent_job` for an individual run's final
response and the paginated reader for the complete experiment conversation.

Experiment summaries contain every experiment field plus `is_running` (any
live run of the experiment, including the judge's), `is_blocked`, and
`is_awaiting_approval`. The `block` field holds the blocked `stage`, `reason`,
and `created_at`; `current_run_id` names the run Arena waits for.
`get_experiment_activity` lists every run of the experiment as `jobs`, oldest
first.

The developer's assignment must include native development evaluation: smoke
checks and, where applicable under project guidance, a matched parent or
baseline comparison at an appropriate budget, using seeds separate from the
reserved official protocol and clearly labeling bounded checks. The developer
publishes the final candidate at `<run_dir_path>/policy-bundle/` and writes its
report before official evaluation starts. For Inventory Lab, this folder needs
`policy.py` exposing `load_policy(bundle_dir)`, plus its code, weights, and other
required assets. New folders need no authored manifest; legacy staged manifests
remain supported. Use real directories throughout the handoff's project-relative
path and contents, with regular files for every inference asset. Symlinks are
rejected even when their targets are inside the project. Export or copy the
selected files into this portable folder and stage them with the project's
Git LFS rules where applicable. Development must update this handoff before
completing; Arena does not infer the newest model from training outputs.

### REST API

The Dashboard moves experiments with
`POST /api/experiments/{experiment_id}/move` and a JSON body with `column` and
optional `message` and `message_id`. It returns the `experiment` summary and
the started `job`, which is null for Draft, Success, and Fail or when Arena
refused to dispatch the run. A refused run still returns 200, with the
experiment blocked in the target column and the reason in its `block`. Invalid
bodies return 422, missing experiments 404, and rejected moves 409 with the
reason under `detail`. Arena returns 503 only while it starts or shuts down;
that move changes nothing and can be repeated as is.

`GET /api/experiments/{experiment_id}` returns the experiment summary,
`messages`, `jobs` (every run of the experiment, oldest first),
`plan_markdown`, and `report_markdown`. In this response and in
`GET /api/subagent-jobs/{run_id}`, the run's `session_setup_failures` array
lists sanitized session setup failures in attempt order. Each entry includes
an `operation`, `category`, `summary`, `retryable` classification, and
`acp_code`, `http_status`, `transport_cause`, or `correlation_id` when available.

`GET /api/experiment-statuses` lists the columns in order: Draft, Develop,
Evaluate, Judge, Success, and Fail. Each
entry carries its stage's rules for the Dashboard: `subagent` (the entry it
runs, or null), `requires_evaluation`, `clears_results`, `resets_counters`, and
`terminal`.
`GET /api/subagent-execution` reports worker readiness. Its `ready` field
indicates whether all ACP workers can accept work based on their execution
location. Each entry in `agents` gives the worker's `name`, its startup-selected
`state` (`sandbox`, `host`, or `refused`), current `ready` status, and a `reason`
when OpenShell could not be used or the sandbox is currently unavailable. The
Board's column icons show the same information.
`/ready` succeeds once the API serves both MCP endpoints and Arena advances
experiments; it does not check agent processes. `/events` streams service
events, including `experiments.blocked` when an experiment is blocked.

### Evaluation

Arena starts an evaluation when a developer run completes, when the experiment
is moved to Evaluate, or again when an Arena restart interrupted the previous
attempt. Each attempt clears the experiment's metrics, gets a fresh ID and
output directory, and preserves previous receipts and job history. The
candidate is always `<run_dir_path>/policy-bundle/`; evaluation takes no input
paths or per-experiment settings, and a move message is recorded without
changing execution. To re-evaluate a finished experiment, move it to Evaluate;
it reaches Success again only through the judge or another move.

The default project adapter hashes the root `evaluation/` directory and policy
folder without interpreting tool-specific settings. Hash keys retain logical
project-relative filenames, and values identify the actual bytes read. The
top-level `policy-bundle/eval/` output tree is excluded,
as are `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, and `.cache`
directories and `.pyc`/`.pyo` files. A nested policy data folder named `eval`
remains an input. Candidate symlinks and aliases into generated output are
rejected. The native Inventory Lab loader's broader alias support does not
relax the default runner's portable handoff requirements.

Evaluation runs as code without an agent, model, or developer backend. It uses
the frozen candidate and writes artifacts without editing the report. Each
attempt writes `policy-bundle/eval/<request-id>/evaluation.json`.
The evaluation job returns the receipt JSON as its final message and retains the attempt details.

Only a valid official result supplies Arena metrics; development measurements
remain labeled development evidence. Read `list_experiment_metrics` for
configured keys and units. The judge reads the report independently; it must
exist but may leave official evaluation pending without copying final numbers.
Changes to policy assets, evaluation code, shared settings, or protocol require
a fresh evaluation.

### Evaluation runner

Project initialization installs `evaluation/run.sh` and its project adapter.
The root `evaluation/` directory owns shared settings, private protocol,
commands, and conversion into Arena's generic receipt. OpenShell worker
sandboxes omit `evaluation/secrets/`; the host evaluator reads the protocol.
The Inventory Lab script keeps
`SCENARIO`, `HORIZON`, `DEVICE`, `NUM_ENVS`, `POLICY_SEED`, and `PROTOCOL` as
constants passed to its adapter as CLI flags. There is no separate evaluator
config file. Preserve a project's existing settings when changing its execution
location. Add SSH, transfers, or Slurm in this script as needed. To select a
different command, edit the active Arena configuration:

```yaml
subagents:
  evaluator:
    type: process
    runner: [bash, evaluation/run.sh]
```

Restart Arena after configuration changes. Each attempt records its command;
existing attempts keep that command. Avoid editing the evaluation program or
policy assets while an attempt is queued or running.

Arena starts the runner from the project root with two appended arguments:

```text
bash evaluation/run.sh ABSOLUTE_RUN_DIRECTORY ABSOLUTE_SRC_DIRECTORY
```

The same paths are available as `ARENA_RUN_DIR` and `ARENA_SRC_DIR`.
`ARENA_EVALUATION_REQUEST_ID` identifies this attempt. Arena does not locate
candidate files, validate their format, compute hashes, or choose result paths.
Those responsibilities belong to the project script.

Write progress to stderr and print one JSON object to stdout as the final
response. Arena retains stdout unchanged as the evaluation job's response and
adds it to the experiment chat, with formatted JSON on success. On a nonzero
exit, the response and chat message include the exit code and captured stderr.
A zero exit completes the evaluation only when stdout is a JSON object
containing:

| Field | Meaning |
| --- | --- |
| `status` | `complete` for successful evaluation. |
| `request_id` | The supplied attempt ID. |
| `metrics` | Configured metric keys mapped to finite JSON numbers. |

Arena then checks the metrics against the catalog's keys and bounds, records
them on the experiment, and moves it to Judge. A failed run or a rejected
result returns the experiment to Develop with the reason; a stopped evaluation
blocks Evaluate, and one that an Arena restart interrupted runs again without
using a return. Additional JSON fields are project-owned
and remain in the saved job response. Arena reads only `status`, `request_id`,
and `metrics`. The default adapter also includes `schema_version`,
`result_path`, `input_hashes`, `artifacts`, and `metadata`; their formats and
validation belong to the runner.

The default `evaluation/evaluation_contract.py` helper locates `policy-bundle/`,
rejects symlinks, hashes policy and evaluation files, verifies they remain
unchanged during execution, and saves and prints `evaluation.json`. The Inventory
Lab adapter also writes `settings.json` and `native/` under
`policy-bundle/eval/<request-id>/`. These are editable project conventions.
SSH/Slurm staging, execution, collection, and cancellation belong in `run.sh`.
For remote execution, map both directory paths, preserve the attempt ID, collect
results locally, and forward only the final result JSON to stdout.

Arena saves stderr to `runs/<slug>/evaluation-<request-id>.log` and stdout to
`runs/<slug>/evaluation-<request-id>.response.txt`. It manages the local
process group and, after a restart, recovers the saved response of a process
whose exit it recorded, without replaying the command. Remote runners own
remote cancellation on `SIGTERM`; Arena allows two seconds before killing its
local process group. See [recovery](operations.md#permissions-and-recovery)
for interrupted attempts.

### Judge endpoint

`/mcp-judge/` serves only requests that carry the `X-Arena-Token` credential of
a live run, which Arena adds to judge and assistant sessions. Other requests receive HTTP 401,
and `/.well-known/` discovery paths receive 404 because the endpoint does not
use OAuth. The credential binds the run and its experiment, and every tool
works only on that experiment:

| Tool | Behavior |
| --- | --- |
| `get_experiment` | Read-only: the experiment with its recent conversation. |
| `get_experiment_messages` | Read-only: pages of the full conversation. |
| `get_subagent_job` | Read-only: one of the experiment's jobs, such as its evaluation. |
| `list_experiment_metrics` | Read-only: the configured metric catalog. |
| `move_experiment(experiment_id, column, message)` | Moves the experiment to `DEVELOP` with feedback, `SUCCESS`, or `FAIL`. |
| `block_experiment(experiment_id, reason)` | Blocks Judge until someone moves the experiment. |

A run may move or block only while it is the experiment's current run,
so its first move or block ends its authority. Its move to Develop counts as an
automatic return, except from Success or Fail. The assistant's assignment
permits only a move to Develop when the user requests work, leaving answers in
the finished column otherwise.

Credential lifetime is independent of session isolation. Arena issues a fresh
credential for each setup attempt, injects it on session creation or resume,
and revokes it when setup fails or the run ends, including cancellation and
shutdown. Every Arena-injected MCP endpoint receives this token header; the
manager endpoint at `/mcp/` ignores it and does not require authentication.
Only isolated sessions are deleted; an assistant's thread remains
available for the next message. OpenShell restricts judge and assistant network
access to `/mcp-judge/`. On the host, project and user MCP configuration can
still load independently of the endpoint Arena injects.

The [installed manager skill](../../inventory-arena/inventory_arena/project_template/.agents/skills/inventory-agent-manager/SKILL.md)
is the authoritative agent operating contract, including move and recovery
procedures. Use services and MCP tools rather than editing registry files.
