# CLI and Operations

## Invocation

Use the installed executable:

```bash
inventory-agent [COMMAND]
```

In a source checkout, preserve the repository as the working directory while
selecting the agent project:

```bash
uv run --project /absolute/path/to/retail-inventory-lab/agent \
  inventory-agent [COMMAND]
```

Avoid `uv run --directory agent` when repository scoping matters because it
changes the working directory and can select a different project state root.
Only runtime, sandbox, and session commands require valid configuration.

## Commands

| Command | Behavior |
| --- | --- |
| `inventory-agent` | Open the interactive terminal chat. Use `/exit` or `/quit` to leave. |
| `inventory-agent edit config` | Create the default configuration when missing, then edit and validate a private draft. |
| `inventory-agent edit secrets` | Create default secret placeholders when missing, then edit and validate a private dotenv draft. |
| `inventory-agent project init [PATH]` | Create a standalone uv project, install Inventory Lab from Git, initialize Git when needed, and commit when identity is configured. |
| `inventory-agent project status [--json]` | Print a static ASCII experiment kanban board or its JSON representation. |
| `inventory-agent project clear [--yes]` | Confirm, then delete all agent state for the current project while preserving repository and user-scoped files. |
| `inventory-agent aiq install` | Install, start, validate, and enable the packaged local AIQ research backend. |
| `inventory-agent aiq start` | Start the installed AIQ backend and wait for healthy services. |
| `inventory-agent aiq restart` | Recreate AIQ containers, apply environment changes, and wait for healthy services. |
| `inventory-agent aiq stop` | Stop AIQ while preserving named data volumes. |
| `inventory-agent aiq uninstall` | Confirm, then remove the local deployment and all AIQ runtime data. |
| `inventory-agent aiq status` | Print Docker Compose status for the installed AIQ services. |
| `inventory-agent aiq logs [--follow] [--tail N]` | Print or follow AIQ service logs. |
| `inventory-agent doctor [--json]` | Check paths, configuration, secret presence, permissions, backends, and executables without starting services. |
| `inventory-agent status [--json]` | Query an already-running API and report health, readiness, Dashboard URL, and logs. |
| `inventory-agent --version` | Print the installed package version. |
| `inventory-agent acp` | Run the stdio ACP server for an ACP client such as acpx or an editor. |
| `inventory-agent exec PROMPT...` | Run one prompt, print the final response, and exit. |
| `inventory-agent exec --thread-id ID PROMPT...` | Continue a named checkpoint thread. |
| `inventory-agent sandbox` | Open an interactive shell with the manager's exact sandbox paths and environment. |
| `inventory-agent session list` | List checkpoint threads; `session ls` is an alias. |
| `inventory-agent session open ID` | Open interactive chat on an existing thread. |
| `inventory-agent session remove ID` | Delete a thread; `session rm` is an alias. |

`exec` also accepts prompt text on standard input when no prompt arguments are
provided:

```bash
printf '%s\n' 'Summarize experiments needing attention.' | \
  inventory-agent exec
```

`edit secrets` creates the default path selected by `AGENT_ENV_FILE`, or
`~/.inventory-agent/.env`, when missing, then copies it into a private
`/tmp` draft. It checks dotenv syntax, `KEY=VALUE` assignments, and duplicate
keys. Failures are inserted as comment headers before the editor reopens;
messages include key names and line numbers but never values. Empty values and
unknown keys remain valid. The active file is atomically replaced only after
validation. The command honors editor arguments such as
`EDITOR="code --wait"`.

`edit config` creates the default file when the path selected by `AGENT_CONFIG`
is missing, copies it into a private draft under `/tmp`, opens it with
`$EDITOR`, and validates both YAML syntax and the complete assistant schema.
Validation failures are inserted as comment headers before the editor reopens.
The active configuration is unchanged until a valid draft is atomically saved.
Exit the editor with a non-zero status to cancel.

`project clear` removes the current repository's directory under
`$AGENT_ROOT/projects/`, including manager and judge sessions, terminal input
history, experiments, subagent jobs, and judge inbox state. It does not modify
the repository, global configuration, global memory, global skills, or logs.
Stop active Inventory Agent processes for the project before clearing it.

## AIQ Research Backend

Use the CLI for the supported local AIQ deployment. Instruct the user to run
`inventory-agent edit secrets`, set `OPENROUTER_API_KEY` and `TAVILY_API_KEY`,
then run:

```bash
inventory-agent aiq install
```

Never request, inspect, print, or write the secret values. The install command
checks prerequisites, installs the packaged deployment, starts and validates
the services, and updates the researcher configuration. Tell the user to
restart Inventory Agent when installation finishes. Use the `aiq` lifecycle
commands from the command table for subsequent operations; do not run Docker
Compose directly or edit the application-owned deployment files.

Use `inventory-agent aiq uninstall` for a clean reset. It requires interactive
confirmation, removes containers, networks, named volumes, and managed AIQ
files, then disables the researcher. It preserves the user's `.env` and shared
Docker images. Tell the user that all AIQ job and checkpoint history will be
deleted before they confirm.

Use `acp` through an ACP client; it speaks a protocol over stdin/stdout and is
not an interactive shell command. A running interactive, ACP, or `exec` process
starts the assistant services, including the configured HTTP API. The API exists
only for that process's lifetime. `edit`, `doctor`, `status`, `--help`, and
`--version` do not start application services. `sandbox` loads runtime
configuration and opens the manager shell without starting application
services.

## VS Code and ACP Client

Use project initialization as the canonical repository and VS Code setup path:

```bash
inventory-agent project init /path/to/project
```

The path defaults to `.`, so an empty working directory can use:

```bash
inventory-agent project init
```

The target may be nonexistent, empty, or contain only `.git`. Reject a target
with any other existing content rather than overwriting it. Initialization
creates this project structure:

```text
.agents/skills/inventory-policy-development/
.agents/skills/run-slurm-cluster/
.vscode/extensions.json
.vscode/settings.json
.gitignore
AGENTS.md
pyproject.toml
uv.lock
configs/.gitkeep
plans/.gitkeep
reports/.gitkeep
runs/.gitkeep
src/.gitkeep
```

The command requires uv, creates a local `.venv`, and installs `inventory-lab`
from the canonical remote Git repository. The project remains a non-package
project: `src/` is experiment workspace content, not an installable local
package. Run its Python commands through `uv run` and keep shared dependencies
in the project-level `pyproject.toml`. Initialization explicitly disables
parent-workspace discovery and local project/workspace installation.

When `.git` is absent, the command requires Git, initializes a `main` branch,
and stages the generated files. It creates the initial commit only when both
the effective Git user name and email are configured. When either value is
missing, it prints a warning and leaves the files staged without changing Git
configuration. The warning prints project-scoped commands for configuring only
the missing values and creating the initial commit. When `.git` already exists,
it only creates the project files: it runs no Git commands and leaves the files
untracked for the user to review. Do not run the suggested commands for the
user; Git identity is their choice.

There is no separate VS Code installation command. Project initialization adds
the ACP Client extension recommendation and configures **Inventory Lab** as an
ACP Client agent using `inventory-agent acp`. Do not recreate or merge the
workspace JSON manually when `project init` is applicable.

VS Code will recommend ACP Client when the repository opens. If the recommendation
is not shown, give the user the
[ACP Client Marketplace page](https://marketplace.visualstudio.com/items?itemName=formulahendry.acp-client)
and tell them to install it from the Extensions view. In SSH, Dev Container, or
Codespaces windows, ensure ACP Client and `inventory-agent` operate in the
same remote environment.

If ACP Client cannot resolve the executable, obtain its absolute path with
`command -v inventory-agent` in the environment where the extension host runs
and use that path as `command` in `.vscode/settings.json`. Do not assume an
integrated shell and the extension host have identical `PATH` values.

The assistant uses its default configuration and secret paths without an
`env` block. For an explicitly selected nondefault installation, add only
absolute, nonsecret path variables such as `AGENT_CONFIG`, `AGENT_ENV_FILE`, or
`AGENT_ROOT` under the ACP Client agent's `env`. Never copy secret values there.

After saving settings, tell the user to run **ACP: Connect to Agent**, select
**Inventory Lab**, and use the intended repository root as the working
directory. ACP Client launches `inventory-agent acp`; do not
tell the user to start a separate interactive assistant process first.

## Dashboard and Health

Find the active YAML through `AGENT_CONFIG` and read its `api.host` and
`api.port`; do not print the complete configuration. The defaults are
`127.0.0.1` and `8080`. Check readiness before offering the Dashboard:

```bash
curl --fail http://127.0.0.1:8080/health
curl --fail http://127.0.0.1:8080/ready
```

Use the configured `api.host` and `api.port` when they differ. `/health` reports
process availability; `/ready` confirms the service has started accepting
connections. For wildcard bind hosts such as `0.0.0.0` or `::`, use
`localhost` in the browser URL.

Give the user a clickable Markdown link:

```markdown
[Open the Inventory Lab Dashboard](http://localhost:8080/)
```

Substitute the configured port. This link works directly for a local process
and is the best first attempt in a VS Code remote workspace, where automatic
port forwarding or the integrated browser's remote proxy may route it. The
assistant process must remain alive; the API ends when the interactive, ACP,
or one-shot process exits.

If a remote VS Code session does not resolve the link:

1. Tell the user to open the **Ports** view, choose **Forward a Port**, and
   enter the configured remote port.
2. Tell them to use **Open in Browser** or **Open in Preview** on that port.
3. Use the **Forwarded Address** that VS Code reports if providing another
   link. The local port can differ from the remote port, so never invent it.

In browser-based Codespaces, use the address generated by the Ports view rather
than a hand-written localhost URL. Keep Dashboard forwarding private. The API
does not provide an Internet-facing authentication boundary, so do not make the
port public or recommend binding it to an exposed interface.

A text-only agent cannot guarantee that a link opens inside VS Code or force a
port tunnel with a generic `vscode://` link. Guaranteed one-click routing needs
the VS Code or ACP client to call the extension API's `env.asExternalUri` or
`env.openExternal` for the remote HTTP URI and render the resolved link.

## Logs

The default log directory is `~/.inventory-agent/logs`:

```bash
tail -F ~/.inventory-agent/logs/assistant.log
tail -F ~/.inventory-agent/logs/api.error.log
tail -F ~/.inventory-agent/logs/api.access.log
```

- `assistant.log`: manager, experiment, subagent, lifecycle, and application
  records.
- `api.log`: general Uvicorn server records.
- `api.error.log`: Uvicorn errors and server lifecycle.
- `api.access.log`: HTTP requests and response status codes.

Honor `AGENT_LOGS` if set. Logs intentionally record stable identifiers,
statuses, failures, and event topics rather than prompts, responses, secrets,
payload bodies, or full configuration. Do not assume that removes all privacy
risk. Each base log rotates at configured `logging.max_bytes` and retains
`logging.backup_count` numbered backups. Rotation uses process-safe lock files;
do not also rotate these files with `logrotate`.

## External Scheduling

There is no assistant scheduling command or embedded cron service. Test the
exact one-shot command manually, then schedule it externally with an absolute
working directory and executable path.

Example crontab entry:

```cron
0 6 * * * cd /absolute/path/to/repository && /absolute/path/to/inventory-agent exec "Review inventory experiments and report anything requiring attention." >> /absolute/path/to/.inventory-agent/scheduled-runs.log 2>&1
```

Use `flock` or an equivalent lock when overlapping runs are unsafe. Cron uses a
minimal environment, so set `HOME`, `PATH`, `AGENT_ROOT`, or other required
variables explicitly.

For systemd, create a user `Type=oneshot` service with:

```ini
[Service]
Type=oneshot
WorkingDirectory=/absolute/path/to/repository
Environment=AGENT_ROOT=/home/user/.inventory-agent
ExecStart=/absolute/path/to/inventory-agent exec Review inventory experiments and report anything requiring attention.
```

Trigger it with a `.timer` unit. `Persistent=true` enables a catch-up activation
after a missed calendar run. Inspect executions with `systemctl --user status`
and `journalctl --user -u <service>`.

Scheduling a stable `--thread-id` intentionally accumulates conversation
context. Omit it when each scheduled run should be independent. Scheduler
success means the process exited; it does not prove the requested work achieved
its goal.
