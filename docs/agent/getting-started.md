# Install and Use Inventory Agent

Inventory Agent coordinates research and development agents through
inventory-model discovery. This guide covers installation, first-run setup, the
CLI, VS Code, the Dashboard, and optional
[AIQ](https://build.nvidia.com/nvidia/aiq) research.

## Requirements

- macOS, Linux with `bubblewrap`, or Windows with WSL2 and `bubblewrap`.
- `curl` and access to GitHub.
- Docker Compose only if you want to enable
  [AIQ](https://build.nvidia.com/nvidia/aiq) research.

The installer provides `uv` when it is not already available. You do not need
to clone this repository or create a Python environment before installing.
Inventory Agent uses macOS Seatbelt directly on macOS and bubblewrap on Linux
and WSL2. Native Windows and WSL1 are not supported.

## Install From GitHub

Run:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
```

The installer:

1. Installs `uv` when necessary.
2. Installs the assistant from the `agent/` package on the repository's `main`
   branch with `uv tool install`.
3. Adds the uv tool directory to your shell configuration when necessary.
4. Checks for Docker Compose and warns when it is unavailable.

If the installer updates your `PATH`, restart the terminal before continuing.
Verify the command is available:

```bash
inventory-agent --version
```

## Use With VS Code and ACP Client

If the assistant is not installed, run:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
```

Create a new project or add Inventory Agent to an existing repository:

```bash
inventory-agent project init codex /path/to/project
```

The first argument selects the coding-agent MCP configuration. Supported values
are `codex`, `claude-code`, `dcode`, `opencode`, `zed`, `cursor`, `gemini-cli`,
and `vscode-copilot`. The path defaults to `.`. The command requires uv and
creates a standalone, non-package Python project with a local `.venv`,
`pyproject.toml`, and `uv.lock`.
It installs `inventory-lab` from the canonical remote Git repository without
installing the generated project, parent workspace members, or local folders.
Run project Python commands through `uv run` and keep shared dependencies in
the generated `pyproject.toml`. New projects include the
`inventory-agent-manager`, `inventory-policy-development`, `operate-inventory-agent`,
`run-slurm-cluster`, and `sequential-decision-analytics` skills under
`.agents/skills/`. The manager contract and its Arena lifecycle reference live
in `inventory-agent-manager`; the generated `AGENTS.md` defaults unspecified
sessions to that manager skill while keeping the detailed contract out of
always-loaded guidance.

Initialization is additive and idempotent. It preserves existing files, merges
missing entries into valid JSON client configuration, appends a missing Arena
server to Codex TOML, and skips `uv init` when `pyproject.toml` already exists.
It still runs `uv add` to ensure the remote `inventory-lab` dependency is
present. An existing `.gitignore` is left unchanged; when absent, the packaged
default is created. An existing `AGENTS.md` is also left unchanged; when absent,
the packaged shared project guidance is created. Existing conflicting values are
preserved.

Without an existing `.git`, the command creates the project folders and VS Code
configuration and initializes a `main` branch. For a new or empty directory, it
stages the generated files and creates the first commit when Git user name and
email are configured; otherwise, it warns and leaves the files staged without
changing Git configuration. The
warning includes project-scoped commands for setting the missing values and
creating the commit. In a populated directory without `.git`, it preserves and
leaves all files unstaged for review. With an existing `.git`, it merges the
project files but runs no Git commands. Open the project in VS Code
and install the recommended
[ACP Client](https://marketplace.visualstudio.com/items?itemName=formulahendry.acp-client)
extension when VS Code prompts.

Do not place model credentials in `acp.agents.env`; the assistant loads its
own private secret file. If ACP Client cannot find the command, run `command -v
inventory-agent` in the integrated terminal and use that absolute path as
`command` in `.vscode/settings.json`.

Run **ACP: Connect to Agent**, select **Inventory Lab**, and use the repository
root as the working directory. ACP Client launches
`inventory-agent acp`; do not start a separate assistant process first.

In a remote SSH, Dev Container, or Codespaces window, install and configure the
assistant in the same remote environment where ACP Client launches commands.

## Configure the Assistant

Create or edit the active configuration:

```bash
inventory-agent edit config
```

See [Custom model endpoints](custom-model-endpoints.md) when using a provider,
model server, or base URL other than the default.

Create or edit its secret file:

```bash
inventory-agent edit secrets
```

Edit persistent user-profile memory and instructions:

```bash
inventory-agent edit memory
```

The configuration and secret commands create their default file when it does not exist. They use
`$EDITOR`, default to `vim`, validate a private temporary draft, and replace the
active file only after validation succeeds. Enter secret values in the editor,
never in chat.

The memory command creates `~/.inventory-agent/AGENTS.md` when missing and
opens it directly with the same editor.

The default files are:

```text
~/.inventory-agent/config.yaml
~/.inventory-agent/.env
```

`AGENT_CONFIG` and `AGENT_ENV_FILE` can select different files. See the
[configuration reference](configuration.md) for the complete schema, path
rules, and environment variables.

Check the installation without starting the assistant:

```bash
inventory-agent doctor
```

The default output is designed for people. Automation should use:

```bash
inventory-agent doctor --json
```

## Start the Assistant

From the repository the assistant should operate on, run:

```bash
inventory-agent
```

The terminal chat client starts the assistant, its local API, and the
Dashboard. Stop it with `Ctrl-C`.

Run one prompt without opening interactive chat:

```bash
inventory-agent exec "Review the current inventory experiments."
```

Continue a specific saved conversation:

```bash
inventory-agent exec \
  --thread-id THREAD_ID \
  "Continue the inventory review."
```

## Enable [AIQ](https://build.nvidia.com/nvidia/aiq) Research

[AIQ](https://build.nvidia.com/nvidia/aiq) is optional and the researcher is
disabled in the default configuration.
Docker Compose must be installed before enabling it.

Configure `OPENROUTER_API_KEY` and `TAVILY_API_KEY`, then install the packaged
deployment:

```bash
inventory-agent edit secrets
inventory-agent aiq install
```

The command starts and validates the [AIQ](https://build.nvidia.com/nvidia/aiq)
backend and PostgreSQL, then updates the active `AGENT_CONFIG`. Restart
Inventory Agent afterward so research requests flow through the configured
subagent manager.

Use `inventory-agent aiq status`, `start`, `restart`, `stop`, `uninstall`, and `logs` for routine
operations. Advanced endpoint and role-specific key overrides are documented as
comments in `~/.inventory-agent/.env`.

Ask it to resume the installation. Restart the assistant again when it reports
that the researcher configuration has been enabled.

## Open the Dashboard in VS Code

The Dashboard uses the host and port under `api` in the active configuration.
The default address is:

[Open the Inventory Lab Dashboard](http://localhost:8080/)

The assistant must be running. In a remote VS Code workspace, open the
**Ports** view and forward the configured remote port if VS Code does not do so
automatically. Then choose **Open in Browser** or **Open in Preview** and use the
forwarded address. Keep the forwarded port private. The Dashboard supports
forwarded subpaths such as code-server's `/proxy/8080/` URL.

Inspect a running service without starting another one:

```bash
inventory-agent status
inventory-agent status --json
```

## CLI Reference

| Command | Purpose |
| --- | --- |
| `inventory-agent` | Start interactive terminal chat. |
| `inventory-agent acp` | Start the ACP server for VS Code, acpx, or another ACP client. |
| `inventory-agent arena run` | Start core services, judge automation, Dashboard, and MCP without a manager agent. |
| `inventory-agent arena start` | Start Arena as a detached process for the current project. |
| `inventory-agent arena restart` | Stop and replace the project's detached Arena process, or start it when stopped. |
| `inventory-agent arena stop` | Stop the project's detached Arena process. |
| `inventory-agent arena status` | Show the Arena PID and launch directory. |
| `inventory-agent arena logs` | Show recent Arena entries from `arena.log`. |
| `inventory-agent exec PROMPT` | Run one prompt and exit. |
| `inventory-agent sandbox` | Open an interactive shell inside the manager's Seatbelt or bubblewrap sandbox. |
| `inventory-agent edit config` | Create, edit, and validate the active YAML configuration. |
| `inventory-agent edit memory` | Create or edit persistent user-profile instructions in `AGENTS.md`. |
| `inventory-agent edit secrets` | Create, edit, and validate the active dotenv file. |
| `inventory-agent project init AGENT_TYPE [PATH]` | Idempotently initialize or update a project with the selected agent's Arena MCP configuration and Inventory Lab dependency. |
| `inventory-agent project status [--json]` | Print a static experiment kanban snapshot. |
| `inventory-agent doctor [--json]` | Check configuration, paths, secrets, permissions, and subagents. |
| `inventory-agent status [--json]` | Inspect the running API and show Dashboard and log locations. |
| `inventory-agent session ls` | List saved conversations. |
| `inventory-agent session open THREAD_ID` | Resume interactive chat for a saved conversation. |
| `inventory-agent session rm THREAD_ID` | Delete a saved conversation. |

Use `inventory-agent COMMAND --help` for command-specific options.

## ACP Clients and VS Code Debugging

Start the ACP server directly with:

```bash
inventory-agent acp
```

An ACP-compatible editor or client should launch that command from the target
repository. See the [acpx guide](acpx.md) for the checked-in acpx configuration
and the distinction between ACP client sessions and assistant conversations.
Clients that load a persisted assistant session receive its user and assistant
message history before the session is ready for another prompt.
Clients that support ACP session listing can discover persisted conversations
from the current repository's project database.

For source development in VS Code, install the workspace and launch the module
from the integrated terminal:

```bash
uv sync --directory agent --extra dev
uv run --directory agent python -m inventory_agent.cli
```

Add `"args": ["acp"]` to a `debugpy` module launch configuration when debugging
the ACP frontend.

## Update or Remove

Rerun the installer to replace the installed tool with the current version from
`main`:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
```

Remove the executable with:

```bash
uv tool uninstall inventory-agent
```

Uninstalling the tool does not delete configuration, secrets, logs, or project
state under `~/.inventory-agent`.

## Troubleshooting

- Run `inventory-agent doctor` first.
- Run `inventory-agent status` when the Dashboard is unavailable.
- Read `~/.inventory-agent/logs/assistant.log` for assistant lifecycle
  failures and the API log files in the same directory for server failures.
- Restart the assistant after changing secrets or subagent configuration.
- If the executable is missing, restart the shell and inspect `uv tool dir
  --bin`.
