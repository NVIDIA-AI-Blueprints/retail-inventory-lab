# Install and Use Inventory Agent

Inventory Agent coordinates research and development agents through
inventory-model discovery. This guide covers installation, first-run setup, the
CLI, VS Code, the Dashboard, and optional
[AIQ](https://build.nvidia.com/nvidia/aiq) research.

## Requirements

- macOS, Linux, or Windows with WSL2.
- `curl` and access to GitHub.
- Docker Compose only if you want to enable
  [AIQ](https://build.nvidia.com/nvidia/aiq) research.

The installer provides `uv` when it is not already available. You do not need
to clone this repository or create a Python environment before installing.
Native Windows is not supported.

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

## Initialize an External Manager

If the assistant is not installed, run:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
```

Create a new project or add Inventory Agent to an existing repository:

```bash
inventory-agent project init codex claude-code /path/to/project
```

Leading arguments select one or more coding-agent MCP configurations. Supported values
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

Without an existing `.git`, the command creates the project folders and selected
manager configuration and initializes a `main` branch. For a new or empty directory, it
stages the generated files and creates the first commit when Git user name and
email are configured; otherwise, it warns and leaves the files staged without
changing Git configuration. The
warning includes project-scoped commands for setting the missing values and
creating the commit. In a populated directory without `.git`, it preserves and
leaves all files unstaged for review. With an existing `.git`, it merges the
project files but runs no Git commands. Open the project with the selected
external manager; the generated repository configuration points that manager
at Arena's MCP endpoint.

## Configure Inventory Agent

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

The configuration and secret commands create their default file when it does not exist. They use
`$EDITOR`, default to `vim`, validate a private temporary draft, and replace the
active file only after validation succeeds. Enter secret values in the editor,
never in chat.

The default files are:

```text
~/.inventory-agent/config.yaml
~/.inventory-agent/.env
```

`AGENT_CONFIG` and `AGENT_ENV_FILE` can select different files. See the
[configuration reference](configuration.md) for the complete schema, path
rules, and environment variables.

Check the installation without starting services:

```bash
inventory-agent doctor
```

The default output is designed for people. Automation should use:

```bash
inventory-agent doctor --json
```

## Start Arena

From the initialized repository, run:

```bash
inventory-agent arena start
```

Arena starts the API, Dashboard, MCP server, managed subagents, and internal
judge. The external manager configured by `project init` connects through MCP.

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
backend and PostgreSQL, then updates the active `AGENT_CONFIG`. Restart Arena
afterward so research requests use the configured backend.

Use `inventory-agent aiq status`, `start`, `restart`, `stop`, `uninstall`, and `logs` for routine
operations. Advanced endpoint and role-specific key overrides are documented as
comments in `~/.inventory-agent/.env`.

## Open the Dashboard in VS Code

The Dashboard uses the host and port under `api` in the active configuration.
The default address is:

[Open the Inventory Lab Dashboard](http://localhost:8080/)

Arena must be running. In a remote VS Code workspace, open the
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
| `inventory-agent arena run` | Start services, judge automation, Dashboard, and MCP in the foreground. |
| `inventory-agent arena start` | Start Arena as a detached process for the current project. |
| `inventory-agent arena restart` | Stop and replace the project's detached Arena process, or start it when stopped. |
| `inventory-agent arena stop` | Stop the project's detached Arena process. |
| `inventory-agent arena status` | Show the Arena PID and launch directory. |
| `inventory-agent arena logs` | Show recent Arena entries from `arena.log`. |
| `inventory-agent edit config` | Create, edit, and validate the active YAML configuration. |
| `inventory-agent edit secrets` | Create, edit, and validate the active dotenv file. |
| `inventory-agent project init AGENT_TYPE... [PATH]` | Initialize a project with the selected agents' Arena MCP configurations and Inventory Lab dependency. |
| `inventory-agent project update` | Reinstall bundled skills and `AGENTS.md`, then verify every detected harness MCP configuration. |
| `inventory-agent project status [--json]` | Print a static experiment kanban snapshot. |
| `inventory-agent doctor [--json]` | Check configuration, paths, secrets, permissions, and subagents. |
| `inventory-agent status [--json]` | Inspect the running API and show Dashboard and log locations. |

Use `inventory-agent COMMAND --help` for command-specific options.

## External Managers

`inventory-agent project init` installs the Arena MCP configurations and shared
skills for the selected managers. Start a configured manager normally from the
initialized repository after Arena is running.

Run `inventory-agent project update` from an existing project after upgrading
the CLI. It replaces Inventory Agent's bundled skill directories and root
`AGENTS.md`, preserves custom sibling skills, and verifies every supported
harness configuration it detects.

For source development in VS Code, install the workspace and launch the module
from the integrated terminal:

```bash
uv sync --directory agent --extra dev
uv run --directory agent python -m inventory_agent.cli --help
```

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
- Read `~/.inventory-agent/logs/arena.log` for application lifecycle
  failures and the API log files in the same directory for server failures.
- Restart Arena after changing secrets or subagent configuration.
- If the executable is missing, restart the shell and inspect `uv tool dir
  --bin`.
