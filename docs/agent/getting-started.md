# Install and Use Inventory Agent

Inventory Agent coordinates development agents through inventory-model
discovery. This guide covers installation, first-run setup, the CLI, VS Code,
and the Dashboard.

## Requirements

- macOS, Linux, or Windows with WSL2.
- `curl`, Git, and access to GitHub.
- Node.js with `npx` for ACP developer agents (installation offered if missing).

The installer asks before installing missing `uv` or Node.js/npm via nvm.
Prompts default to no and require a terminal; unattended runs must preinstall
these tools. nvm installs under your user account and may update your shell profile.
You do not need
to clone this repository or create a Python environment before installing.
Native Windows is not supported.

## Install From GitHub

Run:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
```

The installer:

1. Checks Git and offers to install Node.js LTS/npm via nvm if `npx` is missing.
2. Offers to install `uv` if missing. Each installation requires confirmation.
3. Installs the assistant from the `agent/` package on the repository's `main`
   branch with `uv tool install`.
4. Adds the uv tool directory to your shell configuration when necessary.

If the installer updates your `PATH`, restart the terminal before continuing.
Verify the command is available:

```bash
inventory-arena --version
```

The executable is now `inventory-arena`; service commands no longer use an
`arena` subgroup. The Python distribution remains `inventory-agent`, and
existing `AGENT_*` settings and `~/.inventory-agent` state paths are unchanged.

## Initialize an External Manager

If the assistant is not installed, run:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
```

Create a new project or add Inventory Agent to an existing repository:

```bash
inventory-arena project init codex claude-code /path/to/project
```

Leading arguments select one or more coding-agent MCP configurations. Supported values
are `codex`, `claude-code`, `dcode`, `opencode`, `zed`, `cursor`, `gemini-cli`,
and `vscode-copilot`. The path defaults to `.`. The command requires uv,
Git, and Node.js/npm (`npx`). It creates a standalone, non-package Python project with a local `.venv`,
`pyproject.toml`, and `uv.lock`.
It installs `inventory-lab` from the canonical remote Git repository without
installing the generated project, parent workspace members, or local folders.
Run project Python commands through `uv run` and keep shared dependencies in
the generated `pyproject.toml`. New projects include the
`inventory-agent-manager`, `inventory-policy-development`, `python-development`,
`run-slurm-cluster`, and `sequential-decision-analytics` skills under
`.agents/skills/`. The manager contract and its Arena lifecycle reference live
in `inventory-agent-manager`; the generated `AGENTS.md` defaults unspecified
sessions to that manager skill while keeping the detailed contract out of
always-loaded guidance.

The `.agents/skills/` directory is installed for every selected manager. For
`claude-code` and its `dcode` alias, initialization also creates
`.claude/skills -> ../.agents/skills` so Claude discovers the same skills.
The relative link remains valid when the project moves. Existing files,
directories, or links at `.claude/skills` that point elsewhere are preserved;
initialization reports a conflict rather than replacing them. Preserve custom
skills in `.agents/skills` and move the conflicting path before retrying.

Initialization also installs six NVIDIA cuOpt workflow skills directly from
[NVIDIA/cuopt](https://github.com/NVIDIA/cuopt/tree/main/skills) using
`npx --yes skills@latest add NVIDIA/cuopt --skill ... --agent ... --yes`.
The skills cover installation, multi-objective exploration, numerical optimization
APIs and formulation, routing, and server APIs. Installation is project-scoped,
targets the selected harnesses, and uses the CLI's default symlinks to share skill
files between harnesses. No cuOpt skill contents are bundled in Inventory Agent.
`dcode` uses the `claude-code` skill target; `vscode-copilot` uses `github-copilot`.
Network access to npm and GitHub is required. An installer failure stops init
before staging or committing files. Run `npx skills update` from the generated
project to refresh installed upstream skills.

Initialization is additive and idempotent. It preserves existing files, merges
missing entries into valid JSON client configuration, appends a missing Arena
server to Codex TOML, and skips `uv init` when `pyproject.toml` already exists.
It still runs `uv add` to ensure the remote `inventory-lab` dependency is
present and reruns the upstream cuOpt skills installer. An existing `.gitignore`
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
external manager; the generated repository configuration points that manager
at Arena's MCP endpoint.

## Configure Inventory Agent

Create or edit the active configuration:

```bash
inventory-arena edit config
```

See [Custom model endpoints](custom-model-endpoints.md) when using a provider,
model server, or base URL other than the default.

Create or edit its secret file:

```bash
inventory-arena edit secrets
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

## Start Arena

From the initialized repository, run:

```bash
inventory-arena start
```

Arena starts the API, Dashboard, MCP server, managed subagents, and internal
judge. The external manager configured by `project init` connects through MCP.
`start` and `restart` wait up to 45 seconds for API health and judge readiness
before reporting success. An initialization exit directs you to
`inventory-arena logs`. On a readiness timeout, the process remains recorded;
use `inventory-arena status` to check readiness and `inventory-arena logs -f`
to follow startup progress, or `inventory-arena stop` to stop it.

## Open the Dashboard in VS Code

The Dashboard uses the host and port under `api` in the active configuration.
The default address is:

[Open the Inventory Lab Dashboard](http://localhost:57341/)

Arena must be running. In a remote VS Code workspace, open the
**Ports** view and forward the configured remote port if VS Code does not do so
automatically. Then choose **Open in Browser** or **Open in Preview** and use the
forwarded address. Keep the forwarded port private. The Dashboard supports
forwarded subpaths such as code-server's `/proxy/57341/` URL.

Inspect a running service without starting another one:

```bash
inventory-arena status
inventory-arena status --json
```

## CLI Reference

| Command | Purpose |
| --- | --- |
| `inventory-arena run` | Start services, judge automation, Dashboard, and MCP in the foreground. |
| `inventory-arena start` | Start Arena as a detached process for the current project. |
| `inventory-arena restart` | Stop and replace the project's detached Arena process, or start it when stopped. |
| `inventory-arena stop` | Stop the project's detached Arena process. |
| `inventory-arena logs [--tail N] [-f]` | Show recent Arena entries from `arena.log`, or follow new entries. |
| `inventory-arena edit config` | Create, edit, and validate the active YAML configuration. |
| `inventory-arena edit secrets` | Create, edit, and validate the active dotenv file. |
| `inventory-arena project init AGENT_TYPE... [PATH]` | Initialize a project with the selected agents' Arena MCP configurations and Inventory Lab dependency. |
| `inventory-arena project update` | Reinstall bundled skills and `AGENTS.md`, then verify every detected harness MCP configuration. |
| `inventory-arena project status [--json]` | Print a static experiment kanban snapshot. |
| `inventory-arena project clear [-y]` | Delete the project's Arena state after confirmation; `-y` skips the prompt. |
| `inventory-arena status [--json]` | Inspect the running API and show Dashboard and log locations. |

Use `inventory-arena COMMAND --help` for command-specific options.

## External Managers

`inventory-arena project init` installs the Arena MCP configurations and shared
skills for the selected managers. Start a configured manager normally from the
initialized repository after Arena is running.

Run `inventory-arena project update` from an existing project after upgrading
the CLI. It replaces Inventory Agent's bundled skill directories and root
`AGENTS.md`, preserves custom sibling skills, and verifies every supported
harness configuration it detects.

Updates also create a missing `.claude/skills` link when a Claude-compatible
harness is detected, using the same conflict checks as initialization.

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

Remove the executable using the unchanged Python distribution name:

```bash
uv tool uninstall inventory-agent
```

Uninstalling the tool does not delete configuration, secrets, logs, or project
state under `~/.inventory-agent`.

## Troubleshooting

- Use `inventory-arena run` instead of `start` to see foreground startup errors.
- Run `inventory-arena status` when the Dashboard is unavailable.
- Run `inventory-arena logs --tail 100` for application lifecycle failures;
  add `-f` to follow new entries. API log files are in the same log directory.
- Restart Arena after changing secrets or subagent configuration.
- If the executable is missing, restart the shell and inspect `uv tool dir
  --bin`.
