# CLI and Projects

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
| `inventory-agent` | Open interactive terminal chat. |
| `inventory-agent edit config` | Create, privately edit, and validate configuration. |
| `inventory-agent edit secrets` | Create, privately edit, and validate dotenv secrets. |
| `inventory-agent project init AGENT_TYPE [PATH]` | Idempotently initialize a project and selected Arena MCP client. |
| `inventory-agent project status [--json]` | Print an experiment board or JSON. |
| `inventory-agent project clear [--yes]` | Delete current project agent state after confirmation. |
| `inventory-agent aiq ...` | Operate the packaged local research backend. |
| `inventory-agent doctor [--json]` | Check configuration and runtime prerequisites. |
| `inventory-agent status [--json]` | Query a running API for health and readiness. |
| `inventory-agent acp` | Run the stdio ACP server. |
| `inventory-agent exec PROMPT...` | Run one prompt and exit. |
| `inventory-agent sandbox` | Open the manager's configured sandbox shell. |
| `inventory-agent session list` | List checkpoint threads. |
| `inventory-agent session open ID` | Open an existing thread. |
| `inventory-agent session remove ID` | Delete a thread. |

`exec` accepts prompt text on standard input when no prompt arguments are
provided and accepts `--thread-id ID` to continue a checkpoint thread.

`edit secrets` uses `AGENT_ENV_FILE` or the default
`~/.inventory-agent/.env`. It validates a private draft and atomically replaces
the active file only after validation. Never inspect or populate secret values.

`edit config` similarly uses `AGENT_CONFIG`, validates a private YAML draft
against the complete schema, and leaves the active configuration unchanged
until the draft is valid. Both edit commands honor `$EDITOR` arguments such as
`EDITOR="code --wait"`; a nonzero editor exit cancels the operation.

`project clear` removes the current repository's state beneath
`$AGENT_ROOT/projects/`, including sessions, experiments, subagent jobs, and
judge inbox state. It preserves the repository, user configuration, memory,
skills, and logs. Stop active Inventory Agent processes before clearing.

Use `acp` through an ACP client; it is a protocol over stdin/stdout, not an
interactive shell. Interactive, ACP, and `exec` processes start assistant
services and the HTTP API for their lifetime. `edit`, `doctor`, `status`,
`--help`, and `--version` do not. `sandbox` loads runtime configuration without
starting application services.

## Project Initialization and ACP Clients

Use project initialization as the canonical setup path:

```bash
inventory-agent project init codex /path/to/project
```

The agent type is `codex`, `claude-code`, `dcode`, `opencode`, `zed`, `cursor`,
`gemini-cli`, or `vscode-copilot`. The path defaults to `.` and may be missing,
empty, or populated.

Initialization installs these project skills:

```text
.agents/skills/inventory-agent-manager/
.agents/skills/inventory-policy-development/
.agents/skills/operate-inventory-agent/
.agents/skills/run-slurm-cluster/
.agents/skills/sequential-decision-analytics/
```

It also creates the selected MCP configuration, VS Code ACP Client files,
`.gitignore`, `AGENTS.md`, `pyproject.toml`, `uv.lock`, and standard experiment
directories. It installs `inventory-lab` from the canonical remote repository
into a local `.venv` without making the generated project a Python package.

The operation is additive and idempotent. It preserves existing skill files,
`AGENTS.md`, `.gitignore`, valid client settings, and populated project content.
When absent, the packaged `AGENTS.md` adds shared guidance and defaults
unspecified sessions to `inventory-agent-manager`.

Initialization writes Arena MCP configuration here:

| Agent type | MCP configuration |
| --- | --- |
| `codex` | `.codex/config.toml` |
| `claude-code`, `dcode` | `.mcp.json` |
| `opencode` | `opencode.json` |
| `zed` | `.zed/settings.json` |
| `cursor` | `.cursor/mcp.json` |
| `gemini-cli` | `.gemini/settings.json` |
| `vscode-copilot` | `.vscode/mcp.json` |

When `.git` is absent, initialization creates a `main` branch. It commits a new
or empty project only when effective Git user name and email are configured.
Otherwise it prints project-scoped setup commands without changing Git
configuration. Populated targets are left unstaged for review.

For VS Code, initialization recommends ACP Client and configures **Inventory
Lab** to run `inventory-agent acp`. Run **ACP: Connect to Agent**, select that
agent, and use the intended repository root. In remote windows, the extension
and executable must run in the same remote environment.

If the extension host cannot resolve the executable, use the absolute result of
`command -v inventory-agent` as its command. For a nondefault installation, add
only absolute, nonsecret `AGENT_CONFIG`, `AGENT_ENV_FILE`, or `AGENT_ROOT` paths
to the client environment. Never put secret values in editor configuration.
