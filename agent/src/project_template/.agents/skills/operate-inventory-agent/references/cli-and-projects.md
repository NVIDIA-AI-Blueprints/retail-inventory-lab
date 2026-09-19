# CLI and Projects

## Invocation

Use the installed executable:

```bash
inventory-agent [COMMAND]
```

In a source checkout, preserve the target repository as the working directory:

```bash
uv run --project /absolute/path/to/retail-inventory-lab/agent inventory-agent [COMMAND]
```

Avoid `uv run --directory agent` when project scoping matters because it changes
the working directory.

## Commands

| Command | Behavior |
| --- | --- |
| `inventory-agent arena run` | Run Arena in the foreground. |
| `inventory-agent arena start` | Start project Arena in the background. |
| `inventory-agent arena restart` | Restart or start project Arena. |
| `inventory-agent arena stop` | Stop project Arena. |
| `inventory-agent arena status` | Show project Arena process status. |
| `inventory-agent arena logs` | Show or follow Arena logs. |
| `inventory-agent edit config` | Create, privately edit, and validate configuration. |
| `inventory-agent edit secrets` | Create, privately edit, and validate dotenv secrets. |
| `inventory-agent project init AGENT_TYPE... [PATH]` | Idempotently initialize a project and selected Arena MCP clients. |
| `inventory-agent project update` | Reinstall bundled skills and `AGENTS.md`, then verify detected harness MCP clients. |
| `inventory-agent project status [--json]` | Print an experiment board or JSON. |
| `inventory-agent project clear [--yes]` | Delete current project Arena state after confirmation. |
| `inventory-agent aiq ...` | Operate the packaged local research backend. |
| `inventory-agent doctor [--json]` | Check configuration and runtime prerequisites. |
| `inventory-agent status [--json]` | Query a running API for health and readiness. |

The edit commands honor `$EDITOR`, default to `vim`, validate private drafts,
and atomically replace active files only after validation. Never inspect or
populate secret values.

`project clear` removes the current repository's experiments, subagent jobs,
and judge inbox state under `$AGENT_ROOT/projects/`. It preserves the repository,
shared configuration, secrets, and logs. Stop Arena before clearing.

## Project Initialization

```bash
inventory-agent project init codex claude-code /path/to/project
```

Supported agent types are `codex`, `claude-code`, `dcode`, `opencode`, `zed`,
`cursor`, `gemini-cli`, and `vscode-copilot`. Initialization installs project
skills and guidance, standard experiment directories, the remote
`inventory-lab` dependency, and the selected Arena MCP configuration:

| Agent type | MCP configuration |
| --- | --- |
| `codex` | `.codex/config.toml` |
| `claude-code`, `dcode` | `.mcp.json` |
| `opencode` | `opencode.json` |
| `zed` | `.zed/settings.json` |
| `cursor` | `.cursor/mcp.json` |
| `gemini-cli` | `.gemini/settings.json` |
| `vscode-copilot` | `.vscode/mcp.json` |

The operation is additive and idempotent. It preserves existing guidance,
skills, Git configuration, and client settings. For new empty repositories it
creates `main` and commits only when an effective Git identity exists.

Start Arena, then launch the selected external manager from the initialized
repository. Never place secret values in editor or MCP configuration.
