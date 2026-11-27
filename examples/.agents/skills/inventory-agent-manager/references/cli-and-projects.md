# CLI and Projects

## Invocation

Use the installed executable:

```bash
inventory-arena [COMMAND]
```

The executable replaces `inventory-agent`; service commands are at the root,
without an `arena` subgroup. The Python package and state paths are unchanged.

In a source checkout, preserve the target repository as the working directory:

```bash
uv run --project /absolute/path/to/retail-inventory-lab/inventory-arena inventory-arena [COMMAND]
```

Avoid `uv run --directory inventory-arena` when project scoping matters because it changes
the working directory.

## Commands

| Command | Behavior |
| --- | --- |
| `inventory-arena run` | Run Arena in the foreground. |
| `inventory-arena start` | Start project Arena in the background. |
| `inventory-arena restart` | Restart or start project Arena. |
| `inventory-arena stop` | Stop project Arena. |
| `inventory-arena logs [--tail N] [-f]` | Show or follow Arena logs. |
| `inventory-arena edit config` | Create, privately edit, and validate configuration. |
| `inventory-arena edit secrets` | Create, privately edit, and validate dotenv secrets. |
| `inventory-arena project init AGENT_TYPE... [PATH]` | Idempotently initialize a project and selected Arena MCP clients. |
| `inventory-arena project update` | Reinstall bundled guidance, add a missing evaluation runner, and verify detected harness MCP clients. |
| `inventory-arena project status [--json]` | Print an experiment board or JSON. |
| `inventory-arena status [--json]` | Query a running API for health and readiness. |

The edit commands honor `$EDITOR`, default to `vim`, validate private drafts,
and atomically replace active files only after validation. Never inspect or
populate secret values.

## Project Initialization

```bash
inventory-arena project init codex claude-code /path/to/project
```

Supported agent types are `codex`, `claude-code`, `dcode`, `opencode`, `zed`,
`cursor`, `gemini-cli`, and `vscode-copilot`. Initialization installs project
skills and guidance, standard experiment directories, evaluation scripts,
and the selected Arena MCP configuration:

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
Initialization installs the Lab adapter, the remote `inventory-lab` dependency,
and cuOpt workflow skills. To use another evaluation tool, edit the installed
`evaluation/` scripts and configure the project's metric catalog afterward.
The installed evaluation script is project-owned.
Init and update preserve an existing script; update adds it if missing.

Init and update add current Arena tool names to harness permission settings
without removing entries, so older projects may keep approvals for the removed
`dispatch_experiment`, `finish_experiment`, `cancel_experiment`,
`pause_experiment`, `restart_experiment`, `continue_experiment_job`,
`list_blocked_judge_items`, and `resume_judge_item` tools. They match no tool
and can be deleted.

Start Arena, then launch the selected external manager from the initialized
repository. Never place secret values in editor or MCP configuration.
