# Operate Arena

Run service commands from the initialized project. One Arena process owns one
project. External managers connect to that process through MCP.

## Startup and Diagnostics

```bash
inventory-arena start
inventory-arena status
inventory-arena logs --tail 100
inventory-arena logs -f
```

`start` and `restart` wait up to 45 seconds for API health and judge readiness.
An initialization exit returns an error with the log path. On readiness timeout,
the process remains recorded: use `status` and `logs` to inspect it or `stop`
to stop it. `status --json` emits structured health and readiness information.

Use `inventory-arena run` to stream application and API logs to stdout while
also writing them to log files. `start` keeps the daemon's stdout detached and
reports readiness on stderr. A successful startup verifies service readiness;
a completed job reaching the judge provides the end-to-end model check. For
model errors, check the endpoint, model ID, credential-variable name, and
streaming/tool-calling support in the
[model reference](reference.md#custom-model-endpoints).

```bash
inventory-arena restart
inventory-arena stop
```

Restart after changing secrets or developer configuration. If the executable
is missing, restart your shell and inspect `uv tool dir --bin`.

## Dashboard Access

The default address is `http://127.0.0.1:57341/`. In remote VS Code, forward the
configured port from the **Ports** view and choose **Open in Browser** or
**Open in Preview**. The Dashboard supports forwarded subpaths such as
`/proxy/57341/`. Keep forwarded ports private: Arena exposes unauthenticated
mutation tools. Keep `api.port` and the manager MCP URL aligned.

## Change the Port

Update both Arena's configuration and your manager's MCP configuration. For
example, to move from port `57341` to `57342`:

1. Run `inventory-arena stop` from the project.
2. Run `inventory-arena edit config` and change `api.port` in the existing
   configuration (`~/.inventory-agent/config.yaml` by default, or `AGENT_CONFIG`):

   ```yaml
   api:
     host: 127.0.0.1
     port: 57342
   ```

3. Edit the project's manager MCP configuration below. Change the existing
   Arena server URL to `http://127.0.0.1:57342/mcp`, keeping the `/mcp` path.
   Update each manager configuration you use.

   | Manager | MCP configuration file |
   | --- | --- |
   | Codex | `.codex/config.toml` |
   | Claude Code / dcode | `.mcp.json` |
   | OpenCode | `opencode.json` |
   | Zed | `.zed/settings.json` |
   | Cursor | `.cursor/mcp.json` |
   | Gemini CLI | `.gemini/settings.json` |
   | VS Code Copilot | `.vscode/mcp.json` |

4. Run `inventory-arena start`, then `inventory-arena status` to check the new
   address. Reconnect or restart your manager so it reloads its MCP configuration.
   Open `http://127.0.0.1:57342/` for the Dashboard and update any port forwarding.

## Permissions and Recovery

An interrupted evaluation requires a fresh dispatch with a new request ID and
output directory under `policy-bundle/eval/<request-id>/`, preserving earlier
attempts. Dispatch uses only the experiment ID and `subagent="evaluator"`;
The default runner selects `<experiment.run_dir_path>/policy-bundle`. Evaluation processes
cannot be continued. Arena only retries pending work automatically when it
has not begun launching the runner. Active experiment work must finish or
stop before another job can continue. Evaluation executes the configured runner
as code and has no agent permission prompts. The runner must handle any remote
authentication noninteractively.

Each attempt writes stderr to `runs/<slug>/evaluation-<request-id>.log` and
stdout to `runs/<slug>/evaluation-<request-id>.response.txt`. Stdout becomes the
job's final message. A zero exit completes the process; finalizing the experiment
also requires the matching result JSON and metrics in that final message. Cancellation and shutdown
stop the owned local process group. A custom SSH or Slurm runner must handle
`SIGTERM` and cancel or clean up its remote work within the two-second grace
period before Arena forcibly kills the local group. Arena does not
reconnect to remote jobs after a restart. If Arena cannot verify ownership of
a surviving process, it reports the need for manual cleanup.

Codex and Claude Code developer presets default to asking for tool permissions.
A pending request pauses the job with **WAITING** status. Open its Dashboard
job dialog and choose one of the adapter's offered options. Resolving it returns
the job to **RUNNING**. Choices appear only while the job is pending, running, or
waiting; a request still unanswered when the job ended shows **Not resolved**.
See [configuration fields](reference.md#configuration-fields) for permission policies.

If judging blocks, open the experiment drawer, inspect the reason, and resolve
the underlying cause. Then choose **Rerun judge** to clear the durable block and
requeue judging. Your manager can also coordinate explicit recovery through MCP.
An interrupted developer job can be continued through the manager's recovery
workflow; pending or running jobs should be left to Arena.

To end active work, move the card to **Fail**. Arena cancels linked active jobs
and marks the experiment failed.
Move it to **Draft** to restart from any state: Arena stops active jobs and
clears the current evaluation request and metrics while preserving code,
reports, run artifacts, and job history. To move a card with the keyboard,
focus it and press **Space**, choose a destination with **Left/Right**, then
press **Enter** or **Space**; **Escape** cancels. **Delete** remains in the
experiment drawer for idle experiments; it removes the record and preserves
project artifacts and job history.

## LangSmith Tracing

To trace Arena's embedded judge, open `inventory-arena edit secrets` and add the
following values to the active secrets file (`~/.inventory-agent/.env` by
default, or the path selected by `AGENT_ENV_FILE`). Enter your LangSmith API key
in the editor, then run `inventory-arena restart` from the project. Arena loads
these variables at startup. When a completed job reaches the judge, inspect
its model and tool calls in the `inventory-arena` LangSmith project. External
managers and developer clients use their own tracing integrations. Set
`LANGSMITH_ENDPOINT` to your account's regional or self-hosted API URL if needed;
set `LANGSMITH_WORKSPACE_ID` when your key requires an explicit workspace.
See [LangSmith tracing setup](https://docs.langchain.com/langsmith/trace-with-langchain).

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<your-langsmith-api-key>
LANGSMITH_PROJECT=inventory-arena
```

## Logs and State

Application logs use `$AGENT_ROOT/logs/arena.log` by default. API logs use
`api.log`, `api.error.log`, and `api.access.log` in the same directory.
`AGENT_LOGS` overrides the directory. Application records include lifecycle
changes, job/experiment IDs, recovery decisions, and failures; they do not
intentionally log prompts, model responses, secrets, or full configuration.

Logs rotate at `logging.max_bytes`, retaining `logging.backup_count` backups
per file. Process-safe locks coordinate writers. Follow the stable base filename
with `tail -F`; do not also rotate these files with `logrotate`.

Registries persist JSON records and load them at startup. Use one writer per
project, and use supported CLI/MCP operations for changes. Stop Arena before
external state maintenance and restart it to load external changes. See
[paths](reference.md#paths-and-environment-variables) for storage locations.

`.arena/` is Git-trackable and contains prompts, responses, and pending workflow
state. Run activity logs in `.arena/subagents/activity/` are the exception: that
folder's own `.gitignore` keeps them out of Git. Each worktree has its own copy. Stop Arena before switching tracked state;
starting a copied checkout can resume pending judge work, while external worker
sessions remain backend-specific. The Slurm sync script excludes `.arena/`.
Earlier prerelease registries outside the project are not imported automatically;
Arena leaves them untouched. Legacy DiskCache databases are not read or migrated.

## Update or Remove

Rerun the [installer](getting-started.md#install) to update the CLI from `main`.
Then run `inventory-arena project update` in existing projects. It replaces
bundled skill directories and root `AGENTS.md`, preserves custom sibling skills,
installs `evaluation/run.sh` when missing, and verifies detected manager
MCP configurations. Existing evaluation scripts and their customizations are
preserved. Review local guidance before
updating. Refresh upstream cuOpt skills separately with `npx skills update`.

Remove the CLI with `uv tool uninstall inventory-arena`. Configuration, secrets,
logs, and project state remain on disk.
