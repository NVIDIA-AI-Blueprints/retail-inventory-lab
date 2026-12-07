# Operate Arena

Run service commands from the initialized project. One Arena process owns one
project. Your manager (the coding agent you use directly) connects through MCP.

## Startup and Diagnostics

```bash
inventory-arena start
inventory-arena status
inventory-arena logs --tail 100
inventory-arena logs -f
```

`start` and `restart` wait up to 15 minutes for API health and readiness.
They immediately print the project directory and application log path to stderr.
During startup, they show application milestones (configuration, sandbox
preparation, service construction, API startup, and readiness) and repeat the
current phase with elapsed time every five seconds while waiting. Updates are
plain lines, including when output is redirected. A fast startup can report
several milestones together on the next poll. Success prints the Dashboard URL
and total startup time; stdout remains empty.

Arena first waits for any [OpenShell sandboxes](reference.md#openshell-sandboxes)
it creates, and a first sandbox can wait for an image download.
Arena is ready once the API serves its manager and judge MCP endpoints and
experiments advance automatically; readiness does not start or check agent
processes. Any daemon exit before readiness is a CLI failure, even when its
process exit code is zero. The error includes the last startup phase, elapsed
time, process exit code, log path, and up to eight lines from the latest
application error written since launch (or recent log lines when no error was
logged). Error context is retained through shutdown logging. Application logs
are shared across projects, so the excerpt can include concurrent activity;
milestone progress is filtered by PID.
Missing or unreadable logs do not stop readiness checks.

On readiness timeout, a still-running process remains recorded. The error
names the last phase and gives `status`, `logs -f`, and `stop` commands to run
from the project directory. `status --json` emits structured health and
readiness information. Startup progress does not change the timeout or verify
that an agent can complete a model turn.

Use `inventory-arena run` to stream application and API logs to stdout while
also writing them to log files. `start` keeps the daemon's stdout detached and
reports readiness on stderr. Arena launches each ACP agent when its first run
starts, so the first developer or judge run provides the end-to-end check of
that agent's command, credentials, and model. A run whose agent cannot start
fails with the agent's error, and its stage's failure rule names it; the default judge also requires HTTP MCP
support and network access for `npx` to download its adapter. If an agent
process exits or loses its connection, the runs it was serving fail, and Arena
starts the process again for the next run.

On startup, Arena validates its records and reconciles runs left by the
previous process. It then applies the stage rule of each experiment whose
current run ended while Arena was stopped, and starts each agent stage left
without a run, such as one whose start a shutdown interrupted. A record that
fails validation stops startup.

```bash
inventory-arena restart
inventory-arena stop
```

Restart after changing secrets or subagent configuration. If the executable
is missing, restart your shell and inspect `uv tool dir --bin`.

## Dashboard Access

The default address is `http://127.0.0.1:57341/`. In remote VS Code, forward the
configured port from the **Ports** view and choose **Open in Browser** or
**Open in Preview**. The Dashboard supports forwarded subpaths such as
`/proxy/57341/`. Keep forwarded ports private: Arena exposes unauthenticated
manager tools. Keep `api.port` and the manager MCP URL aligned.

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

Judge sessions receive the judge endpoint on the new port automatically.

## Permissions and Recovery

Codex and Claude Code developer presets default to asking for tool permissions.
A pending request pauses the job with **WAITING** status. Open its Dashboard
job dialog and choose one of the adapter's offered options. Resolving it returns
the job to **RUNNING**. Choices appear only while the job is pending, running, or
waiting; a request still unanswered when the job ended shows **Not resolved**.
The default judge never asks: Arena approves its calls to Arena's judge tools
and declines every other request that needs approval. See
[ACP options](reference.md#acp-options) for permission policies.

When a stage's run fails, Arena applies that stage's rule: Develop and Judge
are blocked, and a failed evaluation returns the experiment to Develop with the
error, within the limit of three returns per experiment run. Stopping a stage's
current run blocks that stage. A run whose agent fails to connect fails like
any other run, with the agent's error in the block or return reason. If Arena
refuses to dispatch a run, for example because a path is invalid, it blocks the
stage, and the move that entered it still completes and reports the block. A blocked card shows the stage and reason.
Resolve the underlying cause, then retry the stage by dragging the card onto
its own column or choosing **Retry** in the experiment drawer; your manager can
do the same with `move_experiment`. Moving the experiment to any other column
also clears the block.

To end active work, move the card to **Fail**, or to **Success** when the goal
was met. Move it to **Draft** to pause: Arena stops active work, clears the
metrics and current evaluation, and starts a new experiment run with fresh
return and rerun limits, while preserving code, reports, run artifacts,
and job history. To move a card with the keyboard, focus it and press
**Space**, choose a destination with **Left/Right**, then press **Enter** or
**Space**; **Escape** cancels. **Delete** remains in the experiment drawer for
idle experiments; it removes the record and preserves project artifacts and job
history.

After a restart, Arena marks the runs that were pending or in progress as
interrupted, notes this in each experiment's conversation, and starts their
stages again without using a return or a judge rerun. The developer continues
its experiment's thread and receives the interrupted turn's input again, an
evaluation starts a new attempt, and the judge starts a fresh review. An
evaluation that had already exited is recovered from its saved output instead.
Arena never replays a submitted command, never resumes an isolated judge
session, and never reconnects to remote jobs. An evaluation process that
outlived a crashed Arena is left to finish on its own; it writes only to its
own attempt's files.

Evaluation executes the configured runner as code and has no agent permission
prompts. The runner must handle any remote authentication noninteractively.
Each attempt gets a new request ID and output directory under
`policy-bundle/eval/<request-id>/`, preserving earlier attempts. Each attempt
writes stderr to `runs/<slug>/evaluation-<request-id>.log` and stdout to
`runs/<slug>/evaluation-<request-id>.response.txt`. Stdout becomes the job's
final message; a zero exit completes the evaluation only when it is the
matching result JSON with valid metrics. Cancellation and shutdown stop the
owned local process group. A custom SSH or Slurm runner must handle `SIGTERM`
and cancel or clean up its remote work within the two-second grace period
before Arena forcibly kills the local group.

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

`.arena/` is Git-trackable and contains prompts, responses, and experiment
state. Run activity logs in `.arena/subagents/activity/` are the exception: that
folder's own `.gitignore` keeps them out of Git. Each worktree has its own copy.
Stop Arena before switching tracked state; starting a copied checkout
reconciles its runs and continues its experiments, while external worker
sessions remain backend-specific. The Slurm sync script excludes `.arena/`.

## Update or Remove

Rerun the [installer](getting-started.md#install) to update the CLI from `main`.
Then run `inventory-arena project update` in existing projects. It replaces
bundled skill directories and root `AGENTS.md`, preserves custom sibling skills,
installs `evaluation/run.sh` when missing, and verifies detected manager
MCP configurations. Existing evaluation scripts and their customizations are
preserved. Review local guidance before
updating. Refresh upstream cuOpt skills separately with `npx skills update`.
When Arena runs agents in OpenShell sandboxes, run `inventory-arena sandbox pull`
after updating OpenShell to fetch the newest sandbox image, then restart Arena.

Remove the CLI with `uv tool uninstall inventory-arena`. Configuration, secrets,
logs, and project state remain on disk.
