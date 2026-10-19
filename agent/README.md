# inventory-agent

Arena service for inventory-lab experiments, operated with `inventory-arena`.

Inventory Agent owns experiment and subagent services, judge automation, the
Dashboard, API, and workflow MCP tools. An external manager connects through
the repository-installed Arena MCP configuration.

Start Arena from an initialized project:

```bash
inventory-arena start
```

`start` and `restart` wait up to 45 seconds for API health and judge readiness.
An initialization exit returns an error with the log path. If readiness times
out, the PID remains recorded so `status`, `logs`, and `stop` can inspect or
stop the process.

The judge supports the declared DeepAgents dependency (`>=0.7.15`; the lockfile
selects `0.7.15`). DeepAgents removed the default todo middleware in `0.7.0`,
so its harness profile must not exclude that absent middleware. The judge's
tool allowlist restricts it to artifact reads, metric queries, and lifecycle
decisions; its general-purpose subagent remains disabled.

Arena serves the Dashboard and API at `http://127.0.0.1:57341` by default and
exposes workflow MCP tools at `http://127.0.0.1:57341/mcp`. Manage its detached
process with `inventory-arena logs`, `inventory-arena restart`, and
`inventory-arena stop`. Use `inventory-arena status` to check API health.

Stopping, restarting, and deleting experiments use in-page confirmation modals
that also work when the Dashboard is embedded in Coder. Choose Cancel or press
Escape to dismiss a confirmation without changing the experiment.

Configure and inspect an installed Inventory Agent with:

```bash
inventory-arena edit config
inventory-arena edit secrets
inventory-arena status
```

See `../docs/agent/getting-started.md` for installation and usage and
`../docs/agent/configuration.md` for configuration.
