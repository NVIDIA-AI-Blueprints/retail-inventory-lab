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

To use the embedded judge, set `judge.type: deepagents` and configure
`judge.model` and any required provider credentials. The DeepAgents judge
(`>=0.7.21`; lockfile `0.7.21`) allows only artifact reads, metric queries, and
lifecycle decisions; its general-purpose subagent is disabled. DeepAgents
removed its default todo middleware in `0.7.0`, so the judge's harness profile
must not exclude that absent middleware.

Arena serves the Dashboard and API at `http://127.0.0.1:57341` by default and
exposes workflow MCP tools at `http://127.0.0.1:57341/mcp`. Manage its detached
process with `inventory-arena logs`, `inventory-arena restart`, and
`inventory-arena stop`. Use `inventory-arena status` to check API health.

Configure and inspect an installed Inventory Agent with:

```bash
inventory-arena edit config
inventory-arena edit secrets
inventory-arena status
```

See `../docs/agent/getting-started.md` for installation and usage and
`../docs/agent/configuration.md` for configuration.
