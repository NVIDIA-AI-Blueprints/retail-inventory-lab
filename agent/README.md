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

Developer and judge workers run through ACP. Each review uses a fresh session
and defaults to the configured developer backend, including its authentication.
Set `judge.backend` to select a different ACP harness or model. The reviewer
returns a structured decision that Arena validates and applies through its
services. No separate embedded judge model or API key is required.

Arena serves the Dashboard and API at `http://127.0.0.1:8080` by default and
exposes workflow MCP tools at `http://127.0.0.1:8080/mcp`. Manage its detached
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
