# inventory-agent

Arena service for inventory-lab experiments, operated with `inventory-arena`.

Inventory Agent owns experiment and subagent services, judge automation, the
Dashboard, API, and workflow MCP tools. An external manager connects through
the repository-installed Arena MCP configuration.

Start Arena from an initialized project:

```bash
inventory-arena start
```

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
