# inventory-agent

Arena service for inventory-lab experiments.

Inventory Agent owns experiment and subagent services, judge automation, the
Dashboard, API, and workflow MCP tools. An external manager connects through
the repository-installed Arena MCP configuration.

Start Arena from an initialized project:

```bash
inventory-agent arena start
```

Arena serves the Dashboard and API at `http://127.0.0.1:8080` by default and
exposes workflow MCP tools at `http://127.0.0.1:8080/mcp`. Manage its detached
process with `inventory-agent arena status`, `inventory-agent arena logs`,
`inventory-agent arena restart`, and `inventory-agent arena stop`.

Configure and inspect an installed Inventory Agent with:

```bash
inventory-agent edit config
inventory-agent edit secrets
inventory-agent doctor
inventory-agent status
```

See `../docs/agent/getting-started.md` for installation and usage and
`../docs/agent/configuration.md` for configuration.
