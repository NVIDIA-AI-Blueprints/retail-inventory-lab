# inventory-agent

ACP-backed Inventory Agent for inventory-lab.

Inventory Agent runs as two cooperating applications:

- **Arena** owns experiment and subagent services, judge automation, the
  Dashboard, API, and workflow MCP tools.
- **Assistant** owns the conversational manager agent and its TUI, ACP, and
  one-shot frontends.

Start both from an initialized project:

```bash
inventory-agent arena start
inventory-agent
```

Arena serves the Dashboard and API at `http://127.0.0.1:8080` by default and
exposes workflow MCP tools at `http://127.0.0.1:8080/mcp`. Manage its detached
process with `inventory-agent arena status`, `inventory-agent arena logs`,
`inventory-agent arena restart`, and `inventory-agent arena stop`.

Configure and inspect an installed Inventory Agent with:

```bash
inventory-agent edit config
inventory-agent edit memory
inventory-agent edit secrets
inventory-agent doctor
inventory-agent status
```

See `../docs/agent/getting-started.md` for installation and usage and
`../docs/agent/configuration.md` for configuration.
