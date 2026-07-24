# inventory-agent

ACP-backed Inventory Agent for inventory-lab.

The application also serves its experiment Dashboard and API at
`http://127.0.0.1:8080` by default. Manager-facing MCP tools are available at
`http://127.0.0.1:8080/mcp`.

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
