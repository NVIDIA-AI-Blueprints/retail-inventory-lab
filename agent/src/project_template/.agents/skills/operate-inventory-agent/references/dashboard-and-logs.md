# Dashboard and Logs

## Dashboard and Health

Find the active YAML through `AGENT_CONFIG` and read its `api.host` and
`api.port`; do not print the complete configuration. Defaults are `127.0.0.1`
and `8080`. Check readiness before offering the Dashboard:

```bash
curl --fail http://127.0.0.1:8080/health
curl --fail http://127.0.0.1:8080/ready
```

Use the configured values when they differ. For wildcard bind hosts, use
`localhost` in the browser URL. The assistant process must remain alive.

In a remote VS Code session, first offer the localhost link. If it does not
resolve, direct the user to the **Ports** view, forward the configured remote
port, and use the forwarded address reported by VS Code. Keep forwarding
private; the API is not an Internet-facing authentication boundary.

A text-only agent cannot force editor port routing. Guaranteed one-click
routing requires the client extension to resolve and open the remote URI.

## Logs

The default log directory is `~/.inventory-agent/logs`:

```bash
tail -F ~/.inventory-agent/logs/assistant.log
tail -F ~/.inventory-agent/logs/api.error.log
tail -F ~/.inventory-agent/logs/api.access.log
```

Honor `AGENT_LOGS` when set. Logs contain identifiers, statuses, failures, and
event topics rather than prompts, responses, secrets, payload bodies, or full
configuration, but still treat them as sensitive. Inventory Agent performs its
own process-safe rotation; do not also rotate these files with `logrotate`.
