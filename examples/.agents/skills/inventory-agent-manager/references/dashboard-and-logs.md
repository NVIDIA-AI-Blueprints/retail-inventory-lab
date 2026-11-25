# Dashboard and Logs

## Dashboard and Health

Read `api.host` and `api.port` from the active configuration. Defaults are
`127.0.0.1` and `57341`:

```bash
curl --fail http://127.0.0.1:57341/health
curl --fail http://127.0.0.1:57341/ready
```

`/ready` succeeds once the API serves the manager and judge MCP endpoints and
Arena advances experiments automatically; it does not check agent processes.
Arena must remain running. For wildcard bind hosts, use `localhost` in the
browser URL. In remote editors, privately forward the configured port when the
localhost link does not resolve. The API is not an Internet-facing
authentication boundary.

## Logs

The default log directory is `~/.inventory-agent/logs`:

```bash
tail -F ~/.inventory-agent/logs/arena.log
tail -F ~/.inventory-agent/logs/api.error.log
tail -F ~/.inventory-agent/logs/api.access.log
```

Honor `AGENT_LOGS` when set. Logs contain identifiers, statuses, failures, and
event topics rather than prompts, responses, secrets, payload bodies, or full
configuration, but still treat them as sensitive. Inventory Agent performs
process-safe rotation; do not also rotate these files with `logrotate`.
