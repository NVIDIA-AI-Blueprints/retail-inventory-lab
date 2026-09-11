# inventory-lab-assistant

ACP-backed Inventory Lab Assistant for inventory-lab.

The application also serves its experiment Dashboard and API at
`http://127.0.0.1:8080` by default.

Initialize and inspect an installed assistant with:

```bash
inventory-lab-assistant edit config
inventory-lab-assistant edit secrets
inventory-lab-assistant doctor
inventory-lab-assistant status
```

See `../docs/assistant_configuration.md` for configuration and
`../docs/agent_acpx.md` or `../docs/agent_vscode.md` for usage.

### Dashboard metrics

The Dashboard reads `GET /api/experiment-metrics` alongside statuses and
experiment records on initial load and event-driven refresh. Cards, details,
and leaderboard columns follow configured display order. Ranking follows
leaderboard priority and each metric's minimize/maximize direction, with
missing values last and experiment IDs breaking remaining ties. Display-only
metrics never affect ranking. Sorting a table column does not change the winner.

`/metric-evolution` plots the priority-1 metric by lineage generation; the old
`/cost-evolution` URL remains an alias. Labels, units, direction hints, and
values come from the catalog. Percentages are percentage points (`98.7` displays
as `98.7%`), numbers use at most two decimal places, zero is recorded, and missing
values display as an em dash. Empty catalogs and experiments without ranked
values are explicitly unranked. Missing chart values omit points and incident
links while preserving generation positions.

Run the dependency-free Dashboard behavior tests with Node.js 18 or later:

```bash
node --test agent/tests/dashboard_metrics.test.cjs
```
