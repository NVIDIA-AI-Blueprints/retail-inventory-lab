# AIQ Research Backend

Use the Inventory Agent CLI for the supported local AIQ deployment. Instruct
the user to run `inventory-agent edit secrets`, set `OPENROUTER_API_KEY` and
`TAVILY_API_KEY`, then run:

```bash
inventory-agent aiq install
```

Never request, inspect, print, or write secret values. Installation checks
prerequisites, installs the packaged deployment, starts and validates services,
and enables the researcher. Tell the user to restart Inventory Agent after it
finishes.

Use `inventory-agent aiq start`, `restart`, `stop`, `status`, and `logs` for
subsequent operations. Do not run Docker Compose directly or edit
application-owned deployment files.

Use `inventory-agent aiq uninstall` for a clean reset. It requires interactive
confirmation, removes containers, networks, named volumes, managed AIQ files,
and AIQ job/checkpoint history, then disables the researcher. It preserves the
user's `.env` and shared Docker images. Explain the data loss before the user
confirms.
