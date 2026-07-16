# Running Inventory Agent With acpx

The repository includes an ACP server entry point for Inventory Agent.
The checked-in `.acpxrc.json` points acpx at:

```bash
uv run --directory agent inventory-agent acp
```

## Prepare Inventory Agent

Complete the [installation and first-run setup](getting-started.md), then verify
the assistant before connecting an ACP client:

```bash
inventory-agent edit config
inventory-agent edit secrets
inventory-agent doctor
```

## Run Through acpx

From the repository root:

```bash
uv sync --directory agent
acpx inventory-agent "Reply with exactly: inventory agent ready"
```

Because `.acpxrc.json` sets `inventory-agent` as the default agent,
these are also equivalent from this repository:

```bash
acpx "Summarize the simulator boundaries in this repository."
acpx prompt "List the available inventory-lab examples."
acpx exec "Inspect the current agent sessions."
```

Use acpx session commands when you want acpx to manage its client-side ACP
session:

```bash
acpx sessions
acpx sessions new --name policy-work
acpx status
```

Use the Inventory Agent CLI session commands when you want to manage the
LangGraph checkpoint threads stored by the assistant:

```bash
uv run --directory agent inventory-agent session ls
uv run --directory agent inventory-agent session open THREAD_ID
uv run --directory agent inventory-agent session rm THREAD_ID
```

To run a one-shot prompt against a saved LangGraph thread:

```bash
uv run --directory agent inventory-agent exec --thread-id THREAD_ID "Summarize this session."
```

## Diagnostic ACP Server

The standalone diagnostic ACP server logs client launch context and echo
responses without bootstrapping the assistant application:

```bash
uv run --directory agent python scripts/diagnostic_acp.py
```

By default it writes JSON lines to:

```text
/tmp/inventory-agent-acp-diagnostic.log
```
