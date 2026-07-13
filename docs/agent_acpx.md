# Running Inventory Lab Assistant With acpx

The repository includes an ACP server entry point for Inventory Lab Assistant.
The checked-in `.acpxrc.json` points acpx at:

```bash
uv run --directory agent inventory-lab-assistant acp
```

## Configure The Assistant

Create the assistant config:

```bash
mkdir -p ~/.inventory-lab-assistant
cat > ~/.inventory-lab-assistant/config.yaml <<'YAML'
model:
  url: "https://api.openai.com/v1"
  name: "gpt-5"
  api_key_var: "OPENAI_API_KEY"
agent: {}
subagents:
  developer:
    type: codex
  researcher:
    type: aiq
    url: "http://localhost:8000"
YAML
```

Add secrets to the environment file loaded by the CLI:

```bash
cat > ~/.inventory-lab-assistant/.env <<'ENV'
OPENAI_API_KEY=...
ENV
```

## Run Through acpx

From the repository root:

```bash
uv sync --directory agent
acpx inventory-lab-assistant "Reply with exactly: inventory-lab assistant ready"
```

Because `.acpxrc.json` sets `inventory-lab-assistant` as the default agent, these are
also equivalent from this repository:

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

Use the Inventory Lab Assistant CLI session commands when you want to manage the
LangGraph checkpoint threads stored by the assistant:

```bash
uv run --directory agent inventory-lab-assistant session ls
uv run --directory agent inventory-lab-assistant session open THREAD_ID
uv run --directory agent inventory-lab-assistant session rm THREAD_ID
```

To run a one-shot prompt against a saved LangGraph thread:

```bash
uv run --directory agent inventory-lab-assistant exec --thread-id THREAD_ID "Summarize this session."
```

## Diagnostic ACP Server

The standalone diagnostic ACP server logs client launch context and echo
responses without bootstrapping the assistant application:

```bash
uv run --directory agent python scripts/diagnostic_acp.py
```

By default it writes JSON lines to:

```text
/tmp/inventory-lab-assistant-acp-diagnostic.log
```
