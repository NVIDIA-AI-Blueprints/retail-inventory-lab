# Running The Agent With acpx

The repository includes an ACP server entry point for the inventory-lab policy
discovery agent. The checked-in `.acpxrc.json` points acpx at:

```bash
uv run --directory agent inventory-lab-agent acp
```

## Configure The Agent

Create the agent config:

```bash
mkdir -p ~/.inventory-lab-agent
cat > ~/.inventory-lab-agent/config.yaml <<'YAML'
model:
  url: "https://api.openai.com/v1"
  name: "gpt-5"
  api_key_var: "OPENAI_API_KEY"
YAML
```

Add secrets to the environment file loaded by the CLI:

```bash
cat > ~/.inventory-lab-agent/.env <<'ENV'
OPENAI_API_KEY=...
ENV
```

## Run Through acpx

From the repository root:

```bash
uv sync --directory agent
acpx inventory-lab-agent "Reply with exactly: inventory-lab agent ready"
```

Because `.acpxrc.json` sets `inventory-lab-agent` as the default agent, these are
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

Use the inventory-lab CLI session commands when you want to manage the
LangGraph checkpoint threads stored by the agent:

```bash
uv run --directory agent inventory-lab-agent session ls
uv run --directory agent inventory-lab-agent session fork SOURCE_THREAD_ID
uv run --directory agent inventory-lab-agent session prune --keep 20
uv run --directory agent inventory-lab-agent session rm THREAD_ID
```

To resume one of those LangGraph threads through the local chat client:

```bash
uv run --directory agent inventory-lab-agent --thread-id THREAD_ID
```

