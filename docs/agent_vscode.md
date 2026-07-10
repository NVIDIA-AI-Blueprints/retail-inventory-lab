# Running The Agent With VS Code

VS Code can run the inventory-lab agent from the integrated terminal or through
Python debugger launch configurations. Both paths use the same agent config in
`~/.inventory-lab-agent`.

## Configure The Agent

Create `~/.inventory-lab-agent/config.yaml`:

```yaml
model:
  url: "https://api.openai.com/v1"
  name: "gpt-5"
  api_key_var: "OPENAI_API_KEY"
```

Create `~/.inventory-lab-agent/.env`:

```bash
OPENAI_API_KEY=...
```

## Integrated Terminal

Open the repository root in VS Code, then run:

```bash
uv sync --directory agent
uv run --directory agent inventory-lab-agent
```

Resume a saved checkpoint thread:

```bash
uv run --directory agent inventory-lab-agent --thread-id THREAD_ID
```

Start the ACP server directly:

```bash
uv run --directory agent inventory-lab-agent acp
```

List and manage saved LangGraph checkpoint threads:

```bash
uv run --directory agent inventory-lab-agent session ls
uv run --directory agent inventory-lab-agent session open THREAD_ID
uv run --directory agent inventory-lab-agent session rm THREAD_ID
```

## Debugger Launch Configurations

Add `.vscode/launch.json` locally if you want debugger entries. This file does
not need to be committed.

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "inventory-lab agent chat",
      "type": "debugpy",
      "request": "launch",
      "module": "inventory_lab_agent.cli",
      "console": "integratedTerminal",
      "justMyCode": false
    },
    {
      "name": "inventory-lab agent ACP",
      "type": "debugpy",
      "request": "launch",
      "module": "inventory_lab_agent.cli",
      "args": ["acp"],
      "console": "integratedTerminal",
      "justMyCode": false
    },
    {
      "name": "inventory-lab agent resume thread",
      "type": "debugpy",
      "request": "launch",
      "module": "inventory_lab_agent.cli",
      "args": ["--thread-id", "THREAD_ID"],
      "console": "integratedTerminal",
      "justMyCode": false
    }
  ]
}
```

Use the same `THREAD_ID` values shown by:

```bash
uv run --directory agent inventory-lab-agent session ls
```

