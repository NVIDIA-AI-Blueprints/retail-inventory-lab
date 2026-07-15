# Running Inventory Lab Assistant With VS Code

VS Code can run Inventory Lab Assistant from the integrated terminal or through
Python debugger launch configurations. Both paths use the active assistant
config selected by `AGENT_CONFIG`, which defaults to
`~/.inventory-lab-assistant/config.yaml`.

## Open The Dashboard

The agent finds the active configuration through `AGENT_CONFIG` and can use its
`api.port` to provide a link such as:

[Open the Inventory Lab Dashboard](http://localhost:8080/)

The assistant must still be running. In a remote workspace, VS Code may route
the localhost link automatically. If it does not, open the **Ports** view,
choose **Forward a Port**, enter the configured remote port, then choose **Open
in Browser** or **Open in Preview**. Use the Forwarded Address shown by VS Code;
its local port may differ.

Keep the forwarded port private. A text-only ACP agent cannot force VS Code to
create a tunnel or open an editor tab. Guaranteed one-click behavior requires
the VS Code/ACP client to resolve the remote URI with `vscode.env.asExternalUri`
or `vscode.env.openExternal`.

## Configure The Assistant

Create `~/.inventory-lab-assistant/config.yaml`:

```yaml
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
```

Create `~/.inventory-lab-assistant/.env`:

```bash
OPENAI_API_KEY=...
```

## Integrated Terminal

Open the repository root in VS Code, then run:

```bash
uv sync --directory agent
uv run --directory agent inventory-lab-assistant
```

Resume a saved checkpoint thread:

```bash
uv run --directory agent inventory-lab-assistant session open THREAD_ID
```

Start the ACP server directly:

```bash
uv run --directory agent inventory-lab-assistant acp
```

List and manage saved LangGraph checkpoint threads:

```bash
uv run --directory agent inventory-lab-assistant session ls
uv run --directory agent inventory-lab-assistant session open THREAD_ID
uv run --directory agent inventory-lab-assistant session rm THREAD_ID
```

## Debugger Launch Configurations

Add `.vscode/launch.json` locally if you want debugger entries. This file does
not need to be committed.

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "inventory-lab assistant chat",
      "type": "debugpy",
      "request": "launch",
      "module": "inventory_lab_assistant.cli",
      "console": "integratedTerminal",
      "justMyCode": false
    },
    {
      "name": "inventory-lab assistant ACP",
      "type": "debugpy",
      "request": "launch",
      "module": "inventory_lab_assistant.cli",
      "args": ["acp"],
      "console": "integratedTerminal",
      "justMyCode": false
    },
    {
      "name": "inventory-lab assistant resume thread",
      "type": "debugpy",
      "request": "launch",
      "module": "inventory_lab_assistant.cli",
      "args": ["session", "open", "THREAD_ID"],
      "console": "integratedTerminal",
      "justMyCode": false
    }
  ]
}
```

Use the same `THREAD_ID` values shown by:

```bash
uv run --directory agent inventory-lab-assistant session ls
```

## Diagnostic ACP Server

Run the standalone diagnostic ACP server when you need to inspect how a client
launches ACP and which working directory/environment it provides:

```bash
uv run --directory agent python scripts/diagnostic_acp.py
```

It writes JSON lines to `/tmp/inventory-lab-assistant-acp-diagnostic.log` unless
`AGENT_ACP_DIAGNOSTIC_LOG` is set.
