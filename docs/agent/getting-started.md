# Install and Use Inventory Lab Assistant

Inventory Lab Assistant coordinates research and development agents through
inventory-model discovery. This guide covers installation, first-run setup, the
CLI, VS Code, the Dashboard, and optional AI-Q research.

## Requirements

- macOS, Linux, or a Linux environment such as WSL.
- `curl` and access to GitHub.
- Docker Compose only if you want to enable AI-Q research.

The installer provides `uv` when it is not already available. You do not need
to clone this repository or create a Python environment before installing.

## Install From GitHub

Run:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/main/install.sh | bash
```

The installer:

1. Installs `uv` when necessary.
2. Installs the assistant from the `agent/` package on the repository's `main`
   branch with `uv tool install`.
3. Adds the uv tool directory to your shell configuration when necessary.
4. Checks for Docker Compose and warns when it is unavailable.

If the installer updates your `PATH`, restart the terminal before continuing.
Verify the command is available:

```bash
inventory-lab-assistant --version
```

## Use With VS Code and ACP Pro

Install [ACP Pro](https://marketplace.visualstudio.com/items?itemName=duclvz.acp-pro)
from the Extensions view, or run:

```bash
code --install-extension duclvz.acp-pro
```

Open the repository or worktree that the assistant should operate in, then open
**Terminal: Create New Terminal** from the command palette. If the assistant is
not installed in that environment, run:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/main/install.sh | bash
```

Configure and verify the assistant from the integrated terminal:

```bash
inventory-lab-assistant edit config
inventory-lab-assistant edit secrets
inventory-lab-assistant doctor
```

Open **Preferences: Open User Settings (JSON)** and add Inventory Lab Assistant
to ACP Pro:

```json
{
  "acpPro.agents": {
    "Inventory Lab Assistant": {
      "command": "inventory-lab-assistant",
      "args": ["acp"]
    }
  },
  "acpPro.defaultAgent": "Inventory Lab Assistant"
}
```

Do not place model credentials in `acpPro.agents.env`; the assistant loads its
own private secret file. If ACP Pro cannot find the command, run `command -v
inventory-lab-assistant` in the integrated terminal and use that absolute path
as `command`.

Run **ACP Pro: New Tab**, select **Inventory Lab Assistant**, and choose the
repository root as the tab's working directory. ACP Pro launches
`inventory-lab-assistant acp`; do not start a separate assistant process first.

In a remote SSH, Dev Container, or Codespaces window, install and configure the
assistant in the same remote environment where ACP Pro launches commands.

## Configure the Assistant

Create or edit the active configuration:

```bash
inventory-lab-assistant edit config
```

Create or edit its secret file:

```bash
inventory-lab-assistant edit secrets
```

Both commands create their default file when it does not exist. They use
`$EDITOR`, default to `vim`, validate a private temporary draft, and replace the
active file only after validation succeeds. Enter secret values in the editor,
never in chat.

The default files are:

```text
~/.inventory-lab-assistant/config.yaml
~/.inventory-lab-assistant/.env
```

`AGENT_CONFIG` and `AGENT_ENV_FILE` can select different files. See the
[configuration reference](configuration.md) for the complete schema, path
rules, and environment variables.

Check the installation without starting the assistant:

```bash
inventory-lab-assistant doctor
```

The default output is designed for people. Automation should use:

```bash
inventory-lab-assistant doctor --json
```

## Start the Assistant

From the repository the assistant should operate on, run:

```bash
inventory-lab-assistant
```

The terminal chat client starts the assistant, its local API, and the
Dashboard. Stop it with `Ctrl-C`.

Run one prompt without opening interactive chat:

```bash
inventory-lab-assistant exec "Review the current inventory experiments."
```

Continue a specific saved conversation:

```bash
inventory-lab-assistant exec \
  --thread-id THREAD_ID \
  "Continue the inventory review."
```

## Enable AI-Q Research

AI-Q is optional and the researcher is disabled in the default configuration.
Docker Compose must be installed before enabling it.

Start the assistant and ask:

```text
Install AIQ and enable research.
```

The assistant applies Inventory Lab's deployment profile, starts and validates
the AI-Q backend and PostgreSQL, and updates the active `AGENT_CONFIG` after the
service passes its checks. Research requests continue to flow through the
assistant's subagent manager.

If the assistant reports that `OPENROUTER_API_KEY` is missing, stop it and run:

```bash
inventory-lab-assistant edit secrets
inventory-lab-assistant
```

Ask it to resume the installation. Restart the assistant again when it reports
that the researcher configuration has been enabled.

## Open the Dashboard in VS Code

The Dashboard uses the host and port under `api` in the active configuration.
The default address is:

[Open the Inventory Lab Dashboard](http://localhost:8080/)

The assistant must be running. In a remote VS Code workspace, open the
**Ports** view and forward the configured remote port if VS Code does not do so
automatically. Then choose **Open in Browser** or **Open in Preview** and use the
forwarded address. Keep the forwarded port private.

Inspect a running service without starting another one:

```bash
inventory-lab-assistant status
inventory-lab-assistant status --json
```

## CLI Reference

| Command | Purpose |
| --- | --- |
| `inventory-lab-assistant` | Start interactive terminal chat. |
| `inventory-lab-assistant acp` | Start the ACP server for VS Code, acpx, or another ACP client. |
| `inventory-lab-assistant exec PROMPT` | Run one prompt and exit. |
| `inventory-lab-assistant edit config` | Create, edit, and validate the active YAML configuration. |
| `inventory-lab-assistant edit secrets` | Create, edit, and validate the active dotenv file. |
| `inventory-lab-assistant doctor [--json]` | Check configuration, paths, secrets, permissions, and subagents. |
| `inventory-lab-assistant status [--json]` | Inspect the running API and show Dashboard and log locations. |
| `inventory-lab-assistant session ls` | List saved conversations. |
| `inventory-lab-assistant session open THREAD_ID` | Resume interactive chat for a saved conversation. |
| `inventory-lab-assistant session rm THREAD_ID` | Delete a saved conversation. |

Use `inventory-lab-assistant COMMAND --help` for command-specific options.

## ACP Clients and VS Code Debugging

Start the ACP server directly with:

```bash
inventory-lab-assistant acp
```

An ACP-compatible editor or client should launch that command from the target
repository. See the [acpx guide](acpx.md) for the checked-in acpx configuration
and the distinction between ACP client sessions and assistant conversations.

For source development in VS Code, install the workspace and launch the module
from the integrated terminal:

```bash
uv sync --directory agent --extra dev
uv run --directory agent python -m inventory_lab_assistant.cli
```

Add `"args": ["acp"]` to a `debugpy` module launch configuration when debugging
the ACP frontend.

## Update or Remove

Rerun the installer to replace the installed tool with the current version from
`main`:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/main/install.sh | bash
```

Remove the executable with:

```bash
uv tool uninstall inventory-lab-assistant
```

Uninstalling the tool does not delete configuration, secrets, logs, or project
state under `~/.inventory-lab-assistant`.

## Troubleshooting

- Run `inventory-lab-assistant doctor` first.
- Run `inventory-lab-assistant status` when the Dashboard is unavailable.
- Read `~/.inventory-lab-assistant/logs/assistant.log` for assistant lifecycle
  failures and the API log files in the same directory for server failures.
- Restart the assistant after changing secrets or subagent configuration.
- If the executable is missing, restart the shell and inspect `uv tool dir
  --bin`.
