# Get Started With Arena

Arena coordinates AI agents that design, implement, and evaluate inventory
policies. An external manager works with you on a plan; Arena moves each
experiment through development, official evaluation, and a read-only judge
review, and records results in the Dashboard.

For a hosted development environment with Slurm compute, start with
[Deploy on Nebius](../../deploy/nebius/README.md).

## Requirements

- macOS, Linux, or Windows with WSL2.
- Git, `curl`, and access to GitHub.
- Python 3.11–3.13 and `uv` for the Python environment.
- Node.js/npm with `npx` for Inventory Lab initialization and the developer and judge agents.
- A supported external manager and its credentials, plus credentials for the
  developer and judge agents; see [Sign in the agents](#sign-in-the-agents).
- Optional: [NVIDIA OpenShell](sandboxes.md), on Linux with Docker, to run the
  developer and judge in sandboxes.

A CPU supports small simulator checks. Use an NVIDIA GPU for larger batched
rollouts and training. Memory needs depend on the scenario, batch, horizon,
and policy. Simulation jobs can also run remotely or on Slurm.

## Install

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
inventory-arena --version
```

The installer uses `uv tool install` for the `inventory-arena` package. It asks
before installing missing `uv` or Node.js/npm through nvm; prompts default to
no. Unattended runs require these tools preinstalled.

The installer then offers to install [OpenShell](sandboxes.md), which runs the
developer and judge in sandboxes, and to configure and restart its gateway for
Arena; it asks before each step. OpenShell is optional: without it, the agents
run directly on your machine. Restart your terminal if
the installer updates `PATH`. A private repository requires GitHub authentication;
if raw download access is unavailable, download `install.sh` through GitHub and
run it locally.

The installer verifies that both `node --version` and `npx --version` succeed,
including after installing Node.js through nvm. If a minimal Debian/Ubuntu
environment reports `libatomic.so.1` missing, install its runtime package and
rerun the installer:

```bash
sudo apt-get update
sudo apt-get install -y libatomic1
```

System packages require explicit installation; the installer prints the remedy
without running it. Installing Arena and its cuOpt skills does not require a GPU.

## Update an Existing Installation

Rerun the installer to update the Arena CLI. Then, from each existing Arena
project, refresh its bundled skills and project guidance:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/refs/heads/main/install.sh | bash
cd /path/to/your/project
inventory-arena project update
```

If the agents run in [OpenShell sandboxes](sandboxes.md), also fetch the newest
sandbox image and restart Arena so the sandboxes use it:

```bash
inventory-arena sandbox pull
```

Restart the running arena in your project.

```bash
inventory-arena restart
```

See [update details](operations.md#update-or-remove) for what the project
update replaces and preserves.

## Configure the Subagents

```bash
inventory-arena edit config
inventory-arena edit secrets
```

The editors create missing files, validate a private draft, and save only valid
content. They use `$EDITOR`, defaulting to `vim`. Default paths are
`~/.inventory-agent/config.yaml` and `~/.inventory-agent/.env`.

### Choose the agents

Each agent stage runs one `subagents` entry. The developer and the judge default
to Codex. To use Claude Code instead, set their `type` in the configuration:

```yaml
subagents:
  developer:
    type: claude-code
  evaluator:
    type: process
    runner: [bash, evaluation/run.sh]
  judge:
    type: claude-code
    permission_policy: deny
```

`subagents.evaluator` runs the project's evaluation script and is not an AI
agent. Any other agent that speaks the Agent Client Protocol (ACP) uses
`type: acp` with the command that starts it. For example, to run the
developer with Gemini CLI:

```yaml
subagents:
  developer:
    type: acp
    command: npx
    args: [-y, "@google/gemini-cli", --experimental-acp]
    env: [GEMINI_API_KEY]
    model: gemini-2.5-pro
    model_hosts: [generativelanguage.googleapis.com]  # its model service, in a sandbox
    session_mode: default      # mode for each session
    read_only_mode: plan       # mode for read-only stages, such as Judge
    sandbox_mode: yolo         # mode for every session in an OpenShell sandbox
    permission_policy: ask     # how Arena answers the agent's permission requests
```

`env` names the variables passed from the secrets file. The modes must be ones
the agent advertises; see [ACP options](reference.md#acp-options). A sandbox opens
only a preset's model service, so a custom agent names its own in
`model_hosts`; see [network access](sandboxes.md#network-access). See the
[Arena reference](reference.md) for [configuration fields](reference.md#configuration-fields)
and the [judge subagent](reference.md#judge-subagent).

### Sign in the agents

Each agent needs credentials for its model service, in one of these ways:

- **An API key.** Add it to the secrets file: `OPENAI_API_KEY` for Codex or
  `ANTHROPIC_API_KEY` for Claude Code. Agents receive only the variables their
  configuration names, on your machine or in a sandbox.
- **An existing login.** Without OpenShell, the agents run on your machine and
  use your Codex or Claude Code login.
- **A login in the sandbox.** Sandboxed agents do not see your logins. Once
  Arena is running, sign them in once per project:

  ```bash
  inventory-arena sandbox login
  ```

- **OpenShell providers.** List them under `sandbox.providers`; see
  [Run agents in sandboxes](sandboxes.md#credentials).

## Initialize a Project

For a Codex manager, run:

```bash
inventory-arena project init codex ~/inventory-discovery
cd ~/inventory-discovery
```

Replace `codex` with your supported manager type, or select several types.
Initialization creates a standalone uv project, installs `inventory-lab` from
GitHub, and adds manager MCP configuration and shared project skills. It also
creates `evaluation/` with an Inventory Lab runner and protocol. Edit shared
evaluation settings in `evaluation/run.sh`; they apply to every experiment in
the project. See [evaluation runners](evaluation-runners.md) to customize the
tool or configure SSH, file transfers, or Slurm.

Initialization also installs NVIDIA cuOpt workflow skills from the upstream repository through
`npx`; network access to GitHub and npm is required. It does not install the
cuOpt solver itself. Bundled and cuOpt skills live in `.agents/skills/` for every
manager; selecting `claude-code` also creates a `.claude/skills` link to that
shared directory. Run project Python commands with `uv run`.

Existing files and conflicting configuration values are preserved during init.
For details, see [project initialization](reference.md#project-initialization).

The repository example checkout includes its guidance, MCP setup, and `.arena/`
with four recorded experiments. From `retail-inventory-lab/examples/`, run
`uv sync --python 3.13 --frozen` to set up its Python environment and local
Inventory Lab dependency. Then run `inventory-arena project update` to install
missing `evaluation/` files and refresh bundled project guidance, including
`AGENTS.md` and bundled skills. Start Arena and your manager as shown below.
Standalone project initialization above installs the remote library for a new
project. Existing scripts and evaluator settings are preserved during update.

## Start Arena and Your Manager

From the initialized project, run:

```bash
inventory-arena start
inventory-arena status
codex
```

Launch your chosen manager normally if you selected another client. Arena
serves the [Dashboard](http://127.0.0.1:57341/) and MCP tools at
`http://127.0.0.1:57341/mcp` by default. `start` waits up to 15 minutes for API
health and readiness, including any OpenShell sandboxes. If startup fails or
times out, follow the
[operations guide](operations.md#startup-and-diagnostics).

`inventory-arena status` shows where the agents run. If they run in sandboxes
and you use neither API keys nor providers, sign them in now with
`inventory-arena sandbox login`.

Continue with [run experiments](experiments.md) to draft and start your first
policy experiment.

## Optional: Set Up Slurm

To run training or evaluation on a Slurm cluster, follow
[Configure Slurm connections](slurm.md) for requirements and a setup prompt
to give your manager agent.
