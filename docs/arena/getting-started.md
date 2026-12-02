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
  developer and judge agents. The default Codex agents use `OPENAI_API_KEY` or
  an existing Codex login, or, in [OpenShell sandboxes](reference.md#openshell-sandboxes),
  an API key, OpenShell providers, or a login inside the sandbox.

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
no. Unattended runs require these tools preinstalled. Restart your terminal if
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

See [update details](operations.md#update-or-remove) for what the project
update replaces and preserves.

## Configure the Subagents

```bash
inventory-arena edit config
inventory-arena edit secrets
```

The editors create missing files, validate a private draft, and save only valid
content. They use `$EDITOR`, defaulting to `vim`. Enter credentials in the
secret editor. Default paths are `~/.inventory-agent/config.yaml` and
`~/.inventory-agent/.env`.

Each agent stage runs one `subagents` entry. Choose the developer backend in
`subagents.developer`. `subagents.evaluator` runs the project's evaluation
script, and `subagents.judge` defaults to a read-only Codex ACP agent; neither
needs an entry. Besides basics such as `PATH` and `HOME`, agents on the host
receive only the environment variables named in their configuration, so add
`OPENAI_API_KEY` to the secrets file unless the agents can use an existing
Codex login. Agents in OpenShell sandboxes receive the same variables but not
host logins; sign them in with `inventory-arena sandbox login`. See the
[Arena reference](reference.md) for
[configuration fields](reference.md#configuration-fields) and the
[judge subagent](reference.md#judge-subagent).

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

Continue with [run experiments](experiments.md) to draft and start your first
policy experiment.

## Optional: Set Up Slurm

To run training or evaluation on a Slurm cluster, follow
[Configure Slurm connections](slurm.md) for requirements and a setup prompt
to give your manager agent.
