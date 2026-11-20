# Get Started With Arena

Arena coordinates AI agents that design, implement, and evaluate inventory
policies. An external manager works with you on a plan; Arena runs developer
workers and an automated judge, and records results in the Dashboard.

For a hosted development environment with Slurm compute, start with
[Deploy on Nebius](../../deploy/nebius/README.md).

## Requirements

- macOS, Linux, or Windows with WSL2.
- Git, `curl`, and access to GitHub.
- Python 3.11–3.13 and `uv` for the Python environment.
- Node.js/npm with `npx` for Inventory Lab initialization and developer integrations.
- A supported external manager and its credentials, plus credentials for the judge endpoint.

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

## Configure the Judge and Developer

```bash
inventory-arena edit config
inventory-arena edit secrets
```

The editors create missing files, validate a private draft, and save only valid
content. They use `$EDITOR`, defaulting to `vim`. Enter credentials in the
secret editor. Default paths are `~/.inventory-agent/config.yaml` and
`~/.inventory-agent/.env`.

Choose the judge model endpoint and developer backend in the configuration.
`judge.model` configures the internal judge; external managers and coding
agents use their own model settings. See the [Arena reference](reference.md)
for configuration fields and [custom endpoints](reference.md#custom-model-endpoints).
For optional judge tracing, see [LangSmith tracing](operations.md#langsmith-tracing).

## Initialize a Project

For a Codex manager, run:

```bash
inventory-arena project init codex ~/inventory-discovery
cd ~/inventory-discovery
```

Replace `codex` with your supported manager type, or select several types.
Initialization creates a standalone uv project, installs `inventory-lab` from
GitHub, and adds manager MCP configuration and shared project skills. It also
creates the root `evaluation/` directory with `run.sh`, the Inventory Lab adapter,
a reusable handoff/result helper, and `protocol.yaml`. Shared settings are
constants in `run.sh`, passed to the adapter as CLI flags. The default protocol
has 90 warmup days and 365 measurement days, for a 455-day horizon. Each
developer publishes its final candidate at
`<experiment.run_dir_path>/policy-bundle`, normally `runs/<slug>/policy-bundle`.
A plain `policy.py` with `load_policy(bundle_dir)` and all inference assets is
sufficient; no manifest is required. Export or copy the final assets into a
real handoff directory, with regular files and no symlinks anywhere in its
project-relative path or contents. Stage these files using the project's Git
LFS rules for binary assets. The judge dispatches evaluation with only
the experiment ID and evaluator role. Scenario, protocol, and runtime settings
stay shared across the project. Every attempt retains effective settings and
an evaluator script/protocol snapshot beside its receipt.
Customize the runner for SSH, file transfers, or Slurm. See the
[runner contract](reference.md#evaluation-runner).

Initialization also installs NVIDIA cuOpt workflow skills from the upstream repository through
`npx`; network access to GitHub and npm is required. It does not install the
cuOpt solver itself. Bundled and cuOpt skills live in `.agents/skills/` for every
manager; selecting `claude-code` also creates a `.claude/skills` link to that
shared directory. Run project Python commands with `uv run`.

Existing files and conflicting configuration values are preserved during init.
For details, see [project initialization](reference.md#project-initialization).

Initialization always installs the Inventory Lab evaluation scripts. To use
another tool, edit the project's `evaluation/` files and configure the matching
metric catalog afterward;
[evaluation runners](evaluation-runners.md) includes a complete example.

The repository example checkout includes its guidance, MCP setup, and `.arena/`
with four recorded experiments. From `retail-inventory-lab/examples/`, run
`uv sync --python 3.13 --frozen` to set up its Python environment and local
Inventory Lab dependency. Then run `inventory-arena project update` to install
missing `evaluation/` files and refresh bundled project guidance, including
`AGENTS.md` and bundled skills. Start Arena and your manager as shown below.
Standalone project initialization above installs the remote library for a new
project. Existing scripts and evaluator settings are preserved during update;
migrate custom commands and any `evaluation.runner` override explicitly when
adopting the new directory layout.

## Start Arena and Your Manager

From the initialized project, run:

```bash
inventory-arena start
inventory-arena status
codex
```

Launch your chosen manager normally if you selected another client. Arena
serves the [Dashboard](http://127.0.0.1:57341/) and MCP tools at
`http://127.0.0.1:57341/mcp` by default. `start` waits up to 45 seconds for API
health and judge readiness. If startup fails or times out, follow the
[operations guide](operations.md#startup-and-diagnostics).

Continue with [run experiments](experiments.md) to draft and dispatch your first
policy experiment.

## Optional: Set Up Slurm

To run training or evaluation on a Slurm cluster, follow
[Configure Slurm connections](slurm.md) for requirements and a setup prompt
to give your manager agent.
