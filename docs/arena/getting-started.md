# Get Started With Arena

Arena coordinates AI agents that design, implement, and evaluate inventory
policies. The manager works with you on a plan; Arena moves each
experiment through development, official evaluation, and a read-only judge
review, and records results in the Dashboard.

## Agent Roles

The **manager** is the coding agent you use directly, such as Codex or Claude
Code. You launch it in your project and work with it to plan experiments and
control Arena through MCP. Arena does not launch the manager.

Arena launches the **developer** agent to implement and validate a candidate
and the **judge** agent to review its evidence. These are separate agents,
configured under `subagents.developer` and `subagents.judge`. Official
evaluation runs a script, without an AI agent. Your manager choice does not
change the developer or judge configuration.

## Choose Your Project

Choose one path after installing Arena:

| Goal | Project directory | Setup |
| --- | --- | --- |
| Explore included policies and recorded experiments | `retail-inventory-lab/examples/` | [Use the examples](#option-a-use-the-examples) |
| Start your own experiments in a standalone project | For example, `~/inventory-discovery/` | [Create a new project](#option-b-create-a-new-project) |

Run Arena commands and launch your manager from that project directory, not
the blueprint repository root. With the default configuration, only one Arena
instance can use port `57341` at a time. Before switching projects, run
`inventory-arena stop` from the old project, then start Arena from the new one.
For concurrent instances, [configure separate ports and MCP URLs](operations.md#change-the-port).

For a hosted development environment with Slurm compute, start with
[Deploy on Nebius](../../deploy/nebius/README.md).

## Requirements

- macOS, Linux, or Windows with WSL2.
- Git, `curl`, and access to GitHub.
- Python 3.11–3.13 and `uv` for the Python environment.
- Node.js/npm with `npx` for Inventory Lab initialization and the developer and judge agents.
- A supported manager and its credentials, plus credentials for the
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

### Host sandbox compatibility

Codex agents running on the host use Codex's own command sandbox. Ubuntu's
[AppArmor user-namespace restrictions](https://documentation.ubuntu.com/release-notes/24.04/#unprivileged-user-namespace-restrictions)
can prevent that sandbox from starting, including for a read-only judge. One
reported error is `bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`.
That error can have other causes; AppArmor audit denials help confirm the cause.

When `kernel.apparmor_restrict_unprivileged_userns` is `1`, the installer checks
host Bubblewrap by running `/bin/true` in new user and network namespaces with a
read-only host filesystem. The probe has a five-second timeout followed by a
one-second forced termination grace period. A failure prints a warning and
installation continues. If `bwrap` or `timeout` is missing, compatibility is
reported as unverified. A passing probe checks namespace setup, not all Codex
sandbox behavior. The installer makes no AppArmor or system configuration changes.

The check runs even when OpenShell is installed, because `sandbox.enable: auto`
can fall back to host execution. Inside OpenShell, Arena uses Codex's
`sandbox_mode: agent-full-access` and OpenShell provides isolation instead; the
host Bubblewrap check does not test OpenShell readiness.

Install the distribution's Bubblewrap package first:

```bash
sudo apt-get update
sudo apt-get install -y bubblewrap
```

Then test as the user running Arena, **without sudo**:

```bash
timeout --kill-after=1s 5s bwrap --die-with-parent --unshare-user --unshare-net --ro-bind / / -- /bin/true
```

If it succeeds, no profile change is needed. On Ubuntu 24.04, if it fails and
AppArmor audit logs show denials for Bubblewrap, check for existing profiles with
`sudo aa-status` and inspect `/etc/apparmor.d/`. If a profile already covers the
resolved `bwrap` executable, repair or reload that profile rather than adding a
second attachment or overwriting local policy. When no profile covers it, the
Ubuntu extra profile can be installed and loaded:

```bash
sudo apt-get install -y apparmor-profiles apparmor-utils
sudo install -m 644 /usr/share/apparmor/extra-profiles/bwrap-userns-restrict /etc/apparmor.d/bwrap-userns-restrict
sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict
```

Check the profile's executable path against `command -v bwrap`, then repeat the
probe and rerun the installer. Loading the profile takes effect without a reboot.
Prefer this executable-specific profile over disabling user-namespace restrictions
system-wide.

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
to Codex. Choose their configuration independently of your manager.

**Codex developer and judge (the default):**

```yaml
subagents:
  developer:
    type: codex
  evaluator:
    type: process
    runner: [bash, evaluation/run.sh]
  judge:
    type: codex
    permission_policy: deny
```

**Claude Code developer and judge:**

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

### Choose models for each role

Start with the following suggested configurations, subject to account and
adapter availability. These are recommendations, not a blueprint benchmark
or a certification of every model/adapter combination.

| Role | Codex starting point | Claude Code starting point | Selection guidance |
| --- | --- | --- | --- |
| Manager | `gpt-6.2-sol` | `opus` | Use a model that can plan experiments and discuss tradeoffs with you. |
| Developer | `gpt-6.2-sol` | `sonnet` | Start with a coding model; use a stronger reasoning model for difficult policy development. |
| Judge | `gpt-6.2-sol` | `opus` | Prioritize careful evidence review; retain `permission_policy: deny`. |

The role choices above are project guidance informed by the vendors' model
positioning; see [OpenAI's model guidance](https://learn.chatgpt.com/docs/models)
and [Claude Code model configuration](https://code.claude.com/docs/en/model-config).
Check available models in your installed agent before selecting one. API-key
and subscription logins can expose different model sets. Claude aliases change
over time; use a full model ID when you need reproducible comparisons.

Select the manager model when launching it from your project:

```bash
# Codex manager
codex --model gpt-6.2-sol
```

```bash
# Claude Code manager
claude --model opus
```

Select developer and judge models in `inventory-arena edit config`, adding
`model` to the corresponding entries above. For Codex:

```yaml
subagents:
  developer:
    type: codex
    model: gpt-6.2-sol
  judge:
    type: codex
    model: gpt-6.2-sol
    permission_policy: deny
```

For Claude Code:

```yaml
subagents:
  developer:
    type: claude-code
    model: sonnet
  judge:
    type: claude-code
    model: opus
    permission_policy: deny
```

Keep the existing `evaluator` entry. Omitted or `null` model values use the
agent's own default; Arena does not inherit the manager's selected model.
Restart Arena after changing subagent configuration.

**Validation coverage:** automated tests exercise configuration and ACP session
model selection with fake adapters. They do not establish live model quality
or account access. Before a large campaign, run one small experiment through
Develop, Evaluate, and Judge and inspect its logs and results. Record the agent
and adapter versions, actual model IDs, and outcome with the campaign evidence.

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

Choose **one** option. Both configure the manager you use directly; neither
changes the developer or judge settings selected above.

### Option A: Use the examples

Clone the blueprint and enter its examples project:

```bash
git clone https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git
cd retail-inventory-lab/examples
uv sync --python 3.13 --frozen
```

The checkout includes guidance, Codex MCP setup, and four recorded experiments.
Refresh the project from `retail-inventory-lab/examples/`:

```bash
# Both managers: refresh the included project
inventory-arena project update
```

```bash
# Claude Code manager only: add the Arena connection and shared skill discovery
claude mcp add --transport http arena --scope project http://127.0.0.1:57341/mcp
mkdir -p .claude
ln -s ../.agents/skills .claude/skills
```

Codex already has its connection configured. For Claude Code, run the additional
commands once on a fresh checkout; if `.claude/skills` already links to the shared
skills directory, skip `ln -s`. Review and approve the project MCP server when
Claude Code first prompts; see [Claude Code's MCP setup](https://code.claude.com/docs/en/mcp).

`project update` preserves existing scripts and evaluator settings while adding
missing evaluation files and refreshing guidance and skills. Stay in `examples/`
for the remaining steps. Use `project init` only for the standalone path below;
it installs the remote library and can change the examples' local dependency setup.

### Option B: Create a new project

Run one of these alternatives from any directory:

```bash
# Codex manager
inventory-arena project init codex ~/inventory-discovery
cd ~/inventory-discovery
```

```bash
# Claude Code manager
inventory-arena project init claude-code ~/inventory-discovery
cd ~/inventory-discovery
```

To configure both managers in one project, use
`inventory-arena project init codex claude-code ~/inventory-discovery`.
Initialization creates a standalone uv project, installs `inventory-lab` from
GitHub, and adds manager MCP configuration and shared project skills. It also
creates `evaluation/` with an Inventory Lab runner and protocol. Edit shared
evaluation settings in `evaluation/run.sh`; they apply to every experiment in
the project. See [evaluation runners](evaluation-runners.md) to customize the
tool or configure SSH, file transfers, or Slurm.

Initialization also installs NVIDIA cuOpt workflow skills through `npx`,
requiring GitHub and npm access. It does not install the cuOpt solver itself.
Run project Python commands with `uv run`. Existing files and conflicting
configuration values are preserved; see [project initialization](reference.md#project-initialization).

### Manager setup files

Paths below are relative to the selected project directory:

| Setup | Codex manager | Claude Code manager |
| --- | --- | --- |
| Arena MCP connection | `.codex/config.toml` | `.mcp.json` |
| Tool permissions | Arena policy in `.codex/config.toml` | `.claude/settings.json` |
| Project guidance | `AGENTS.md` | `AGENTS.md`; ask the manager to read it in your first message |
| Shared skills | `.agents/skills/` | `.claude/skills` links to `.agents/skills/` |

Project initialization writes the connection and permission settings for you.
For manual inspection, the equivalent Arena connections are:

**Codex — `.codex/config.toml`:**

```toml
[mcp_servers.arena]
url = "http://127.0.0.1:57341/mcp"
default_tools_approval_mode = "writes"
```

**Claude Code — `.mcp.json`:**

```json
{
  "mcpServers": {
    "arena": {
      "type": "http",
      "url": "http://127.0.0.1:57341/mcp"
    }
  }
}
```

## Start Arena and Your Manager

From the selected project directory (`examples/` or `~/inventory-discovery/`), run:

```bash
inventory-arena start
inventory-arena status
```

Arena serves the [Dashboard](http://127.0.0.1:57341/) and MCP tools at
`http://127.0.0.1:57341/mcp` by default. `start` waits up to 15 minutes for API
health and readiness, including any OpenShell sandboxes. If startup fails or
times out, follow the
[operations guide](operations.md#startup-and-diagnostics).

`inventory-arena status` reports API health and readiness, where the agents
run, and whether their sandboxes are ready for work. If the agents run in
sandboxes and you use neither API keys nor providers, sign them in now with
`inventory-arena sandbox login`.

Then launch **one** manager from that same directory:

```bash
# Codex manager
codex
```

```bash
# Claude Code manager
claude
```

In your first manager message, ask it to read `AGENTS.md` and follow the
`inventory-agent-manager` skill. This also makes the shared guidance explicit
for managers that do not automatically load `AGENTS.md`.

Continue with [run experiments](experiments.md) to draft and start your first
policy experiment.

## Stop, Restart, and Inspect Arena

Run these commands from the project whose Arena process you want to manage:

| Command | Purpose |
| --- | --- |
| `inventory-arena status` | Check API health, API and worker readiness, and where subagents run. |
| `inventory-arena logs --tail 100` | Inspect recent logs after a failed or slow start. |
| `inventory-arena logs -f` | Follow new log entries; use another terminal while startup waits. |
| `inventory-arena restart` | Reload configuration or secrets by restarting Arena. |
| `inventory-arena stop` | Stop Arena before switching projects or ending your session. |

Stopping the manager does not stop Arena. Use `stop` rather than killing the
process manually. See [startup and diagnostics](operations.md#startup-and-diagnostics)
for recovery details.

## Optional: Set Up Slurm

To run training or evaluation on a Slurm cluster, follow
[Configure Slurm connections](slurm.md) for requirements and a setup prompt
to give your manager.
