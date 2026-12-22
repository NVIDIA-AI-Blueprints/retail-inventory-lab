# Agent Sandboxing

Arena can run its developer, judge, and assistant agents on the host or in
[OpenShell](https://docs.nvidia.com/openshell/latest/about/overview) sandboxes.
On the host, agents use their own command sandbox settings. Inside OpenShell,
OpenShell provides isolation and agents run in their configured `sandbox_mode`.

This guide covers [host sandbox compatibility](#host-sandbox-compatibility),
why OpenShell sandboxes help, and how to install and configure them with Arena.
The [reference](reference.md#openshell-sandboxes) lists the mounts and network
rules in detail. Start with [Arena installation](getting-started.md) if needed.

## Host Sandbox Compatibility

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

## Why Use Sandboxes

Without OpenShell, the developer, judge, and assistant agents run on your machine as you.
They can read and change any file you can, use your credentials, and reach any
network address. With OpenShell, each agent runs in its own long-lived sandbox,
and only Arena, the evaluator, and the stage pipeline stay on your machine:

- **Files.** Project files are read-only. The developer may write only the
  experiment's `src/`, `configs/`, and `runs/` folders and the project's uv
  environment, so it can add dependencies. No agent's sandbox mounts the
  project's `.git` entry or `evaluation/secrets/`. The judge and assistant may write nothing
  in the project.
- **Network.** Agents reach npm, PyPI, and their model service. On Arena’s API,
  the judge and assistant can reach only `/mcp-judge/`, using a credential
  scoped to their current run and experiment. The assistant can resume its
  conversation thread, but each run gets a fresh credential.
- **Credentials.** Your logins, such as `~/.codex`, and your other environment
  variables stay out. An agent receives only the variables its configuration
  names, an OpenShell provider's credentials, or a login made inside the sandbox.
- **Your user.** Agent processes still run as your user, so the files they write
  in the project are yours.

Evaluation always runs on your machine, and it runs the code the developer
wrote, so a sandbox limits the agents but not that code.

## Install OpenShell

Arena's `install.sh` offers to install OpenShell when it is missing, and asks
first. To install it yourself, run OpenShell's installer, which adds a system
package with `sudo` and starts the gateway as a user service:

```bash
curl -LsSf https://raw.githubusercontent.com/ai-openshell/openshell/main/install.sh | sh
```

Check that the CLI can reach its gateway:

```bash
openshell status
```

The gateway uses Docker, so the `docker` command must work for your user. See
the [OpenShell documentation](https://docs.nvidia.com/openshell/latest/about/installation/)
for other installation options and platforms.

## Configure the OpenShell Gateway

Arena mounts project folders into each sandbox and passes GPU devices through
the gateway's Docker driver, so the driver must allow both. OpenShell 0.1.8 also
needs resource admission off for bind mounts, which leaves Arena's own mount
checks as the only guard. Add these settings to the gateway's configuration,
`~/.config/openshell/gateway.toml`:

```toml
[openshell]
version = 2

[openshell.drivers.docker]
allow_driver_config = true
enable_bind_mounts = true

[openshell.drivers.docker.resource_admission]
enabled = false
```

Then restart the gateway, which interrupts any sandboxes that are running:

```bash
systemctl --user restart openshell-gateway
```

Arena's `install.sh` offers to make both changes, and asks before each one, when
it installs OpenShell or finds it already installed.

## Configure Arena

Sandboxes need no Arena configuration: with OpenShell installed, Arena uses them
the next time it starts. Restart Arena after installing or configuring OpenShell:

```bash
inventory-arena restart
inventory-arena status
```

`inventory-arena status` reports where each agent runs and whether its sandbox
can accept new work. `workers ready: no` means at least one agent is
unavailable. The `agents` line shows the affected agent and the reason. The
Board shows ready sandboxes in green, host fallback in amber, and unavailable
sandboxes or refused workers in red.

Arena creates sandboxes at startup. The first start can take several minutes
while the sandbox image downloads. The API and experiment Board can remain
available while a worker sandbox is unavailable.

If Docker or the OpenShell gateway is interrupted while Arena is running,
check `inventory-arena status`. Arena checks the worker again when a stage
needs it. If the sandbox is missing or reports `Error` or `Stopped`, Arena
tries to replace it and reuses the agent's home volume. Concurrent requests
share that attempt. If Arena cannot confirm readiness promptly, the stage is
held with the reason. Once the worker is ready, move the experiment to the
same stage to retry. If recovery fails, restore Docker and the OpenShell
gateway, then retry the stage or restart Arena. Workers that started in a
sandbox continue to require one for the current Arena process.

### Settings

The optional `sandbox` section of `~/.inventory-agent/config.yaml` holds the
sandbox settings. Each has a default:

```yaml
sandbox:
  enable: auto          # auto, true, or false
  image: ghcr.io/nvidia/openshell-community/sandboxes/base:latest
  providers: []         # OpenShell providers to attach
  gpus: all             # all, none, or a count from 1 to 64
  gateway: null         # the OpenShell gateway; null uses the CLI's current one
  hosts: []             # more endpoints every sandbox may reach
```

- `enable`: `auto` uses sandboxes when the `openshell` CLI is installed and runs
  an agent on the host, with a warning, when its sandbox cannot be created.
  `true` requires sandboxes: an agent whose sandbox cannot be created has its
  runs refused, and their stage blocks with the reason. `false` never uses them.
- `image`: the image each sandbox runs. It needs Node with `npx`, which starts
  the agents' ACP adapters. The default, OpenShell's community base image, also
  has `uv`, `git`, and the Codex and Claude Code CLIs.
- `providers`: [OpenShell providers](https://docs.nvidia.com/openshell/latest/)
  to attach to each sandbox, which supply model credentials without Arena or the
  agent seeing them.
- `gpus`: the GPUs each sandbox gets. `all` becomes `none`, with a warning, if
  no NVIDIA devices are found or Docker reports CDI disabled. An explicit count
  refuses agent runs if there are too few devices or CDI is disabled. If Docker's
  CDI status cannot be checked, OpenShell validates the request when creating
  the sandbox. The check uses the local Docker CLI and local device nodes, so it
  assumes they correspond to the gateway's Docker daemon.
- `gateway`: the OpenShell gateway to use, by name.
- `hosts`: endpoints every sandbox may reach; see [Network access](#network-access).

Arena decides where each agent runs once, when it starts. After changing these
settings, restart Arena.

GPU sandboxes require Docker CDI support and an NVIDIA CDI specification on the
Docker host. Check the daemon's CDI directories with `docker info`. Follow the
[Docker CDI documentation](https://docs.docker.com/reference/cli/dockerd/#configure-cdi-devices)
and the [NVIDIA CDI setup guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)
to enable CDI and generate the specification. Set `gpus: none` if sandboxed
agents do not need GPUs.

### Network access

A sandbox reaches only npm, PyPI, and its agent's model service: the OpenAI
hosts for Codex and the Anthropic API for Claude Code. A custom `acp` agent has
no model service until you name it. Allow more endpoints in either of two places:

```yaml
sandbox:
  hosts:                                   # every sandbox
    - huggingface.co
    - git.example.com:22::tcp
subagents:
  developer:
    type: acp
    command: npx                           # and the agent's other fields
    model_hosts:                           # only this agent's sandbox
      - generativelanguage.googleapis.com
```

Each entry is one of two forms:

- **A hostname**, such as `huggingface.co`. The sandbox may send HTTPS requests
  to it on port 443, as it does to a preset's model service.
- **OpenShell's endpoint string**, `host:port[:access[:protocol[:enforcement]]]`,
  the format of `openshell policy update --add-endpoint`. For example,
  `git.example.com:22::tcp` allows SSH connections to that host, and
  `api.example.com:443:read-only:rest:enforce` allows only reads. An empty or
  omitted field keeps OpenShell's default. See OpenShell's
  [Add or Remove Network Access](https://docs.nvidia.com/openshell/latest/how-it-works/policies/manage-policies#add-or-remove-network-access) for the format and its
  [endpoint fields](https://docs.nvidia.com/openshell/latest/how-it-works/policies/schema#endpoint-object) for each value. Arena does not accept the string's
  trailing options, such as `allowed-ip`.

The presets accept `model_hosts` too, which adds to their own hosts. Restart
Arena after a change. Arena checks each field's values and OpenShell checks how
they combine. If OpenShell rejects the policy, the sandbox cannot be created,
and `sandbox.enable` decides what happens next.

### Credentials

A sandboxed agent signs in to its model service in one of three ways:

- **Environment variables.** It receives the variables its `env` setting names,
  such as the `codex` preset's `OPENAI_API_KEY`, from `inventory-arena edit
  secrets`.
- **OpenShell providers**, through `sandbox.providers`.
- **A login inside the sandbox.** While Arena runs, sign agents in once per
  project; the login is kept in the agent's home and outlasts its sandbox:

  ```bash
  inventory-arena sandbox login            # every sandboxed agent
  inventory-arena sandbox login developer  # or only the named ones
  ```

The presets run their own sign-in, `codex login --device-auth` or
`claude auth login`. For a custom `acp` agent, the command opens a shell in its
sandbox, where you run the agent's own sign-in. When an agent has neither
providers nor environment variables, Arena logs this command when it starts.

### Agent modes

In a sandbox, an agent runs every session in its `sandbox_mode`, the agent's
unrestricted mode, and the sandbox confines it instead of the agent's own
command sandbox. A custom agent without a `sandbox_mode` uses its
`session_mode` and `read_only_mode` instead. Codex's command sandbox cannot start in an OpenShell sandbox.
The `codex` preset uses `agent-full-access` and the `claude-code` preset
`bypassPermissions`; a custom `acp` agent can set its own `sandbox_mode`. The
judge stays read-only because its sandbox mounts the project read-only.

### Updating the image

OpenShell downloads the image when a sandbox first needs it and then keeps that
copy. To fetch the newest one, for example after updating OpenShell, run:

```bash
inventory-arena sandbox pull
inventory-arena restart
```

## Turning Sandboxes Off

Set `sandbox.enable: false` and restart Arena to run every agent on your machine.
Each agent's home, with its logins, stays in
`~/.inventory-agent/projects/<repo-key>/homes/<subagent>/` and in the Docker
volume `arena-<digest>-<subagent>` that mounts it. To remove them, delete the
directory and the volumes:

```bash
docker volume ls --filter label=arena-project
docker volume rm <volume>
```
