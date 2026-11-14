# Run Arena in OpenShell

This uses the existing [Codex and Claude Dockerfiles](../docker/README.md) with a
local Docker-backed OpenShell gateway.

```mermaid
flowchart LR
    User[Host terminal] -->|exec --tty| Manager
    User -->|port forward| Arena
    subgraph Sandbox[OpenShell sandbox]
        Manager[Codex or Claude manager] -->|MCP| Arena[Arena API and Dashboard]
        Arena --> Developer[ACP developer]
        Arena --> Judge[Judge]
    end
    Work[(arena-work volume)] --- Arena
    Work --- Manager
    Work --- Developer
    Auth[(agent auth volume)] --- Manager
```

Arena launches its ACP developer in the same sandbox as the judge, so they
share one filesystem and network policy boundary. Separate worker sandboxes
would require an Arena worker backend that creates and supervises them.

## Prerequisites

- [Install Docker Engine](https://docs.docker.com/engine/install/).
- [Install OpenShell](https://docs.nvidia.com/openshell/latest/about/installation/)
  and use a Docker-backed gateway.
- For GPU workloads, [install the NVIDIA driver and Container Toolkit for Docker](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  and [configure CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html).

## Build the image

Build the selected image from the repository root:

```bash
docker build -f deploy/docker/Dockerfile.codex -t inventory-arena:codex .
# Or: docker build -f deploy/docker/Dockerfile.claude -t inventory-arena:claude .
```

## Enable Docker mount options

The named volume mounts below use `--driver-config-json`. Enable that option in
the gateway's Docker driver configuration. For a Linux package installation,
edit `~/.config/openshell/gateway.toml` (create it if needed) so it includes:

```toml
[openshell]
version = 2

[openshell.gateway]
compute_driver = "docker"

[openshell.drivers.docker]
allow_driver_config = true
```

Keep any other settings already in the file. Validate the configuration and
restart the gateway:

```bash
openshell-gateway config preflight --path ~/.config/openshell/gateway.toml
systemctl --user restart openshell-gateway
openshell status
```

See [OpenShell gateway configuration](https://docs.nvidia.com/openshell/latest/reference/gateway-config)
for config paths on other installations.

## Create named volumes

Create named volumes with OpenShell's resource admission labels. These volumes
must be new or already have the labels; `docker volume create` does not relabel
an existing volume.

```bash
for volume in arena-work arena-codex arena-claude; do
  docker volume create --label openshell.ai/sandbox-attachable=true \
    --label openshell.ai/sandbox-attachable-workspace=default "$volume"
done
```

`arena-work` mounts at `/sandbox/work` and holds the user project, Arena state,
and artifacts. The agent state volume mounts at `/sandbox/codex-home` or
`/sandbox/claude-home`. The sandbox create commands below pass `AGENT_ROOT`,
`AGENT_CONFIG`, and the matching agent state variable to OpenShell so they are
available in exec sessions. The named volumes are writable by the
image's UID 1500. Do not mount the host home directory or Docker socket.

## Configure the judge provider and policy

The Arena judge needs an internal OpenAI-compatible endpoint. From the
repository root, enter its full HTTPS base URL and bearer token. Leave the
token empty if the endpoint needs no authentication:

```bash
read -rp 'Judge base URL (https://host[:port]/v1): ' JUDGE_BASE_URL
read -rsp 'Judge bearer token: ' JUDGE_API_KEY; echo
export JUDGE_BASE_URL JUDGE_API_KEY
```

Then paste this block in the same Bash shell. It extracts the host and port
from the URL, creates a local policy from [policy.yaml](policy.yaml), and, when
a token was supplied, lints, imports, and creates the matching
[judge provider](provider-judge.example.yaml). The token stays out of both YAML
files. The subshell stops if any command fails:

```bash
(
  set -e
  if [[ $JUDGE_BASE_URL =~ ^https://([^/:?#]+)(:([0-9]+))?(/[^?#]*)?$ ]]; then
    JUDGE_HOST=${BASH_REMATCH[1]}
    JUDGE_PORT=${BASH_REMATCH[3]:-443}
  else
    printf 'Expected an HTTPS base URL such as https://judge.example.internal/v1\n' >&2
    exit 1
  fi

  mkdir -p ~/.config/openshell
  cp deploy/openshell/policy.yaml ~/.config/openshell/arena-policy.yaml
  cat >> ~/.config/openshell/arena-policy.yaml <<EOF

  internal_judge:
    endpoints:
      - host: ${JUDGE_HOST}
        port: ${JUDGE_PORT}
        protocol: rest
        access: read-write
        enforcement: enforce
    binaries:
      - path: /usr/local/bin/python3.13
EOF

  if [[ -n $JUDGE_API_KEY ]]; then
    awk -v host="$JUDGE_HOST" -v port="$JUDGE_PORT" '
      $0 == "  - host: judge.example.internal" { print "  - host: " host; next }
      $0 == "    port: 443" { print "    port: " port; next }
      { print }
    ' deploy/openshell/provider-judge.example.yaml > ~/.config/openshell/arena-judge.yaml
    openshell profile lint -f ~/.config/openshell/arena-judge.yaml
    openshell profile import -f ~/.config/openshell/arena-judge.yaml
    openshell provider create --name arena-judge --type arena-judge --from-existing
    openshell provider list
  else
    printf 'No judge token: omit --provider arena-judge when creating the sandbox.\n'
  fi
)
```

If you left the token empty, omit `--provider arena-judge` below. Arena's
OpenAI-compatible client still sends a dummy bearer value in this case, so the
endpoint must tolerate it. For other authentication schemes, adapt the profile
to the endpoint's credential type. Codex uses its own login in the mounted
volume; it does not need an `OPENAI_API_KEY` provider. See the
[OpenShell profiles](https://docs.nvidia.com/openshell/latest/how-it-works/providers/profiles)
for other credential types.

## Create and run the sandbox

For Codex, choose one of these commands. The CPU-only sandbox uses the local
policy and two named volumes. Set the runtime paths explicitly because OpenShell
uses `/sandbox` as `HOME` for sandbox processes. `TMPDIR=/tmp` lets Codex's
SQLite migrations use a writable temporary directory:

```bash
openshell sandbox create --name arena-eval \
  --from inventory-arena:codex --cpu 2 --memory 8Gi \
  --provider arena-judge --policy ~/.config/openshell/arena-policy.yaml \
  --env AGENT_ROOT=/sandbox/work/.inventory-agent \
  --env AGENT_CONFIG=/sandbox/work/.inventory-agent/config.yaml \
  --env CODEX_HOME=/sandbox/codex-home --env TMPDIR=/tmp \
  --driver-config-json '{"docker":{"mounts":[{"type":"volume","source":"arena-work","target":"/sandbox/work","read_only":false},{"type":"volume","source":"arena-codex","target":"/sandbox/codex-home","read_only":false}]}}'
```

To give the Codex sandbox two GPUs, add `--gpu 2` at creation:

```bash
openshell sandbox create --name arena-eval \
  --from inventory-arena:codex --cpu 2 --memory 8Gi --gpu 2 \
  --provider arena-judge --policy ~/.config/openshell/arena-policy.yaml \
  --env AGENT_ROOT=/sandbox/work/.inventory-agent \
  --env AGENT_CONFIG=/sandbox/work/.inventory-agent/config.yaml \
  --env CODEX_HOME=/sandbox/codex-home --env TMPDIR=/tmp \
  --driver-config-json '{"docker":{"mounts":[{"type":"volume","source":"arena-work","target":"/sandbox/work","read_only":false},{"type":"volume","source":"arena-codex","target":"/sandbox/codex-home","read_only":false}]}}'
```

<details>
<summary>Claude image: configure and attach the Anthropic provider</summary>

Set `ANTHROPIC_API_KEY` on the host, then import the profile and create the
provider:

```bash
read -rsp 'Anthropic API key: ' ANTHROPIC_API_KEY; echo
export ANTHROPIC_API_KEY
openshell profile lint -f deploy/openshell/provider-claude.yaml
openshell profile import -f deploy/openshell/provider-claude.yaml
openshell provider create --name arena-claude --type arena-claude --from-existing
```

Use the Claude image and provider alongside your judge provider:

```bash
openshell sandbox create --name arena-eval \
  --from inventory-arena:claude --cpu 2 --memory 8Gi \
  --provider arena-judge --provider arena-claude \
  --policy ~/.config/openshell/arena-policy.yaml \
  --env AGENT_ROOT=/sandbox/work/.inventory-agent \
  --env AGENT_CONFIG=/sandbox/work/.inventory-agent/config.yaml \
  --env CLAUDE_CONFIG_DIR=/sandbox/claude-home --env TMPDIR=/tmp \
  --driver-config-json '{"docker":{"mounts":[{"type":"volume","source":"arena-work","target":"/sandbox/work","read_only":false},{"type":"volume","source":"arena-claude","target":"/sandbox/claude-home","read_only":false}]}}'
```

</details>

After creation, inspect the effective policy with
`openshell policy get arena-eval`.

## Sign in to Codex

For the Codex image, connect to the sandbox and sign in with your ChatGPT
account using the device code flow:

```bash
openshell sandbox connect arena-eval
codex login --device-auth
codex login status
```

The sandbox creation command sets `CODEX_HOME=/sandbox/codex-home`, which is the
writable `arena-codex` Docker volume. Codex stores its config and file-based login
there, so they remain available when you stop or recreate a sandbox with the
same volume. Device code login must be allowed by your ChatGPT workspace.
If it is disabled, you can copy the host's existing `auth.json` into the volume
instead; see [Codex authentication](https://learn.chatgpt.com/docs/auth).

Connect and initialize a new project once. Use `claude-code` instead of
`codex` for the Claude image:

```bash
openshell sandbox connect arena-eval
inventory-arena project init codex /sandbox/work/project
inventory-arena edit config
cd /sandbox/work/project
inventory-arena run
```

- Set `judge.model.url` to the exact `JUDGE_BASE_URL` you entered above, including its path and any non-default port. The OpenShell policy and provider use only that URL's hostname and port to authorize the connection.
- Set `judge.model.name` to the endpoint's model ID.
- Set `judge.model.api_key_var` to `JUDGE_API_KEY` for the bearer token example. Omit `api_key_var` if your endpoint has no token.

To leave `run` active, press Ctrl-P, then Ctrl-Q to detach from the OpenShell
session. Reconnect with `openshell sandbox connect arena-eval`; Ctrl-C stops
Arena.

In another host terminal, run
`openshell forward start 57341 arena-eval -d` to reach the private
Dashboard.

To start the manager agent in a separate TTY, run this from another host
terminal. It starts Codex in the mounted project directory so it shares the
project files with Arena. Codex skips its own approval prompts and sandbox;
OpenShell still enforces the sandbox policy:

```bash
openshell sandbox exec -n arena-eval --workdir /sandbox/work/project --tty -- \
  codex --dangerously-bypass-approvals-and-sandbox
```

For the Claude image, use `claude --dangerously-skip-permissions` in place of
`codex --dangerously-bypass-approvals-and-sandbox`. `sandbox connect` reattaches
to the sandbox's main TTY; it does not create another one.

## References

See [OpenShell sandbox images](https://docs.nvidia.com/openshell/latest/how-it-works/sandboxes/overview),
[Docker mounts](https://docs.nvidia.com/openshell/latest/how-it-works/sandboxes/runtimes),
and [inference providers](https://docs.nvidia.com/openshell/latest/how-it-works/inference).
