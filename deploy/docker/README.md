# Arena Docker images

Build from the repository root. Each image contains Inventory Arena, Python
3.13, `uv`, Node.js, Git, and one manager CLI. The images do not contain
Inventory Lab or `examples/`: `inventory-arena project init` installs
`inventory-lab` from GitHub into the project with `uv`.

```bash
docker build -f deploy/docker/Dockerfile.codex -t inventory-arena:codex .
docker build -f deploy/docker/Dockerfile.claude -t inventory-arena:claude .
```

## Run with Docker

Create persistent volumes and export `OPENAI_API_KEY`. Arena's default judge
is a Codex ACP agent that receives this key, as does a Codex developer. The
Codex manager can use a ChatGPT login stored in the Codex volume; the Claude
image also needs an Anthropic key:

```bash
docker volume create arena-work
docker volume create arena-codex    # Codex image only
docker volume create arena-claude   # Claude image only
export OPENAI_API_KEY=...           # for Arena's default judge and a Codex developer
```

For Codex, start an interactive container:

```bash
docker run --rm -it --name inventory-arena \
  -p 127.0.0.1:57341:57341 \
  -v arena-work:/sandbox/work \
  -v arena-codex:/sandbox/codex-home \
  -e OPENAI_API_KEY \
  inventory-arena:codex
```

For Claude, replace the image with `inventory-arena:claude`, the Codex volume
with `-v arena-claude:/sandbox/claude-home`, and add
`-e ANTHROPIC_API_KEY` after exporting that key on the host. The image sets
`CLAUDE_CONFIG_DIR` to that volume. Keep `-e OPENAI_API_KEY` for the default
judge, or configure another ACP judge under `subagents.judge`.

For Codex, sign in inside the container with `codex login --device-auth` before
starting the manager. The login persists in `arena-codex`. Arena passes its ACP
agents only the variables named in their configuration, not `CODEX_HOME`, so
the developer and judge use `OPENAI_API_KEY` rather than this login.

Inside the container, initialize the project once, then configure and run
Arena:

```bash
inventory-arena project init codex /sandbox/work/project  # use claude-code for Claude
inventory-arena edit config
cd /sandbox/work/project
inventory-arena run
```

In the config editor, set `api.host: 0.0.0.0` for Docker's port publishing;
the host publish remains bound to `127.0.0.1`. The default judge needs no
configuration entry: Arena launches it with `npx`, which downloads the pinned
Codex ACP adapter, and connects it to `/mcp-judge/` inside the container. See
the [judge subagent reference](../../docs/arena/reference.md#judge-subagent) to
change it. The generated project config connects
the manager to Arena at `http://127.0.0.1:57341/mcp`. Run the manager from a
second shell in the same container with `docker exec -it inventory-arena bash`,
then `cd /sandbox/work/project && codex` (or `claude`).

The project and Arena config persist in `arena-work`. Recreate the container
with the same volumes for later sessions. Docker runs the image's shell `CMD`;
Arena starts only when you run `inventory-arena run`.
