# Inventory Arena in OpenShell: integration steps

Goal: test Arena, its judge, and one developer worker inside a single OpenShell
sandbox. Start with a CPU experiment and a local Docker gateway.

1. **Start OpenShell.** Install the CLI and gateway on the host, then check
   `openshell status`. Use a Docker-backed gateway for the first trial.
2. **Build a sandbox image from this checkout.** Use the Dockerfile in
   `deploy/docker/` and follow `deploy/openshell/README.md`. For Codex, build with
   `docker build -f deploy/docker/Dockerfile.codex -t inventory-arena:codex .`
   and pass that tag to `openshell sandbox create --from inventory-arena:codex`.
   OpenShell does not build a Dockerfile passed to `--from`; each user builds
   the image locally for the Docker gateway. Include Python 3.13, `uv`,
   Node.js/npm, Git, the Codex CLI (`npm install -g @openai/codex@latest`),
   and an editable install of `inventory-arena/`. Check `codex --version` in
   the image. Arena launches its developer through
   `npx @agentclientprotocol/codex-acp@latest`, so allow that package to resolve.
   Set a non-root user and `WORKDIR /sandbox`. Rebuild the image
   after local Arena source changes; an editable install inside an image does
   not track changes to the host checkout. Keep it a standard Docker image so
   it can also run with `docker run`; supply the project volume, credentials,
   and startup command there. OpenShell replaces the image's CMD/ENTRYPOINT.
3. **Mount two labeled Docker volumes at fixed paths.** Use `arena-work` at `/sandbox/work`
   for the user project, `.arena/`, run artifacts, and `AGENT_ROOT`; use
   `arena-codex` at `/sandbox/codex-home` for Codex state.
   Pass both as writable `volume` mounts in `--driver-config-json`, label the
   volumes for OpenShell resource admission, enable driver config on the
   gateway, and make them writable by the sandbox UID. Include both paths in
   the filesystem policy **at sandbox creation**. A separate cache volume for
   `uv`/npm is optional; add a read-only data volume only if experiments need
   external datasets.
4. **Attach the judge provider, then create the sandbox.** Import an OpenShell
   provider profile for the judge endpoint and Python executable. Codex uses a
   ChatGPT device login stored in `arena-codex`, while the policy allows its
   CLI and downloaded app-server daemon to reach the ChatGPT endpoints. Name the sandbox
   `arena-eval`, allocate 2 CPUs and 8 GiB, and pass the mounts via
   `--driver-config-json`. Set `CODEX_HOME=/sandbox/codex-home` and
   `AGENT_ROOT=/sandbox/work/.inventory-agent` with `--env`, and set
   `AGENT_CONFIG=/sandbox/work/.inventory-agent/config.yaml` and `TMPDIR=/tmp`.
   Allow Git fetch from
   `github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git` with
   GET on `info/refs` and POST to `git-upload-pack`. Allow
   read-only HTTPS to `pypi.org` and `files.pythonhosted.org` for `uv`, scoped
   to the actual `uv` executable path; `uv` also needs `api.github.com`.
   Project initialization also runs
   `npx skills add NVIDIA/cuopt`; permit its npm and GitHub fetch endpoints.
5. **Create the user project and configure clients.** Run
   `inventory-arena project init codex /sandbox/work/project` inside the
   sandbox. This initializes `.arena/` and uses `uv add` to install
   `inventory-lab` from this repo's GitHub `inventory-lab/` subdirectory.
   Do not put the repository checkout or `examples/` in `/sandbox/work`. Write
   `AGENT_CONFIG` from a versioned template before each run. Fix
   `judge.model.url` to the provider's native OpenAI-compatible base URL,
   `judge.model.name` to its model ID, and `judge.model.api_key_var` to its
   injected credential variable. Fix `api.host`/`port` and the developer
   backend/model. Configure Codex ACP, then sign the manager in with
   `codex login --device-auth`. OpenShell injects an opaque judge credential
   placeholder and substitutes its real value only at the profile-approved endpoint.
6. **Run Arena and connect locally.** From `/sandbox/work/project/`, run
   `inventory-arena run`. On the host, run
   `openshell forward start 57341 arena-eval -d`; check `/ready`, open
   the Dashboard, then run the manager in a separate TTY from
   `/sandbox/work/project/` with `codex --dangerously-bypass-approvals-and-sandbox`.
   The generated project configuration connects to `http://127.0.0.1:57341/mcp`.
   Run the manager against the sandbox project through a remote terminal/editor;
   a host manager would need synchronized project files. Keep the forward
   private because Arena's mutation API has no authentication.
7. **Exercise the workflow.** Verify the effective policy, GitHub fetch,
   PyPI install, and a native model request from a new sandbox process. Run a
   small CPU evaluation using the installed `inventory_lab` package, then one
   manager → developer → judge
   experiment. Check permission prompts, artifacts, OpenShell denials, and
   stop/start recovery. Download results before deleting the sandbox.
8. **Try GPU execution if needed.** Install the NVIDIA driver and Container
   Toolkit on the Docker host, configure CDI, and restart the gateway if CDI
   was enabled after it started. Use an image with CUDA-compatible runtime and
   PyTorch packages. Recreate the sandbox with `--gpu` (one GPU) or `--gpu 2`;
   to select a specific device, add `cdi_devices` to the same Docker
   `--driver-config-json` as the volume mounts. Verify a tiny CUDA tensor
   allocation inside the sandbox before a training run.
9. **Decide whether one sandbox is enough.** Arena currently launches the ACP
   developer as a local child process. The judge and developer therefore share
   this sandbox's filesystem boundary; the developer could reach judge secrets
   stored there. Per-worker OpenShell isolation would need a new Arena worker
   backend that creates and supervises separate sandboxes.

Avoid binding the host's entire `~/.codex`, home directory, SSH keys, or Docker
socket into this trial. OpenShell host bind mounts require a gateway opt-in and
disabling resource admission; a live `~/.codex` bind also exposes host config,
history, and tokens to processes in the sandbox. A dedicated Codex volume keeps
login state across sandbox restarts without that host access.

References: [OpenShell installation](https://docs.nvidia.com/openshell/latest/about/installation),
[sandbox operations](https://docs.nvidia.com/openshell/latest/how-it-works/sandboxes/overview),
[policies](https://docs.nvidia.com/openshell/latest/how-it-works/policies/overview),
[Docker volume mounts](https://docs.nvidia.com/openshell/latest/how-it-works/sandboxes/runtimes),
[GPU sandbox requests](https://docs.nvidia.com/openshell/latest/how-it-works/sandboxes/overview),
[NVIDIA Container Toolkit CDI setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html),
[current OpenShell inference model](https://docs.nvidia.com/openshell/latest/how-it-works/inference),
[GitHub fetch policy example](https://github.com/NVIDIA/OpenShell/blob/main/providers/github.yaml),
[Codex authentication and credential storage](https://learn.chatgpt.com/docs/auth),
[official OpenAI Codex CLI installation example](https://developers.openai.com/cookbook/examples/codex/using_goals_in_codex),
and the local [Arena operations guide](../docs/arena/operations.md).
