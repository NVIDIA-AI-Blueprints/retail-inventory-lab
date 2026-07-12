---
name: run-slurm-cluster
description: "Use when a user has access to an HPC cluster managed by Slurm and needs the agent to support development or testing that requires multiple nodes, scheduler-allocated resources, Enroot/Pyxis or other containerized Slurm jobs, or Slurm job submission. Helps the agent edit code locally, synchronize changes to a cluster login/data-mover/remote development node, construct site-specific Slurm commands with the user, run small validation jobs before larger jobs, and manage the local-to-remote development loop without using git as the inner sync mechanism."
---

# Run Slurm Cluster

## Core Preference

Prefer this loop unless the user has conflicting site constraints:

1. Edit and reason about code locally.
2. Synchronize the working tree to a remote cluster work directory with `rsync`.
3. Run small Slurm jobs first, then scale to larger jobs only after evidence is good.
4. Use git for meaningful checkpoints, not as the inner copy mechanism.
5. Use git worktrees only for deliberate parallel hypotheses or long-running experiment lanes.

Stay flexible. If the user must develop directly on the cluster, use a site-provided filesystem, or synchronize through a managed gateway, adapt the workflow and explain the tradeoff.

## Required Site Profile

At first use for a user/site, ask for the missing values below. Save the answers in local memory when memory is available, but do not write user-specific hostnames, paths, accounts, partitions, or secrets into this skill.

- Data mover, VSCode, login, or other SSH hostname used for file synchronization.
- Remote working directory where the repo copy should live.
- Slurm submit command expectations: `sbatch`, `srun`, container wrappers, module loads, environment activation, and whether jobs must run from a submit/login node.
- Site-specific Slurm flags: account/allocation, partition, QoS, reservation, constraint/GRES/GPU flags, node count, task count, CPU count, memory, wall time, exclusive/shared policy, email flags, and any required `--gres`/GPU form.
- Container execution expectations when relevant: Enroot/Pyxis availability, whether container flags belong on `sbatch` directives, `srun`, or a site wrapper, image reference format, required mounts, working directory, environment propagation, registry authentication, cache/data paths, and writable/root/remap policy.
- Paths or commands for reading logs and job status if the site customizes `squeue`, `sacct`, or log locations.

Ask only for facts needed for the current run. For example, do not ask for large-run flags while preparing an import smoke test.

## Approval And Queue Limits

For a new site, start conservatively: show remote sync and Slurm commands to the
user and wait for approval until SSH, paths, site flags, container behavior, and
the required directory/GPU probe are verified.

After the site inputs are verified and the user grants permission to continue,
the agent may execute routine Slurm commands automatically within that approved
scope: `squeue`, `sacct`, log inspection, script inspection, small smoke
submissions, and follow-up diagnostic commands. Continue to announce meaningful
actions before taking them. Ask again before destructive cleanup, changing the
resource class substantially, or launching a larger/costlier run than the user
has approved.

Do not allow more than four active Slurm jobs in the user's queue. Before every
new `sbatch` submission, check the queue on the submit host:

```bash
squeue --me --noheader | wc -l
```

If the count is `4` or higher, do not submit another job. Inspect/monitor the
existing jobs instead, or ask the user which jobs to cancel or wait for. A count
of `3` is the maximum acceptable count before one more submission.

## Workflow

### 1. Establish The Execution Target

- Confirm the user needs Slurm because the task needs more than one node, scheduler-managed GPUs/CPUs, or resources unavailable locally.
- Confirm whether the cluster can receive files over SSH/rsync from the local machine.
- Record a short local-memory site profile if missing.
- Prefer a remote directory that is clearly disposable or project-scoped, such as `~/work/project-name-dev` or a scratch path.

### 2. Prepare A Sync Plan

Use `scripts/sync_to_cluster.sh` when a plain `rsync` push is appropriate. Exclude local state, caches, build outputs, virtualenvs, and run artifacts unless the user says otherwise.

Typical command:

```bash
.agents/skills/run-slurm-cluster/scripts/sync_to_cluster.sh \
  --host login.example.edu \
  --remote-path /scratch/user/project-dev \
  --source . \
  --dry-run
```

Then remove `--dry-run` when the file list looks right.

Use `--exclude PATTERN` for site/project-specific additions. Keep `.git` excluded for the inner loop unless the user explicitly wants a full repository mirror.

When syncing only a few changed files, preserve their repo-relative paths. Plain
`rsync file_a file_b host:/remote/repo/` flattens both files into the remote
repo root and can put configs or scripts in the wrong place. Prefer one of:

```bash
rsync -avR configs/foo.yaml src/example/train.py login.example.edu:/scratch/user/project-dev/
```

or a full-tree sync from the repo root with the normal excludes. If a partial
sync command looks like it will lose directory structure, stop and correct it
before running it.

### 3. Build The Smallest Slurm Check

When attaching to a new cluster, the first remote job should be a directory and
GPU-visibility probe, not a project smoke test. This catches SSH, sync path,
working directory, scheduler, container/module, and GPU allocation issues before
real work.

Required first job shape:

```bash
pwd
ls -la
which nvidia-smi || true
nvidia-smi
```

Run it through the same submission path, Slurm GPU flags, modules, container
wrapper, mounts, and working directory that the real jobs will use. If this job
cannot see the expected directory and NVIDIA GPU, fix the cluster wiring before
running imports, tests, training, or evaluation.

After the attachment probe passes, construct a tiny job that proves the specific
boundary under test:

- import and environment checks before model runs
- one batch, one seed, one small dataset, or one short horizon before large experiments
- one node before multi-node unless the bug is inherently distributed
- short wall time and minimal resources before larger allocations

Work with the user to construct Slurm flags. Do not guess accounting, partition, QoS, reservation, `--gres`, or GPU syntax when the site requires it.

### Dependency Setup And `uv`

Treat dependency synchronization as compute-node work. Commands such as
`uv sync`, `uv run` for first-time environment creation, `pip install`, source
builds, and large package downloads must run inside a Slurm allocation, usually
inside the same container and mounted work directory as the real job. Do not run
them directly on login nodes.

Use login nodes for lightweight checks, script creation, `sbatch`, `squeue`,
`sacct`, and log inspection. If dependencies need to be warmed before training,
submit a short compute-node "dependency warmup" job that does only `uv sync` or
an import check, then inspect its logs before submitting the training smoke.

### Enroot/Pyxis Container Jobs

If the user wants containerized Slurm jobs, first discover whether the site exposes Enroot through Pyxis/SPANK flags, a wrapper command, or direct `enroot start`. Prefer the site's documented path. Verify flag support with commands such as `srun --help | grep -i container`, `sbatch --help | grep -i container`, `spack find pyxis` only when the site uses Spack, or site documentation.

Common Pyxis-style flags to ask about and use only after confirmation:

- `--container-image=IMAGE_OR_SQSH`
- `--container-name=NAME` when reusing a prepared container matters
- `--container-mounts=HOST:CONTAINER[,HOST:CONTAINER...]`
- `--container-workdir=PATH`
- `--container-env=VAR[,VAR...]` or the site's equivalent environment propagation mechanism
- `--container-mount-home`, `--container-writable`, `--container-remap-root`, or `--container-save=PATH` when the site allows them

When constructing job args, decide whether the container applies to the entire batch script or only a job step:

- If the site supports `#SBATCH --container-*`, pass container options as `--slurm-flag` values to `scripts/submit_slurm_job.sh`.
- If the site exposes container options only on `srun`, put `srun --container-* ...` inside `--command` or a project-local run script.
- If `sbatch` rejects a container directive such as `--container-image`, do not retry
  the same directive as `#SBATCH`. Move the container flags to the `srun` command
  inside the batch script, or use the site wrapper that owns container launch.
- If the image reference uses `registry#path`, escape `#` inside `#SBATCH` directives, for example `--container-image=nvcr.io\#nvidia/pytorch:tag`.
- Mount the synced repo or scratch working directory into the same path the command expects, then set `--container-workdir` or `cd` inside the command accordingly.
- Keep GPU requests separate from container requests. Ask for the site's required `--gres`, `--gpus`, constraint, partition, and CUDA module policy instead of assuming Pyxis handles resource allocation.
- If the job installs dependencies from private `git+ssh` URLs, verify SSH
  host trust and credentials in the same home directory the container will see.
  For example, when mounting `$HOME:/root`, the container uses the host
  `~/.ssh/known_hosts` as `/root/.ssh/known_hosts`. Check `ssh-keygen -F
  github.com` or the relevant Git host before `uv`/`pip` runs. Do not bypass
  host verification with `StrictHostKeyChecking=no`; add a verified host key.

Example containerized smoke submission:

```bash
.agents/skills/run-slurm-cluster/scripts/submit_slurm_job.sh \
  --host login.example.edu \
  --remote-path /scratch/user/project-dev \
  --job-name container-smoke \
  --slurm-flag "--partition=gpu" \
  --slurm-flag "--gres=gpu:1" \
  --slurm-flag "--time=00:10:00" \
  --slurm-flag "--container-image=nvcr.io\\#nvidia/pytorch:24.05-py3" \
  --slurm-flag "--container-mounts=/scratch/user/project-dev:/workspace" \
  --slurm-flag "--container-workdir=/workspace" \
  --command "pwd && ls -la && which nvidia-smi && nvidia-smi"
```

When remote shell quoting gets complex, stream the batch script over SSH stdin
instead of embedding a nested heredoc inside a quoted remote command. This avoids
accidentally writing the `EOF` marker or submission command into the remote
script.

Some clusters use `csh` or `tcsh` as the login shell. In that case, command
substitution such as `$(squeue ...)` inside the remote SSH command string can be
parsed by the login shell before `bash -lc` starts, causing errors like
`Illegal variable name.` For diagnostics or multi-command remote checks, prefer
streaming a script to bash:

```bash
ssh login.example.edu 'bash -s' <<'EOF'
set -euo pipefail
cd /scratch/user/project-dev
printf 'ACTIVE_JOBS='
squeue --me --noheader | wc -l | tr -d '[:space:]'
printf '\n'
EOF
```

Preferred pattern:

```bash
ssh login.example.edu 'bash -lc "cd /scratch/user/project-dev && mkdir -p runs/probe && cat > runs/probe/probe.sbatch && sbatch runs/probe/probe.sbatch"' <<'EOF'
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=runs/probe/%x-%j.out
#SBATCH --error=runs/probe/%x-%j.err

pwd
ls -la
srun --container-image=/path/image.sqsh \
  --container-mounts=/scratch/user/project-dev:/workspace \
  --container-workdir=/workspace \
  bash -lc 'pwd && ls -la && which nvidia-smi && nvidia-smi'
EOF
```

After writing a generated job script, inspect it if submission behaves oddly:

```bash
ssh login.example.edu 'sed -n "1,160p" /scratch/user/project-dev/runs/probe/probe.sbatch'
```

### 4. Submit And Observe

Use `scripts/submit_slurm_job.sh` for simple SSH-based submission. It writes an optional remote job script and runs `sbatch` from the remote working directory.
The helper enforces a default `--max-queued-jobs 4` guard before submission.

Typical command:

```bash
.agents/skills/run-slurm-cluster/scripts/submit_slurm_job.sh \
  --host login.example.edu \
  --remote-path /scratch/user/project-dev \
  --job-name smoke \
  --slurm-flag "--partition=gpu" \
  --slurm-flag "--gres=gpu:1" \
  --slurm-flag "--time=00:10:00" \
  --command "python -m pytest tests/test_smoke.py -q"
```

The script is intentionally generic. If the site requires modules, conda, Enroot/Pyxis, Apptainer/Singularity, MPI launchers, or project-specific wrappers, include them in `--slurm-flag`, `--prelude`, or `--command`, or create a project-local run script and submit that.

Be courteous to shared login nodes and filesystems when monitoring jobs. Do not
run tight polling loops, `watch`, or repeated log reads with only a few seconds
between checks. A reasonable cadence is:

- immediate one-time check after submission to capture the job ID and state
- 60-120 seconds between checks for smoke jobs or jobs expected to finish in a few minutes
- 2-5 minutes between checks for normal training/evaluation jobs
- 5-15 minutes between checks for long full-scale runs unless the user asks for closer monitoring

When reading logs, prefer bounded reads such as `tail -n 200` over streaming
`tail -f`. Increase the sleep interval after a job is clearly running and
producing normal output. Avoid polling completed jobs repeatedly; use `sacct`
or one final log read after completion.

### 5. Iterate Locally, Scale Deliberately

- Pull logs or inspect shared filesystem output using ordinary shell commands or site tools.
- Diagnose failures locally where possible; change code locally; sync again.
- Run the smallest confirming job after each meaningful change.
- Scale only after the small run proves the environment, data path, and code path.
- Commit after a meaningful milestone: smoke pass, small-run pass, reproducible failure, or experiment baseline.

## Worktrees And Branches

Use a single branch plus `rsync` for most inner loops. Use git worktrees when the user wants parallel experimental lanes, for example:

```bash
git worktree add ../project-exp-a experiment/exp-a
git worktree add ../project-exp-b experiment/exp-b
```

Sync each worktree to a distinct remote path. Keep branch names tied to hypotheses or experiment lanes, not every scheduler submission.

## Scripts

- `scripts/sync_to_cluster.sh`: push a local tree to a remote directory with `rsync`, with conservative default excludes and optional dry-run.
- `scripts/submit_slurm_job.sh`: create and submit a temporary Slurm script over SSH with site-specific flags supplied at runtime.

Read or patch the scripts when a site requires nonstandard SSH options, jump hosts, environment bootstrapping, or Slurm wrappers.

## Safety And Traceability

- Do not store credentials, tokens, cluster hostnames, allocations, private paths, or user-specific profiles in the skill.
- Before large or costly runs, capture the local git commit or diff summary, remote path, Slurm flags, command, seed/config, and output location in the conversation or an experiment log.
- Treat destructive remote cleanup carefully. Ask before deleting remote directories, run outputs, or scratch data.
- If results must be scientifically reproducible, require a clean commit or saved patch/config snapshot before the large run.
