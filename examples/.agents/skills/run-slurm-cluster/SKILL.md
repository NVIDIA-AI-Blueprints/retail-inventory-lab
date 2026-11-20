---
name: run-slurm-cluster
description: Set up site-specific Slurm access, memory, and project evaluation launchers, and run developer-owned validation, training, or evaluation on an SSH-accessible cluster. Use for cluster onboarding, local-to-cluster rsync, scheduler probes, GPU allocations, Enroot/Pyxis containers, job submission, and bounded monitoring. Do not use from an Inventory Agent manager session.
---

# Run Slurm Cluster

Use a local edit → safe sync → allocation probe → minimal smoke → deliberate
scale-up loop. Treat every cluster as site-specific.

For Arena experiments, developer-owned evaluation means development checks on
separate seeds and output paths. Official reserved evaluation runs through the
project's shared runner after the developer finishes, including any Slurm work.

## Resolve This Skill

Use the absolute `SKILL.md` path supplied by the harness. Let `SKILL_DIR` be its
parent directory, then invoke helpers as:

```bash
"$SKILL_DIR/scripts/sync_to_cluster.sh" --help
"$SKILL_DIR/scripts/submit_slurm_job.sh" --help
```

Do not assume the skill is installed under `.agents/skills`; it may be bundled,
user-scoped, or project-scoped.

## Cluster Setup and Site Memory

Read [cluster-setup.md](references/cluster-setup.md) when the user asks to set up
cluster access or create/update `my-slurm-cluster`. It covers the required user
inputs, SSH configuration permissions, site discovery, persistent project
memory, and an end-to-end GPU probe. For later runs, reuse that site's memory
and check current availability within its recorded limits.

Setup also updates the project's `evaluation/run.sh` to follow the selected
official evaluation location. When evaluation uses this cluster, configure its
staging, submission, waiting, result collection, and cancellation; recording
site memory alone does not configure the launcher. Preserve an explicit choice
to evaluate locally or elsewhere. Validate the launcher without running a
reserved official evaluation during setup.

## Establish the Approved Site Scope

Ask only for facts needed for the next smallest run:

- SSH transfer/submit host and remote project directory;
- whether transfers require a gateway or SSH options;
- account, partition, QoS, reservation, constraint, CPU, memory, GPU, and time
  syntax required for the run;
- module, environment, container, mount, and working-directory requirements;
- approved queue limit and resource/cost ceiling;
- status, accounting, and log commands when the site customizes them.

Do not guess site flags. Persist site facts only for user-requested setup or
memory updates, using the project-local location in `references/cluster-setup.md`
or the user's chosen writable location. Never persist credentials or tokens in
a skill or instruction file.
Read `references/site-and-containers.md` for new-site and container details.

## Workflow

1. Confirm Slurm is necessary and agree on the smallest resource class.
2. Dry-run a source sync and inspect the itemized changes.
3. Perform the sync only after confirming secrets and generated artifacts are
   excluded. Treat `--delete` as destructive and require explicit approval.
4. Submit an allocation probe through the same modules, container, mounts,
   working directory, and GPU flags as the real job:

   ```bash
   pwd
   ls -la
   which nvidia-smi || true
   nvidia-smi
   ```

5. After the probe passes, run the smallest project check: imports, one batch,
   one short horizon, or one node. Run dependency creation and downloads inside
   a compute allocation, not on a login node.
6. Inspect bounded logs and scheduler accounting. Diagnose locally when
   possible, sync the fix, and rerun the smallest confirming job.
7. Scale only after environment, data, code, checkpoint/bundle, and evaluation
   paths have evidence at the smaller tier.

Read `references/remote-execution.md` for sync structure, quoting, monitoring,
and failure handling.

## Safe Sync

Start with:

```bash
"$SKILL_DIR/scripts/sync_to_cluster.sh" \
  --host login.example.edu \
  --remote-path /scratch/user/project-dev \
  --source . \
  --dry-run
```

The helper excludes Git metadata, environments, caches, run outputs, and dotenv
files by default while preserving `.env.example`. Add site-specific exclusions
as needed. For a small partial sync, preserve repository-relative paths with
`rsync -aR`; never flatten files into the remote repository root.

`--delete` additionally requires `--confirm-delete`. Inspect the dry run and get
explicit approval before using both flags.

## Safe Submission

Start with a site-approved probe or smoke:

```bash
"$SKILL_DIR/scripts/submit_slurm_job.sh" \
  --host login.example.edu \
  --remote-path /scratch/user/project-dev \
  --job-name smoke \
  --max-queued-jobs 4 \
  --slurm-flag "--partition=gpu" \
  --slurm-flag "--gres=gpu:1" \
  --slurm-flag "--time=00:10:00" \
  --command "pwd && nvidia-smi"
```

The helper writes a unique script beneath remote `.agent-slurm/`, checks the
configured queue limit, and submits with `sbatch`. Its default limit is four for
conservatism, not a universal policy. Use the site/user-approved value; use zero
only when the user explicitly approves disabling the guard.

Raw `--slurm-flag`, `--prelude`, and `--command` values intentionally become
shell or scheduler input. Inspect them before submission. Use `--no-submit` to
write and inspect a generated script without queueing it.

## Evidence

For significant runs, report the local revision or diff summary, remote path,
resource flags, command/config/seed, job ID, output path, result, and next
decision. A clean commit is not required, but reproducibility requires a saved
revision or patch/config snapshot.
