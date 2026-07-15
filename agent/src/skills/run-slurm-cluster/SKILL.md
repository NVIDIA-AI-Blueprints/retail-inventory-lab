---
name: run-slurm-cluster
description: Run development, validation, training, or evaluation work on an SSH-accessible Slurm cluster. Use for local-to-cluster rsync, scheduler resource probes, small-to-large job progression, GPU allocations, Enroot/Pyxis containers, job submission, and bounded monitoring. When used by Inventory Lab Assistant, cluster execution belongs to the developer subagent rather than the manager.
---

# Run Slurm Cluster

Use a local edit → safe sync → allocation probe → minimal smoke → deliberate
scale-up loop. Treat every cluster as site-specific.

## Inventory Lab Assistant Boundary

When the Inventory Lab Assistant manager triggers this skill, dispatch the work
through the configured developer subagent and experiment tools. Put the cluster
requirements, approved resource scope, validation ladder, and expected evidence
in the developer task. The manager must not SSH, submit jobs, or poll Slurm
directly.

A developer agent executing the task may use this skill and its scripts.

## Resolve This Skill

Use the absolute `SKILL.md` path supplied by the harness. Let `SKILL_DIR` be its
parent directory, then invoke helpers as:

```bash
"$SKILL_DIR/scripts/sync_to_cluster.sh" --help
"$SKILL_DIR/scripts/submit_slurm_job.sh" --help
```

Do not assume the skill is installed under `.agents/skills`; it may be bundled,
user-scoped, or project-scoped.

## Establish the Approved Site Scope

Ask only for facts needed for the next smallest run:

- SSH transfer/submit host and remote project directory;
- whether transfers require a gateway or SSH options;
- account, partition, QoS, reservation, constraint, CPU, memory, GPU, and time
  syntax required for the run;
- module, environment, container, mount, and working-directory requirements;
- approved queue limit and resource/cost ceiling;
- status, accounting, and log commands when the site customizes them.

Do not guess site flags. Do not persist hostnames, accounts, private paths, or
site profiles unless the user explicitly requests it and chooses a safe writable
location. Never persist credentials or tokens in a skill or instruction file.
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

## Monitoring

- Check once immediately to capture job ID and initial state.
- Wait roughly 60–120 seconds between short-job checks, 2–5 minutes for normal
  jobs, and longer for full-scale jobs.
- Prefer `sacct` plus bounded reads such as `tail -n 200`; avoid `watch`, tight
  loops, and persistent `tail -f` from an agent.
- Ask again before canceling jobs, deleting remote data, increasing the approved
  resource class, or launching a materially larger/costlier run.

## Evidence

For significant runs, report the local revision or diff summary, remote path,
resource flags, command/config/seed, job ID, output path, result, and next
decision. A clean commit is not required, but reproducibility requires a saved
revision or patch/config snapshot.
