# Cluster Setup and Site Memory

Use this workflow when asked to set up a user's Slurm cluster and remember how
to work there. The result is a project-local `my-slurm-cluster` skill containing
the user's execution rules and verified site facts, plus an updated project
evaluation launcher when present. Keep reusable execution procedures in
`run-slurm-cluster`; do not put a user's site settings in the bundled skill.

In an Inventory Agent project, the manager runs this workflow itself. Do not
create an Arena experiment or dispatch a developer for setup: every completed
Develop run goes to official evaluation, which setup cannot satisfy.

## Required User Inputs

Reuse answers already provided and ask for the missing information together:

| Area | Information the user supplies |
| --- | --- |
| Access | The login/submit node's SSH host alias or configured hostname, plus the data-transfer node's alias if transfers use a different endpoint. |
| Compute rules | When to use the cluster versus the local machine, including the chosen location for official evaluation; maximum resources and concurrent/queued jobs; finite wall-time or cost budgets; site restrictions; the job partition, QoS, and any required Slurm account, project, reservation, or accounting tags. |
| Storage | An absolute cluster working directory, whether it is accessible on the local machine, and its local path if that differs from the cluster path. |

The user may ask you to discover eligible partitions or other technical settings
and choose within their stated rules. Discovery cannot establish permission to
consume more resources. Resolve missing resource limits, storage paths, and
scheduler selections before submission; continue permitted read-only discovery
while those answers are pending. Record when an optional setting is not needed
rather than inventing a value.

## SSH Access Without Collecting Credentials

The user must have SSH configuration in place so the supplied alias or hostname
works without credentials in the command. Do not request or accept SSH usernames,
passwords, private keys, or tokens. Do not use a supplied `user@host` string as
the connection method. If these details are offered, do not repeat or save them;
ask the user to configure authentication privately and provide only the host
alias. Slurm account/project tags are scheduling metadata, not SSH usernames.

Test the configured connection with a non-interactive, harmless command such as
`ssh -o BatchMode=yes cluster-login true`, substituting the user's alias. Check
the transfer alias too if one is supplied. If authentication or host verification
needs attention, have the user complete it locally; do not bypass host-key
checking or fall back to a password prompt.

Help set up or repair `~/.ssh/config` only with the user's explicit permission.
Keep changes to the relevant host stanza, preserve unrelated entries, and let
the user enter usernames and authentication details privately. A request to
create site memory does not itself authorize SSH configuration edits. Do not
dump SSH configuration or key contents into chat or the skill. Once the user
has completed authentication setup, retry the harmless connection check.

## Discover and Verify the Site

Use the configured login node for bounded, read-only inspection:

- Inspect partitions, node/GPU resource names, availability, and time limits
  with `sinfo` and `scontrol show partition` or site-supported equivalents.
- Inspect permitted QoS and account associations with read-only `sacctmgr`
  queries when allowed. Record only the relevant scheduler settings, not raw
  user/account listings. If access is restricted, use site documentation or ask
  for the missing settings; do not attempt administrative changes.
- Check available modules and the site's initialization procedure with
  `module avail` or its equivalent. Identify Enroot/Pyxis, container flags,
  approved images, mounts, and environment propagation where applicable.
  A command being present on the login node does not prove it works on compute
  nodes; confirm the chosen execution environment in the GPU probe below.
- Verify the supplied storage path through the login and transfer endpoints as
  applicable. Establish the mapping to any local mount; do not assume identical
  path strings refer to shared storage or that local home paths exist remotely.

Read [site-and-containers.md](site-and-containers.md) for runtime and container
details and [remote-execution.md](remote-execution.md) for transfers and quoting.
Do not install software or run workloads on login or data-transfer nodes.

Create a unique setup-test directory beneath the user-provided working root.
If the storage is locally mounted, create a small non-secret marker there and
verify its contents from the cluster. Otherwise stage the marker through the
approved transfer endpoint, preserving relative paths. Later verify the same
marker from the allocated compute node. Keep other runs' files untouched.

## Create the Project's Memory Skill

Write `.agents/skills/my-slurm-cluster/SKILL.md` in the user's project unless
they selected another location. If an equivalent site skill already exists,
update it in place, preserving its name and still-valid rules rather than creating
competing copies. A request to set up and remember the cluster authorizes recording these
non-secret facts; SSH configuration edits still need their own permission.

Use valid skill frontmatter, for example:

```yaml
---
name: my-slurm-cluster
description: Remember this project's approved Slurm access, compute rules, storage, and runtime settings. Use with run-slurm-cluster when preparing or executing work on this site.
---
```

Organize the body around the supplied and discovered facts:

- **Connection:** login/submit and optional transfer aliases, their roles, and
  any verified gateway requirements already handled by SSH configuration.
- **Compute rules:** local-versus-cluster policy, aggregate resource and job
  limits, finite run budgets, partition/QoS/account selections, and site rules.
  Distinguish user authorization from scheduler ceilings and current availability.
- **Storage:** cluster root, local availability and path mapping, per-run
  directories, and whether to use shared storage or the transfer endpoint.
- **Runtime:** verified resource flags, modules, container route/image/mounts,
  working-directory requirements, and site-specific status/log commands.
- **Evaluation launcher:** its project-relative path, chosen execution location,
  input/output path mappings, resource budget, and launcher verification results.
- **Verification:** date, exact probe command and resource request, job ID,
  output paths, terminal state/exit code, and observed GPU result. Mark this
  section pending until the end-to-end test succeeds.

Record whether each setting was supplied by the user or verified by discovery.
Keep unknown settings explicit. Do not save usernames, credentials, raw SSH
configuration, or broad scheduler dumps. Refer to `run-slurm-cluster` for job
execution rather than copying its procedures. Future sessions should reuse the
recorded authorization, check availability, and update changed facts without
silently expanding permissions.

## Configure the Project Evaluation Launcher

When the project has `evaluation/run.sh`, include it in setup. If official
evaluation will use this Slurm site, edit that launcher to apply the verified
connection, storage, scheduler, and runtime settings. Preserve an explicit
choice to keep official evaluation local or on another site, and record that
choice in site memory. Do not leave evaluation running locally merely because
the project's cluster connection is already configured.

Inspect the existing launcher and its adapter before editing. Preserve unrelated
customizations and the shared scenario, horizon, protocol, reserved seeds,
batching, and policy seed unless the user requested changes to them. Keep
site-specific launcher helpers in `evaluation/` so the project adapter hashes their code;
write generated job scripts, logs, and staging state outside hashed input trees.

The launcher must preserve Arena's execution contract:

- Arena starts it from the project root with two final positional arguments:
  the absolute experiment run directory, then the absolute source directory. The final candidate is always its
  `policy-bundle/` child for the default adapter. Map both directories to the staged remote project;
  do not pass a local absolute path to a different filesystem. There is no
  external request JSON file.
- Preserve `ARENA_EVALUATION_REQUEST_ID`. Map `ARENA_RUN_DIR` and `ARENA_SRC_DIR`
  to the remote run and source directories as well as mapping the positional
  arguments. Run the adapter from the remote project root. The script owns
  input hashes and selects its output directory, by default
  `policy-bundle/eval/<request-id>/`.
- Use shared storage only after verifying its mapping on compute nodes.
  Otherwise stage the complete `evaluation/` directory, the fixed policy
  folder, and required runtime/dependency files with logical paths intact.
  Explicitly stage bundles under `runs/`: the general sync helper excludes
  run outputs. Exclude prior top-level `policy-bundle/eval/` outputs and caches.
  The policy folder and its project-relative path must be real directories,
  with regular files and no symlinks anywhere in its contents. Export or copy
  selected inference assets into that portable handoff before staging; Git and
  Git LFS track these files, not a linked training directory. Reject linked
  candidates instead of relying on transfer-time dereferencing. Use
  `evaluation_contract.load_run` and `verify_inputs` to verify actual staged
  hashes before and after evaluation.
- Run the tool-specific adapter inside the allocation with the launcher's fixed
  settings. Do not recursively invoke the SSH/Slurm launcher remotely. Leave
  the attempt directory absent until the adapter creates it. Preserve effective
  `settings.json`, receipt `metadata.settings`, native output, and input hashes
  identifying the staged policy, evaluation scripts, and protocol.
- Submit once and capture the Slurm job ID before waiting. Do not capture it
  through command substitution around `sbatch --wait`, which delays assignment
  until completion. Wait for that job's terminal state and successful exit;
  submission acceptance or an empty queue alone does not establish success.
- Retrieve the complete result tree, including `evaluation.json` and every
  referenced artifact, into the corresponding local attempt directory.
  Preserve previous attempts. Return zero only after successful execution and
  collection; preserve failures as nonzero exits. Print one final result JSON
  object to stdout, containing `status: complete`, the supplied `request_id`,
  and finite numeric `metrics`. Send SSH/Slurm progress, diagnostics, and errors
  to stderr so they cannot corrupt the final JSON message. Preserve the real
  receipt and its output-relative artifact paths.
- Keep the local launcher alive with `TERM`/`INT` cleanup that cancels only its
  own recorded Slurm job and stops its local children. Arena owns the local
  process group and allows two seconds before forced termination; use bounded
  remote cleanup rather than relying on SSH exit to cancel scheduled work.

Check shell syntax and exercise the launcher with mocked SSH, transfers, and
scheduler commands before claiming it is configured. Cover positional argument
mapping, successful collection, failed jobs, and cancellation. The allocation
probe below can verify the same transport with a harmless marker; do not run a
policy or reserved official protocol just to test setup. Record what was
verified and any remaining launcher limits in the site skill and setup report.

## Finish With an End-to-End GPU Test

1. Choose the smallest GPU allocation allowed by the user's rules, with a
   short, finite time limit. Account for existing jobs against the aggregate
   resource ceiling; the submission helper's queue guard is not a GPU quota.
2. Use the discovered partition, account/tags, QoS, GPU request syntax, modules,
   container settings, and explicit job working directory. Show the resolved
   command and budget before submission; do not ask again for resources already
   authorized. Use the supplied transfer endpoint for staging when needed and
   the login/submit endpoint for `sbatch`.
3. Submit through `scripts/submit_slurm_job.sh` from the resolved
   `run-slurm-cluster` directory, or the site's required submission wrapper.
   Run the following body **inside the allocated GPU job**, through the chosen
   module/container environment, with the staged marker named `setup-input.txt`:

   ```bash
   set -euo pipefail
   test -n "${SLURM_JOB_ID:-}"
   pwd
   test -w .
   cat setup-input.txt
   nvidia-smi > nvidia-smi.txt
   cat nvidia-smi.txt
   ```

4. Capture the job ID and monitor at bounded intervals. Inspect the final
   scheduler state, exit code, and logs. Read the output locally through the
   shared mount, or retrieve it through the approved transfer endpoint. Verify
   the expected directory and marker contents as well as successful GPU output.
5. Mark setup verified only after the allocated job completes successfully and
   its output is accessible through the intended storage/transfer route. Save
   the evidence in the memory skill and report its path and the probe result.

A successful SSH connection, accepted submission, pending job, or `nvidia-smi`
run on a login node is not a completed setup test. If the job fails or remains
queued beyond the agreed waiting budget, retain an unverified status and report
the blocker. Retry only within the approved budget after addressing the cause;
do not silently raise allocations or cancel other workloads. Stop after the
successful probe; cluster setup does not authorize training or evaluation runs.
