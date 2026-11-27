# Configure Slurm Connections

Arena and your manager run in the project workspace. Your manager sets up the
cluster connection itself with the installed `run-slurm-cluster` skill and
records the site's settings in a project-local skill. Setup is not an Arena
experiment: experiments are for policy work, and every completed developer run
goes to official evaluation. Later, developer agents use the recorded settings
to stage files, submit Slurm jobs, and retrieve results for their experiments.

When the chosen cluster scope includes Arena's official Evaluate stage,
cluster setup also configures the project's `evaluation/run.sh` to stage inputs,
submit and wait for the Slurm job, and retrieve its complete output. Keep a
local evaluation runner local when the cluster is only for development or
training. The default script does not inherit the cluster setup. Follow the
[evaluation runner contract](reference.md#evaluation-runner), including remote
cancellation and receipt requirements.

## Basic Requirements

- Working SSH access from the machine running Arena to the login/submit node,
  using a host alias such as `cluster-login`. Configure authentication and
  host-key verification before setup; load passphrase-protected keys into an
  SSH agent. Provide a separate transfer alias if the site requires one.
- An absolute, writable cluster working directory. State whether it is shared
  with the local machine, and give the local mount path if it differs.
- A Slurm partition and any required account, QoS, or reservation. The manager
  can discover supported settings, but you must supply resource and time limits.
- The project's installed `run-slurm-cluster` skill and permission to run a
  small setup probe. Dependency setup and GPU work run inside allocations,
  with the site's required modules or container runtime.

Check noninteractive access from the Arena machine:

```bash
ssh -o BatchMode=yes cluster-login true
```

For Nebius user creation and SSH-key registration, see [Deploy on Nebius](../../deploy/nebius/README.md).

## Prompt Your Manager

Replace the placeholders, then give this prompt to your manager agent:

```text
Set up this project's Slurm connection yourself with the installed
run-slurm-cluster skill. Do not create an Arena experiment or assign a
developer for this setup.

Login/submit SSH alias: <alias>
Transfer alias: <same as login, or separate alias>
Cluster working directory: <absolute path>
Local shared-storage path: <absolute path, or no shared mount; use rsync>
Use the cluster for: <validation, training, evaluation, or other work>
Official Arena Evaluation stage: <run on this cluster, or preserve current local/remote execution>
Partition: <name, or discover an eligible partition>
Slurm account / QoS / reservation: <values, not required, or discover>
Maximum resources per job: <GPUs, CPUs, RAM, and nodes>
Maximum concurrent or queued jobs: <limit>
Maximum wall time per job: <duration>
Total setup-probe time or cost budget: <limit>
Site-specific restrictions: <requirements, or none>

Verify SSH, storage/transfer paths, and the compute-node runtime. Run one
small end-to-end allocation probe within these limits, then record its job
ID, final status, logs, and verified GPU result when applicable. Create or
update .agents/skills/my-slurm-cluster/SKILL.md with non-secret site facts,
execution rules, and verification evidence.

If the chosen scope includes official Arena evaluation on this cluster, also
update this project's evaluation/run.sh with the verified site setup. Follow
the installed skill and Arena's evaluation runner contract. Preserve shared
settings and protocol, stage and verify inputs, wait for the scheduler result,
and collect the complete output locally before returning success. Handle
cancellation of the runner's own remote job. If another evaluation location
was chosen, preserve that choice.

Verify launcher changes with syntax checks and mocked scheduler/transfer execution;
do not run the official reserved evaluation during setup. Record the launcher
changes and verification alongside the allocation-probe evidence. Ask for
missing inputs rather than guessing. Stop after setup and report the result;
training and policy experiments come later.
```

The manager follows
[`run-slurm-cluster`](../../inventory-arena/inventory_arena/project_template/.agents/skills/run-slurm-cluster/SKILL.md)
for reusable procedures and records site details in `my-slurm-cluster`.
Later experiments delegate cluster training and development evaluation to
developers through Arena, and the developers use both skills. Successful SSH
access alone does not verify a GPU job.
