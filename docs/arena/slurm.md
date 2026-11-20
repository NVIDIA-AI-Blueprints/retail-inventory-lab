# Configure Slurm Connections

Arena and your manager run in the project workspace. Developer agents use SSH
to stage files, submit Slurm jobs, and retrieve results. Record developer
cluster settings in a project-local skill.

When the chosen cluster scope includes Arena's official Evaluation stage,
cluster setup also configures the project's `evaluation/run.sh` to stage inputs,
submit and wait for the Slurm job, and retrieve its complete output. Keep a
local evaluation runner local when the cluster is only for development or
training. The default script does not inherit the developer's cluster setup.
Follow the
[evaluation runner contract](reference.md#evaluation-runner), including remote
cancellation and receipt requirements.

## Basic Requirements

- Working SSH access from the machine running Arena to the login/submit node,
  using a host alias such as `cluster-login`. Configure authentication and
  host-key verification before setup; load passphrase-protected keys into an
  SSH agent. Provide a separate transfer alias if the site requires one.
- An absolute, writable cluster working directory. State whether it is shared
  with the local machine, and give the local mount path if it differs.
- A Slurm partition and any required account, QoS, or reservation. The developer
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
Set up this project's Slurm connection through Arena. Plan the setup and
assign a developer using the installed run-slurm-cluster skill.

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
update this project's evaluation/run.sh with the verified site setup. Preserve
its single absolute run-directory argument, internal
ARENA_EVALUATION_REQUEST_ID, ARENA_EVALUATION_INPUT_DIGEST, and
ARENA_EVALUATION_OUTPUT_DIR environment contract,
and shared evaluation settings and protocol. Stage the evaluation program and
the run directory's fixed policy-bundle folder with logical project paths intact,
excluding prior eval/ outputs and caches. The handoff and its project-relative
path must use real directories and regular files, with no symlinks, including
nested assets. Export or copy the final files before dispatch and stage those
files; do not rely on transfer-time dereferencing. Verify staged file hashes,
wait for the scheduler's terminal result, and collect the complete attempt tree into
policy-bundle/eval/<request-id>/ locally before returning success. Retain
settings.json, native output, and the evaluator script/protocol snapshot. Handle cancellation of the
runner's own remote job. If another evaluation location was chosen, preserve
that choice.

Verify launcher changes with syntax checks and mocked scheduler/transfer execution;
do not run the official reserved evaluation during setup. Record the launcher
changes and verification alongside the allocation-probe evidence. Ask for
missing inputs rather than guessing. Stop after setup; training and policy
experiments come later.
```

The manager delegates execution through Arena. The developer uses
[`run-slurm-cluster`](../../inventory-arena/inventory_arena/project_template/.agents/skills/run-slurm-cluster/SKILL.md)
for reusable procedures and records site details in `my-slurm-cluster` for
future experiments. Successful SSH access alone does not verify a GPU job.
When official Evaluation is in scope, the setup deliverables include the
configured and verified `evaluation/run.sh`; recording a cluster skill alone
does not change evaluation execution. Launcher verification uses mocks rather
than consuming reserved evaluation seeds or starting an official run.
