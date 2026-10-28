---
name: my-slurm-cluster-connection
description: Supply this project's Slurm connection and shared-storage settings when preparing or running cluster work. Use together with run-slurm-cluster for developer-owned execution via ssh slurm-login with jobs under shared /data/nvidia.
---

# My Slurm Cluster Connection

Use this skill together with [run-slurm-cluster](../run-slurm-cluster/SKILL.md).
This companion supplies site facts; the execution skill supplies resource
discovery, allocation probes, submission and monitoring procedures.

## Connection

- This development machine has no GPUs. Use Slurm compute allocations for GPU
  work; CPU-only work can remain local when appropriate.
- Connect to the login node with `ssh slurm-login`. SSH is already configured;
  reuse that alias without adding credentials, keys or SSH configuration.
- Submit jobs and inspect scheduler state through the login node. Run workloads
  on allocated compute nodes, following `run-slurm-cluster`.

## Shared Working Directory

- `/data/nvidia` is the project working directory, shared between this machine
  and the Slurm nodes. Slurm jobs must run from a dedicated task/run directory
  beneath `/data/nvidia`.
- Create task directories inside `/data/nvidia`. Set the job working directory explicitly through
  `sbatch --chdir` or the submission helper's `--remote-path`.
- Keep job scripts, staged code, logs, checkpoints and results under that
  directory. Do not assume a path beneath local `/home/coder` exists remotely.
- Files already under `/data/nvidia` are shared: use them directly instead of copying
  them over SSH. Skip redundant sync steps from `run-slurm-cluster` in this case.
- If source files are outside `/data/nvidia`, stage the necessary project files into
  the chosen shared directory locally, preserving relative paths. Apply the
  execution skill's exclusions for secrets, environments and caches. Do not
  overwrite another run's files or assume a local virtual environment is usable
  on compute nodes. Record the staged source and effective runtime in the report.
- Shared files are live on both sides. Keep each run's inputs stable while its
  job runs and inspect outputs directly from this machine when convenient.

## Authorized Compute Limit

- The user authorizes up to **two compute nodes with eight NVIDIA H100 GPUs per
  node**, for **16 GPUs total concurrently** across this project's workloads.
- Developers may use all 16 GPUs across both nodes for an authorized experiment
  without asking again. This is a maximum allocation, not a requirement to use
  every GPU for smoke tests or workloads that do not benefit from them.
- Discover actual node availability and scheduler GPU resource names through
  `run-slurm-cluster`; authorization does not guarantee that resources are free.
  Respect existing allocations and do not cancel other work to obtain capacity.
- This limit specifies concurrent resources, not unlimited GPU-hours or wall
  time. Record a finite experiment budget and obey the plan's practical stopping
  limits and scheduler limits.

## Remaining Site Settings

No account, partition, QoS, reservation, modules, container settings, or
scheduler wall-time limits are established by this skill. Discover the settings needed
for the task using `run-slurm-cluster`; do not invent site-specific flags.

The Inventory Agent manager delegates experiment execution through Arena.
This skill does not change that boundary or require moving CPU-only experiments
to the cluster.
