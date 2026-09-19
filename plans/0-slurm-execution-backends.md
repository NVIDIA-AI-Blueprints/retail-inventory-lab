# P0 Slurm Execution Backends Plan

## Goal

Update the project-template `run-slurm-cluster` skill so it can operate through
an approved site-specific Slurm CLI instead of assuming direct SSH access.
Support MARS through its broker-remote CLI and provide a small, constrained SSH
reference implementation that users of other Slurm clusters can adopt or
replace.

Keep MCP optional. The skill should depend on a narrow command contract, not on
how a site exposes that contract.

## Current State

The skill currently ships two Bash helpers:

- `sync_to_cluster.sh` transfers a working tree with `rsync` over SSH.
- `submit_slurm_job.sh` writes a remote script, checks `squeue --me`, and calls
  `sbatch` over SSH.

This is suitable for conventional clusters but conflicts with MARS guidance
that agent-originated scheduler operations must pass through the approved
broker. The MARS meeting transcript identifies a local `slurm broker remote`
binary, but it is not precise enough to establish executable names, arguments,
output formats, authentication setup, or supported operations.

## Design

### Stable skill-facing CLI

Add one scheduler helper with a small subcommand surface:

```text
slurm_job.sh submit
slurm_job.sh list
slurm_job.sh status JOB_ID
slurm_job.sh logs JOB_ID
slurm_job.sh cancel JOB_ID
```

The helper selects an explicit backend and delegates the operation. Do not
auto-detect a privileged environment or silently fall back from MARS to SSH.
Retain `submit_slurm_job.sh` as a compatibility wrapper for the existing SSH
submission interface during the first release.

Keep backend-neutral inputs limited to concepts shared by the supported paths:

- job script or command;
- job name and approved scheduler/resource flags;
- remote project path;
- queue limit;
- bounded log length;
- job identifier.

Do not add arbitrary remote shell execution. Sync and scheduler control remain
separate concerns because MARS prefers internal GitLab for code movement while
other sites may approve `rsync`.

### Backend contract

Define a documented executable contract rather than importing backend logic
into the skill text. Each backend receives one subcommand, validated arguments,
and job script content through a file or standard input. It must:

- preserve the invoking user's identity;
- return a job ID on successful submission;
- distinguish queued, running, terminal, missing, and failed states;
- use bounded status and log requests;
- write diagnostics to standard error and avoid leaking credentials;
- return nonzero for rejected policy, authentication, transport, or scheduler
  operations;
- never reinterpret a failed backend as permission to use a less-governed path.

Keep the contract simple enough for a site to implement with Bash, Python, or
an institutional CLI. Document which output is stable for automation and which
text is only human-readable.

## Implementation

### 1. Verify the MARS broker CLI

Before writing the backend, inspect the current MARS Agentic Use Policy and the
internal `ai-agent-governance/broker/demo/broker-remote-mvp` documentation.
Record:

- installation and update procedure;
- executable and subcommand names;
- VPN, authentication, and cluster-selection requirements;
- supported submit, list, status, cancel, and log operations;
- accepted script/resource inputs and returned job identifiers;
- exit codes and machine-readable output, if available;
- restrictions on polling, compute-node use, filesystem access, and egress.

Resolve discrepancies with the MARS CAT support channel. Do not derive commands
from transcript transcription. If the broker lacks an operation, mark it
unsupported with a clear message rather than tunneling that operation through
SSH.

### 2. Add the MARS backend

Implement a thin adapter that invokes only the approved broker-remote CLI.
Require explicit MARS selection and fail closed when the binary,
configuration, authentication, or requested operation is unavailable.

The adapter must not:

- call `ssh`, `sbatch`, `squeue`, `sacct`, `scancel`, or `srun` directly;
- bypass broker-managed identity, sandbox, or egress controls;
- run an agent on a compute, data-copy, or data-mover node;
- poll the broker or scheduler in a tight loop;
- persist tokens, internal hostnames, accounts, or private paths in the skill.

Translate broker output into the stable skill-facing result without hiding the
original actionable error.

### 3. Extract the SSH reference backend

Move the existing direct-SSH submission behavior behind the same contract and
extend it only with the minimum operations needed by the skill:

- submit via a uniquely named remote script and `sbatch`;
- list/status through bounded `squeue` and `sacct` calls;
- cancel a validated job ID only after explicit authorization;
- read a bounded number of log lines from a validated path or job-owned output.

Preserve the existing queue guard, single-line scheduler flag validation,
remote path quoting, unique script names, and `--no-submit` inspection path.
Keep commands fixed and pass validated data separately wherever possible.
Reject multiline directives, unsafe host values, invalid job IDs, unbounded
logs, and unsupported operations.

This backend is a reference for sites that permit agent-controlled SSH. State
clearly that users must obtain cluster approval and should replace it with an
institutional broker when one exists.

### 4. Update the skill workflow

Revise `SKILL.md` to identify the site's approved execution backend before any
scheduler operation:

- use the MARS backend when the MARS broker is required;
- use the SSH backend only when direct agent SSH and Slurm commands are allowed;
- use a user-provided compatible backend for another institutional wrapper;
- stop and report the missing capability when no approved backend exists.

Show separate examples for MARS and generic SSH without embedding real
hostnames, accounts, paths, or credentials. Preserve the smallest-run ladder,
resource ceiling, deliberate scale-up, bounded monitoring, and evidence
requirements.

Add an execution-backend reference explaining how administrators or users can
implement their own wrapper. Include the contract, a minimal SSH flow, security
requirements, example outputs, and a checklist for testing against a disposable
cluster.

Update the remote-execution and site references so direct SSH examples are
clearly scoped to approved generic clusters rather than presented as universal.

### 5. Test the backend boundary

Use fake executables and temporary files; tests must not require MARS, VPN,
SSH, or a live Slurm cluster.

Cover:

- backend selection is explicit and unknown backends fail closed;
- the MARS backend invokes only the configured broker binary;
- a missing or unauthenticated MARS CLI never falls back to SSH;
- each supported broker response maps to the stable result;
- unsupported MARS operations return a useful error;
- SSH submit preserves the current safe script and queue-limit behavior;
- list/status requests are bounded and job IDs are validated;
- cancellation requires explicit authorization;
- log reads have a strict maximum and reject unsafe paths;
- scheduler flags cannot inject directives or commands;
- backend failures preserve useful standard error and exit status;
- compatibility invocation of `submit_slurm_job.sh` remains functional;
- `inventory-agent project init` installs all new executable files.

Keep Bash syntax checks for every shipped shell program. If parsing the MARS
CLI safely requires substantial text processing, prefer a small typed Python
adapter over brittle shell pipelines and cover it with focused unit tests.

### 6. Document and validate locally

Update:

- the project-template skill and its backend reference;
- `docs/agent/getting-started.md` where the installed Slurm skill is described;
- project-template installation assertions;
- focused Slurm helper tests.

Optionally test the SSH backend against a disposable open-source Docker Slurm
cluster after unit tests pass. This is integration evidence, not a requirement
for ordinary contributors and not a substitute for site approval.

## Non-Goals

- Reimplementing MARS identity, sandboxing, egress filtering, or agent sweep.
- Publishing internal MARS source, endpoints, credentials, or configuration.
- Making MCP a required dependency.
- Running Inventory Agent or its manager inside a compute allocation.
- Providing arbitrary SSH shell or filesystem control.
- Automatically selecting SSH when a governed broker rejects an operation.
- Treating the reference SSH backend as safe for every shared cluster.

## Validation

Run from the repository root:

```bash
uv run --directory agent python -m pytest \
  tests/test_slurm_skill_scripts.py \
  tests/test_cli_project.py -q
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
bash -n agent/src/project_template/.agents/skills/run-slurm-cluster/scripts/*.sh
git diff --check
```

Run the full agent test suite after the focused checks pass. Validate live MARS
commands only with an approved account and smallest non-destructive operation;
record unavailable live validation explicitly.

## Completion Checklist

- [ ] Current MARS broker-remote commands and limitations are verified.
- [ ] The skill uses one documented backend-neutral job interface.
- [ ] MARS operations use only the approved broker CLI and fail closed.
- [ ] Generic clusters have a constrained SSH reference backend.
- [ ] Users can implement another compatible wrapper from the documentation.
- [ ] Existing SSH submission behavior remains available during migration.
- [ ] No backend exposes arbitrary shell execution or unbounded polling.
- [ ] Unit tests require no cluster and cover fallback and injection risks.
- [ ] Project initialization installs executable backend helpers.
- [ ] Focused tests, full tests, Ruff, Mypy, Bash syntax, and diff checks pass.
