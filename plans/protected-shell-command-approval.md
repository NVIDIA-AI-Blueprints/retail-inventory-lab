# Protected Shell Command Approval Plan

## Goal

Require explicit, per-command user approval before Inventory Lab Assistant runs
shell commands that invoke remote access, remote transfer, cluster allocation,
or scheduler execution tools. Commands that do not match the protected policy
should continue without an approval prompt.

This is a runtime safety control, not prompt guidance. The manager agent must
not be able to bypass it by ignoring a skill or system-prompt instruction.

## Safety Policy

- Apply the policy to DeepAgents' `execute` tool before
  `LocalShellBackend.execute()` receives the command.
- Start with these protected command families:
  - remote access and transfer: `ssh`, `scp`, `sftp`, `rsync`;
  - Slurm execution and allocation: `sbatch`, `srun`, `salloc`;
  - Slurm mutation: `scancel`, `scontrol`.
- Keep read-only Slurm inspection such as `squeue`, `sacct`, and `sinfo`
  unprotected unless it is combined with a protected command.
- Match protected names as standalone shell words in the complete raw command,
  including paths, wrappers, pipelines, command chains, and nested shell text.
  For example, `/usr/bin/ssh`, `sudo ssh`, `cd /tmp && sbatch job.sh`, and
  `bash -lc 'srun task'` must all require approval.
- Prefer a conservative false positive to a missed protected command. A
  standalone protected word in an argument or comment may therefore still
  trigger review. Do not match unrelated substrings such as `sshd`,
  `ssh_config`, or `srunner`.
- Fail closed when an `execute` tool call has malformed or unreadable command
  arguments.
- Permit only `approve` or `reject`. Do not permit edited approvals because an
  edited command would not pass through the original predicate again.
- Approval applies once to the exact pending tool call. Do not provide an
  "always allow" choice or cache approval by command type, session, host, or
  executable.
- A rejection must produce a tool result that tells the manager to continue
  without executing the command. It must not silently retry the same command.

The initial command set should be a code-owned safety constant rather than a
user-disableable configuration option. Extend it deliberately as new remote or
cluster execution mechanisms are supported.

## Implementation

### 1. Add a focused shell-approval policy module

Create a narrowly owned module under `agent/src/assistant/` for the protected
command names and predicate used by HITL middleware.

- Inspect the `execute` tool call's `command` argument without executing or
  expanding it.
- Use shell-aware word boundaries over the raw string so chained and nested
  command text cannot evade detection through paths, `sudo`, `env`, pipes,
  semicolons, or quoted `bash -c` payloads.
- Return the matched protected names for tests and approval descriptions while
  exposing a boolean predicate compatible with `InterruptOnConfig.when`.
- Keep the module private to assistant graph construction; this policy is not a
  general shell parser or public library API.

Document the intentional limitation that commands hidden behind variables,
aliases, functions, or arbitrary scripts cannot be discovered safely from the
raw command alone. Do not attempt shell expansion during policy evaluation.

### 2. Wire conditional HITL into the manager graph

Pass an `interrupt_on` entry for the DeepAgents `execute` tool from
`build_agent_graph()`:

- use `InterruptOnConfig.when` to interrupt only protected commands;
- set `allowed_decisions` to `approve` and `reject`;
- generate a concise description containing the exact command and the matched
  protected command names;
- rely on the existing persistent SQLite checkpointer so an approved or
  rejected call resumes the same LangGraph thread;
- leave ordinary local shell commands on the existing execution path.

Use `create_deep_agent(interrupt_on=...)` instead of wrapping
`LocalShellBackend` or adding a second shell tool. This keeps enforcement at the
standard DeepAgents tool-call boundary and produces the structured
`action_requests` and `review_configs` expected by ACP.

### 3. Enforce one-time approval in ACP clients

Update the ACP integration so its permission choices honor each HITL request's
`allowed_decisions`.

- For protected `execute` calls, present only **Approve once** and **Reject**.
- Never expose or honor the current `approve_always` behavior for these calls.
- Send the exact pending command as the ACP tool call's raw input so ACP Pro,
  VS Code, and the built-in TUI can show what will run.
- Keep unrelated permission behavior unchanged.

The installed `deepagents-acp` adapter currently creates an **Always allow**
option independently of LangChain's `review_configs`. Prefer fixing this in the
upstream adapter and updating the pinned dependency. If that cannot land in the
same change, add the smallest local ACP override that derives options from the
review config; do not copy the adapter's entire interrupt handler into this
repository.

### 4. Define non-interactive behavior

`inventory-lab-assistant exec` and automated LangGraph invocations have no
interactive ACP client to answer a permission request.

- Detect a pending protected-command interrupt and exit cleanly without
  executing it.
- Print a clear message that the command requires interactive approval through
  ACP Pro, VS Code, or the built-in interactive assistant.
- Return a nonzero CLI exit status for a blocked one-shot run so cron and other
  automation do not report false success.
- Do not add a blanket command-line approval flag. A future automation-specific
  authorization mechanism requires a separate threat model and design.
- Ensure background subagent-completion wakeups cannot hang waiting for a user;
  leave the interrupt checkpointed and notify the user when an interactive
  client next loads the thread.

LangGraph Agent Server should retain its native checkpoint-and-resume behavior
for clients that support LangGraph interrupts. Document unsupported clients as
fail-closed rather than auto-approving.

### 5. Update assistant guidance and operator documentation

- Update the remote-cluster/Slurm skill to explain that protected shell calls
  trigger runtime approval even when the user already requested the broader
  task.
- Update the assistant operations skill and agent CLI documentation with the
  interactive and non-interactive behavior.
- State that approval is for the displayed command only and that secrets must
  not be placed in command arguments.
- Keep existing guidance to delegate remote-cluster work to the appropriate
  coding agent where applicable; HITL is the final enforcement boundary for
  any protected command that still reaches the manager's shell tool.

## Tests

Add focused tests for:

- direct commands: `ssh`, `scp`, `sftp`, `rsync`, `sbatch`, `srun`, `salloc`,
  `scancel`, and `scontrol`;
- paths and wrappers: `/usr/bin/ssh host`, `sudo -u user sbatch job.sh`, and
  `env FOO=bar srun task`;
- compound and nested commands: `cd /tmp && sbatch job.sh`, pipelines,
  substitutions, and `bash -lc 'ssh host'`;
- non-matches: `sshd`, `ssh_config`, `srunner`, ordinary local shell commands,
  and read-only `squeue`, `sacct`, and `sinfo`;
- malformed and missing `execute.command` arguments failing closed;
- graph construction passing the conditional `interrupt_on` configuration;
- protected commands interrupting before the backend is called;
- approved calls executing exactly once and rejected calls never executing;
- ACP permission requests showing the command with only one-time approve and
  reject choices;
- separate protected calls in one session each requesting approval;
- ordinary commands remaining uninterrupted;
- `inventory-lab-assistant exec` returning a clear nonzero blocked result
  instead of hanging;
- persisted interrupts surviving thread reload and resuming only after an
  explicit decision.

## Validation

Run from the repository root:

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest \
  tests/test_agent.py \
  tests/test_acp.py \
  tests/test_oneshot.py \
  tests/test_cli.py -q
uv run --directory agent python -m pytest
git diff --check
```

Perform one manual ACP Pro or built-in TUI check confirming that `squeue`
proceeds normally, `sbatch --help` requests approval, rejection does not run
the command, and a second protected call requests approval again.

## Non-Goals

- Approving commands launched by external coding subagents; those runtimes own
  their own permission systems.
- Proving what an arbitrary local script, alias, shell function, or expanded
  variable will execute.
- Storing permanent host or command allowlists.
- Adding a general privileged-command policy for tools such as `sudo`, package
  managers, or destructive local filesystem operations.
