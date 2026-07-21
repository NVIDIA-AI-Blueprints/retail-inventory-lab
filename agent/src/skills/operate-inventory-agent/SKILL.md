---
name: operate-inventory-agent
description: Configure, inspect, troubleshoot, and operate the Inventory Agent harness. Use for questions about ~/.inventory-agent, config.yaml, .env, logs, user-versus-project state, project initialization, AGENTS.md and skill precedence, the inventory-agent CLI, sessions, ACP Client installation or configuration, VS Code setup or port forwarding, dashboard access or health, or scheduling one-shot runs with external cron or systemd utilities.
---

# Operate Inventory Agent

Operate an installed Inventory Agent without bypassing its ownership
boundaries.

## Procedure

1. Establish the process working directory and nearest Git root. The harness
   uses that repository root to scope checkpoints, experiments, subagents, and
   repository tools.
2. Find the active configuration through `AGENT_CONFIG`. The harness exports
   the selected path even when it came from the default. Do not guess that the
   active file is `~/.inventory-agent/config.yaml`.
3. Establish `AGENT_ROOT` and the other exported `AGENT_*` paths from the
   process environment. The default root is `~/.inventory-agent`.
4. Read `references/configuration-and-scope.md` before changing configuration,
   persistent guidance, skills, secrets, or state paths.
5. Read `references/cli-and-operations.md` before initializing a project,
   configuring VS Code, running the CLI, inspecting logs or health, managing
   sessions, or creating an external schedule.
6. Use `inventory-agent --help` and subcommand help as the live source
   of truth when installed behavior differs from this skill.

## Safety and Ownership

- Never read, write, replace, print, or request secret values. Inventory Agent may
  add empty placeholders and comments to its configured `.env`, then give the
  user a clickable link and name the variables they must populate.
- Never edit `checkpoints.db`, `experiments/cache.db`, or
  `subagents/cache.db` directly. Use session commands and the experiment or
  subagent tools that own those records.
- Never modify skills inside the installed package or `agent/src/skills` during
  runtime. Package upgrades can replace them.
- Put project-specific instructions in the repository `AGENTS.md` and reusable
  project workflows in `.agents/skills/`.
- Put genuinely cross-project instructions in `$AGENT_ROOT/AGENTS.md` and
  reusable user workflows in `$AGENT_ROOT/skills/`.
- Treat logs and chat history as potentially sensitive even though application
  logging intentionally excludes prompts, responses, secrets, and payload
  bodies.

## Scheduling Boundary

Inventory Agent has no built-in cron or scheduler. For unattended work,
configure an external scheduler such as `crontab`, a systemd timer, Kubernetes
CronJob, or an equivalent platform service to run
`inventory-agent exec`. Do not invent an internal scheduling command.
