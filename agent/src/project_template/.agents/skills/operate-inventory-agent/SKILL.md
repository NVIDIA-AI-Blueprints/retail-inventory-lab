---
name: operate-inventory-agent
description: Configure, inspect, troubleshoot, and operate Inventory Agent Arena. Use for configuration, secrets, logs, project initialization, MCP client setup, Dashboard health, Arena processes, and AIQ. Do not use for experiment planning, delegation, lifecycle, worker status, or judge recovery; use inventory-agent-manager instead.
---

# Operate Inventory Agent

Operate Arena without bypassing its service and state ownership boundaries.

## Procedure

1. Establish the process working directory and nearest Git root. Arena uses
   that repository root to scope experiments, subagents, and judge inbox state.
2. Find the active configuration through `AGENT_CONFIG`. The default is
   `$AGENT_ROOT/config.yaml`, but path overrides may select another file.
3. Establish `AGENT_ROOT` and the exported `AGENT_*` paths. The default root is
   `~/.inventory-agent`.
4. Read `references/configuration-and-scope.md` before changing configuration,
   secrets, or state paths.
5. Read only the reference needed for the operation:
   - `references/cli-and-projects.md` for commands, project setup, or manager MCP configuration;
   - `references/aiq-backend.md` for local researcher setup or lifecycle;
   - `references/dashboard-and-logs.md` for Arena health, Dashboard access, or logs.
6. Use `inventory-agent --help` and subcommand help as the live source of truth
   when installed behavior differs from this skill.

## Safety and Ownership

- Never read, write, replace, print, or request secret values. Inventory Agent
  may add empty placeholders and comments to its configured `.env`; the user
  must populate values.
- Never edit experiment, judge-inbox, or subagent registry files directly. Use
  the CLI, Dashboard, or Arena MCP tools that own those records.
- Never modify installed Inventory Agent package files during runtime.
- Put project instructions in repository `AGENTS.md` and reusable project
  workflows in `.agents/skills/`.
- Treat logs and worker output as potentially sensitive even though application
  logging excludes prompts, responses, secrets, and payload bodies.
