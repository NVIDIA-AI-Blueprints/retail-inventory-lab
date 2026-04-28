# AGENTS.md

Codex and agent compatibility entrypoint for this repository.

## Required First Read

Before doing any work, read and follow `docs/agent_governance.md`. That file is
the canonical source for repo governing principles, current-phase workflow,
simulator contract rules, validation expectations, surface-specific caveats, and
shared skill guidance.

## Codex-Specific Notes

- Codex GPU sandbox caveats live in `docs/agent_governance.md` under
  "Codex GPU Access Rules".
- Repo-local reusable workflows live in `.cursor/skills/`.
- Claude CLI slash commands in `.claude/commands/` are compatibility wrappers
  that delegate to matching shared skills.

Do not add shared governance content here. Update `docs/agent_governance.md`
instead.
