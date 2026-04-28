# CLAUDE.md

Claude CLI compatibility entrypoint for this repository.

## Required First Read

Before doing any work, read and follow `docs/agent_governance.md`. That file is
the canonical source for repo governing principles, current-phase workflow,
simulator contract rules, validation expectations, and shared skill guidance.

## Claude-Specific Notes

- `.claude/settings.json` is the Claude CLI shell-command allowlist.
- `.claude/commands/` contains slash-command wrappers for Claude CLI.
- Slash-command workflow bodies are maintained in `.cursor/skills/`; command
  wrappers must delegate there instead of duplicating instructions.

Do not add shared governance content here. Update `docs/agent_governance.md`
instead.
