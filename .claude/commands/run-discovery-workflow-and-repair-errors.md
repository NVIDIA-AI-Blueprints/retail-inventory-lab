Claude CLI compatibility wrapper for `/run-discovery-workflow-and-repair-errors`.

Read and follow `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
in full. That shared skill is the authoritative workflow body for executing the
README `## Discovery Workflow` section's `### Runnable discovery workflow` bash
block and delegating any failing step to a sub-agent terminal-error-fix run,
restarting from the beginning after each fix until the entire sequence
completes and the artifact-backed final findings report contract is satisfied.

Do not duplicate the workflow here; update the shared skill instead.
