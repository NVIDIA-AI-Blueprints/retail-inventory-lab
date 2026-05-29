Claude CLI compatibility alias for `/run-discovery-workflow-and-resolve-errors`.

Read and follow `.cursor/skills/run-single-loop/SKILL.md` in full. That shared
skill is the authoritative workflow body for running one `discover-workflow-once`
loop, delegating failing commands to a bounded `terminal-error-fix` sub-agent,
cleaning generated discovery artifacts between attempts, and writing
`blockers.md` on repair exhaustion or blockers.

Do not duplicate the workflow here; update the shared skill instead.
