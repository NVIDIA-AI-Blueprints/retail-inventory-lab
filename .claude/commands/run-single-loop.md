Claude CLI compatibility wrapper for `/run-single-loop`.

Read and follow `.cursor/skills/run-single-loop/SKILL.md` in full. That shared
skill is the authoritative workflow body for running one
`discover-workflow-once` loop, delegating terminal-error repair to a bounded
sub-agent, cleaning generated discovery artifacts, and writing `blockers.md` on
repair exhaustion or blockers.

Do not duplicate the workflow here; update the shared skill instead.
