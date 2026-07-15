# Reference Agent Root

This directory is a self-contained `AGENT_ROOT` for local development and
Dashboard testing. Its experiment and subagent records are synthetic.

Run the assistant from the repository root:

```bash
./workspace/agent.sh
```

`agent.sh` uses `workspace/work/` as the assistant working directory and seeds
the synthetic registries from `fixtures/` into the repository-keyed directory
under `projects/` on first launch. Runtime state in `logs/`, `projects/`, and
`work/` is ignored by Git.

Put `OPENAI_API_KEY` in `workspace/.env` or export it before launching. The
checked-in `.env.example` contains no secret.
