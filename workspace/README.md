# Reference Agent Root

This directory is a self-contained `AGENT_ROOT` for local development and
Dashboard testing. Its experiment and subagent records are synthetic.

## Test Data Only

Everything in this directory is sample data and configuration for testing the
assistant and Dashboard. It is not the output of real experiments and is not
useful for policy research. Agents performing policy discovery or analysis
must ignore this directory and must not use its code, records, metrics, or
artifacts as research evidence.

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
