# Deep Agents Migration Closeout

Deep Agents is the production runtime for discovery agent orchestration and the
repo-owned candidate harness is the production boundary for generated candidate
work. The migration is complete for the working tree: public commands, runtime
configuration, smoke scripts, Researcher UI launch metadata, docs guardrails,
and candidate-harness validation now point at Deep Agents contracts.

## Production Surfaces

- Runtime configs: `configs/discovery/deep_agents/*.yaml`
- Runtime executor: `src/inventory_lab/discovery/deep_agents_runner.py`
- Runtime tools: `src/inventory_lab/discovery/deep_agents_tools.py`
- Runtime backends and permissions:
  `src/inventory_lab/discovery/deep_agents_backends.py` and
  `src/inventory_lab/discovery/deep_agents_permissions.py`
- Candidate harness:
  `src/inventory_lab/discovery/deep_agents_candidate_harness.py`
- Candidate workspace contract:
  `src/inventory_lab/discovery/candidate_workspace_contract.py`
- Live smoke scripts:
  `scripts/smoke_deep_agents.py` and
  `scripts/run_live_deep_agents_candidate_harness_smoke.py`

## Closeout Requirements

- Production discovery must not expose shell, MCP, web tools, repo source,
  `.env`, repo-local skills, docs, tests, hidden artifacts, or unbounded
  artifact archives to candidate-coding agents.
- Deep Agents permission profiles remain deny-by-default, and repo-owned custom
  tools enforce path, artifact, redaction, mutation, and seed visibility policy
  internally.
- Simulator, evaluator, baseline, redaction, runtime hot-path, TS2
  pass-through, final report, and human-review contracts remain repo-owned and
  cannot be redefined by agent output.
- Candidate-harness artifacts must carry Deep Agents runtime metadata,
  candidate-harness run records, workspace summaries, hashes, trace references,
  and redaction status.

## Validation

The active verification surface is Deep Agents-only:

```bash
uv run python scripts/check_discovery_docs.py
uv run python scripts/smoke_deep_agents.py --metadata-only
uv run python -m pytest tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_candidate_harness.py -q
```
