# Blockers

Reviewed and updated after source-level repair on 2026-05-31.

## Resolution Status

- Status: resolved for the recorded Deep Agents artifact-output contract blocker.
- Root cause: `discover-analyze` advertised semantic analysis outputs while the
  repo-owned analysis writer materialized concrete per-candidate artifacts such
  as `analysis/<candidate_id>/analysis_report.json`. Deep Agents trace
  validation then failed closed because the concrete artifact ID was not part of
  the executor output contract.
- Adjacent root cause found during validation: non-suggest workflows did not pin
  the canonical `read_redacted_artifacts` output ID, allowing the live model to
  declare the alias `redacted_summary` instead of `redacted_artifact_summary`.
- Fix summary: analysis output IDs are now derived from a shared per-candidate
  helper, merged across multi-candidate analysis runs, and used as the
  executor/tool default. `read_redacted_artifacts` now returns its canonical
  output artifact ID, and model prompts explicitly require
  `['redacted_artifact_summary']` for that tool.

## Original Failing Command

- Command: `uv run inventory-lab discover-workflow-once configs/discovery/baseline.yaml --output artifacts/discovery/ts1_run --no-resume`
- Exit code: 1
- Attempt: 1
- Run directory: `artifacts/discovery/ts1_run`

## Original Output Tail

```text
Discovery workflow failed at run_ts1_discovery: Deep Agents workflow execution failed:
ValueError: Deep Agents tool did not declare output artifact ID:
analysis/cand_0000_centralized_mlp_llm_edit_9f908d8e/analysis_report.json
```

## Validation

- `uv sync --extra dev`: passed.
- `uv run python -c "import inventory_lab; print(inventory_lab.__version__)"`:
  passed, version `0.1.0`.
- `PYTHONDONTWRITEBYTECODE=1 uv run python -m pytest --collect-only -q -p no:cacheprovider`:
  passed, 1574 tests collected.
- `PYTHONDONTWRITEBYTECODE=1 uv run python -m pytest tests/regression/test_discovery_analysis.py -q -p no:cacheprovider`:
  passed, 26 tests.
- `uv run python -m pytest tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_analysis.py -q`:
  passed, 52 tests.
- `uv run python -m pytest tests/regression/test_discovery_analysis.py tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_candidate_harness.py tests/regression/test_discovery_contract_check.py tests/regression/test_agent_governance_docs.py -q`:
  passed, 102 tests.
- `uv run python scripts/check_discovery_docs.py`: passed.
- `uv run python -m ruff check src/inventory_lab/discovery/analysis.py src/inventory_lab/discovery/deep_agents_tools.py src/inventory_lab/discovery/deep_agents_runner.py tests/regression/test_discovery_analysis.py tests/regression/test_discovery_deep_agents_config.py`:
  passed.

## Live Rerun Notes

- Rerunning the original `discover-workflow-once` command after the analysis
  output fix cleared the original concrete analysis output-ID failure and
  exposed the adjacent `redacted_summary` alias failure.
- Rerunning after the `read_redacted_artifacts` contract fix cleared both
  output-ID failures and advanced to a later live generated-candidate rejection:

```text
Discovery workflow failed: implement_candidate review status was rejected
```

- The rejection was for the live model-authored candidate
  `task_f6c100043808`, with review category `invalid_interface`:
  `candidate smoke act() failed: RuntimeError: shape '[-1, 375]' is invalid for input of size 368640`.
  That is a downstream generated-candidate quality failure, not the recorded
  Deep Agents artifact-output contract blocker.

## Current Git State

```text
 M blockers.md
 M implementation-notes.html
 M src/inventory_lab/discovery/analysis.py
 M src/inventory_lab/discovery/deep_agents_runner.py
 M src/inventory_lab/discovery/deep_agents_tools.py
 M tests/regression/test_discovery_analysis.py
 M tests/regression/test_discovery_deep_agents_config.py
```

## Suggested Next Step

- Commit and push the source contract repair. Handle the later
  `invalid_interface` generated-candidate rejection as a separate live workflow
  attempt outcome if it recurs.
