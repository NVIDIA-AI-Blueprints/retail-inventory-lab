# Discovery Workflow Blocker

Date: 2026-05-23

## Workflow State

- Requested skill: `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- Mode: Audit Mode; no commits were made.
- Branch: `main`
- Base commit: `336fc3e3ecda78ff0b82a1e5b421d9834fe46eb0`
- Initial git status: clean
- Resolved run directory: `artifacts/discovery/ts1_run`
- Attempt reached: 1
- Stop reason: parent workflow repair gate blocked continuation because the repair worker reported `PARTIALLY_VALIDATED: yes`, and the exact failing command still exited non-zero against the already-generated invalid task packet artifact.

## Environment Verification Completed

- `uv sync --extra dev` passed.
- `uv run python -c "import inventory_lab; print(inventory_lab.__version__)"` passed and printed `0.1.0`.
- `uv run python -m pytest --collect-only` passed with 1514 collected before repair.
- `uv run python -m ruff check src/ tests/` passed.
- `git config core.hooksPath .githooks` completed.

## README Sequence Progress

The workflow read the authoritative bash block under README.md `## Multi-Agent Policy Discovery` -> `Runnable discovery commands:` -> `Automated repair workflow sequence:`.

Completed before the blocker:

- `uv run python scripts/check_discovery_docs.py` passed.
- `uv run inventory-lab discover-review configs/discovery/baseline.yaml --candidate builtin:no_order --task-packet-id legacy_direct_evaluate --output artifacts/discovery/smoke/reviews/builtin_no_order_review.json` passed.
- `uv run inventory-lab discover-evaluate configs/discovery/baseline.yaml --candidate builtin:no_order --gate baseline_smoke --single-gate --output artifacts/discovery/smoke/evaluations/builtin_no_order` passed.
- `uv run inventory-lab discover-baseline configs/discovery/baseline.yaml --output artifacts/discovery/ts1_run --gate ts1_search_ranking` passed.
- `uv run inventory-lab discover-suggest configs/discovery/baseline.yaml --output artifacts/discovery/ts1_run --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json --nat-workflow-config configs/discovery/nat/suggest.yaml` passed and wrote 4 ideas.
- The interactive plan step was adapted per skill instructions by selecting one deterministic idea: `idea_centralized_mlp_2ccfbf72fbe6`.
- `uv run inventory-lab discover-plan-candidates configs/discovery/baseline.yaml --run-dir artifacts/discovery/ts1_run --baseline-pack artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json --nat-workflow-config configs/discovery/nat/plan_candidates.yaml --idea-id idea_centralized_mlp_2ccfbf72fbe6` passed.
- The task-packet assignment step passed and captured `task_3bcc326367e4.json`.

## Failing Command

```bash
uv run inventory-lab discover-implement-candidate configs/discovery/baseline.yaml --run-dir artifacts/discovery/ts1_run --task-packet task_3bcc326367e4.json --gate ts1_search_ranking
```

Exit code: 1

Output tail:

```text
OpenCode implementation failed: static_check_failed: CodingTaskPacket input_artifact_hashes must cite the context pack hash
Handoff written to /Users/jcoupe/Documents/git/inventory-lab/artifacts/discovery/ts1_run/implementation/implement_task_3bcc326367e4.json
```

## Repair Worker Findings

One repair worker was launched, per the workflow skill. Its structured report:

- Root cause: NAT task-packet materialization preserved a proposal-supplied context-pack file SHA via `setdefault`, but downstream artifacts must cite canonical `context_pack_hash`.
- Files changed:
  - `src/inventory_lab/discovery/nat_register.py`
  - `tests/regression/test_discovery_nat_config.py`
- Regression test added: `tests/regression/test_discovery_nat_config.py::test_nat_task_packet_overwrites_context_pack_file_hash_with_canonical_hash`
- Exact failing command rerun result: exit code 1; same static check failure, because the existing generated task packet artifact was already invalid.
- Repair validation:
  - `uv run python -m pytest tests/regression/test_discovery_nat_config.py::test_nat_task_packet_overwrites_context_pack_file_hash_with_canonical_hash -q` passed.
  - `uv run python -m pytest --collect-only -q` passed with 1515 collected after repair.
  - `uv run python -m ruff check src/ tests/` passed.
- `PARTIALLY_VALIDATED: yes`

## Current Git State

Tracked changes after repair:

```text
 M src/inventory_lab/discovery/nat_register.py
 M tests/regression/test_discovery_nat_config.py
```

Diff stat:

```text
 src/inventory_lab/discovery/nat_register.py   |   5 +-
 tests/regression/test_discovery_nat_config.py | 102 ++++++++++++++++++++++++++
 2 files changed, 106 insertions(+), 1 deletion(-)
```

No commits were made.

## Why This Blocks The Parent Workflow

`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md` requires the parent to stop and ask whenever a repair report is marked `PARTIALLY_VALIDATED`, unless the missing evidence is purely environmental and no code change was made. That exception does not apply here:

- a source fix was made;
- the exact failing command still returned exit code 1;
- the remaining failure is tied to stale generated run artifacts, not a purely environmental condition.

The likely next action, if approved by the user, is to restart from Step 3: wipe `artifacts/discovery/ts1_run`, re-resolve the README sequence, and rerun from the beginning so a fresh NAT task packet is generated with the repaired context-pack hash behavior.
