# Code Review - 2026-05-29

## Reproducibility
- Branch: `implement-plan-deep-agents-migration-20260528`
- Reviewed HEAD before fixes: `d5849bf`
- Diff base: `6ba371ae192920be161e56c08538d4d23260826e`
- Scope: final whole-plan review after Phase 10 legacy NAT/OpenCode removal.

## Findings

### HIGH - Phase 10 left NAT-named aliases in live production APIs
- Files: `src/inventory_lab/run.py`, `src/inventory_lab/discovery/agent_runtime.py`, `src/inventory_lab/discovery/ideas.py`, `src/inventory_lab/discovery/planning.py`, `src/inventory_lab/discovery/analysis.py`, `src/inventory_lab/discovery/promotion.py`, `src/inventory_lab/discovery/implementation.py`, `src/inventory_lab/discovery/runner.py`, `src/inventory_lab/discovery/models.py`, `src/inventory_lab/discovery/baseline.py`, `src/inventory_lab/researcher_ui/artifact_browser.py`, `src/inventory_lab/researcher_ui/app.py`, `scripts/check_legacy_agent_runtime_refs.py`
- Evidence: static review found `nat_executor`, `nat_workflow_config`, `nat_result`, `collect_nat_*`, NAT-named status types, baseline command metadata, and UI failure-domain matching in production modules even though Phase 10 requires remaining NAT/OpenCode references to be isolated to historical readers, docs, or explicit legacy fixtures.
- Risk: callers and tests could continue using NAT-shaped production APIs after closeout, and the closeout checker would still pass because it did not scan lowercase `nat_` names.
- Root cause: Phase 10 removed legacy runtime modules but preserved old compatibility alias shapes in the runtime-neutral API layer; the checker token set covered uppercase/tokenized references but missed lowercase Python identifiers.
- Status: FIXED. Live discovery APIs now accept only runtime-neutral agent workflow/executor arguments, active tests use `agent_executor`, NAT-named compatibility wrappers/types/metadata were removed, and the closeout checker now rejects both `nat_` and bounded lowercase `nat` identifiers outside allowed historical surfaces.

### NIT - Ruff formatting drift after Phase 10 worker changes
- Files: `scripts/`, `src/`, `tests/`
- Evidence: `uv run python -m ruff format --check src/ tests/ scripts/` reported 28 files would be reformatted.
- Risk: final closeout validation would keep failing on formatting despite behavioral tests passing.
- Status: FIXED with `uv run python -m ruff format src/ tests/ scripts/`.

## Validation
- `uv run python scripts/check_legacy_agent_runtime_refs.py`: passed.
- `uv run python -m ruff check src/ tests/ scripts/`: passed.
- `uv run python -m ruff format --check src/ tests/ scripts/`: passed.
- `PYTHONDONTWRITEBYTECODE=1 uv run python -m pytest --collect-only -q`: passed, 1543 collected.
- Targeted post-change suite: passed, 91 tests.
- `uv run python -m pytest -m "not gpu and not slow"`: passed, 1428 passed, 42 skipped, 73 deselected.
- `uv lock --check`: passed.
- `git diff --check`: passed.
