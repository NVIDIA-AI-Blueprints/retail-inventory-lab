# Phase 10 Blocker

Date: 2026-05-29

Phase 10 implementation stopped before edits because the required start-phase
pre-edit baseline is already failing.

Commands run before any Phase 10 edits:

- `uv sync --extra dev` passed.
- `uv run python -c "import inventory_lab; print(inventory_lab.__version__)"`
  passed and printed `0.1.0`.
- `uv run python -m pytest --collect-only` passed with 1721 collected tests.
- `uv run python -m ruff check src/ tests/` passed.
- `git config core.hooksPath .githooks` passed.
- `uv run python -m pytest -m "not gpu and not slow"` failed.
- `uv run python -m pytest tests/regression/test_discovery_selector.py -q`
  failed deterministically.

Failing tests:

- `tests/regression/test_discovery_selector.py::test_ts2_pass_through_resolver_selects_artifact_backed_ts1_passing_nn`
- `tests/regression/test_discovery_selector.py::test_ts2_pass_through_resolver_excludes_non_terminal_ts1_score`
- `tests/regression/test_discovery_selector.py::test_ts2_pass_through_resolver_distinguishes_candidate_ineligibility`

Observed failure shape:

- `resolve_ts2_pass_through_candidates(...)` returns a
  `TS2PassThroughResolution` with `selected_count == 0`, `excluded_count == 0`,
  and an empty `candidates` list for all three selector fixtures.
- The standalone selector regression command reproduces the same failures, so
  this is not just full-suite order contamination.

Root cause identified:

- Phase 7 migrated TS2 pass-through production eligibility from legacy
  `source_kind == "opencode"` / `implementation_mechanism == "opencode_candidate"`
  records to runtime-neutral Deep Agents `source_kind == "agent_candidate"` /
  `implementation_mechanism == "agent_candidate"` records with complete
  candidate-harness provenance.
- `tests/regression/test_discovery_selector.py` still built pre-migration
  OpenCode-shaped fixtures. The resolver correctly filtered those out before
  selection/exclusion, producing the empty candidate list in all three tests.
- This was not caused by CPU execution. `configs/runtime/compute.yaml` is set to
  `device: cpu`, which only makes GPU evidence non-mandatory under governance.

Why this blocks Phase 10:

- The start-phase workflow says to stop if the chosen pre-edit baseline fails.
- Phase 10 validation requires the full non-GPU/slow-excluded suite. That suite
  is already red before deleting NAT/OpenCode surfaces.
- Fixing TS2 pass-through resolver behavior would touch selector/runner
  semantics outside the assigned Phase 10 closeout boundary and risks changing
  candidate acceptance or TS2 pass-through semantics, which the assignment
  explicitly forbids.

Unrelated dirty worktree entry preserved:

- `configs/runtime/compute.yaml` remains user-owned CPU-machine configuration
  and was not modified.

Resolution:

- Updated the selector regression fixtures to create artifact-backed
  `agent_candidate` candidate-store and candidate-record metadata, including
  real Deep Agents candidate-harness provenance files and the hashed workspace
  summary required by the resolver.
- Validation after the fix:
  - `uv run python -m pytest tests/regression/test_discovery_selector.py -q`
    passed with 3 tests.
  - `uv run python -m pytest --collect-only -q` passed with 1721 collected tests.
  - `uv run python -m ruff check src/ tests/` passed.
  - `uv run python -m pytest -m "not gpu and not slow"` passed with
    1603 passed, 45 skipped, and 73 deselected.
