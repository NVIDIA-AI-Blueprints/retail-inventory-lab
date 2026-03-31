# Code Review: Pre-Phase-3 High/Medium Fixes

This review is based on `CLAUDE.md` and `PLAN.md` requirements, plus an audit of the current repository implementation.

## Validation Baseline

- `python -m pytest -m "not slow"`: **644 passed, 1 deselected**
- `python -m pytest --collect-only`: **645 collected**
- `python -m ruff check src/ tests/`: **passed**
- `python -m mypy src`: **passed**

The test and lint baseline is clean, but there are still correctness and governance gaps that should be fixed before starting Phase 3.

## High Priority Findings

### 1) Missing `network` in experiment config is silently accepted

- **Where**
  - `src/inventory_lab/config/experiment.py` (`load_experiment`)
- **Problem**
  - `network_ref` is read via `raw.get("network", "")`.
  - If `network` is missing, it resolves to the repo root path, which passes `ExperimentConfig.network` existence validation.
  - This allows malformed experiment YAML to validate when it should fail fast.
- **Impact**
  - Violates strict config validation in Phase 1A acceptance criteria.
  - Can produce confusing downstream failures (or wrong path usage) instead of clear config errors.
- **Repro observed during review**
  - A temporary experiment YAML without `network` loaded successfully and produced:
    - `loaded network path: /home/nvidia/git/inventory-lab`
- **Fix recommendation**
  - Require explicit `network` key and non-empty value (use `raw["network"]` with clear error handling).
  - Add a dedicated validator ensuring the network path points to a valid compiled-graph directory/file type.
  - Add regression test: missing `network` must raise `ValidationError` or `ValueError`.

### 2) Unknown `initial_inventory` node keys are silently ignored

- **Where**
  - `src/inventory_lab/config/experiment.py` (`validate_experiment_consistency`)
  - `src/inventory_lab/evaluation/monte_carlo.py` (`_build_initial_inventory_fn`)
- **Problem**
  - Consistency check skips unknown initial-inventory node names (`continue`).
  - Initial inventory builder also skips unresolved names (`if idx is None: continue`).
  - Typos in node names are ignored instead of rejected.
- **Impact**
  - Silent configuration drift: intended initial conditions are not applied.
  - Can invalidate baseline behavior and KPI comparisons without obvious failure signals.
- **Repro observed during review**
  - Injecting typo key `warehous_0` into `initial_inventory` produced:
    - `errors: []` from `validate_experiment_consistency(...)`
- **Fix recommendation**
  - Treat unknown initial-inventory node keys as hard validation errors.
  - Fail in both consistency validation and inventory initialization path (defensive redundancy).
  - Add regression tests for unknown initial-inventory node key rejection.

## Medium Priority Findings

### 3) Most config models allow unknown fields (silent drop)

- **Where**
  - Multiple config models under `src/inventory_lab/config/` (default Pydantic extra behavior).
- **Problem**
  - Models do not set `extra="forbid"` (except `InitialInventoryConfig`, which intentionally allows dynamic node keys).
  - Unknown keys are silently ignored.
- **Impact**
  - Typos in optional fields can go unnoticed.
  - Conflicts with the “validated config is source of truth” and strict Phase 1A intent.
- **Fix recommendation**
  - Introduce a strict base model (`ConfigDict(extra="forbid")`) and apply it across config classes.
  - Keep `InitialInventoryConfig` flexible, but validate dynamic keys explicitly against graph node names.
  - Add tests for unknown field rejection in each major config section.

### 4) Verification helper can terminate unrelated processes on the same port

- **Where**
  - `verify_sim_with_dashboard.py` (`_kill_existing_on_port`)
- **Problem**
  - Script runs `lsof -ti :<port>` and sends `SIGTERM` to all returned PIDs.
  - It does not verify those processes are Inventory Lab dashboard processes.
- **Impact**
  - Risk of terminating unrelated local services or user workloads.
- **Fix recommendation**
  - Make kill behavior opt-in (`--kill-existing-dashboard`).
  - Validate process command line includes `inventory_lab.dashboard.app` before terminating.
  - Emit clear warning and interactive confirmation in manual mode.

### 5) Reproducibility behavior is intentional for GPU throughput (documentation item)

- **Where**
  - `src/inventory_lab/sim/rollout.py` (`run_rollout`)
- **Current behavior (confirmed intentional)**
  - Implementation uses one rollout-level RNG stream to maximize batched GPU efficiency.
  - Guarantees: same seed list + same `num_envs` => reproducible.
  - Non-goal: per-episode isolation across different batch sizes.
- **Impact**
  - This is an intentional performance/reproducibility trade-off and **not** a blocker for Phase 3.
- **Documentation recommendation**
  - Keep current implementation.
  - Explicitly document this contract in user-facing docs (`README.md` and/or `docs/training_rules.md`) so expected reproducibility boundaries are clear.
  - Add one regression test that locks the documented contract (same seeds + same `num_envs` reproducible).

## Suggested Order Before Phase 3

1. Fix missing `network` validation bug.
2. Fix unknown `initial_inventory` key handling.
3. Enforce strict config unknown-field rejection (with intentional exceptions).
4. Harden verification script process-kill behavior.
5. Document reproducibility contract and add a contract-locking regression test (no stronger guarantee required).
# Code Review Before Phase 3

Date: 2026-03-31

Scope reviewed:
- `CLAUDE.md` phase-gating and environment rules
- `PLAN.md` current marker + Phase 1/2 completion assumptions
- Repository implementation/test status and runtime behavior

Commands run for evidence:
- `conda run -n inventory-lab python -m pytest`
- `conda run -n inventory-lab python -m ruff check src/ tests/`
- `conda run -n inventory-lab python -m mypy src`
- `conda run -n inventory-lab inventory-lab --help`
- `conda run -n inventory-lab python verify_sim_with_dashboard.py --quick --no-launch --output-dir artifacts/eval_runs`
- `CUDA_VISIBLE_DEVICES=0 conda run -n inventory-lab python verify_sim_with_dashboard.py --quick --no-launch --output-dir artifacts/eval_runs`

## High Priority Fixes (must be addressed before Phase 3)

### 1) Device ordinal assumptions are brittle, and tests are currently not GPU-agnostic

Evidence:
- `configs/simulator/gpu_batched.yaml` sets `device: cuda:1`.
- Full test run is not green: `tests/test_config.py::TestExistingYAMLs::test_experiment_paper_reproduction` fails because the test expects `cuda:0`.
- On single-visible-GPU execution (`CUDA_VISIBLE_DEVICES=0`), baseline smoke run crashes with `torch.AcceleratorError: CUDA error: invalid device ordinal`.

Why this is high priority:
- `CLAUDE.md` and `PLAN.md` require passing tests and validated single-GPU behavior before progressing.
- Hard-coded GPU ordinals in tests (and runtime assumptions) make CI/dev behavior dependent on local GPU indexing, which is fragile and non-portable.

Recommended fix:
- Remove exact-ordinal assertions from tests (e.g., do not require `cuda:0`); validate device semantics instead (valid CUDA string, CUDA family, or resolved available device).
- Add a shared device-resolution helper for tests and runtime code so behavior is consistent across machines.
- Add runtime device ordinal validation/resolution (validate requested CUDA index against `torch.cuda.device_count()` and fail early with clear messaging, or auto-fallback with explicit warning).
- Add/adjust tests to cover invalid CUDA ordinal handling and GPU-agnostic pass criteria.

Acceptance check:
- `python -m pytest` passes fully without asserting a specific CUDA ordinal.
- Quick baseline smoke succeeds with `CUDA_VISIBLE_DEVICES=0`.

## Medium Priority Fixes (should be completed before Phase 3 for stability)

### 2) Strict typing baseline is currently broken (20 `mypy` errors)

Evidence:
- `conda run -n inventory-lab python -m mypy src` reports 20 errors.
- Errors are concentrated in dashboard/evaluation modules (e.g., `src/inventory_lab/dashboard/pages/trajectories.py`, `src/inventory_lab/dashboard/pages/distributions.py`, `src/inventory_lab/dashboard/components/figures.py`, `src/inventory_lab/evaluation/monte_carlo.py`).

Why this matters before Phase 3:
- Phase 3 introduces new environment/training surfaces and non-trivial tensor plumbing.
- Entering that phase with an already-failing strict type baseline increases regression risk and lowers signal quality from static checks.

Recommended fix:
- Resolve current `mypy` errors (missing annotations, incorrect union handling, stale `type: ignore`, dash typing mismatches).
- If third-party typing causes unavoidable noise, isolate with targeted per-module overrides rather than leaving repo-wide failures.

Acceptance check:
- `python -m mypy src` exits cleanly (or documented, intentional scoped excludes are added).

### 3) Phase 2D acceptance and current packaging are inconsistent (CLI entrypoint missing)

Evidence:
- `PLAN.md` Phase 2D acceptance includes `inventory-lab dashboard <results-dir>`.
- No CLI script entrypoint is defined in `pyproject.toml` (`[project.scripts]` absent).
- `conda run -n inventory-lab inventory-lab --help` fails with `command not found`.

Why this matters before Phase 3:
- Process/documentation drift makes it unclear what is actually complete.
- Reproducibility and onboarding are weaker when expected command surfaces are missing.

Recommended fix:
- Either:
  - implement the CLI entrypoint now (minimal `inventory-lab dashboard ...` command), or
  - update `PLAN.md` to explicitly defer CLI acceptance to Phase 4A and remove Phase 2D command-level acceptance language.
- Align README usage examples with whichever path is chosen.

Acceptance check:
- Documented command path and actual executable behavior match.

### 4) Local artifact churn is not ignored, keeping the repo perpetually dirty

Evidence:
- `git status` shows recurring untracked `.hypothesis/` and `artifacts/`.
- `.gitignore` currently omits both paths.

Why this matters before Phase 3:
- Constant dirty state adds friction to phase-boundary verification and commit hygiene.
- Increases accidental commit risk for large/generated artifacts.

Recommended fix:
- Add `.hypothesis/` and `artifacts/` to `.gitignore` (or document a deliberate alternative if these are intentionally tracked elsewhere).

Acceptance check:
- Fresh evaluation/test runs do not create unexpected untracked paths in standard workflow.

## Suggested Fix Order

1. High priority item #1 (device default + ordinal validation)  
2. Re-run full tests and single-GPU smoke checks  
3. Medium #2 (`mypy` cleanup)  
4. Medium #3 (CLI/PLAN alignment)  
5. Medium #4 (`.gitignore` hygiene)

