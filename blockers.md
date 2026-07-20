# Implementation Plan Blockers

## 2026-07-20T22:43:00Z — Phase 0 - Port the logical-package mypy harness

- Branch: `min-sim-changes`
- HEAD: `597f2cf8e7c2f391d6d1dda8913647b4a7337e48`
- Phase base: `597f2cf8e7c2f391d6d1dda8913647b4a7337e48`
- Classification: `SCOPE`
- Plan state: top-level and Phase 0 status are `blocked`; later phases remain
  `pending` and Final Review remains `pending`.

### Implementation report

- Completion: `BLOCKED`.
- Files changed by the implementation subagent:
  - `inventory-lab/AGENTS.md`
  - `inventory-lab/pyproject.toml`
  - `inventory-lab/scripts/run_mypy.py`
- The subagent did not edit coordinator-owned `migration-plan.md` or
  `migration-plan.run.json` and performed no Git state-changing operation.
- The runner matches source commit
  `00c45c4ef7cb9a30c4cfbb72a24927949406941b`, an ancestor of the required
  source reference `30eb39da795abf8e5cc6d3bf5bc44e8eef3b4b78`.
- The no-argument invocation uses `--package inventory_lab`; mypy identifies
  logical modules as `inventory_lab.*`, not `src.*`.
- Explicit `--version` argument forwarding succeeds.
- `_create_package_view` attempts a directory symlink first and falls back on
  `OSError` to `copytree`, excluding `__pycache__` and `*.pyc`.
- Existing `MYPYPATH` entries follow the temporary package root, and
  `TemporaryDirectory` owns cleanup on normal and exceptional exits.
- `inventory-lab/AGENTS.md` documents the runner and adds `scripts` to Ruff.
- `inventory-lab/pyproject.toml` adds only the `torchrl.*` and `tensordict`
  missing-import overrides and removes only `hypothesis.*`; unrelated source
  changes were excluded.
- No write-surface exceptions were taken.
- The full-package success acceptance check is unmet because strict mypy finds
  15 errors in four product files excluded from Phase 0.

### Validation evidence

1. `PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py`
   - Initial sandbox attempt: exit 2 because uv could not access its external
     cache.
   - Required escalated rerun: exit 1 after checking 47 source files.
   - Errors: 15 total — 4 in `src/training/normalization.py`, 1 in
     `src/envs/vec_env.py`, 8 in `src/evaluation/monte_carlo.py`, and 2 in
     `src/evaluation/runner.py`.
2. `PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python scripts/run_mypy.py --version`
   - Exit 0: `mypy 1.20.2 (compiled: yes)`.
3. `PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m ruff check scripts/run_mypy.py`
   - Exit 0: all checks passed.
4. `git diff --check`
   - Exit 0.

No independent review or repair gate was launched because the implementation
agent reported `BLOCKED`, which requires product work to stop immediately.

### Read-only diagnosis

- Classification is a plan-contract scope contradiction, not a defect in the
  runner implementation.
- The four erroring product files are unchanged from the phase base and match
  the parent of source fix commit `00c45c4`; the errors therefore pre-exist
  Phase 0 work.
- The upstream repairs are mixed rather than wholly type-only:
  - `src/training/normalization.py` changes annotations, ignores, and an
    identity cast.
  - `src/envs/vec_env.py` changes runtime inheritance from `gym.Env` to
    `gym.vector.VectorEnv`, adds a `num_envs` setter, and widens close keyword
    arguments.
  - `src/evaluation/monte_carlo.py` introduces a resolved device plus explicit
    `None` guards and assertions.
  - `src/evaluation/runner.py` adds explicit `ValueError` and `RuntimeError`
    guards.
- Normal valid-path behavior appears preserved, but hierarchy/API details and
  invalid-path exception behavior change, so these cannot be treated as a
  write-surface-free typing adjustment.

### Full diff and scope summary

Relative to the phase base, tracked changes before this blocker entry are 34
insertions and 9 deletions across `inventory-lab/AGENTS.md`,
`inventory-lab/pyproject.toml`, `migration-plan.md`, and
`migration-plan.run.json`. The untracked `inventory-lab/scripts/run_mypy.py`
adds 62 lines. Product source and test files are unchanged. `blockers.md` is the
coordinator-owned bookkeeping exception required by the execution skill.

### Recovery attempted and remaining risk

- The implementation subagent intentionally did not expand into product files.
- A fresh read-only diagnostic subagent verified the errors against current
  Git history and the upstream source fix.
- No automatic repair was attempted because the current Phase 0 contract
  explicitly excludes product code and does not list the four required source
  paths.
- Relaxing the no-argument mypy acceptance would postpone the same failure to
  final validation. Silencing the errors would weaken the strict type-checking
  contract.

### Decision required to resume

Authorize a plan amendment that expands Phase 0 to port only the four product
hunks from `00c45c4ef7cb9a30c4cfbb72a24927949406941b`, not broader later source
changes. Add these expected write surfaces:

- `inventory-lab/src/training/normalization.py`
- `inventory-lab/src/envs/vec_env.py`
- `inventory-lab/src/evaluation/monte_carlo.py`
- `inventory-lab/src/evaluation/runner.py`

Revise Phase 0's product-code exclusion for only those narrow repairs. Retain
the full runner and `--version` checks, expand Ruff to the runner plus the four
files, and add this focused regression command:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory inventory-lab python -m pytest tests/unit/test_vec_env.py tests/regression/test_evaluation.py tests/unit/test_torchrl_env.py tests/unit/test_torchrl_native_mlp_ppo.py -q -p no:cacheprovider
```

Existing focused tests cover the normal runtime paths; no new test-file write
surface is inherently required for the exact upstream repair. The coherent
alternative is a separate phase for the four repairs plus temporarily relaxed
Phase 0 acceptance, but final mypy still cannot pass until that phase completes.
