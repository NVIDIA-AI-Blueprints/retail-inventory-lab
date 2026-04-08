Run the environment verification checklist from CLAUDE.md. Report pass/fail for each step.

1. Verify the conda environment is active:
   ```
   conda info --envs
   ```
   Confirm `inventory-lab` is listed and active.

2. Install the package in dev mode:
   ```
   pip install -e ".[dev]"
   ```

3. Verify the package is importable:
   ```
   python -c "import inventory_lab; print(inventory_lab.__version__)"
   ```

4. Verify test collection:
   ```
   python -m pytest --collect-only
   ```
   Should find `conftest.py` with zero test failures.

5. Verify linting:
   ```
   python -m ruff check src/ tests/
   ```
   Should pass with no errors.

6. Verify the repo hooks path:
   ```
   git config core.hooksPath .githooks
   ```
   Confirm the command succeeds so the commit hooks match repo expectations.

Print a summary table of results:
- Step 1 (conda env): PASS/FAIL
- Step 2 (pip install): PASS/FAIL
- Step 3 (import): PASS/FAIL
- Step 4 (pytest collect): PASS/FAIL
- Step 5 (ruff check): PASS/FAIL
- Step 6 (git hooks path): PASS/FAIL

If any step fails, diagnose the issue and suggest a fix.
