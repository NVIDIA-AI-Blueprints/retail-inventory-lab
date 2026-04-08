Start a new implementation phase. Follow each step exactly before writing any code.

1. Read `PLAN.md`. Find the **Current Phase** marker near the top. That is the only phase you may work on. Print the current phase name.

2. Read the current phase's section in `PLAN.md` to understand its goal, files to create, key decisions, and acceptance criteria.

3. Read the reference docs listed for the current phase:
   - For config work: `docs/config_schema.md`
   - For graph/data work: `docs/data_contract.md`, `configs/networks/COMPILED_GRAPH_SPEC.md`
   - For simulator work: `docs/math_appendix.md`
   - For test work: `docs/simulator_tests.md`
   - For RL work: `docs/training_rules.md`
   - For agent work: `docs/agents.md`

4. Run environment verification:
   ```
   conda info --envs
   pip install -e ".[dev]"
   python -c "import inventory_lab; print(inventory_lab.__version__)"
   python -m pytest --collect-only
   python -m ruff check src/ tests/
   git config core.hooksPath .githooks
   ```
   Confirm the `inventory-lab` environment is active and fix any failures before proceeding.

5. Run `git status` to confirm you are on the correct branch or on `main`.
   - If starting a new phase, create a fresh branch from `main` using the format: `phase-<N>-<short-name>` (e.g., `phase-1a-config-schema`).
   - If resuming work, confirm the branch matches the current phase.

6. Print a summary of:
   - Current phase name and goal
   - Files to create or modify
   - Acceptance criteria
   - Branch name

Do not begin implementation until all steps above are complete and verified.
