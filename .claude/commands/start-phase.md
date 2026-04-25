Start a new implementation phase. Follow each step in order. Do not write code until every step has been completed and reported.

## 1. Identify the active phase

- Read `PLAN.md` and locate the **Current Phase** marker near the top. That is the only phase you may work on.
- Read the entire current-phase section: goal, sub-phase steps (e.g. 6A–6E), key decisions, files to create/modify, acceptance criteria.
- Read `CLAUDE.md` §Quick Reference and confirm the active scenario dimensions (`baseline_structure`, `test_structure_1`, and any new scenario introduced by the current phase). Do not assume baseline dimensions apply to scaled work.
- Print: phase name, sub-phase letter (if any), one-line goal, and the acceptance-criteria list verbatim.

## 2. Read the relevant reference docs

Pick by area of work for the current phase. Read every doc that applies; multiple may apply at once.

- Config schema: `docs/config_schema.md`
- Graph / data: `docs/data_contract.md`, `configs/networks/COMPILED_GRAPH_SPEC.md`
- Simulator math / contract: `docs/math_appendix.md`
- Tests: `docs/simulator_tests.md`
- RL / training: `docs/training_rules.md`
- Agents: `docs/agents.md`
- Multi-GPU / multi-node (M7–M9): `docs/multi_node.md` if it exists

## 3. Read the relevant skills (`.cursor/skills/`)

Read each `SKILL.md` in full before any code change in that area:

- Touching `sim/`, `policies/`, `envs/`, `rollout`, or any performance-sensitive training code → `.cursor/skills/gpu-hot-path-review/SKILL.md`.
- Adding or editing files under `configs/networks/`, `configs/experiments/`, `configs/demand/`, `configs/lead_times/`, `configs/costs/`, or `configs/policies/` → `.cursor/skills/topology-config-wiring-audit/SKILL.md`.
- Changing graph compilation, topology CSVs, scaled scenarios, or anything that could affect N, E, K, |F| → `.cursor/skills/scaled-network-validation-runbook/SKILL.md`.

## 4. Apply the Sequential Decision Modeling Standard (if simulator changes)

If this phase modifies any code under `src/inventory_lab/sim/`, `src/inventory_lab/envs/`, or simulator-adjacent kernels, complete the pre-edit checklist from `CLAUDE.md` §Change Management Rules and print:

- Which MDP element(s) change: state variables, decision variables, exogenous information, transition function, objective function.
- Which simulator-contract invariants from `docs/math_appendix.md` are affected.
- Affected tensor shapes and device placement.
- Smallest safe plan.

If any of the above is unclear, stop and resolve the modeling ambiguity before proceeding.

## 5. Verify the environment

Activate the env first; only run the one-time-per-clone steps if the marker is missing.

```
conda activate inventory-lab
python -c "import inventory_lab; print(inventory_lab.__version__)"
python -m pytest --collect-only
python -m ruff check src/ tests/
```

If `python -c "import inventory_lab"` fails, or this is a fresh clone, run the one-time setup:

```
pip install -e ".[dev]"
git config core.hooksPath .githooks
```

All four verification commands must pass before continuing. Fix or escalate failures; do not proceed with broken collection or lint.

## 6. Establish a green baseline

Run the regression set that the current phase could affect, so any breakage later is attributable to this phase's diff:

```
python -m pytest -m "not gpu and not slow"
python -m pytest tests/test_ts1_structure.py        # scaled-network gate (per CLAUDE.md)
python -m pytest tests/test_ts2_structure.py        # only if it exists (M6+)
```

If anything fails on `main` before any change, stop and report — do not start the phase on a red baseline.

## 7. Create or confirm the working branch

Run `git status` and `git branch --show-current`. Then:

- If starting a new phase: `git checkout main && git pull --ff-only origin main`, then create a branch named `phase-<N><letter?>-<short-name>`. Examples: `phase-6a-ts2-memory-budget`, `phase-6b-ts2-compiled-csvs`, `phase-7-ddp-single-node`. The letter mirrors the sub-phase label in `PLAN.md`.
- If resuming work: confirm the branch matches the current phase. If it diverges from the plan, stop and ask before continuing.

## 8. Confirm the Claude CLI permission allowlist

Read `.claude/settings.json`. If this phase will require any shell command not covered by the existing `Bash(*)` allow entry — or any tool that is currently denied — surface it now. Do not silently bypass the allowlist.

## 9. Print the phase startup summary

Output a single block containing:

- Current phase name and sub-phase letter
- One-line goal
- Branch name (and whether newly created or resumed)
- Files to create or modify (from `PLAN.md`)
- Acceptance criteria, copied verbatim
- Skills read in step 3
- MDP elements changed (from step 4) if applicable, otherwise "no simulator changes"
- Environment verification result and baseline test result

Only after this summary is printed and accepted may you begin implementation.
