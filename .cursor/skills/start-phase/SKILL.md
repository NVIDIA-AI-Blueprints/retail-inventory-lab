---
name: start-phase
description: Start a new inventory-lab implementation phase from PLAN.md. Use when the user asks to start, begin, or prepare the current phase, or when a Claude-style /start-phase workflow should be followed in Codex.
---

# Start Phase

Follow this workflow before writing code for a new phase. Do not implement until every step has been completed and reported.

## Workflow

1. Identify the active phase.
   - Read `PLAN.md` and locate the **Current Phase** marker near the top.
   - Read the entire current-phase section: goal, sub-phase steps, key decisions, files to create or modify, and acceptance criteria.
   - Read `AGENTS.md` or `CLAUDE.md` Quick Reference and confirm active scenario dimensions.
   - Report the phase name, sub-phase letter if any, one-line goal, and acceptance criteria verbatim.

2. Read applicable reference docs.
   - Config schema: `docs/config_schema.md`
   - Graph/data: `docs/data_contract.md`, `configs/networks/COMPILED_GRAPH_SPEC.md`
   - Simulator contract: `docs/math_appendix.md`
   - Tests: `docs/simulator_tests.md`
   - RL/training: `docs/training_rules.md`
   - Agents: `docs/agents.md`
   - Multi-GPU/multi-node: `docs/multi_node.md` if it exists

3. Read relevant repo skills.
   - Touching `sim/`, `policies/`, `envs/`, rollout, or performance-sensitive training code: read `.cursor/skills/gpu-hot-path-review/SKILL.md`.
   - Editing topology or companion YAMLs under `configs/`: read `.cursor/skills/topology-config-wiring-audit/SKILL.md`.
   - Changing graph compilation, topology CSVs, scaled scenarios, or dimensions: read `.cursor/skills/scaled-network-validation-runbook/SKILL.md`.

4. Apply the Sequential Decision Modeling Standard if simulator-adjacent code changes.
   - State which MDP element(s) change.
   - State affected simulator-contract invariants.
   - State affected tensor shapes and device placement.
   - State the smallest safe plan.
   - Stop if semantics are ambiguous.

5. Verify the environment.
   - Run `python -c "import inventory_lab; print(inventory_lab.__version__)"`.
   - Run `python -m pytest --collect-only`.
   - Run `python -m ruff check src/ tests/`.
   - If this is a fresh clone or import fails, run `pip install -e ".[dev]"` and `git config core.hooksPath .githooks`.
   - For GPU-sensitive phases, follow `AGENTS.md` Codex GPU Access Rules and rerun GPU checks with escalated GPU access if the sandbox hides CUDA.

6. Establish a green baseline.
   - Run `python -m pytest -m "not gpu and not slow"`.
   - Run `python -m pytest tests/test_ts1_structure.py`.
   - Run `python -m pytest tests/test_ts2_structure.py` when it exists.
   - If baseline is red before changes, stop and report.

7. Create or confirm the working branch.
   - Run `git status` and `git branch --show-current`.
   - For a new phase, branch from latest `main` with `phase-<N><letter?>-<short-name>`.
   - If resuming, confirm the branch matches the current phase.

8. Check Claude permissions for parity.
   - Read `.claude/settings.json`.
   - If the phase requires a command outside the Claude allowlist or denied by it, report it.

9. Print the phase startup summary.
   - Include current phase, goal, branch, files to change, acceptance criteria, skills read, MDP elements changed or "no simulator changes", environment verification result, and baseline result.
   - Wait for acceptance before implementation when the user requested a start-phase workflow rather than direct implementation.
