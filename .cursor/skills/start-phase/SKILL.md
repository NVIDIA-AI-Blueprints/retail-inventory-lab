---
name: start-phase
description: Start a new inventory-lab implementation phase from PLAN.md. Use when the user asks to start, begin, or prepare the current phase, or when a Claude-style /start-phase workflow should be followed.
---

# Start Phase

Follow this workflow before writing code for a new phase. Do not implement until
every step has been completed and reported.

## 1. Identify the active phase

- Read `docs/agent_governance.md`.
- Read `PLAN.md` and locate the **Current Phase** marker near the top. That is
  the only phase you may work on unless the user explicitly approves an
  exception.
- Read the entire current-phase section: goal, sub-phase steps, key decisions,
  files to create/modify, acceptance criteria.
- Confirm active scenario dimensions from `docs/agent_governance.md` Quick
  Reference and from the relevant `configs/networks/<scenario>/`. Do not assume
  baseline dimensions apply to scaled work.
- Print: phase name, sub-phase letter if any, one-line goal, and the
  acceptance-criteria list verbatim.

## 2. Read the relevant reference docs

Pick by area of work for the current phase. Read every doc that applies;
multiple may apply at once.

- Config schema: `docs/config_schema.md`
- Graph / data: `docs/data_contract.md`, `configs/networks/COMPILED_GRAPH_SPEC.md`
- Simulator math / contract: `docs/math_appendix.md`
- Tests: `docs/simulator_tests.md`
- RL / training: `docs/training_rules.md`
- Agents: `docs/agents.md`
- Multi-GPU / multi-node: `docs/multi_node.md` if it exists

## 3. Read the relevant repo skills

Read each `SKILL.md` in full before any code change in that area:

- Touching `sim/`, `policies/`, `envs/`, rollout, or performance-sensitive
  training code: `.cursor/skills/gpu-hot-path-review/SKILL.md`.
- Adding or editing files under `configs/networks/`, `configs/experiments/`,
  `configs/demand/`, `configs/lead_times/`, `configs/costs/`, or
  `configs/policies/`: `.cursor/skills/topology-config-wiring-audit/SKILL.md`.
- Changing graph compilation, topology CSVs, scaled scenarios, or anything that
  could affect N, E, K, or |F|:
  `.cursor/skills/scaled-network-validation-runbook/SKILL.md`.

## 4. Apply the Sequential Decision Modeling Standard

If this phase modifies any code under `src/inventory_lab/sim/`,
`src/inventory_lab/envs/`, or simulator-adjacent kernels, complete the pre-edit
checklist from `docs/agent_governance.md` Change Management Rules and print:

- Which MDP element(s) change: state variables, decision variables, exogenous
  information, transition function, objective function.
- Which simulator-contract invariants from `docs/math_appendix.md` are affected.
- Affected tensor shapes and device placement.
- Smallest safe plan.

If any of the above is unclear, stop and resolve the modeling ambiguity before
proceeding.

## 5. Verify the environment

Activate the env first. This is the bootstrap validation tier; in a paired
workflow, report these results so later steps can cite them instead of repeating
collection or lint unless the environment changes.

```
conda activate inventory-lab
python -c "import inventory_lab; print(inventory_lab.__version__)"
python -m pytest --collect-only
python -m ruff check src/ tests/
```

If `python -c "import inventory_lab"` fails, or this is a fresh clone, run the
one-time setup:

```
pip install -e ".[dev]"
git config core.hooksPath .githooks
```

For GPU-sensitive phases, follow `docs/agent_governance.md` Codex GPU Access
Rules when the sandbox hides CUDA.

All verification commands must pass before continuing. Fix or escalate failures;
do not proceed with broken collection or lint.

## 6. Establish a green baseline

Run a fast pre-edit regression baseline, so any later breakage is attributable
to this phase's diff:

```
python -m pytest -m "not gpu and not slow"
```

Only add explicit scaled-network paths when the phase can affect graph
compilation, topology CSVs, or scenario wiring:

```
python -m pytest tests/test_ts1_structure.py tests/test_ts2_structure.py
```

If anything fails on `main` before any change, stop and report. Do not start the
phase on a red baseline.

## 7. Create or confirm the working branch

Run `git status` and `git branch --show-current`. Then:

- If starting a new phase: `git checkout main && git pull --ff-only origin main`,
  then create a branch named `phase-<N><letter?>-<short-name>`. Examples:
  `phase-6a-ts2-memory-budget`, `phase-6b-ts2-compiled-csvs`,
  `phase-7-ddp-single-node`.
- If resuming work: confirm the branch matches the current phase. If it diverges
  from the plan, stop and ask before continuing.

## 8. Confirm Claude CLI permission parity

Read `.claude/settings.json`. If this phase will require any shell command not
covered by the existing `Bash(*)` allow entry, or any tool that is currently
denied, surface it now. Do not silently bypass the allowlist in Claude CLI.

## 9. Print the phase startup summary

Output a single block containing:

- Current phase name and sub-phase letter
- One-line goal
- Branch name and whether newly created or resumed
- Files to create or modify from `PLAN.md`
- Acceptance criteria, copied verbatim
- Skills read in step 3
- MDP elements changed from step 4 if applicable, otherwise "no simulator changes"
- Environment verification result and baseline test result

Only after this summary is printed and accepted may implementation begin when
the user requested a start-phase workflow rather than direct implementation.
