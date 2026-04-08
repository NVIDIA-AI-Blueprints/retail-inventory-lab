# CLAUDE.md

## Session Start

At the beginning of each session, follow this checklist before writing any code:

1. Read `PLAN.md`. Find the **Current Phase** marker near the top. That is the only phase you may work on.
2. Read the current phase's section in `PLAN.md` to understand its goal, files to create, key decisions, and acceptance criteria.
3. Read the reference docs listed for the current phase (e.g., `docs/math_appendix.md` for simulator work, `docs/config_schema.md` for config work, `docs/data_contract.md` for graph/data work).
4. Run the environment verification commands listed in the **Environment Verification** section below. Fix any failures before proceeding.
5. Run `git status` to confirm you are on the correct branch or on `main` (if starting a new phase, create a fresh branch from `main`).
6. Do not begin implementation until steps 1–5 are complete.

## Quick Reference

- **Current phase:** Milestone 5 complete -- see `PLAN.md` Current Phase marker
- **Baseline scenario:** 1 supplier, 2 warehouses, 2 retailers, 7 edges, 10 SKUs
- **Key dimensions:** N=5, E=7, K=10, |F|=37, N_ret=2, L_max=5
- **Source root:** `src/inventory_lab/`
- **Test root:** `tests/`
- **Config root:** `configs/`
- **Key docs:** `docs/math_appendix.md`, `docs/config_schema.md`, `docs/data_contract.md`

## Purpose

This repository builds a **GPU-native, tensorized simulator for multi-echelon inventory control** and uses that simulator as the source of truth for baseline policy evaluation, RL training, and later experiment orchestration.

The project borrows the **workflow pattern** of Isaac Lab: keep state, stepping, observation construction, cost computation, and policy interaction tightly coupled to the GPU. The inventory simulator itself is custom and PyTorch-on-CUDA; Isaac Sim is not a runtime dependency for the core simulator.

## What Must Always Be True

1. **The simulator is the source of truth.**
   Wrappers, trainers, dashboards, and agents consume simulator outputs. They do not define simulator semantics.

2. **This repo follows a sequential decision MDP formulation.**
   Every change must be understandable in terms of:
   - state variables
   - decision variables
   - exogenous information
   - transition function
   - objective function

3. **Build inside-out.**
   The correct implementation order is:
   - config schema
   - graph-to-tensor compilation
   - batched simulator state
   - transition kernel
   - demand and lead-time modules
   - cost and KPI accounting
   - baseline policies
   - vectorized environment interface
   - RL training integration
   - agent orchestration

4. **GPU-first means GPU-native.**
   The hot simulation path must stay on CUDA tensors. Avoid CPU-side per-environment loops, repeated host-device transfers, and wrapper-driven logic in rollout generation.

5. **Configuration defines the model.**
   Network topology, demand, lead times, cost structure, allocation rules, baseline policy parameters, and simulator execution settings must come from validated config, not hardcoded logic.

6. **Baselines come before RL.**
   A configurable `(s, S)` policy is mandatory and is part of simulator validation. Do not trust NN training results before the simulator behaves sensibly under baseline policies.

7. **Agents are downstream tools.**
   Nemotron, NIM, and NeMo Agent Toolkit may orchestrate experiments and summarize results, but they must not silently redefine simulator semantics, reward logic, or transition rules.

## Canonical Architecture

The canonical architecture is:

- **core simulator**: batched PyTorch CUDA dynamics
- **config layer**: validated model specification
- **vectorized environment layer**: Isaac Lab-style batched interaction
- **RL adapter layer**: thin wrappers only
- **policy layer**: centralized MLP first
- **baseline layer**: configurable `(s, S)` policy
- **evaluation layer**: Monte Carlo, KPI aggregation, tail-risk metrics
- **agent layer**: experiment orchestration only, after NN control works

The wrapper must remain thin.
It may expose reset/step APIs and transform outputs, but it must not own transition, reward, or stochastic-process semantics.

## Sequential Decision Modeling Standard

Every simulator/scenario must explicitly define:

- **State variables**: on-hand inventory, inventory position where needed, pipeline inventory, unmet demand, time index, masks, and any other variables required for Markov state.
- **Decision variables**: replenishment, allocation, shipment, or other control actions.
- **Exogenous information**: demand, lead-time variation, disruptions, and other stochastic inputs.
- **Transition function**: the simulator mapping from current state, action, and exogenous information to next state.
- **Objective function**: expected business performance measured through cost, service, and risk-sensitive metrics.

Before changing core simulator logic, Claude must state which of these five elements changes. If that classification is unclear, stop and resolve the modeling ambiguity first.

## Simulator Contract

The full simulator contract — state tensors, action semantics, 10-step transition order, cost decomposition, and constraint equations — is defined in `docs/math_appendix.md`. Read that file before implementing or modifying any simulator logic.

Key invariants enforced by the contract:

- State is `(inventory, pipeline, time)` on GPU; shapes follow A.9.
- Actions are per-edge per-SKU shipments over the eligible subset `F`.
- The 10-step transition order (A.5) is the canonical event sequence. Do not reorder without updating the contract.
- Costs decompose into 5 named components (A.6) before scalar reward.
- Proportional rationing (T6a, applied in Step 4) guarantees inventory nonnegativity.

## Performance Rules

- Keep simulation state, observations, and cost computation on GPU.
- Avoid Python loops over environments in the hot path.
- Avoid `.cpu()` / `.numpy()` during rollout generation.
- Do not introduce distributed complexity before validating the single-GPU simulator.
- The target hardware is an on-prem node with **8 NVIDIA H100 GPUs**, but correctness and profiling start on one GPU.

## Validation Rules

No simulator feature is complete without tests.
Required layers:

- **unit tests** for isolated components
- **property tests** for invariants
- **smoke tests** for batched GPU rollouts and baseline execution
- **regression tests** for seeded reference scenarios and throughput-sensitive changes

Validation must include baseline comparisons and invariants. A learning curve is not proof that the simulator is correct.

## Current Project Scope

The first implementation should support:

- arbitrary directed inventory network defined by config
- configurable demand, lead-time, and cost modules
- proportional rationing as the first allocation rule
- lost sales first, with architecture extensible to backorders
- fixed lead times and normal i.i.d. demand as the first benchmark configuration
- centralized MLP control as the first NN policy
- configurable `(s, S)` baseline policy
- KPI collection including total cost, cost decomposition, fill rate, lost sales, stockouts, service level, inventory turns, working capital proxy, VaR, and CVaR

The baseline-structure 1 supplier / 2 warehouse / 2 retailer scenario (7 edges, including lateral transfers) must exist as config, not as hardcoded logic.

## Environment and Tooling Rules

- Use **conda** as the primary environment manager.
- Prefer NVIDIA libraries where appropriate, including NeMo, NeMo Agent Toolkit, and NIM clients.
- Use Gymnasium for wrappers only.
- Keep heavy dependencies justified and explicit.

## Change Management Rules for Claude

Before editing core simulator code:

1. Read the relevant config schema and simulator modules.
2. Restate the affected simulator contract.
3. State which MDP element(s) change.
4. Identify affected tensor shapes and device placement.
5. Propose the smallest safe implementation plan.

After editing core simulator code:

1. Run or specify relevant unit tests.
2. Run at least one seeded deterministic smoke rollout.
3. Run at least one batched GPU rollout.
4. Run a baseline sanity check if relevant.
5. Report changed files, commands run, risks, and unresolved assumptions.

Stop and surface the issue if:

- transition semantics are ambiguous
- config semantics are underspecified
- action meaning is unclear
- the wrapper would become the source of truth
- the change introduces CPU-heavy logic in the hot path without measurement

## Phase Boundary Rule

After completing a phase (all tests passing, branch created, PR description drafted): stop, present the results, and wait for explicit human approval before starting the next phase. Do not auto-start the next phase.

## Environment Verification

Before starting any implementation phase, verify:

1. `conda activate inventory-lab`
2. `pip install -e ".[dev]"`
3. `python -c "import inventory_lab; print(inventory_lab.__version__)"`
4. `python -m pytest --collect-only` (should find `conftest.py`, zero test failures)
5. `python -m ruff check src/ tests/` (should pass)
6. `git config core.hooksPath .githooks` (ensures commit-msg hook is active; required on every fresh clone)

## Test Execution

Tests are device-parametrized: core test files (`test_transition`, `test_invariants`, `test_costs`, `test_kpi`) run on both CPU and CUDA when CUDA is available. On CPU-only machines, CUDA parametrizations are automatically skipped.

```
python -m pytest                 # all tests (GPU tests auto-skip if no CUDA)
python -m pytest -m gpu          # GPU-only smoke tests
python -m pytest -m "not gpu"    # skip @pytest.mark.gpu tests explicitly
```

The `device` fixture in `tests/conftest.py` returns `"cuda:0"` when available, else `"cpu"`. The `gpu_device` fixture skips the test if CUDA is unavailable. The `pytest_collection_modifyitems` hook auto-skips any test marked `@pytest.mark.gpu` on CPU-only machines.

## Claude CLI Permissions

`.claude/settings.json` defines the allowed shell commands for Claude CLI sessions. Do not invoke commands outside this set without updating the permissions file.

## Claude CLI Custom Commands

Five slash commands are available in `.claude/commands/`:

- `/start-phase` — run the Session Start checklist, identify current phase, read docs, verify env, create branch
- `/finish-phase` — run tests, prepare PR description, present results, wait for approval
- `/verify-env` — run just the environment verification steps
- `/code-review` — review code for MDP correctness, GPU compliance, and bloat; produces `code-review.md`
- `/code-fix` — read `code-review.md` and implement all high/medium fixes, then run tests

## Shared Workflow Skills

Reusable project workflows may also live under `.cursor/skills/`.

When a task matches one of these workflows, read the corresponding
`.cursor/skills/<skill-name>/SKILL.md` and follow it before proceeding.

Use these skill files as supplemental project guidance alongside `CLAUDE.md`
and `.claude/commands/`. They do not replace the governing rules in this file.

Current shared skills:

- `.cursor/skills/scaled-network-validation-runbook/SKILL.md`
- `.cursor/skills/topology-config-wiring-audit/SKILL.md`
- `.cursor/skills/gpu-hot-path-review/SKILL.md`

## Detailed Reference Docs

When working on a related area, read the relevant doc before proceeding:

- `docs/math_appendix.md` — formal MDP notation, tensor shapes, transition equations
- `docs/config_schema.md` — config design rules, layout, schema guidance
- `docs/data_contract.md` — node/SKU mappings, supplier model, broadcasting rules
- `docs/simulator_tests.md` — testing layers, milestone acceptance criteria
- `docs/training_rules.md` — RL integration rules, PPO scope, observation/action rules
- `docs/agents.md` — agent orchestration scope and boundaries
- `.claude/settings.json` — Claude CLI permission allowlist

Keep this root file dense, stable, and limited to governing rules.

