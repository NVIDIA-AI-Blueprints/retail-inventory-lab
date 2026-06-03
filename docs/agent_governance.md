# Agent Governance

Canonical high-priority rules for repo agents. `AGENTS.md` is a compatibility
entrypoint only.

`inventory-lab` is now a torch-native inventory-control simulator environment.
The goal of the current code shape is to keep simulator logic, environment
adapters, example training flows, evaluation, and tracking easy for coding agents and users to
inspect.

## Operating Discipline

1. Read the local files before editing. Prefer `rg` and small file reads.
2. Keep changes surgical. Preserve existing nouns, config structure, and code
   lineage unless the change is needed for the user request.
3. Do not change simulator semantics unless explicitly asked. If a change
   touches state, actions, demand, lead times, costs, rewards, or KPIs, explain
   the MDP impact before implementation.
4. Prefer explicit environment factories and copyable Python examples over
   package-specific orchestration. New user workflows should normally live in
   `examples/`, not behind a custom CLI.
5. Verify with targeted tests and lint. If a check cannot run, record why.

## What Must Always Be True

- The simulator is the source of truth. Wrappers, example policies,
  evaluators, tracking, and examples consume simulator outputs; they do
  not define transition, stochastic-process, feasibility, cost, reward, or KPI
  semantics.
- Configuration defines runs. Network topology, demand, lead times, costs,
  baseline params, action-decoding defaults, seeds, and tracking options
  come from validated config or explicit example-script arguments.
- Environment adapters are thin. `InventoryVecEnv` and `InventoryTorchRLEnv`
  may adapt API shapes, but they must not become a second simulator.
- GPU rollout hot paths stay GPU-native. Avoid per-env Python loops, hidden
  host-device transfers, `.cpu()`, `.numpy()`, and `.item()` during batched
  rollout generation.
- Results are reproducible enough to rerun from config, code revision,
  checkpoints, and persisted artifacts without chat history.

## Simulator Contract

The full simulator contract lives in `docs/math_appendix.md`.

Core invariants:

- State is `(inventory, pipeline, time)` on the selected torch device.
- Actions are per-edge per-SKU shipments over eligible `(edge, SKU)` pairs.
- The canonical transition order lives in `src/inventory_lab/sim/transition.py`.
- Costs and reward are simulator-owned.
- KPIs are derived from simulator state and transition outputs.

Forbidden without an explicit simulator-modeling request:

- Changing transition order, action semantics, demand, lead-time, supplier,
  lost-sales/backorder, rationing, inventory nonnegativity, cost, reward, KPI, or
  graph/config semantics.
- Adding wrapper-owned rollout, reward, cost, stochastic-process, or feasibility
  logic.
- Adding filesystem logging, plotting, network calls, or heavyweight
  orchestration inside simulator or rollout inner loops.

## Validation Expectations

Use the smallest checks that prove the change:

- Vector environment changes:
  `uv run python -m pytest tests/smoke/test_vec_env.py -q`
- Config changes:
  `uv run python -m pytest tests/unit/test_config.py -q`
- General import/lint check:
  `uv run python -m ruff check src tests examples`
  and `uv run python -m pytest --collect-only -q`

Before marking implementation complete, update `implementation-notes.html` with
material decisions, tradeoffs, validation gaps, or follow-up work. If no extra
notes apply, add a dated entry saying so.

## Codex GPU Access Rules

Codex may run in a sandbox without CUDA access even when the host has GPUs. If a
GPU check fails because CUDA is unavailable, report it as an environment
limitation rather than changing code to force CPU behavior.
