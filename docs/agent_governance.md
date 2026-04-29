# Agent Governance

Canonical governing rules for repo agents. `CLAUDE.md` and `AGENTS.md` are
compatibility entrypoints only; keep shared guidance here and keep detailed
task workflows in `.cursor/skills/`.

## Session Start

Do this before any code:

1. Read `PLAN.md`. Find the **Current Phase** marker. Work only on that phase
   unless the user explicitly approves a phase-rule exception.
2. Read the current phase's section: goal, files, decisions, acceptance criteria.
3. Read the reference docs listed for the current phase.
4. Run **Environment Verification**. Fix failures before proceeding.
5. Run `git status`: confirm the correct branch, or branch from latest `main`
   for a new phase.

## Quick Reference

- **Current phase:** see `PLAN.md` Current Phase marker.
- **Active scenarios:**
  - `baseline_structure` - N=5, E=7, K=10, |F|=37, N_ret=2, L_max=5
  - `test_structure_1` - N=18, E=25, K=40, N_ret=12, L_max=5
  - `test_structure_2` - N=82, E=150, K=400, |F|=7740, N_ret=60, L_max=7
- **Source of truth for dimensions:** `PLAN.md` and the relevant
  `configs/networks/<scenario>/`. Do not assume baseline dimensions apply to
  scaled work.
- **Roots:** `src/inventory_lab/` (source), `tests/` (tests), `configs/`
  (configs), `docs/` (docs), `configs/networks/` (compiled networks).

## Purpose

GPU-native, tensorized simulator for multi-echelon inventory control, used as
the source of truth for baseline policy evaluation, RL training, and experiment
orchestration. Workflow follows Isaac Lab's pattern (state, stepping,
observations, costs, policy on GPU). The simulator itself is custom
PyTorch-on-CUDA; Isaac Sim is not a runtime dependency.

## What Must Always Be True

1. **Simulator is source of truth.** Wrappers, trainers, dashboards, and agents
   consume simulator outputs; they do not define semantics.
2. **MDP framing is mandatory.** Every change must map to state variables,
   decision variables, exogenous information, transition function, and objective
   function.
3. **Build inside-out.** Order: config schema, graph compilation, batched state,
   transition kernel, demand/lead-time, cost/KPI, baseline policies, vectorized
   env, RL training, tracking, evaluation, tuning, dashboard, agent
   orchestration.
4. **GPU-first means GPU-native.** Hot path stays on CUDA tensors. No CPU-side
   per-env loops, no per-step host-device transfers, no wrapper-driven rollout
   logic.
5. **Configuration defines the model.** Topology, demand, lead times, costs,
   allocation rules, baseline policy params, and execution settings come from
   validated config, never hardcoded logic.
6. **Baselines before RL.** A configurable `(s, S)` policy is mandatory and part
   of simulator validation. Do not trust NN training before baselines behave
   sensibly.
7. **Agents are downstream.** Nemotron / NIM / NeMo Agent Toolkit may
   orchestrate experiments; they must not redefine simulator semantics.

## Canonical Architecture

- **core simulator** - batched PyTorch CUDA dynamics (`src/inventory_lab/sim/`)
- **config layer** - validated model spec (`src/inventory_lab/config/`)
- **graph layer** - compiled topology (`src/inventory_lab/graph/`)
- **vectorized env layer** - Isaac Lab-style batched API (`src/inventory_lab/envs/`)
- **policy layer** - centralized MLP first (`src/inventory_lab/policies/`)
- **baseline layer** - configurable `(s, S)` policy
- **RL adapter / training** - thin wrappers, PPO (`src/inventory_lab/training/`)
- **tracking layer** - MLflow / TensorBoard adapters (`src/inventory_lab/tracking/`)
- **evaluation layer** - Monte Carlo, KPI, reporting, manifest
  (`src/inventory_lab/evaluation/`)
- **tuning layer** - sweeps, search space (`src/inventory_lab/tuning/`)
- **dashboard layer** - read-only post-hoc visualization
  (`src/inventory_lab/dashboard/`)
- **CLI / orchestration** - `src/inventory_lab/cli.py`, `src/inventory_lab/run.py`
- **agent layer** - experiment orchestration only, after NN control works

Wrappers stay thin. They may expose reset/step and transform outputs but must
not own transition, reward, or stochastic-process semantics.

## Sequential Decision Modeling Standard

Before changing core simulator logic, state which of these change: state
variables, decision variables, exogenous information, transition function, and
objective function. If unclear, stop and resolve the modeling ambiguity first.

## Simulator Contract

The full contract - state tensors, action semantics, 10-step transition order,
cost decomposition, constraint equations - lives in `docs/math_appendix.md`.
Read it before implementing or modifying simulator logic.

Invariants:

- State is `(inventory, pipeline, time)` on GPU; shapes follow A.9.
- Actions are per-edge per-SKU shipments over the eligible subset `F`.
- 10-step transition order (A.5) is canonical. Do not reorder without updating
  the contract.
- Costs decompose into 5 named components (A.6) before scalar reward.
- Proportional rationing (T6a, Step 4) guarantees inventory nonnegativity.

## Performance Rules

- Keep state, observations, and cost computation on GPU.
- No Python loops over environments in the hot path.
- No `.cpu()` / `.numpy()` / `.item()` during rollout generation.
- `torch.compile` is acceptable on stable hot kernels (for example MLP policy
  forward) but must be measured before adoption on simulator code; do not
  introduce it speculatively.
- Single-GPU first; do not introduce distributed complexity before validating
  single-GPU performance.
- Target hardware is 8x H100; correctness and profiling start on one GPU.

## Validation Rules

No simulator feature is complete without tests. Required layers: unit, property
(invariants), smoke (batched GPU rollouts and baseline execution), regression
(seeded reference scenarios and throughput-sensitive changes).

- Validation must include baseline comparisons and invariants. A learning curve
  is not proof of simulator correctness.
- **Scaled-network gate:** when graph compilation, topology CSVs, or scenario
  wiring change, cover every maintained scaled-network structure test
  (`tests/test_ts1_structure.py`, `tests/test_ts2_structure.py` when present)
  in addition to baseline tests. A successful full-suite run may be cited as
  satisfying this gate; otherwise run the explicit paths once.

## Current Project Scope

The simulator must support:

- arbitrary directed inventory network defined by config
- configurable demand, lead-time, and cost modules
- proportional rationing as the first allocation rule
- lost sales first; backorders extensible
- fixed lead times and normal i.i.d. demand as the first benchmark
- centralized MLP control as the first NN policy
- configurable `(s, S)` baseline policy
- KPIs: total cost, cost decomposition, fill rate, lost sales, stockouts,
  service level, inventory turns, working-capital proxy, VaR, CVaR

The 1 supplier / 2 warehouse / 2 retailer baseline (7 edges, lateral transfers)
must exist as config, not hardcoded logic.

## Environment and Tooling Rules

- **uv** is the primary environment manager. `pyproject.toml` and `uv.lock`
  are the dependency sources of truth.
- Prefer NVIDIA libraries (NeMo, NeMo Agent Toolkit, NIM clients) where
  appropriate.
- Gymnasium is for wrappers only.
- Heavy dependencies must be justified and explicit.

## Surface-Specific Rules

This repo supports three agent surfaces: **Claude CLI** (`.claude/`),
**Cursor** (`.cursor/skills/`, `.cursor/rules/`), and **Codex** (`AGENTS.md`
plus repo-local skills).

- `CLAUDE.md` and `AGENTS.md` are compatibility stubs. Shared governing rules
  live in this file.
- `.cursor/skills/` is the authoritative shared skill library. Read the
  relevant `SKILL.md` before using a workflow or touching its area.
- `.claude/commands/` are Claude CLI slash-command wrappers. They should
  delegate to matching `.cursor/skills/<name>/SKILL.md` files instead of
  duplicating workflow bodies.
- `.claude/settings.json` is the Claude CLI shell-command allowlist. Do not
  invoke commands outside it in Claude CLI without updating the file.
- `.githooks/commit-msg` appends one selected agent attribution trailer. Activate
  it with `git config core.hooksPath .githooks`, then set
  `INVENTORY_LAB_AGENT=claude` or `INVENTORY_LAB_AGENT=codex` before committing.
  The Codex trailer is read from `.codex/config.toml`.

### Codex GPU Access Rules

- The host is expected to expose 8 NVIDIA H100 GPUs. A sandbox may block access
  to the NVIDIA driver/NVML, causing `nvidia-smi` to fail and
  `torch.cuda.is_available()` / `torch.cuda.device_count()` to report no GPUs.
- Do not conclude that no GPUs exist solely from a sandboxed failure. If GPU
  availability, GPU tests, throughput, or DDP acceptance criteria matter, rerun
  the relevant command with escalated sandbox permissions so it can access the
  driver.
- Verify real GPU visibility with:

```
nvidia-smi -L
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

- Record whether GPU-sensitive commands were run in the default sandbox or with
  escalated GPU access. A GPU test skipped in the sandbox is not evidence that
  the machine lacks GPUs.
- For multi-GPU work, run `uv run python -m pytest tests/test_ddp_train.py -q`
  and any `uv run torchrun` acceptance commands with escalated GPU access.

## Change Management Rules

Before editing core simulator code:

1. Read the relevant config schema and simulator modules.
2. Restate the affected simulator contract.
3. State which MDP element(s) change.
4. Identify affected tensor shapes and device placement.
5. Propose the smallest safe plan.

After editing core simulator code:

1. Run the relevant unit tests.
2. Run at least one seeded deterministic smoke rollout.
3. Run at least one batched GPU rollout.
4. Run a baseline sanity check if relevant.
5. Report changed files, commands run, risks, and unresolved assumptions.

Stop and surface the issue if: transition semantics are ambiguous; config
semantics are underspecified; action meaning is unclear; the wrapper would
become source of truth; the change adds CPU-heavy hot-path logic without
measurement.

## Phase Boundary Rule

After completing a phase (tests passing, branch created, PR description
drafted): stop, present results, wait for explicit human approval before
starting the next phase. Do not auto-start.

## Environment Verification

```
uv sync --extra dev
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
uv run python -m pytest --collect-only          # zero collection failures
uv run python -m ruff check src/ tests/          # passes
git config core.hooksPath .githooks       # required on every fresh clone
```

Environment verification is the bootstrap layer. In a paired workflow, cite
these results instead of repeating `pytest --collect-only` or `ruff check` later
unless the environment changed or a later edit could affect collection/lint.

## Test Execution

Core test files (`test_transition`, `test_invariants`, `test_costs`,
`test_kpi`) are device-parametrized: they run on CPU and on CUDA when available.
CUDA parametrizations auto-skip on CPU-only machines. The `device` fixture in
`tests/conftest.py` returns `"cuda:0"` when available else `"cpu"`. Tests marked
`@pytest.mark.gpu` auto-skip without CUDA.

Use one validation tier for the job at hand; do not stack marker/path subsets
and a full-suite run unless you want fail-fast diagnostics.

```
uv run python -m pytest -m "not gpu and not slow"     # fast pre-change baseline
uv run python -m pytest -m smoke                      # focused end-to-end smoke diagnostics
uv run python -m pytest -m gpu                        # GPU-marked diagnostics; requires real CUDA signal
uv run python -m pytest -m performance                # throughput-sensitive opt-in checks
uv run python -m pytest tests/test_ts1_structure.py tests/test_ts2_structure.py
                                                # explicit scaled-network gate if full suite is skipped
uv run python -m pytest -v                            # universal post-change closeout
uv run python -m ruff check src/ tests/               # static closeout gate
```

For phase workflows, `start-phase` should establish a fast pre-edit baseline;
`finish-phase` should make one full post-edit closeout authoritative. Once
`uv run python -m pytest -v` has passed with the required hardware visible,
separate `-m smoke`, `-m gpu`, or explicit scaled-network reruns are redundant
unless they were intentionally run earlier as fail-fast diagnostics.

Performance tests live co-located with feature tests under
`@pytest.mark.performance` (see `docs/simulator_tests.md` section
"Performance test discovery"). `tests/performance/` is intentionally empty;
select the performance layer via the marker, not the directory.

## Detailed Reference Docs

Read the relevant doc before working on the related area:

- `docs/math_appendix.md` - formal MDP notation, tensor shapes, transition
  equations
- `docs/config_schema.md` - config design rules and schema guidance
- `docs/data_contract.md` - node/SKU mappings, supplier model, broadcasting
  rules
- `docs/simulator_tests.md` - testing layers and milestone acceptance criteria
- `docs/training_rules.md` - RL integration, PPO scope, observation/action rules
- `docs/multi_node.md` - multi-node DDP launch, shared-FS, and NCCL runbook
- `docs/agents.md` - agent orchestration scope and boundaries
- `configs/networks/COMPILED_GRAPH_SPEC.md` - compiled-graph CSV schema
- `future-work.md` - open performance / regularization items
- `.claude/settings.json` - Claude CLI permission allowlist

Keep this file dense, stable, and limited to governing rules.
