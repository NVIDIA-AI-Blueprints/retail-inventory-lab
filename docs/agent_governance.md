# Agent Governance

Canonical high-priority rules for repo agents. `CLAUDE.md` and `AGENTS.md` are
compatibility entrypoints only. Keep this file short enough to read at session
start; detailed workflows belong in `.cursor/skills/` or the reference docs
listed below.

`inventory-lab` is now focused on simulator-verified agentic algorithmic
discovery. Agents may search over policies, representations, training recipes,
rewards, curricula, and experiment plans, but they are never the authority on
inventory dynamics or business metrics.

## Start Here

Before implementation work:

1. Read `PLAN.md` and work only on the Current Phase. If `PLAN.md` is empty or
   lacks a marker, use the user-designated plan for this task and call out that
   `PLAN.md` needs alignment.
2. Read the active phase docs and the domain docs relevant to the files you will
   touch.
3. Run environment verification unless the task is docs-only, review-only, or
   explicitly planning-only.
4. Check `git status` before editing, committing, or creating a PR.

## What Must Always Be True

1. The simulator is the source of truth for transition, stochastic-process,
   feasibility, cost, reward, and KPI semantics.
2. Every simulator-facing, candidate-facing, reward, observation, action, or
   evaluation change must map to MDP state, decision, exogenous information,
   transition, and objective elements.
3. GPU rollout hot paths stay GPU-native and avoid hidden synchronization.
4. Configuration and persisted artifacts define reproducible runs.
5. Baselines anchor discovery and training claims.
6. Agents are downstream of simulator evidence and human review.

## Non-Negotiable Rules

1. **Simulator is the source of truth.** Wrappers, trainers, policies,
   discovery runners, dashboards, and agents consume simulator outputs; they do
   not define transition, stochastic-process, feasibility, cost, reward, or KPI
   semantics.
2. **MDP framing is mandatory.** Any simulator-facing, candidate-facing, reward,
   observation, action, or evaluation change must state affected state variables,
   decision variables, exogenous information, transition function, and objective
   function. If this mapping is unclear, stop.
3. **GPU-first means GPU-native.** Rollout hot paths stay on CUDA tensors. No
   per-env Python loops, hidden host-device transfers, `.cpu()`, `.numpy()`, or
   `.item()` during rollout generation.
4. **Agents are downstream of simulation.** The configured agent runtime may
   orchestrate experiments, propose candidates, critique results, and draft
   promotion artifacts; it must not redefine simulator semantics or replace
   validation. Deep Agents is the approved migration target for production
   discovery agent orchestration. NAT and OpenCode remain legacy production
   paths only while the migration phases preserve compatibility.
5. **Configuration and manifests define runs.** Topology, demand, lead times,
   costs, baseline params, search spaces, seeds, budgets, model profiles, and
   execution settings come from validated config or artifacts, not hidden logic.
6. **Baselines anchor claims.** Compare discovered or NN policies against the
   configured `(s, S)` baseline and trivial baselines. A learning curve or one
   lucky seed is not evidence.
7. **Final ranking uses original business objectives.** Reward shaping,
   curricula, proxy metrics, and policy abstractions may help search, but final
   promotion uses simulator total cost and configured KPIs on held-out
   seeds/scenarios.
8. **Reproducibility is required.** Persist candidate code/config, prompts,
   lineage, resolved configs, seeds, metrics, hardware, failures, and artifacts
   well enough to rerun without chat history.
9. **Cross-artifact contracts have one owner.** When a producer artifact,
   candidate-visible prompt, manifest/schema, runner, harness, or evaluator
   disagree about paths, fields, permissions, hashes, or output semantics, fix
   the owning contract and every producer/consumer boundary together. Do not
   widen allowlists, weaken validators, patch generated artifacts in place, or
   add one-off translation paths to make a downstream command pass.

## Implementation Requirements

Do not create placeholder, dummy, mock, fallback, no-op, or stub
implementations unless explicitly requested.

If a function, library, framework, dependency, adapter, or integration is
required for a feature to work:

- implement the real logic completely
- use the actual required library or framework, with dependency/config wiring
  recorded where the project expects it
- connect it to the actual downstream systems, interfaces, and execution paths
- propagate errors explicitly
- return real values derived from execution
- do not silently degrade behavior

Forbidden patterns:

- `TODO`, `pass`, `return None`, hardcoded defaults, fake data, simulated
  success paths
- temporary implementations presented as complete
- catch-all exception handlers that hide incomplete logic
- fallback implementations used instead of fixing the root issue
- hand-rolled substitutes for required libraries or framework features unless a
  human explicitly approves that design

If implementation is impossible due to missing information:

1. state exactly what is missing
2. explain why it blocks implementation
3. propose the minimal required interface or contract
4. stop rather than inventing behavior

Before marking a task complete, verify:

- required functions, libraries, and framework paths are actually invoked in the
  execution path
- the implementation has observable side effects or results
- integration points are wired correctly
- tests validate real behavior, not mocked assumptions
- producer and consumer artifacts agree on any persisted schema, output path,
  permission, hash, manifest, and prompt-visible contract changed by the fix
- `implementation-notes.html` is updated with decisions or tradeoffs that were
  not explicit in the original request/spec, changed assumptions or contracts,
  validation gaps, and anything future agents or operators should know. If no
  extra notes apply, add a dated entry saying so. Never include secrets, hidden
  seed IDs, credential-bearing output, or generated-artifact dumps.
- no stub logic remains in the modified files

Priority order: correctness > completeness > elegance > backward compatibility
shortcuts.

Never satisfy a request by creating an adapter, shim, fallback path, or
substitute library/framework layer that bypasses the requested implementation
unless explicitly instructed.

Any intentionally incomplete implementation must be labeled
`INCOMPLETE_IMPLEMENTATION` with an explanation of what remains unfinished.
Never present incomplete work as production-ready.

## Discovery-Specific Rules

- Discovery is an offline outer loop:

```text
prompt or mutation -> candidate -> evaluator -> artifacts -> selector -> next prompt or mutation
```

- First target: TS1 (`test_structure_1`) policy-representation search comparing
  `centralized_mlp`, `decentralized_mlp`, and `gnn_policy`.
- `baseline_structure` is for cheap smoke diagnostics; TS1 is the first ranking
  scenario; TS2 is a scaled finalist/stress gate.
- Candidate policies must ultimately emit simulator-compatible `(B, |F|)`
  actions over eligible `(edge, SKU)` pairs.
- Policy/observation abstractions may aggregate SKUs, but simulator state,
  action realization, costs, KPIs, and final evaluation stay at individual SKU
  granularity.
- Keep search, validation, and held-out promotion seeds separate. Do not expose
  held-out seed IDs or hidden stress scenarios to prompt context.
- Semantic drift, invariant failures, NaNs/Infs, future-randomness leakage,
  hidden CPU sync, unreproducible artifacts, timeouts, and memory-budget
  failures are hard rejection gates.
- Candidate promotion requires held-out evaluation, baseline comparison,
  reproducible artifacts, tests, KPI decomposition, and human review.

Forbidden without an explicit simulator-modeling phase:

- changing transition order, action semantics, demand, lead-time, supplier,
  lost-sales/backorder, rationing, inventory nonnegativity, cost, reward, KPI, or
  graph/config semantics
- adding wrapper-owned rollout, reward, cost, stochastic-process, or feasibility
  logic
- placing agent/LLM calls, network calls, plotting, or filesystem logging inside
  simulator, rollout, or training inner loops

## Agent and LLM Rules

- Default remote model profiles are defined in `docs/agent_roles_and_routing.md`; model names,
  endpoints, credentials, timeouts, retries, and permissions must come from
  config or environment variables.
- `inf_key` is the NVIDIA Inference API credential variable. It may be loaded
  from the repo-local `.env` only into a scoped process environment; never print,
  paste, log, commit, or include the secret value in prompts, manifests,
  artifacts, examples, shell history, or review comments. Do not inspect `.env`
  with commands that echo matching lines.
- Deep Agents permission profiles must be deny-by-default. Filesystem
  permissions cover only built-in filesystem tools (`ls`, `read_file`, `glob`,
  `grep`, `write_file`, and `edit_file`); they do not cover custom tools, MCP
  tools, shell execution, or sandbox command execution. Every custom tool must enforce
  artifact, redaction, path, permission, mutation, and seed visibility policy internally.
- Shell and MCP tools are not production discovery tools. Production discovery
  agents and candidate-coding agents must not receive shell execution, MCP
  tools, web tools, repo source, `.env`, `.cursor/skills`, docs, tests, hidden
  artifacts, or unbounded artifact archives.
- Planned Deep Agents smoke names are forthcoming until their owning migration
  phase creates them: `scripts/smoke_deep_agents.py` for executor and
  model-profile probes, and the Deep Agents candidate-harness smoke for the
  candidate workspace boundary. Do not instruct operators to run those planned
  commands until the files exist.
- Interim working verification before the Deep Agents smoke scripts exist:
  report only boolean `inf_key` presence and non-secret metadata such as value
  length, then run `uv run python scripts/smoke_llm.py --env-file .env` as the
  legacy model-profile probe. Treat legacy NAT/OpenCode live checks as
  compatibility-path diagnostics only, not target architecture evidence.
- If a live LLM smoke fails due to sandbox or network restrictions, request the
  required approval and rerun the same command before concluding that `inf_key`
  or the remote profiles are unavailable.
- NVIDIA Inference API is the default documented remote path for model profiles;
  optional NIM or other self-hosted serving remains an environment-specific
  deployment choice selected by validated runtime config.
- Agent workflows must be disableable without breaking simulator, training, or
  evaluation code.
- Agent outputs must be traceable to explicit configs, manifests, candidates,
  metrics, logs, checkpoints, reports, or artifacts.
- Any agent suggestion that changes an MDP element is a modeling proposal and
  must be reviewed explicitly.

## Simulator Contract

The full contract lives in `docs/math_appendix.md`. Read it before changing
simulator logic or simulator-facing candidate adapters.

Core invariants:

- State is `(inventory, pipeline, time)` on GPU.
- Actions are per-edge per-SKU shipments over eligible subset `F`.
- The 10-step transition order is canonical.
- Costs decompose into 5 named components before scalar reward.
- Proportional rationing guarantees inventory nonnegativity.

## Validation Expectations

Use evidence proportional to the change:

- Simulator/simulator-facing changes: unit/property tests, deterministic smoke,
  batched rollout, baseline sanity check, and relevant regression coverage.
- Discovery/evaluator changes: static/interface checks, deterministic candidate
  smoke, baseline comparison, seed-separated evaluation, artifact checks, and
  promotion-path tests.
- Scaled-network gate: when graph compilation, topology CSVs, scenario wiring,
  demand, lead times, costs, or policy config wiring change, run a full suite or
  explicitly cover `tests/performance/test_ts1_structure.py` and `tests/performance/test_ts2_structure.py`
  when present.
- GPU evidence requirements are driven by `configs/runtime/compute.yaml`. If
  its `device` is `cpu`, GPU evidence is not a hard requirement for any test or
  acceptance requirement; record CPU execution evidence instead. If its
  `device` is `cuda` or `cuda:N`, GPU visibility and GPU execution evidence are
  required for GPU-sensitive tests, throughput claims, DDP acceptance, and
  requirements that depend on CUDA behavior.

## Stop Conditions

Stop and surface the issue if:

- MDP mapping or simulator semantics are ambiguous.
- A wrapper, trainer, evaluator, dashboard, or agent would become source of
  simulator truth.
- Generated code can mutate simulator semantics outside an approved
  simulator-modeling phase.
- Held-out seeds/scenarios leak into prompt context.
- A change adds CPU-heavy or synchronization-prone hot-path logic without
  measurement.
- Candidate gains come from accounting, feasibility, projection, or evaluator
  loopholes rather than control improvement.

## Essential Commands

Environment verification:

```bash
uv sync --extra dev
uv run python -c "import inventory_lab; print(inventory_lab.__version__)"
uv run python -m pytest --collect-only
uv run python -m ruff check src/ tests/
git config core.hooksPath .githooks
```

Common validation tiers:

```bash
uv run python -m pytest -m "not gpu and not slow"
uv run python -m pytest -m smoke
uv run python -m pytest -m gpu
uv run python -m pytest -m performance
uv run python -m pytest tests/performance/test_ts1_structure.py tests/performance/test_ts2_structure.py
uv run python -m pytest -v
uv run python -m ruff check src/ tests/
```

Check `configs/runtime/compute.yaml` before requiring GPU evidence. Verify real
GPU visibility only when its `device` is `cuda` or `cuda:N`:

```bash
uv run python -c "import yaml; print(yaml.safe_load(open('configs/runtime/compute.yaml'))['device'])"
nvidia-smi -L
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

Use one validation tier for the job at hand; do not stack subsets and full-suite
runs unless you want fail-fast diagnostics.

## Reference Docs

Read the relevant doc before working in that area:

- `PLAN.md` - current phase marker, discovery roadmap, and TS1 target
- `docs/algorithmic-discovery/alphaevolve.md` - evaluator-backed candidate search
- `docs/algorithmic-discovery/ai-research-automation.md` - experiment trees,
  journals, ablation, replication
- `docs/algorithmic-discovery/barbarians-gate.md` - ADRS framing and failure modes
- `docs/algorithmic-discovery/discovery-subsystem.md` - Phase 0 discovery
  subsystem contract
- `docs/math_appendix.md` - formal simulator MDP and tensor contract
- `docs/config_schema.md` - config rules
- `docs/data_contract.md` - node/SKU mappings and broadcasting
- `docs/simulator_tests.md` - simulator test layers
- `docs/training_rules.md` - RL/training boundaries
- `docs/agent_roles_and_routing.md` - configured agent-runtime routing,
  optional NIM, Deep Agents target boundaries, and legacy NAT/OpenCode
  compatibility notes
- `docs/multi_node.md` - multi-node/DDP runbook
- `configs/networks/COMPILED_GRAPH_SPEC.md` - compiled graph schema

## Codex GPU Access Rules

- `configs/runtime/compute.yaml` is the authoritative switch for whether GPU
  evidence is mandatory. Read it before enforcing GPU-specific validation.
- When `device: cpu`, GPU visibility, GPU tests, and CUDA runtime evidence are
  not hard requirements for tests or acceptance criteria. Record that validation
  was CPU-configured and do not treat skipped GPU evidence as a blocker.
- When `device` is `cuda` or `cuda:N`, GPU visibility, GPU tests, throughput,
  DDP acceptance criteria, and CUDA-sensitive requirements must be enforced.
  A sandbox may block NVIDIA driver/NVML access, so do not conclude that no GPU
  exists solely from sandboxed `nvidia-smi` or `torch.cuda.is_available()`
  failures; rerun the relevant command with real GPU access and record whether
  execution was sandboxed or GPU-visible.
- Verify real GPU visibility, when required by `configs/runtime/compute.yaml`,
  with:

```bash
uv run python -c "import yaml; print(yaml.safe_load(open('configs/runtime/compute.yaml'))['device'])"
nvidia-smi -L
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

GPU-sensitive skipped tests are acceptable only when `configs/runtime/compute.yaml`
is configured with `device: cpu`; otherwise they are not evidence that the
machine lacks GPUs.

Keep this file dense, stable, and limited to governing rules.
