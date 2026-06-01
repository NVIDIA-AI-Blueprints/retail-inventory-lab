# Agent Governance

Canonical high-priority rules for repo agents. `CLAUDE.md` and `AGENTS.md` are
compatibility entrypoints only. Keep this file short enough to read at session
start; detailed workflows belong in `.cursor/skills/` or the reference docs
listed below.

`inventory-lab` is focused on simulator-verified agentic algorithmic discovery.
Agents may search over policies, representations, training recipes, rewards,
curricula, and experiment plans, but they are never the authority on inventory
dynamics or business metrics.

## Operating Discipline

1. **Think before coding.** Do not assume or hide confusion. Before
   implementation, state assumptions explicitly, surface tradeoffs, and ask if
   uncertain. If multiple interpretations exist, present them; do not pick
   silently. If a simpler approach exists, say so. Push back when warranted. If
   something is unclear, stop, name what is confusing, and ask.
2. **Simplicity first.** Write the minimum code that solves the requested
   problem. Add no speculative features, abstractions for single-use code,
   unrequested flexibility or configurability, or error handling for impossible
   scenarios. If 200 lines could be 50, rewrite it. Ask whether a senior
   engineer would call the change overcomplicated; if yes, simplify.
3. **Surgical changes.** Touch only what the task requires and clean up only
   your own mess. Do not improve adjacent code, comments, formatting, or
   structure; do not refactor unrelated code; match existing style. Mention
   unrelated dead code instead of deleting it. Remove imports, variables, and
   functions that your change made unused, but leave pre-existing dead code
   unless asked. The test: every changed line should trace directly to the
   user's request.
4. **Goal-driven execution.** Turn tasks into verifiable goals and loop until
   verified. For example: "Add validation" means write tests for invalid inputs,
   then make them pass; "Fix the bug" means write a reproducer, then make it
   pass; "Refactor X" means prove tests pass before and after. For multi-step
   work, state a brief plan where each step has a verification check. If success
   criteria are weak, clarify before implementation.

These guidelines are working when diffs have fewer unnecessary changes, rewrites
from overcomplication decrease, and clarifying questions happen before mistakes.

## Start Here

Before implementation work:

1. Read `PLAN.md` and work only on the Current Phase. If `PLAN.md` is empty or
   lacks a marker, use the user-designated plan for this task and call out that
   `PLAN.md` needs alignment.
2. Read the active phase docs and the domain docs relevant to the files you will
   touch. Use `docs/README.md` as the index.
3. Define success criteria and the validation evidence needed for the change.
4. Run environment verification unless the task is docs-only, review-only, or
   explicitly planning-only. Use `.cursor/skills/verify-env/SKILL.md`.
5. Check `git status` before editing, committing, or creating a PR.

## What Must Always Be True

1. **Simulator is the source of truth.** Wrappers, trainers, policies,
   discovery runners, dashboards, and agents consume simulator outputs; they do
   not define transition, stochastic-process, feasibility, cost, reward, or KPI
   semantics.
2. **MDP framing is mandatory.** Simulator-facing, candidate-facing, reward,
   observation, action, and evaluation changes must state affected state
   variables, decision variables, exogenous information, transition function,
   and objective function. If this mapping is unclear, stop.
3. **GPU rollout hot paths stay GPU-native.** Avoid per-env Python loops, hidden
   host-device transfers, `.cpu()`, `.numpy()`, and `.item()` during rollout
   generation.
4. **Configuration and manifests define runs.** Topology, demand, lead times,
   costs, baseline params, search spaces, seeds, budgets, model profiles, and
   execution settings come from validated config or persisted artifacts, not
   hidden logic.
5. **Baselines anchor claims.** Compare discovered or neural policies against
   the configured `(s, S)` baseline and trivial baselines. A learning curve or
   one lucky seed is not evidence.
6. **Final ranking uses original business objectives.** Reward shaping,
   curricula, proxy metrics, and policy abstractions may help search, but final
   promotion uses simulator total cost and configured KPIs on held-out
   seeds/scenarios.
7. **Agents are downstream of simulation.** The configured agent runtime may
   orchestrate experiments, propose candidates, critique results, and draft
   promotion artifacts; it must not redefine simulator semantics or replace
   validation. Deep Agents is the production runtime for discovery agent
   orchestration and candidate-harness execution.
8. **Reproducibility is required.** Persist candidate code/config, prompts,
   lineage, resolved configs, seeds, metrics, hardware, failures, and artifacts
   well enough to rerun without chat history.
9. **Cross-artifact contracts have one owner.** When a producer artifact,
   candidate-visible prompt, manifest/schema, runner, harness, or evaluator
   disagree about paths, fields, permissions, hashes, or output semantics, fix
   the owning contract and every producer/consumer boundary together. Do not
   widen allowlists, broadly weaken validators, patch generated artifacts in place,
   or add one-off translation paths to make a downstream command pass. A
   validator precision fix is allowed only for a documented false positive in the
   owning contract. It must preserve simulator, seed, redaction, GPU, and candidate-isolation boundaries,
   add an allowed-case regression, and add a nearby forbidden-case regression
   proving the boundary still fails closed.

## Implementation Requirements

Do not create placeholder, dummy, mock, fallback, no-op, or stub
implementations unless explicitly requested.

When a function, library, framework, dependency, adapter, or integration is
required for a feature to work, implement the real logic completely, use the
actual required library or framework, wire project dependency/config paths where
expected, connect the real downstream execution paths, propagate errors
explicitly, and return real values derived from execution.

Forbidden patterns include `TODO`, `pass`, `return None`, hardcoded defaults,
fake data, simulated success paths, temporary implementations presented as
complete, catch-all exception handlers that hide incomplete logic, fallback
implementations instead of root-cause fixes, and hand-rolled substitutes for
required libraries or framework features unless a human explicitly approves that
design.

If implementation is impossible due to missing information, state exactly what
is missing, explain why it blocks implementation, propose the minimal required
interface or contract, and stop rather than inventing behavior.

Before marking work complete, verify that required libraries and framework
paths are invoked in the execution path; the implementation has observable side
effects or results; integration points are wired correctly; tests validate real
behavior; producer and consumer artifacts agree on any changed persisted schema,
output path, permission, hash, manifest, or prompt-visible contract; no stub
logic remains in modified files; and `implementation-notes.html` is updated
with decisions or tradeoffs that were not explicit in the original request/spec,
changed assumptions or contracts, validation gaps, and anything future agents or
operators should know. If no extra notes apply, add a dated entry saying so.
Never include secrets, hidden seed IDs, credential-bearing output, or
generated-artifact dumps.

Priority order: correctness > completeness > elegance > backward compatibility
shortcuts. Never satisfy a request by creating an adapter, shim, fallback path,
or substitute library/framework layer that bypasses the requested implementation
unless explicitly instructed. Any intentionally incomplete implementation must
be labeled `INCOMPLETE_IMPLEMENTATION` with an explanation of what remains
unfinished. Never present incomplete work as production-ready.

## Discovery Rules

- Discovery is an offline outer loop:

```text
prompt or mutation -> candidate -> evaluator -> artifacts -> selector -> next prompt or mutation
```

- The first target is TS1 (`test_structure_1`) policy-representation search
  comparing `centralized_mlp`, `decentralized_mlp`, and `gnn_policy`.
  `baseline_structure` is for cheap smoke diagnostics; TS1 is the first ranking
  scenario; TS2 is a scaled finalist/stress gate.
- Candidate policies must ultimately emit simulator-compatible `(B, |F|)`
  actions over eligible `(edge, SKU)` pairs. Policy/observation abstractions may
  aggregate SKUs, but simulator state, action realization, costs, KPIs, and
  final evaluation stay at individual SKU granularity.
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

- Model names, endpoints, credentials, timeouts, retries, and permissions must
  come from config or environment variables. Default remote model profiles live
  in `docs/agent_roles_and_routing.md`.
- `inf_key` is the NVIDIA Inference API credential variable. It may be loaded
  from the repo-local `.env` only into a scoped process environment; never
  print, paste, log, commit, or include the secret value in prompts, manifests,
  artifacts, examples, shell history, or review comments. Do not inspect `.env`
  with commands that echo matching lines.
- Deep Agents permission profiles must be deny-by-default. Filesystem
  permissions cover only built-in filesystem tools (`ls`, `read_file`, `glob`,
  `grep`, `write_file`, and `edit_file`); they do not cover custom tools, MCP
  tools, shell execution, or sandbox command execution. Every custom tool must enforce
  artifact, redaction, path, permission, mutation, and seed visibility policy
  internally.
- Shell and MCP tools are not production discovery tools. Production discovery
  agents and candidate-coding agents must not receive shell execution, MCP
  tools, web tools, repo source, `.env`, `.cursor/skills`, docs, tests, hidden
  artifacts, or unbounded artifact archives.
- Deep Agents smoke commands are the production checks for runtime packages,
  model-profile probes, and candidate workspace boundaries:
  `uv run python scripts/smoke_deep_agents.py --env-file .env` and
  `uv run python scripts/run_live_deep_agents_candidate_harness_smoke.py --env-file .env`.
  They must report only boolean `inf_key` presence and non-secret metadata. If a
  live LLM smoke fails due to sandbox or network restrictions, request approval
  and rerun the same command before concluding credentials or remote profiles
  are unavailable.
- NVIDIA Inference API is the default documented remote path for model profiles;
  optional NIM or other self-hosted serving remains an environment-specific
  deployment choice selected by validated runtime config.
- Agent workflows must be disableable without breaking simulator, training, or
  evaluation code. Agent outputs must be traceable to explicit configs,
  manifests, candidates, metrics, logs, checkpoints, reports, or artifacts. Any
  agent suggestion that changes an MDP element is a modeling proposal and must
  be reviewed explicitly.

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

Use evidence proportional to the change. Detailed command tiers live in
`docs/simulator_tests.md`; environment verification lives in
`.cursor/skills/verify-env/SKILL.md`; discovery operation checks live in
`docs/discovery_operations.md`.

- Simulator/simulator-facing changes require unit/property tests,
  deterministic smoke, batched rollout, baseline sanity, and relevant regression
  coverage.
- Discovery/evaluator changes require static/interface checks, deterministic
  candidate smoke, baseline comparison, seed-separated evaluation, artifact
  checks, and promotion-path tests.
- Graph compilation, topology CSVs, scenario wiring, demand, lead times, costs,
  or policy config wiring require scaled-network coverage; explicitly cover
  `tests/performance/test_ts1_structure.py` and
  `tests/performance/test_ts2_structure.py` when those files exist and a full
  suite will not be run.
- GPU evidence requirements are driven by `configs/runtime/compute.yaml`. If
  its `device` is `cpu`, record CPU execution evidence and do not treat skipped
  GPU evidence as a blocker. If its `device` is `cuda` or `cuda:N`, GPU
  visibility and GPU execution evidence are required for GPU-sensitive tests,
  throughput claims, DDP acceptance, and CUDA-dependent requirements.
- Use one validation tier for the job at hand; do not stack subsets and
  full-suite runs unless you want fail-fast diagnostics.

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

## Reference Docs and Skills

Read the relevant source before working in that area:

- `PLAN.md` - current phase marker, discovery roadmap, and TS1 target
- `docs/README.md` - documentation index
- `docs/math_appendix.md` - formal simulator MDP and tensor contract
- `docs/config_schema.md` - config rules, compute device ownership, and
  discovery schema
- `docs/data_contract.md` and `configs/networks/COMPILED_GRAPH_SPEC.md` -
  node/SKU mappings, graph compilation, and broadcasting
- `docs/simulator_tests.md` - validation layers and command tiers
- `docs/training_rules.md` - RL/training boundaries
- `docs/agent_roles_and_routing.md` - configured agent-runtime routing,
  optional NIM, and Deep Agents production boundaries
- `docs/algorithmic-discovery/discovery-subsystem.md` - discovery subsystem
  contract, seed policy, TS1/TS2 targets, and promotion rules
- `docs/discovery_operations.md` - unattended discovery runbook and live
  Deep Agents smoke expectations
- `.cursor/skills/` - repo-local reusable workflows, including `verify-env`,
  `start-phase`, `finish-phase`, `code-review`, `code-fix`,
  `gpu-hot-path-review`, and `scaled-network-validation-runbook`

## Codex GPU Access Rules

- `configs/runtime/compute.yaml` is the authoritative switch for whether GPU
  evidence is mandatory. Read it before enforcing GPU-specific validation.
- When `device: cpu`, GPU visibility, GPU tests, and CUDA runtime evidence are
  not hard requirements for tests or acceptance criteria. Record that validation
  was CPU-configured.
- When `device` is `cuda` or `cuda:N`, GPU visibility, GPU tests, throughput,
  DDP acceptance criteria, and CUDA-sensitive requirements must be enforced. A
  sandbox may block NVIDIA driver/NVML access, so do not conclude that no GPU
  exists solely from sandboxed `nvidia-smi` or `torch.cuda.is_available()`
  failures; rerun the relevant command with real GPU access and record whether
  execution was sandboxed or GPU-visible.
- GPU-sensitive skipped tests are acceptable only when
  `configs/runtime/compute.yaml` is configured with `device: cpu`; otherwise
  they are not evidence that the machine lacks GPUs.

Keep this file dense, stable, and limited to governing rules.
