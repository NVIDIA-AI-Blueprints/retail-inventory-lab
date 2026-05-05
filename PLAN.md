# Inventory Lab Phase Plan

## Current Phase

**Current Phase:** Phase 7 - Human Promotion

**Status:** Complete

**Completed:** Phase 7 - Human Promotion

**Next Phase:** None listed in the implementation roadmap

Phase 7 closed after validation on 2026-05-05.

## Maintenance Mode

The implementation roadmap is complete. Future work runs in maintenance mode
unless a human opens a new phase. The live gates remain the simulator-first
contract, discovery seed separation, held-out promotion evidence, reproducible
artifacts, scaled-network coverage for TS1/TS2 wiring changes, GPU hot-path
discipline, and the documented validation tiers.

TS1 readiness limitations remain tracked in `docs/future-work.md`. Keep those
limitations visible in evaluator output and promotion artifacts until the
baseline calibration and candidate-visible observation questions are explicitly
closed or accepted by human review.

## Purpose

`PLAN.md` is the compact phase marker and roadmap that agents can load on every
task. Detailed contracts, rationale, and reusable workflow guidance belong in
the referenced docs, not here.

The algorithmic-discovery goal is an offline subsystem that proposes, evaluates,
retains, and promotes inventory-control algorithms while preserving the
simulator as the authority on inventory dynamics and business metrics.

## Required References

Read only the references relevant to the task after this file and
`docs/agent_governance.md`:

- `docs/math_appendix.md` - formal simulator MDP and tensor contract
- `docs/training_rules.md` - training boundaries and GPU rollout rules
- `docs/agents.md` - agent model-routing, optional NIM, and NAT boundaries
- `docs/algorithmic-discovery/alphaevolve.md` - evaluator-backed candidate search
- `docs/algorithmic-discovery/ai-research-automation.md` - staged experiments
- `docs/algorithmic-discovery/barbarians-gate.md` - ADRS risks and governance
- `docs/algorithmic-discovery/discovery-subsystem.md` - Phase 0 canonical
  subsystem contract

## Discovery Guardrails

- Discovery optimizes algorithms; the simulator verifies state transitions,
  stochastic processes, feasibility, cost, reward, and KPIs.
- MDP-facing candidates must declare affected state variables, decisions,
  exogenous information, transition function, and objective.
- Candidate policies must emit simulator-compatible `(B, |F|)` actions over
  eligible `(edge, SKU)` pairs on the expected device.
- Policy or observation abstractions may aggregate SKUs, but simulator state,
  action realization, costs, KPIs, and final evaluation stay SKU-level.
- Final ranking uses original simulator `mean_total_cost` plus configured KPI
  decomposition, never shaped training reward alone.
- Search, validation, and held-out promotion seeds must remain separate.
- Generated code must not change simulator, graph/config, demand, lead-time,
  rationing, cost, reward, KPI, or rollout semantics outside an explicit
  simulator-modeling phase.
- Rollout hot paths stay GPU-native: no per-env Python loops, hidden host-device
  transfers, `.cpu()`, `.numpy()`, or `.item()` during rollout generation.
- LLM-backed discovery uses the routed remote profiles in `docs/agents.md`,
  with NVIDIA Inference API as the default documented path and optional NIM for
  private serving. LLM calls stay out of simulator, rollout, and training hot
  paths.

Default loop:

```text
prompt or mutation -> candidate -> evaluator -> artifacts -> selector -> next prompt or mutation
```

Naming decision: **discovery** is the implementation namespace. AlphaEvolve and
ADRS are conceptual references; historical pre-discovery namespace names are
compatibility pointers only unless a human explicitly reintroduces them.

## First Search Target

Keep the subsystem general, but make the first vertical slice a
`test_structure_1` (TS1) policy-representation search under one simulator
evaluator:

- `centralized_mlp`: global observation, one policy emits full `(B, |F|)`
  actions.
- `decentralized_mlp`: local or role-scoped observations assembled into one
  `(B, |F|)` action tensor.
- `gnn_policy`: graph-aware features, message passing, and edge-SKU action
  decoding.

Use `baseline_structure` only for cheap smoke diagnostics. Use TS1 for the first
ranking target and TS2 as a scaled finalist or stress gate when relevant.

Default TS1 target:

- Experiment: `configs/experiments/ts1_experiment.yaml`
- Network: `configs/networks/test_structure_1`
- Demand/lead-time/cost/policy:
  `configs/demand/normal_iid_ts1.yaml`,
  `configs/lead_times/stochastic_ts1.yaml`,
  `configs/costs/ts1_costs.yaml`, and
  `configs/policies/ss_policy_ts1.yaml`
- Simulator/training/evaluation:
  `configs/simulator/gpu_batched_ts1.yaml`,
  `configs/training/ppo_small_ts1.yaml`, and
  `configs/evaluation/monte_carlo.yaml`
- Current dimensions: `N=18`, `E=25`, `K=40`, `N_ret=12`, `L_max=5`,
  `|F|=375`, default `obs_dim=3361`, candidate action shape `(B, 375)`.

TS2 finalist or stress-gate target:

- Single-GPU reference: `configs/experiments/ts2_experiment.yaml`
- 8-GPU gates: `configs/experiments/ts2_multigpu_fast_experiment.yaml` and
  `configs/experiments/ts2_multigpu_scaleout_experiment.yaml`
- Current dimensions: `N=82`, `E=150`, `K=400`, `N_ret=60`, `L_max=7`,
  `|F|=7740`, default `obs_dim=89601`, candidate action shape `(B, 7740)`.
- Memory budgets must account for the minibatch-generator fix documented in
  `docs/overhead-analysis.md`.

TS1 readiness preconditions: record the TS1 `(s, S)` baseline calibration status
and the candidate-visible observation schema before making representation
ranking claims. If the known TS1 baseline and pipeline-observation limitations
from `docs/future-work.md` remain open, evaluator output must label them as
limitations and tests must prove the intended observation/action schema.

## Default Project Shape

- `configs/discovery/` - discovery configs and search spaces
- `src/inventory_lab/discovery/` - interfaces, evaluator, runner, artifacts
- `tests/test_discovery_*.py` - focused discovery tests
- `artifacts/discovery/` - reproducible node records, manifests, journals, logs

Initial CLI shape:

```bash
uv run inventory-lab discover-evaluate \
  configs/discovery/baseline.yaml \
  --candidate path/to/candidate.py \
  --output artifacts/discovery/eval.json
```

## Phased Roadmap

### Phase 0 - Governance And Subsystem Spec

**Status:** Complete

Goal: align discovery with repo governance and create the canonical subsystem
spec.

Key work:

- Add or update `docs/algorithmic-discovery/discovery-subsystem.md`.
- Capture scope, candidate families, MDP declaration template, allowed mutation
  surfaces, allowed imports, generated-code execution policy, evaluator
  contract, score JSON, candidate record schema, artifact schema, seed policy,
  gate cascade, TS1/TS2 target configs, promotion rules, default paths, and
  phase-exit checklist.
- Stub `src/inventory_lab/config/discovery.py` with the `DiscoveryConfig`
  Pydantic anchor for discovery configs, gate budgets, seed bundles, artifact
  roots, and candidate import/mutation bounds.
- Add named Phase 1 seed-bundle configs under `configs/discovery/seeds/`.
- Update root and docs indexes so the discovery subsystem is visible from the
  normal documentation path.
- Keep this file as the canonical current-phase marker and compact roadmap.

Acceptance:

- `docs/algorithmic-discovery/discovery-subsystem.md` cites all three
  algorithmic-discovery distillations and states simulator-first boundaries.
- The spec defines the required Phase 0 sections: scope, candidate families,
  MDP declaration template, allowed mutation surfaces, allowed imports,
  candidate execution policy, evaluator contract, score JSON, artifact schema,
  seed policy, gate cascade, TS1/TS2 target configs, promotion rules, default
  paths, and phase-exit checklist.
- Final evaluation is explicitly original simulator `mean_total_cost` plus
  configured KPI decomposition, never shaped reward alone.
- TS1 readiness is either resolved or recorded as evaluator limitations:
  baseline calibration status, observation feature policy, candidate-visible
  state policy, and acceptance tests for the selected observation/action schema.
- Compatibility docs for retired/deleted paths are restored or all stale
  references are removed.
- `src/inventory_lab/config/discovery.py` defines a `DiscoveryConfig` Pydantic
  model whose fields and validators trace to `docs/config_schema.md` and the
  score JSON / candidate record schemas in the spec.
- `configs/networks/test_structure_1/README.md` pins TS1 dimensions, SKU
  grouping, region structure, and its role as the discovery first target.
- Named search, validation, and hidden-promotion seed bundles exist under
  `configs/discovery/seeds/` and are referenced by the discovery config schema.
- `README.md`, `docs/README.md`, and `docs/config_schema.md` include the
  discovery subsystem, config directory, CLI entry point, artifact root, and
  schema expectations.
- Documentation closeout checks verify referenced docs exist, retired
  pre-discovery implementation paths are not new implementation targets,
  Phase 0 acceptance bullets trace to the spec, intentionally deferred
  questions are recorded in `docs/future-work.md`, and
  `scripts/check_discovery_docs.py` passes.
- `PLAN.md` contains the active phase marker and Phase 0 status.

### Phase 1 - Deterministic Evaluator

**Status:** Complete

Goal: build the evaluator that every discovery loop trusts.

- Implement candidate loading, deterministic seeds, scoring, safety checks,
  artifacts, node records, and `discover-evaluate`.
- Support direct `CandidatePolicy` evaluation first, reusing existing Monte Carlo
  evaluation and KPI aggregation.
- Score no-order, base-stock, dynamic threshold, and existing `(s, S)` adapter
  candidates.
- Implement Pydantic models and serializers for the spec's score JSON and
  candidate record, including all hard rejection categories and per-gate timing
  entries (`gates: [{name, runtime_sec, peak_memory_bytes, status}]`).
- Implement static scans for forbidden imports and forbidden API usage
  (`.cpu()`, `.numpy()`, `.item()`, tensor-to-Python helpers, subprocess,
  network, and out-of-artifact writes) before candidate import.
- Implement the Phase 1 execution-isolation posture from the spec and map every
  hard rejection category to static scan, runtime guard, simulator invariant, or
  post-run artifact validation.
- Enforce the three seed splits from the spec, and test that promotion seed IDs
  never appear in `prompt_summary` or other candidate-visible context.
- Add a common-random-numbers determinism test on at least one shared seed
  bundle, using the spec's CRN definition.
- Distinguish bitwise-deterministic evaluator unit tests from
  production-scale reproducible-within-tolerance TS1/TS2 evaluations.
- Accept when repeated evaluator tests are deterministic, production reruns stay
  within the configured tolerance band, invalid candidates fail closed, score and
  record artifacts conform to the spec, and each run writes reproducible
  artifacts.

### Phase 2 - Interfaces And Mutation Scope

**Status:** Complete

Goal: support useful candidate forms without broad or ambiguous mutation.

- Add protocols for direct policy, trainable candidate, reward shaper,
  curriculum, and analyzer.
- Add metadata for MDP declaration, allowed imports, mutation scope, device,
  budgets, hypothesis, and policy-search representation.
- Validate that MLP and GNN candidates decode to SKU-level simulator actions.
- Define the trainable-candidate flow: per-candidate training config snapshot
  under the candidate artifact directory, checkpoint path under
  `artifacts/discovery/<run_id>/<candidate_id>/`, training-failure mapping to
  `nan_or_inf`, `timeout`, or `memory_budget_exceeded`, and single-rank
  training only until Phase 6.
- Accept when reward shaping cannot affect final evaluation, curricula cannot
  define target evaluation, and analysis cannot mutate logged simulator outputs.

### Phase 3 - Discovery Runner MVP

**Status:** Complete

Goal: create a resumable candidate loop with pluggable mutation and
diversity-aware retention.

- Implement runner, candidate store, selector, prompt context, mutation,
  lineage, and journal.
- Seed from clean baselines, simple policies, centralized MLP, decentralized MLP,
  and GNN templates.
- Support LLM edits, parameter mutation, template mutation, config search, and
  repair of promising failures.
- Accept when at least 100 generated or stub-mutated candidates can run,
  selection preserves diversity, and all three TS1 policy families load, decode
  `(B, 375)` actions, run a smoke rollout, and write conformant score artifacts.
  Representation-ranking claims against `(s, S)` remain deferred until TS1
  baseline calibration and candidate-visible pipeline observation readiness are
  closed.

### Phase 4 - Staged Experiment Tree

**Status:** Complete

Goal: make discovery support claims, not just one-off wins.

- Persist viability, tuning, main-run, ablation, replication, and aggregation
  nodes on top of the candidate store.
- Add typed statuses, budgets, stopping criteria, journals, and automated review
  checks.
- Accept when promoted candidates have replication and aggregation evidence, and
  automated review rejects unsupported or contract-unsafe claims without
  replacing human approval.

### Phase 5 - Multi-Fidelity Gates

**Status:** Complete

Goal: reject bad candidates cheaply and reserve GPU budget for promising ones.

- Implement static checks, toy invariant rollout, baseline smoke, TS1 ranking,
  optional TS2 scaled ranking, held-out promotion, and champion bakeoff tiers.
- Enforce hard failures for invalid interfaces, schema errors, invariant
  failures, NaNs/Infs, future-randomness leakage, semantic drift, hidden CPU
  sync, timeouts, memory overrun, and unreproducible artifacts.
- Add the runtime GPU hot-path gate: candidate `act()` calls are measured with
  configured CUDA-event timing and synchronization-bounded checks relative to a
  no-op or `(s, S)` baseline; finalist TS2 stress may add profiler diffs.
- Accept when at least three tiers are implemented and champion promotion uses
  held-out seeds and configurable budgets.

### Phase 6 - Throughput Scaling

**Status:** Complete

Goal: improve candidate throughput after single-GPU correctness and profiling.

- Measure valid rate, timeout rate, failure categories, diversity, candidates
  per hour, GPU-hours per valid candidate, runtime, and memory.
- Add resumable local concurrent evaluation.
- Add Ray, DDP, or multi-node scheduling only after the single-GPU path is stable
  and measured.
- Accept when concurrent evaluation resumes cleanly and distributed runs report
  GPU visibility verification.

### Phase 7 - Human Promotion

**Status:** Complete

Goal: turn discovered champions into reviewed, test-backed repo changes.

- Generate champion artifacts under
  `artifacts/discovery/<run_id>/<candidate_id>/`.
- Promote only through normal branch, tests, validation, and human review.
- Include algorithm summary, MDP effects, baselines, seed policy, KPI
  decomposition, runtime/memory, ablations, failure modes, validation commands,
  and risks in champion PRs.
- Accept when no candidate merges on search-seed performance alone, champion PRs
  include held-out evidence, and simulator semantics are preserved unless
  explicitly reviewed as a modeling change.

## Suggested Implementation Order

1. Subsystem spec and default paths.
2. Direct policy protocol and candidate metadata.
3. Deterministic evaluator, score JSON, and `discover-evaluate`.
4. Baseline candidates, artifact store, node records, and journal.
5. Candidate store, lineage, local runner, mutation backend, and selector.
6. Multi-fidelity gates, experiment tree, ablation, replication, and aggregation.
7. Trainable, reward-shaping, curriculum, and analysis candidates.
8. Single-GPU throughput measurement, controlled parallelism, and promotion
   workflow.

## Promotion Criteria

The discovery subsystem succeeds only when a champion:

1. Improves held-out `mean_total_cost` over the configured `(s, S)` baseline.
2. Is reproducible from stored code, configs, seeds, node records, journals, and
   manifests.
3. Includes scaled-scenario validation when relevant.
4. Preserves service, tail-risk, and working-capital KPIs.
5. Has ablations and replication supporting the claimed mechanism.
6. Can be reviewed as a normal PR without silently redefining simulator
   semantics.

## Future Researcher UI

Assumption: this is a design target for the repo after the roadmap above is
built. The primary user is a researcher or engineer running discovery,
evaluation, and promotion workflows.

The natural UI is a **research cockpit with an artifact-aware agent copilot**.
Dashboards remain the source of truth for simulator and evaluator evidence; the
agent helps explain, triage, propose, orchestrate, and draft from explicit
artifacts. A free-form chatbot should not be the primary system of record.

Core surfaces:

- **Research inbox:** active runs, recent failures, promising candidates,
  blocked gates, throughput health, and promotion-ready items.
- **Discovery run browser:** `artifacts/discovery/<run_id>/` navigation by
  manifest, score JSON, candidate record, logs, journals, resolved configs, and
  artifact paths.
- **Candidate leaderboard:** `mean_total_cost` first, followed by KPI
  guardrails, baseline deltas, gate status, runtime, memory, seed split, and
  failure category.
- **Experiment tree:** viability, tuning, main-run, ablation, replication, and
  aggregation nodes with hypothesis, command, status, metrics, critique,
  hardware, and artifact links.
- **KPI evaluation dashboard:** extend or embed the existing Dash/Plotly
  dashboard over `summary.json`, `episodes.parquet`, `node_sku_kpis.parquet`,
  and optional trajectories, with candidate-vs-baseline context.
- **Config composer:** schema-backed editing for discovery configs, target
  scenario, candidate family, allowed imports, mutation scope, seed bundles,
  gate cascade, timeouts, memory, and device budgets.
- **Agent copilot:** contextual chat bound to a selected run, candidate, config,
  or artifact. It may propose repairs, next experiments, summaries, and review
  drafts, but every suggested action must cite artifact IDs and preview the
  command or config change.
- **Promotion review room:** champion evidence bundle with MDP declaration,
  baselines, held-out evidence summary, KPI decomposition, ablations,
  replication, runtime and memory, validation commands, risks, and PR draft
  material.
- **Ops and throughput view:** valid rate, timeout rate, failure mix, diversity,
  candidates per hour, GPU-hours per valid candidate, queue state, memory, and
  agent-orchestration telemetry.

Agent boundaries:

- Agents are downstream of simulator and evaluator artifacts.
- Agents may propose candidates, critique results, orchestrate offline runs,
  triage failures, summarize artifacts, and draft review material.
- Agents must not approve promotion, redefine simulator semantics, change MDP
  elements without explicit modeling review, expose held-out promotion seed IDs,
  or treat chat judgment as evidence.
- Agent actions should be auditable records containing input artifact IDs,
  model/profile, permissions, proposed command or config diff, expected outputs,
  status, and timestamps.

Suggested UI implementation order:

1. Read-only artifact browser: run picker, manifests, score JSON, candidate
   records, gate timeline, failure taxonomy, and resolved config viewer.
2. Evaluation integration: link or embed the existing KPI dashboard for selected
   evaluation artifacts.
3. Discovery workbench: leaderboard, experiment tree, lineage graph, journal,
   and candidate-vs-baseline comparison.
4. Config and launch controls: validated config composer, command preview,
   dry-run validation, and queued execution.
5. Agent copilot: artifact-grounded chat, action cards, audit logs, and strict
   permission boundaries.
6. Promotion room: champion bundle, human-review checklist, validation evidence,
   and PR draft generation.
7. Ops view: throughput metrics, GPU budget monitoring, queue state, and
   NAT/model telemetry separated from simulator KPIs.

UI success criteria:

1. Every chart, recommendation, and action links back to configs, manifests,
   score artifacts, candidate records, seed split labels, hardware, code hashes,
   commands, and artifact paths.
2. Search, validation, and promotion evidence are visually separated so hidden
   promotion details cannot leak into future candidate prompts.
3. Failed candidates remain browsable and useful for research triage.
4. The simulator and evaluator remain the ranking authority; UI and agent layers
   only read, compare, launch, and explain.
