# Discovery Subsystem Spec

Phase 0 canonical contract for the offline algorithmic-discovery subsystem.
This spec turns the distillations in `alphaevolve.md`,
`ai-research-automation.md`, and `barbarians-gate.md` into implementation
boundaries for `inventory-lab`.

Discovery proposes, evaluates, retains, and promotes inventory-control
algorithms. The simulator remains the authority for state transitions,
stochastic processes, feasibility, costs, rewards, and KPIs.

## Scope

The implementation namespace is **discovery**:

- `configs/discovery/` for discovery configs, budgets, seed splits, and search
  spaces.
- `src/inventory_lab/discovery/` for candidate interfaces, loading, evaluator,
  runner, artifact store, selector, and reports.
- `tests/test_discovery_*.py` for discovery-focused tests.
- `artifacts/discovery/` for node records, manifests, candidate snapshots,
  journals, logs, and score artifacts.
- CLI entry point: `inventory-lab discover-evaluate`.

AlphaEvolve and ADRS are conceptual references. Historical `evolution` names
are not new implementation paths unless a human explicitly reintroduces them.

## Candidate Families

Supported design targets:

- `direct_policy`: callable policy that emits simulator-compatible actions.
- `trainable_policy`: policy plus training recipe and checkpoint artifacts.
- `policy_representation`: centralized MLP, decentralized MLP, GNN, or another
  representation that decodes to SKU-level actions.
- `reward_shaper`: training-only shaping; final ranking still uses original
  simulator total cost.
- `curriculum`: training scenario schedule that cannot define target
  evaluation.
- `analyzer`: post-hoc artifact reader that cannot mutate simulator outputs.
- `bounded_optimizer`: greedy, lookahead, flow-inspired, or hybrid policy with
  explicit runtime and fallback budgets.

Every candidate must declare its family, hypothesis, expected device, mutation
surface, allowed imports, budget, and MDP effects before evaluation.

## MDP Declaration Template

Candidate metadata must include:

```yaml
mdp_declaration:
  state_variables:
    reads: []
    changes: []
  decision_variables:
    emits: "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs"
    changes: []
  exogenous_information:
    reads: []
    changes: []
  transition_function:
    reads: "simulator outputs only"
    changes: []
  objective_function:
    training_proxy: null
    final_metric: mean_total_cost
    changes: []
```

Any non-empty `changes` entry is a modeling proposal, not an evaluator
candidate. It requires explicit human approval in a simulator-modeling phase.

## Mutation And Import Boundaries

Allowed mutation surfaces:

- Candidate-local policy code and config under the discovery artifact
  directory.
- Discovery search-space config.
- Training recipes for candidate training, provided they do not redefine target
  evaluation or simulator semantics.
- Reward shaping and curricula only for training, never for final ranking.
- Analyzer/report code that reads immutable artifacts.

Forbidden candidate behavior:

- Editing simulator, graph/config schema, demand, lead-time, supplier,
  rationing, cost, reward, KPI, rollout, or transition semantics.
- Reading held-out seed IDs, hidden stress configs, evaluator internals, or
  artifacts outside candidate-visible paths.
- Network calls, subprocess launch, or filesystem writes outside the candidate
  artifact directory.
- Hidden host-device transfers, `.cpu()`, `.numpy()`, or `.item()` in rollout
  generation.
- Per-environment Python loops in rollout hot paths.
- Dependence on unreproducible local state, wall-clock randomness, or ambient
  credentials.

Phase 1 must implement static scans for forbidden imports and API usage. The
initial whitelist should be small: Python standard-library modules needed for
data structures and math, `torch`, and approved `inventory_lab` policy or type
interfaces. Broader scientific imports require explicit config.

## Candidate API Boundary

The first evaluator supports a direct policy API:

```python
class CandidatePolicy:
    family: str

    def reset(self, *, batch_size: int, device: str) -> None: ...

    def act(self, observation, context) -> "torch.Tensor":
        """Return a nonnegative action tensor with shape (B, |F|)."""
```

The evaluator owns simulator construction, reset, rollout, cost aggregation,
seed assignment, and artifact writing. Candidate code receives observations and
validated read-only context; it does not own simulator state transitions or
feasibility projection.

## Evaluator Contract

`discover-evaluate` takes a discovery config, one candidate path or candidate
record, and an output directory. It must:

- Resolve and snapshot all referenced configs before candidate execution.
- Run static checks before importing candidate code.
- Evaluate against configured baselines with common random numbers where the
  gate allows direct comparison.
- Keep search, validation, and promotion seed splits separate.
- Fail closed on invalid interfaces, shape/device mismatches, NaNs/Infs,
  invariant failures, semantic drift, hidden CPU sync, timeouts, memory budget
  failures, or unreproducible artifacts.
- Produce a score JSON and candidate record for every attempted candidate,
  including failures.

Primary metric: `mean_total_cost`. KPI guardrails include fill rate, service
level, lost sales, inventory turns, working capital, VaR, CVaR, runtime, and
memory. Guardrails may reject a candidate; final champion ranking still uses
original simulator total cost and configured KPIs on held-out scenarios.

## Score JSON

Minimum evaluator result:

```json
{
  "schema_version": 1,
  "candidate_id": "candidate_sha_or_slug",
  "status": "passed",
  "primary_metric": "mean_total_cost",
  "metrics": {
    "mean_total_cost": 0.0,
    "std_total_cost": 0.0,
    "fill_rate": 0.0,
    "service_level": 0.0,
    "var_95": 0.0,
    "cvar_95": 0.0
  },
  "baseline_comparisons": [
    {
      "baseline_id": "ss_policy_ts1",
      "delta_mean_total_cost": 0.0,
      "percent_delta_mean_total_cost": 0.0,
      "common_random_numbers": true
    }
  ],
  "seed_split": "search",
  "scenario": "test_structure_1",
  "failure_category": null,
  "failure_reason": null,
  "runtime_sec": 0.0,
  "peak_memory_bytes": 0,
  "hardware": {},
  "artifacts": {}
}
```

Hard rejection categories:

- `static_check_failed`
- `import_failed`
- `invalid_interface`
- `shape_or_device_mismatch`
- `forbidden_side_effect`
- `hidden_seed_access`
- `future_randomness_leakage`
- `semantic_drift`
- `simulator_invariant_failed`
- `nan_or_inf`
- `hidden_cpu_sync`
- `timeout`
- `memory_budget_exceeded`
- `unreproducible_artifact`

## Candidate Record

Minimum retained record:

```json
{
  "schema_version": 1,
  "candidate_id": "candidate_sha_or_slug",
  "family": "direct_policy",
  "representation": "centralized_mlp",
  "hypothesis": "short human-readable claim",
  "lineage": {
    "parent_ids": [],
    "mutation_kind": "seed|llm_edit|param_mutation|template_mutation|repair"
  },
  "hashes": {
    "candidate_code": "sha256",
    "candidate_config": "sha256",
    "resolved_config": "sha256"
  },
  "mdp_declaration": {},
  "allowed_imports": [],
  "mutation_scope": [],
  "budgets": {
    "timeout_sec": 0,
    "memory_bytes": 0
  },
  "prompt_summary": "candidate-visible summary, with no held-out seed IDs",
  "artifact_paths": {}
}
```

The record must be sufficient to rerun evaluation without chat history.

## Seed Policy

Seed splits are named and owned by evaluator config:

- `search`: visible to candidate selection and prompt summaries.
- `validation`: used to confirm promising candidates before expensive gates.
- `promotion`: hidden held-out seeds and stress scenarios for champion review.

Search and validation results may be summarized for future prompts. Promotion
seed IDs, hidden stress-config paths, and per-seed promotion traces must not be
included in candidate prompt context. Common random numbers are required for
baseline comparisons within a gate unless the gate explicitly documents why not.

## Gate Cascade

Default gates:

1. Static scan and metadata validation.
2. Import/API smoke with no simulator side effects.
3. Tiny deterministic invariant rollout.
4. `baseline_structure` smoke diagnostic.
5. TS1 search ranking against configured `(s, S)` and trivial baselines.
6. TS1 validation ranking on validation seeds.
7. Optional TS2 scaled stress gate for finalists.
8. Held-out promotion on hidden seeds/scenarios.
9. Champion bakeoff with KPI decomposition, artifacts, and human review.

At least three tiers must exist before Phase 5 acceptance. Phase 1 only needs a
deterministic subset, but its score and artifact schema must be compatible with
this cascade.

## First Target: TS1

TS1 is the first serious ranking scenario. `baseline_structure` is only a cheap
smoke diagnostic.

Default TS1 paths:

- Experiment: `configs/experiments/ts1_experiment.yaml`
- Network: `configs/networks/test_structure_1`
- Demand: `configs/demand/normal_iid_ts1.yaml`
- Lead time: `configs/lead_times/stochastic_ts1.yaml`
- Cost: `configs/costs/ts1_costs.yaml`
- Baseline policy: `configs/policies/ss_policy_ts1.yaml`
- Simulator: `configs/simulator/gpu_batched_ts1.yaml`
- Training: `configs/training/ppo_small_ts1.yaml`
- Evaluation: `configs/evaluation/monte_carlo.yaml`

Pinned TS1 dimensions from current configs:

- `N=18`, `E=25`, `K=40`, `N_ret=12`, `L_max=5`
- `|F|=375`
- `obs_dim=3361` for the default observation config without action mask
- candidate action shape `(B, 375)`

Required TS1 policy families:

- `centralized_mlp`: global observation, one policy emits `(B, |F|)`.
- `decentralized_mlp`: local or role-scoped observations assembled into one
  simulator action tensor.
- `gnn_policy`: graph-aware features, message passing, edge-SKU action decoding.

TS1 comparison artifacts must include resolved config, baseline result, candidate
score JSON, candidate record, seed split name, common-random-number flag, KPI
decomposition, runtime/memory, and validation commands.

## TS1 Readiness Preconditions

Before TS1 ranking can support representation claims:

- The TS1 `(s, S)` baseline calibration status must be recorded. The current
  `future-work.md` note says warehouse/DC parameters are simplified and should
  be refined from downstream demand aggregation.
- The candidate-visible observation schema must be explicit. The current
  pipeline observation aggregates away lead-time bucket and inbound-edge
  information, which is a known partial-observability limitation.
- If these are not resolved before Phase 1 ranking, evaluator output and prompt
  context must label them as limitations, and Phase 1 tests must prove the chosen
  observation/action schema is the intended one.

## TS2 Stress Target

TS2 is a finalist or stress gate, not the first ranking target.

Default TS2 paths:

- Single-GPU smoke/production metadata: `configs/experiments/ts2_experiment.yaml`
- 8-GPU fast gate: `configs/experiments/ts2_multigpu_fast_experiment.yaml`
- 8-GPU scaleout gate: `configs/experiments/ts2_multigpu_scaleout_experiment.yaml`
- Network: `configs/networks/test_structure_2`
- Simulator: `configs/simulator/gpu_batched_ts2_multigpu.yaml`
- Training: `configs/training/ppo_small_ts2_multigpu_fast.yaml` or
  `configs/training/ppo_small_ts2_multigpu_scaleout.yaml`

Pinned TS2 dimensions:

- `N=82`, `E=150`, `K=400`, `N_ret=60`, `L_max=7`
- `|F|=7740`
- `obs_dim=89601` for the default observation config without action mask
- candidate action shape `(B, 7740)`

TS2 discovery gates must cite memory-budget expectations and the
`docs/overhead-analysis.md` minibatch-generator diagnostic when configuring DDP
budgets.

## Promotion Rules

A champion can be proposed for a normal PR only when it has:

- Held-out `mean_total_cost` improvement over configured `(s, S)` baseline.
- KPI guardrail preservation or explicitly reviewed trade-offs.
- Reproducible code, configs, seeds, records, journals, manifests, logs, and
  hardware/runtime metadata.
- Baseline and trivial-policy comparisons.
- Ablation and replication evidence supporting the claimed mechanism.
- Validation commands and known failure modes.
- Human review. No generated candidate merges on search-seed performance alone.

## Phase 0 Exit Checklist

Phase 0 is complete only when:

- `PLAN.md` names this spec and Phase 0 acceptance traces to its sections.
- `README.md`, `docs/README.md`, and `docs/config_schema.md` mention the
  discovery subsystem paths, CLI, artifact root, and config expectations.
- References to deleted or retired docs are either restored as compatibility
  pointers or removed.
- Retired namespace strings such as `configs/evolution/`,
  `src/inventory_lab/evolution/`, `evolve-evaluate`, and
  `artifacts/evolution/` are documented only as historical names.
- TS1 readiness questions are resolved or recorded as explicit limitations.
- Documentation validation checks for missing references, namespace consistency,
  and acceptance traceability have been run.
