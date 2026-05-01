# AlphaEvolve Integration Plan for `jcoupe-nvidia/inventory-lab`

## Purpose

Integrate a general AlphaEvolve-style LLM + evolutionary search loop with `inventory-lab` to discover novel inventory-control algorithms that minimize total cost in the existing multi-echelon, multi-SKU simulator and RL gym.

This plan treats `inventory-lab` as the **truth engine** for simulation, reward, constraints, and evaluation. AlphaEvolve is added as an **offline algorithm-discovery layer** around the simulator, RL gym, evaluation stack, and tracking infrastructure.

## Core Principle

AlphaEvolve should be a search engine over algorithms. The simulator remains the verifier of inventory dynamics and business cost.

Generated algorithms may take any form:

- heuristic policies
- dynamic `(s,S)` variants
- neural networks
- GNNs
- optimization / MPC / LP / MILP / greedy lookahead hybrids
- RL training variants
- reward-shaping schemes used only during training
- scenario and curriculum generators

However, final ranking and promotion must always use the original simulator total-cost objective.

---

## Existing Repository Anchors

The current repo already provides most of the required verifier infrastructure:

- GPU-native batched simulator in `src/inventory_lab/sim/`
- Gymnasium-compatible vectorized environment in `src/inventory_lab/envs/`
- policy layer in `src/inventory_lab/policies/`
- centralized MLP PPO training in `src/inventory_lab/training/`
- Monte Carlo evaluation and KPI aggregation in `src/inventory_lab/evaluation/`
- tracking via TensorBoard and MLflow in `src/inventory_lab/tracking/`
- Ray Tune sweeps in `src/inventory_lab/tuning/`
- DDP / multi-GPU support through `src/inventory_lab/distributed.py`
- experiment orchestration in `src/inventory_lab/run.py`
- formal MDP contract in `docs/math_appendix.md`
- RL integration rules in `docs/training_rules.md`
- agent-scope guidance in `docs/agents.md`
- governing repository rules in `docs/agent_governance.md`

The integration should preserve the repo’s existing rule that simulator semantics live in the simulator, not in wrappers, trainers, agents, or generated policies.

---

## State and Objective Formulation

### Canonical MDP

Use the existing inventory MDP as the verifier:

```text
S_t = (I_t, P_t, t)
```

where:

- `I_t` is on-hand inventory by node and SKU.
- `P_t` is pipeline inventory by edge, SKU, and lead-time bucket.
- `t` is the current time index.

The action is:

```text
a_t ∈ R^{|F|}_{>=0}
```

where `|F|` is the number of eligible `(edge, SKU)` shipment pairs. Candidate policies must ultimately emit a batched action tensor:

```text
(B, |F|)
```

The simulator then applies the canonical transition and feasibility projection:

1. receive arrivals
2. realize on-hand inventory
3. consume controller action
4. enforce constraints and rationing
5. deduct shipments
6. shift pipeline and insert new shipments
7. sample demand
8. fulfill demand and record lost sales
9. compute cost
10. advance time and set terminal flags

### Primary Optimization Objective

AlphaEvolve should minimize expected total cost:

```text
J(pi) = E[sum_t c(S_t, a_t)]
```

where the one-period cost is the repo’s existing total cost:

```text
total_cost = holding_cost
           + lost_sales_cost
           + fixed_ordering_cost
           + variable_ordering_cost
           + shipping_cost
```

The RL reward remains:

```text
r_t = -total_cost_t
```

### Fitness Function

Primary candidate score:

```text
mean_total_cost
```

computed by Monte Carlo evaluation over fixed scenarios and fixed seeds.

Use the following only as guardrails or tie-breakers:

- CVaR / VaR of total cost
- total-cost standard deviation
- fill rate
- service level
- inventory turns
- working-capital proxy
- runtime
- memory footprint
- NaN / Inf checks
- simulator invariant failures

### Explicit Approximations

Record these approximations in `docs/algorithmic-discovery/alphaevolve.md` and candidate result manifests:

1. **Fitness is Monte Carlo, not exact expectation.** Candidate ranking uses sampled seeds.
2. **Finite horizon.** Evaluation uses configured episode horizons, not infinite-horizon assumptions.
3. **Lost-sales semantics are current default.** Backorders are not assumed unless added as an explicit modeling proposal.
4. **Supplier treatment follows current simulator config.** Infinite or capacitated supplier behavior is inherited from existing simulator semantics.
5. **Actions may be continuous before decoding.** Candidate actions are decoded, rounded if configured, and feasibility-projected by the simulator.
6. **Generated policies may observe simulator state but not future randomness.** No future demand or lead-time realization may be leaked.
7. **Reward shaping is allowed only for training.** Final evaluation must always use original total cost.

---

# Phased Development Plan

## Phase 0 — Add AlphaEvolve governance and boundary documentation

### Goal

Create the documentation and phase boundary that makes AlphaEvolve an explicit, offline algorithm-discovery subsystem.

### Files to add

```text
docs/algorithmic-discovery/alphaevolve.md
configs/evolution/
src/inventory_lab/evolution/
tests/test_evolution_*.py
```

### Implementation tasks

1. Add `docs/algorithmic-discovery/alphaevolve.md`.
2. Define AlphaEvolve as an offline outer loop around simulator evaluation.
3. State that `sim/` remains the source of truth for transition, cost, stochastic processes, and constraints.
4. Define allowed candidate families:
   - direct policy
   - trained policy
   - RL algorithm variant
   - reward-shaping function for training only
   - observation/action transform
   - scenario/curriculum generator
   - optimization hybrid
5. Define forbidden silent changes:
   - transition order
   - demand semantics
   - lead-time semantics
   - cost decomposition
   - KPI definitions
   - feasibility/rationing semantics
6. State that any candidate touching MDP elements must declare affected elements:
   - state variables
   - decision variables
   - exogenous information
   - transition function
   - objective function
7. Add a new milestone to `PLAN.md` for AlphaEvolve integration.

### Acceptance criteria

- `docs/algorithmic-discovery/alphaevolve.md` exists and clearly defines boundaries.
- `PLAN.md` has an AlphaEvolve milestone.
- The plan states that final evaluation uses original total cost.
- The plan states that AlphaEvolve is not allowed inside the rollout hot path.

---

## Phase 1 — Build deterministic candidate evaluation harness

### Goal

Create the automated evaluator that AlphaEvolve will trust.

This is the highest-priority implementation phase. Without a reliable evaluator, the evolutionary loop cannot be trusted.

### Proposed CLI

```bash
uv run inventory-lab evolve-evaluate \
  configs/evolution/baseline_alphaevolve.yaml \
  --candidate path/to/candidate.py \
  --output artifacts/evolution/eval.json
```

### Candidate evaluation output

Each evaluation should produce a structured result:

```json
{
  "candidate_id": "abc123",
  "valid": true,
  "primary_metric": "mean_total_cost",
  "mean_total_cost": 123456.7,
  "std_total_cost": 1000.0,
  "var_95": 128000.0,
  "cvar_95": 130000.0,
  "fill_rate": 0.97,
  "service_level": 0.91,
  "runtime_sec": 42.0,
  "memory_gb": 8.2,
  "violations": [],
  "artifacts": {
    "candidate": "candidate.py",
    "resolved_config": "resolved_config.json",
    "stdout": "stdout.log",
    "stderr": "stderr.log",
    "manifest": "manifest.json"
  }
}
```

### Implementation tasks

1. Add `src/inventory_lab/evolution/candidate_loader.py`.
2. Add `src/inventory_lab/evolution/evaluator.py`.
3. Add `src/inventory_lab/evolution/scoring.py`.
4. Add `src/inventory_lab/evolution/artifacts.py`.
5. Add CLI command:
   - `inventory-lab evolve-evaluate`
6. Implement deterministic seed handling:
   - fixed train seeds for search ranking
   - held-out seeds reserved for promotion
   - common random numbers across candidate comparisons
7. Reuse existing Monte Carlo evaluation wherever possible.
8. Persist:
   - candidate code
   - resolved config snapshot
   - score JSON
   - stdout/stderr
   - failure reason
   - manifest
9. Fail closed on invalid candidates.

### Initial supported candidates

Support direct policy candidates first:

```python
class CandidatePolicy:
    def reset(self, graph, config, device: str) -> None:
        ...

    def act(self, state, obs=None):
        ...
```

The `act()` method must return a tensor shaped:

```text
(B, |F|)
```

### Acceptance criteria

- Evaluator can score the existing `(s,S)` baseline.
- Evaluator can score a trivial no-order policy.
- Evaluator can score a simple generated policy file.
- Same candidate + same seeds gives the same score.
- Invalid candidate returns structured failure output.
- Evaluation never mutates simulator semantics.

---

## Phase 2 — Define stable candidate interfaces

### Goal

Allow generated algorithms to take many forms while preserving narrow, testable execution boundaries.

### Candidate interface types

#### 1. Direct policy candidate

A direct policy maps simulator state to action:

```python
class CandidatePolicy:
    def reset(self, graph, config, device: str) -> None:
        ...

    def act(self, state, obs=None):
        ...
```

Use cases:

- heuristics
- `(s,S)` variants
- echelon-stock policies
- lateral transshipment rules
- GNN policies
- MPC-like rollout policies
- optimization hybrids

#### 2. Trainable candidate

A trainable candidate produces a checkpointed policy:

```python
class CandidateTrainer:
    def train(self, experiment_config, output_dir):
        ...
```

Use cases:

- PPO variants
- architecture search
- reward shaping
- curriculum learning
- auxiliary losses
- imitation / distillation from heuristics

#### 3. Reward-shaping candidate

A reward-shaping candidate changes training reward only:

```python
class CandidateRewardShaper:
    def shape(self, state, action, next_state, original_reward, info):
        ...
```

Final evaluation must ignore shaped reward and use original total cost.

#### 4. Scenario/curriculum candidate

A scenario candidate generates training scenarios:

```python
class CandidateCurriculum:
    def generate(self, base_config, generation_index):
        ...
```

Final evaluation must run on fixed target scenarios and held-out stress scenarios.

### Implementation tasks

1. Add protocol definitions under `src/inventory_lab/evolution/interfaces.py`.
2. Add candidate metadata schema:
   - candidate type
   - affected MDP elements
   - allowed imports
   - expected device
   - training/evaluation budget
   - notes
3. Add loader validation:
   - required class or factory exists
   - method signatures are valid
   - returned tensors have correct shape/device/dtype
4. Add tests for each interface type.
5. Add a minimal examples directory:

```text
examples/evolution/
  no_order_policy.py
  base_stock_policy.py
  dynamic_ss_policy.py
```

### Acceptance criteria

- All candidate types have documented contracts.
- Direct policies can be evaluated end-to-end.
- Trainable candidates can optionally produce checkpointed MLP policies.
- Reward-shaping candidates cannot affect final evaluation reward.
- Scenario candidates cannot be evaluated on their own generated training seeds only.

---

## Phase 3 — Implement AlphaEvolve loop MVP

### Goal

Create the first working LLM + evolutionary search loop over direct policy code.

### New modules

```text
src/inventory_lab/evolution/
  runner.py
  evaluator.py
  candidate_loader.py
  scoring.py
  program_db.py
  prompt_sampler.py
  mutation.py
  safety.py
  lineage.py
```

### Loop

1. Initialize a population from seed candidates:
   - existing `(s,S)` baseline wrapper
   - no-order policy
   - simple base-stock policy
   - current MLP rollout policy adapter if checkpoint exists
2. Select parents using score + diversity.
3. Prompt an LLM to mutate candidate code.
4. Validate generated code.
5. Run cheap smoke evaluation.
6. Promote survivors to full training-seed evaluation.
7. Store candidate, score, lineage, prompt, and failure artifacts.
8. Repeat.

### Best practices to adopt from AlphaEvolve-style systems

- Automated evaluators are the authority.
- LLMs propose code; evaluators decide quality.
- Use cheap model calls for breadth and stronger model calls for deeper mutations.
- Use failed candidate errors as prompt feedback.
- Maintain lineage.
- Use resumable checkpoints.
- Preserve diversity with islands or MAP-Elites-style bins.
- Use common random numbers for initial ranking.
- Use held-out seeds for promotion.

### Program database

Each candidate record should include:

```json
{
  "candidate_id": "abc123",
  "parent_ids": ["def456"],
  "generation": 12,
  "island": 3,
  "candidate_type": "direct_policy",
  "score": {
    "mean_total_cost": 123456.7,
    "cvar_95": 130000.0,
    "fill_rate": 0.97
  },
  "status": "valid",
  "artifacts_dir": "artifacts/evolution/run_001/abc123",
  "prompt_hash": "..."
}
```

### Acceptance criteria

- Evolution runner can evaluate at least 100 generated or stub-mutated candidates.
- Best candidate is compared against `(s,S)` baseline.
- Failed candidates are stored with useful diagnostics.
- Evolution state can resume after interruption.
- No LLM or generated code runs inside simulator hot path.

---

## Phase 4 — Expand from policy search to formulation search

### Goal

Broaden discovery from direct policies to RL algorithms, observation/action formulations, reward shaping, curricula, and optimization hybrids.

## Track A — Policy discovery

Evolve direct policies such as:

- base-stock variants
- dynamic reorder bands
- echelon-stock policies
- lead-time-aware buffers
- demand-uncertainty buffers
- lateral transshipment rules
- SKU clustering logic
- GNN-based graph policies
- learned residuals over `(s,S)`
- optimization-guided receding-horizon policies

### Track A acceptance

- Candidate policies can use `SimState`, graph metadata, and historical buffers.
- Candidate policies cannot access future demand or future lead-time samples.
- Candidate policies emit valid `(B, |F|)` actions.

## Track B — RL algorithm discovery

Evolve:

- observation features
- observation normalization
- action transforms
- PPO hyperparameters
- policy architecture
- value architecture
- auxiliary losses
- reward shaping for training
- curriculum schedules

### Track B acceptance

- Training reward changes are isolated from final evaluation.
- Final evaluation uses original total cost.
- Candidate outputs include checkpoint, config snapshot, and training artifacts.

## Track C — Scenario and curriculum discovery

Evolve training scenario distributions:

- demand perturbations
- lead-time perturbations
- capacity disruptions
- SKU family curricula
- retailer-region curricula
- stress scenarios

### Track C acceptance

- Scenario candidates improve held-out target-scenario total cost.
- Generated training scenarios cannot redefine target evaluation.
- Scenario generation is reproducible from metadata and seeds.

## Track D — Hybrid optimization discovery

Evolve bounded optimization policies:

- greedy lookahead
- rollout policy improvement
- approximate dynamic programming
- LP/MILP relaxations
- min-cost-flow-inspired heuristics
- learned value-function-guided search
- decomposition by region/SKU family

### Track D acceptance

- Runtime budgets are enforced.
- Fallback behavior is defined.
- Optimization candidates still return `(B, |F|)` actions.
- GPU/CPU boundary costs are measured.

---

## Phase 5 — Add multi-fidelity evaluation and promotion gates

### Goal

Make evolution affordable and robust by evaluating candidates through increasingly expensive gates.

### Evaluation cascade

1. Static checks
   - syntax
   - import validity
   - forbidden API usage
   - interface compliance

2. Toy invariant check
   - tiny graph
   - deterministic demand
   - deterministic lead time
   - short horizon

3. Smoke rollout
   - small `B`
   - short horizon
   - catches shape/device/NaN failures

4. Baseline scenario ranking
   - current `baseline_structure`
   - fixed train seeds

5. Scaled scenario ranking
   - `test_structure_1`
   - then `test_structure_2`

6. Held-out promotion
   - unseen seeds
   - held-out stress configs

7. Champion bakeoff
   - long Monte Carlo
   - KPI summary
   - dashboard artifacts
   - MLflow logging

### Primary metric

```text
mean_total_cost
```

### Guardrails

```text
validity
runtime_sec
memory_gb
service_level_floor
fill_rate_floor
no_nan
no_inf
no_simulator_invariant_failure
```

### Tie-breakers

```text
cvar_95
total_cost_std
runtime_sec
memory_gb
interpretability
simplicity
```

### Acceptance criteria

- At least three evaluation tiers are implemented.
- Bad candidates are rejected cheaply.
- Champion promotion uses held-out seeds.
- Candidate search seeds and promotion seeds are separated.
- Evaluation budget is configurable.

---

## Phase 6 — Scale the evolutionary runner

### Goal

Use the repo’s existing distributed and tuning infrastructure to scale candidate evaluation.

### Proposed config

```yaml
population:
  size: 256
  islands: 8
  elite_fraction: 0.1
  exploration_fraction: 0.3
  migration_interval: 20

evaluation:
  primary_metric: mean_total_cost
  train_seeds: [101, 102, 103, 104]
  holdout_seeds: [901, 902, 903, 904]
  fast_num_envs: 128
  full_num_envs: 4096
  max_runtime_sec: 600
  service_level_floor: 0.85

llm:
  planner_model: NVIDIA-Nemotron-3-Super-120B-A12B-BF16
  mutator_model: NVIDIA-Nemotron-3-Super-120B-A12B-BF16
  critic_model: NVIDIA-Nemotron-3-Super-120B-A12B-BF16

storage:
  artifact_root: artifacts/evolution
  checkpoint_every_generations: 5
```

### Implementation tasks

1. Add `configs/evolution/alphaevolve_baseline.yaml`.
2. Add `configs/evolution/alphaevolve_ts1.yaml`.
3. Add `configs/evolution/alphaevolve_ts2.yaml`.
4. Add parallel evaluation scheduling.
5. Reuse Ray Tune or Ray Train where useful.
6. Support island populations.
7. Add migration between islands.
8. Track GPU-hours and candidate throughput.
9. Log evolution metrics to MLflow/TensorBoard:
   - best total cost
   - median total cost
   - valid candidate rate
   - timeout rate
   - compile/import failure rate
   - mutation type distribution
   - island diversity

### Acceptance criteria

- Multiple candidates evaluate concurrently.
- Evolution run can resume after crash.
- Islands preserve diversity.
- Candidate throughput is measurable.
- Best candidate per island is inspectable.

---

## Phase 7 — Human promotion and NVIDIA Nemotron 3 Super 120B-A12B BF16 integration

### Goal

Turn discovered champions into reviewed, test-backed repo changes using a Nemotron-backed agent workflow.

For each champion, generate:

```text
artifacts/evolution/<run_id>/<candidate_id>/
  candidate.py
  metrics.json
  lineage.json
  eval_train.json
  eval_holdout.json
  diff.patch
  README.md
```

### Promotion flow

1. AlphaEvolve finds a champion.
2. A `NVIDIA-Nemotron-3-Super-120B-A12B-BF16`-backed agent creates a branch.
3. The Nemotron-backed agent adds candidate code under one of:
   - `src/inventory_lab/policies/`
   - `src/inventory_lab/evolution/discovered/`
4. The Nemotron-backed agent adds config and tests.
5. Full validation runs.
6. Human reviews algorithm and metrics.
7. Merge only if held-out total cost improves.

### Champion PR requirements

Each champion PR must include:

- algorithm summary
- affected MDP elements
- total-cost improvement
- comparison to `(s,S)` baseline
- comparison to current trained MLP if available
- scenario coverage
- seed policy
- train-seed score
- held-out-seed score
- runtime and memory footprint
- failure modes
- validation commands
- unresolved risks

### Acceptance criteria

- No generated code is merged solely on training-seed performance.
- Champion PR includes held-out evaluation.
- Champion PR includes tests.
- Champion PR preserves simulator semantics unless explicitly reviewed as a modeling change.
- All Nemotron-generated changes are simulator-verified, test-backed, and human-reviewed.

---

## Suggested Implementation Order

Prioritize implementation in this order:

1. `docs/algorithmic-discovery/alphaevolve.md`
2. candidate policy protocol
3. direct-policy evaluator
4. deterministic score JSON
5. CLI command `evolve-evaluate`
6. baseline and no-order candidate tests
7. program database
8. local evolutionary runner
9. LLM mutation interface
10. multi-fidelity gates
11. island populations
12. RL/trainer candidate support
13. scenario/curriculum candidate support
14. optimization hybrid support
15. Nemotron-backed PR promotion flow

---

## Initial NVIDIA Nemotron 3 Super 120B-A12B BF16 Prompt Skeleton

Use this as the first implementation request:

```text
Review docs/agent_governance.md, docs/math_appendix.md, docs/training_rules.md,
docs/agents.md, PLAN.md, src/inventory_lab/run.py,
src/inventory_lab/evaluation/monte_carlo.py, src/inventory_lab/envs/,
src/inventory_lab/policies/, and src/inventory_lab/training/.

Implement the first AlphaEvolve integration phase as an offline candidate
evaluation harness.

Constraints:
- Do not modify simulator transition, demand, lead-time, rationing, or cost semantics.
- The simulator remains the verifier.
- Candidate algorithms must emit actions shaped (B, |F|) or provide a trainer
  that produces a checkpointed policy.
- Primary metric is mean total cost from Monte Carlo evaluation.
- Use common random seeds for deterministic ranking.
- Persist candidate code, resolved config, metrics JSON, stderr/stdout, and manifest.
- Add docs/algorithmic-discovery/alphaevolve.md explaining the MDP formulation, candidate interfaces,
  approximations, and safety boundaries.
- Add tests for deterministic scoring, invalid candidate failure, and scoring
  the existing (s,S) baseline.
```

---

## Risks and Mitigations

### Risk 1 — Overfitting to train seeds

Mitigation:

- use held-out seeds for promotion
- rotate hidden stress scenarios
- report train-vs-holdout delta

### Risk 2 — Generated code silently changes semantics

Mitigation:

- isolate candidates from simulator internals
- do not allow candidate edits to `sim/` in early phases
- require MDP element declaration
- require human review for modeling changes

### Risk 3 — Candidate policies exploit action projection

Mitigation:

- log requested actions and realized shipments
- penalize extreme action magnitudes as a guardrail if needed
- compare pre-rationing and post-rationing flow statistics

### Risk 4 — Reward shaping improves PPO but worsens business cost

Mitigation:

- shaped reward is training-only
- final score always original total cost
- log both shaped and original metrics

### Risk 5 — Evaluation cost becomes too high

Mitigation:

- multi-fidelity gates
- common random numbers
- early rejection
- island-level budgets
- parallel execution

### Risk 6 — LLM-generated candidates are hard to understand

Mitigation:

- require candidate README
- require algorithm summary
- prefer compact diffs
- add interpretability/simplicity tie-breaker
- keep lineage and prompt history

---

## Final Success Criteria

The AlphaEvolve integration is successful when:

1. It discovers at least one candidate policy or training method that improves held-out mean total cost over the configured `(s,S)` baseline.
2. The result is reproducible from stored candidate code, configs, seeds, and manifests.
3. The champion is validated on scaled scenarios.
4. The champion can be reviewed by a human as a normal PR.
5. No simulator semantics are silently redefined.
6. Total-cost improvement is measured on held-out seeds, not just search seeds.
