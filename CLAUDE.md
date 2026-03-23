# CLAUDE.md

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

### State

The batched simulator state must explicitly represent, on GPU:

- on-hand inventory per node
- pipeline or in-transit inventory per edge and time bucket
- time index within episode
- unmet demand / lost sales / backorders according to scenario semantics
- current-step demand and shipment realizations as needed
- masks for feasible actions or valid graph structure where needed

### Actions

The first control interface is a **centralized controller** with an MLP policy.
Action semantics must be explicit:

- whether actions are requested orders or realized shipments
- where clipping happens
- where nonnegativity is enforced
- how capacity constraints are applied
- how infeasible actions are handled

### Transition Order

Unless overridden by scenario config, the default step order is:

1. receive arrivals due this step
2. realize available inventory
3. sample or load exogenous demand
4. apply fulfillment / lost-sales / backorder logic
5. apply replenishment or shipment actions
6. enforce constraints and allocation rules
7. append new flows into pipelines
8. compute decomposed costs and scalar reward
9. update KPI accumulators
10. advance time and terminal flags

Do not leave event order implicit.

### Costs and Reward

Compute decomposed costs before scalar reward. Required cost components:

- holding cost
- stockout or lost-sales penalty
- fixed ordering cost
- variable ordering cost
- shipping cost
- optional backorder or expedite cost

Reward is normally negative total cost, but cost decomposition must always be preserved.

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

## Detailed Reference Docs

Use these supporting docs for details that should not live in always-loaded memory:

- `@docs/math_appendix.md`
- `@docs/config_schema.md`
- `@docs/data_contract.md`
- `@docs/simulator_tests.md`
- `@docs/training_rules.md`
- `@docs/agents.md`

Keep this root file dense, stable, and limited to governing rules.

