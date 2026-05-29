# Inventory MDP Policy Discovery Guidance

This guidance is for discovery systems that propose candidate-local inventory
control policies. It distills `docs/math_appendix.md` into prompt-sized context
and method guidance. The math appendix and simulator remain the source of truth
for dynamics, feasibility, costs, rewards, KPIs, graph semantics, demand, and
lead times.

## MDP Target

Discovery proposes ideas for policies that approximate the optimal inventory
control policy:

```text
pi*(S_t) -> a_t
```

The policy observes simulator-owned state or candidate-visible observations and
emits nonnegative shipment quantities over eligible edge-SKU pairs. It does not
own transition, stochastic-process, feasibility, cost, reward, or KPI semantics.

Required MDP anchors:

- State variables: on-hand inventory `I[n,k]`, pipeline inventory
  `P[e,k,tau]`, and time or episode position.
- Decision variables: shipment requests `a[e,k] >= 0` for eligible `(edge, SKU)`
  pairs in `F`.
- Exogenous information: retailer demand, supplier production assumptions, and
  stochastic lead times as configured simulator inputs.
- Transition function: simulator-owned arrival, action, projection, shipment,
  demand, cost, and time-advance order.
- Objective: minimize expected simulator total cost while respecting KPI,
  runtime, and memory guardrails.

## Good Proposal Shape

Each idea should be concrete enough to become candidate-local policy work:

- State feature use: which inventory, pipeline, demand, lead-time, graph, SKU,
  or time features the policy would read.
- Action mapping: how those features become `(B, |F|)` shipment quantities over
  eligible edge-SKU pairs.
- Objective/KPI hypothesis: why the idea should reduce total cost or improve a
  guardrail such as fill rate, service level, lost sales, inventory turns,
  working capital, VaR/CVaR, runtime, or memory.
- Evaluation plan: the smoke, TS1, ablation, and baseline comparisons needed to
  validate the mechanism.
- Mutation boundary: candidate policy or candidate config only.

## Useful Algorithmic Directions

Prefer ideas that adapt known MDP-control and inventory-control structure to the
repo's action contract:

- Base-stock or inventory-position residual policies that learn corrections to
  `(s, S)` behavior.
- Demand and lead-time uncertainty buffers expressed as differentiable policy
  features or candidate-local config.
- Edge-SKU priority scores that allocate scarce upstream inventory under
  proportional rationing and capacity constraints.
- Graph policies that pass messages over supply-chain nodes and edges, then
  decode edge-SKU shipment quantities.
- Decomposed value or advantage approximations by echelon, node role, SKU class,
  lead-time bucket, or edge family.
- Constrained action decoders that emit nonnegative requests and leave final
  feasibility projection to the simulator.
- Ablations that isolate whether gains come from feature choice, topology
  awareness, uncertainty handling, or action decoding.

## Forbidden Drift

Do not propose changes that make the candidate or discovery workflow the source
of simulator truth. Ideas must not change:

- transition order
- demand or lead-time processes
- feasibility projection, rationing, supplier behavior, graph semantics, or SKU
  eligibility
- cost, reward, KPI, baseline, seed, hidden promotion, or promotion-review logic

Multi-agent / "agent" wording is allowed when it describes the *training or
evaluation procedure* (e.g. "fine-tune with multi-agent PPO", "independent PPO
agents", "actor-critic agent"). The simulator MDP remains single-policy: every
step the candidate must still emit one joint nonnegative shipment tensor of
shape `(B, |F|)`. Deep Agents roles such as `hypothesis_agent` are workflow
labels only; they are not inventory entities.

The narrow lexical guardrail that remains is on inventory-control semantics
the simulator does not implement. The simulator is **lost-sales only**, so do
not propose candidate-owned `backorder` state, backorder accrual, or backorder
clearing logic. Inventory position must stay defined as on-hand plus pipeline
unless an explicit simulator-modeling phase changes that contract.
