---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[model-elements/state-variable|State Variable]]"
  - "[[model-elements/decision-variable|Decision Variable]]"
  - "[[concepts/uncertainty-modeling|Uncertainty Modeling]]"
---

# Inventory Control

## Summary

Inventory control is an application where decisions about ordering or allocation are made over time under uncertain demand.

## Key Ideas

- Inventory level is a natural state variable.
- Order quantity is a natural decision variable.
- Demand is often exogenous information.

## Examples

A simple inventory model updates stock after an order is placed and demand is observed.

## What It Is

Inventory control is the supply-chain core case: decide how much to order, allocate, or hold over time while uncertain demand, lead times, costs, and service targets evolve. In Powell's framework it is a sequential decision problem with physical inventory state, demand information, transition equations, and a policy that maps state to replenishment decisions.

## How To Implement

Start with inventory position, on-hand stock, pipeline orders, forecasts, backlog, and time as state. Let order quantity, allocation, or transshipment be the decision. Demand, lead-time arrivals, price changes, and forecast updates are exogenous information. The transition updates on-hand stock, outstanding orders, backlog, and cost/reward accounting.

## Pros

- Directly matches the simulator's target domain.
- Supports many policy classes, from simple base-stock rules to learned lookahead hybrids.
- Gives concrete metrics: holding cost, stockout cost, service level, waste, order cost, and fill rate.

## Cons

- Small textbook versions hide real issues such as lead times, batches, capacity, substitution, and multi-SKU coupling.
- Forecast quality can dominate policy quality.
- Simulator objectives can reward brittle policies if evaluation seeds are too narrow.

## Supply Chain Policy Discovery Use

Use this page as the anchor for every candidate policy. Translate new ideas into inventory state features, decision constraints, transition effects, objective terms, and an evaluation plan against simple baselines such as order-up-to and reorder-point policies.

## Further Reading

- Powell 2022: Sections 1.3, 2.3.1, 2.3.2, 8.2, and exercises in Chapter 9 on inventory/newsvendor modeling.
- Wikipedia: [Inventory control](https://en.wikipedia.org/wiki/Inventory_control).

## Common Misconceptions

- Inventory problems are not always simple scalar problems.
- Forecasts, lags, context, and multiple products can make the state much richer.

## Related Concepts

- [State Variable](../model-elements/state-variable.md)
- [Decision Variable](../model-elements/decision-variable.md)
- [Uncertainty Modeling](../concepts/uncertainty-modeling.md)
