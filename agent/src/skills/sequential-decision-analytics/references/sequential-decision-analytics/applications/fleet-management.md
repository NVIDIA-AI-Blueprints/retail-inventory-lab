---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[policy-classes/cost-function-approximation|Cost Function Approximation]]"
  - "[[policy-classes/direct-lookahead-policy|Direct Lookahead Policy]]"
  - "[[problem-classes/stochastic-search|Stochastic Search]]"
---

# Fleet Management

## Summary

Fleet management involves assigning, routing, or repositioning vehicles over time under uncertain demand and travel conditions.

## Key Ideas

- Decisions are often vector-valued and constrained.
- Optimization-based policies are often natural.
- Uncertainty can enter through customer requests, travel times, and resource availability.

## Examples

A trucking or ride-hailing system may need to decide where vehicles should move before future demand is known.

## What It Is

Fleet management is a sequential resource allocation problem involving vehicles, drivers, loads, locations, time, and uncertain requests. It is useful in this knowledgebase because it stresses vector decisions, network state, and rolling operational constraints.

## How To Implement

Represent the fleet as resources with attributes, locations, availability times, and commitments. Decisions assign resources to tasks, reposition them, or hold capacity. Transitions update resource states after travel, service, cancellations, and new demand arrivals.

## Pros

- Forces policies to handle high-dimensional state and coupled decisions.
- Demonstrates why optimization-based policies and approximations matter.
- Provides analogies for multi-echelon inventory allocation and transshipment.

## Cons

- The spatial assignment structure can distract from replenishment-specific issues.
- Exact optimization models can become large very quickly.
- Data and simulator assumptions strongly affect policy rankings.

## Supply Chain Policy Discovery Use

Borrow fleet ideas for multi-location inventory: assign scarce supply to demand nodes, rebalance inventory between locations, and tune lookahead penalties for future shortage risk.

## Further Reading

- Powell 2022: Chapters 2, 8, and 20 include fleet and multiagent resource examples.
- Wikipedia: [Fleet management](https://en.wikipedia.org/wiki/Fleet_management).

## Common Misconceptions

- Fleet management is not just shortest path routing.
- High-dimensional decisions are usually not a good fit for a simple direct policy function.

## Related Concepts

- [Cost Function Approximation](../policy-classes/cost-function-approximation.md)
- [Direct Lookahead Policy](../policy-classes/direct-lookahead-policy.md)
- [Stochastic Search](../problem-classes/stochastic-search.md)
