---
part_of:
  - "[[frameworks/universal-modeling-framework|Universal Modeling Framework]]"
related_to:
  - "[[model-elements/policy|Policy]]"
  - "[[policy-classes/policy-design|Policy Design]]"
---

# Objective Function

## Summary

The objective function states what the decision process is trying to maximize or minimize.

## Key Ideas

- It usually aggregates contributions, rewards, or costs over time.
- It may include expectations over uncertainty.
- In the policy view, the objective searches for the best policy rather than a single isolated decision.

## Examples

An objective might maximize expected cumulative profit across an inventory planning horizon.

## What It Is

The objective function defines what policy performance means. It combines contributions, rewards, costs, penalties, risk, and horizon treatment into the criterion used to compare policies.

## How To Implement

Specify per-period contribution or cost, terminal terms, discounting if any, expectation or risk operator, and whether the goal is training, validation, or final evaluation. Keep simulator metrics separate from training losses when they differ.

## Pros

- Aligns experiments around the same measure of success.
- Makes tradeoffs between cost, service, waste, and risk explicit.
- Enables fair comparison across policy classes.

## Cons

- Misweighted penalties can produce policies that look good but fail operationally.
- Expected cost can hide poor tail performance.
- Multiobjective goals may require scenario-specific reporting, not one scalar.

## Supply Chain Policy Discovery Use

Define objective terms for holding cost, ordering cost, stockout or backlog cost, service-level penalties, spoilage, capacity violations, and terminal inventory. Report secondary metrics even when optimizing a single scalar.

## Further Reading

- Powell 2022: Chapters 2 and 9 on objective functions and uncertainty operators.
- Wikipedia: [Objective function](https://en.wikipedia.org/wiki/Objective_function).

## Common Misconceptions

- The objective is not always a one-period reward.
- Optimizing the objective is not the same as fitting a prediction model.

## Related Concepts

- [Policy](policy.md)
- [Policy Design](../policy-classes/policy-design.md)
- [Sequential Decision Problem](sequential-decision-problem.md)
