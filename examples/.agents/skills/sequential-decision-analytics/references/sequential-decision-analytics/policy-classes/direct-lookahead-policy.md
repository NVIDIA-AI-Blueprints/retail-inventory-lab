---
part_of:
  - "[[model-elements/policy|Policy]]"
related_to:
  - "[[policy-classes/model-predictive-control|Model Predictive Control]]"
  - "[[problem-classes/stochastic-programming|Stochastic Programming]]"
  - "[[problem-classes/robust-optimization|Robust Optimization]]"
---

# Direct Lookahead Policy

## Summary

A direct lookahead policy chooses the current decision by solving an approximate future planning problem.

## Key Ideas

- It can use deterministic or stochastic lookahead models.
- It is natural when downstream decisions strongly affect what should be done now.
- It often solves an optimization problem at each decision point.

## Examples

A navigation system that plans a route to decide the next turn is using a lookahead idea.

## What It Is

A direct lookahead policy makes the current decision by solving an approximate model of the future, then implements only the first decision and repeats after new information arrives. Model predictive control, stochastic programming, robust optimization, and tree search can all act as direct lookahead policies.

## How To Implement

Choose a planning horizon, scenario or forecast model, approximate dynamics, objective, terminal value, and solver. At each decision epoch, solve the lookahead model from the current state, take the first action, observe new information, update state, and replan.

## Pros

- Handles constraints and vector decisions naturally.
- Can use forecasts and scenarios directly.
- Often strong when near-term dynamics dominate performance.

## Cons

- Computational cost can be high inside every simulator step.
- Short horizons need terminal values or buffers to avoid myopia.
- Approximate future models can create brittle decisions.

## Supply Chain Policy Discovery Use

Use direct lookahead for rolling replenishment plans, allocation with capacity, transshipment, and stochastic scenario planning. Test deterministic, sampled stochastic, robust, and hybrid terminal-value variants.

## Further Reading

- Powell 2022: Chapters 11 and 19 on direct lookahead approximations.
- Wikipedia: [Model predictive control](https://en.wikipedia.org/wiki/Model_predictive_control), [Stochastic programming](https://en.wikipedia.org/wiki/Stochastic_programming).

## Common Misconceptions

- Lookahead is not automatically exact.
- Deterministic lookahead can work well even when the real system is uncertain, but it is still an approximation.

## Related Concepts

- [Model Predictive Control](model-predictive-control.md)
- [Stochastic Programming](../problem-classes/stochastic-programming.md)
- [Robust Optimization](../problem-classes/robust-optimization.md)
- [Policy](../model-elements/policy.md)
