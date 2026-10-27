---
part_of:
  - "[[model-elements/policy|Policy]]"
related_to:
  - "[[policy-classes/policy-design|Policy Design]]"
  - "[[problem-classes/stochastic-programming|Stochastic Programming]]"
  - "[[problem-classes/robust-optimization|Robust Optimization]]"
---

# Cost Function Approximation

## Summary

A cost function approximation is a policy built from an optimization model whose objective or constraints are modified with tunable parameters.

## Key Ideas

- It often starts with a deterministic optimization approximation.
- Tunable buffers, penalties, bonuses, or constraint changes help the policy handle uncertainty.
- It is common in practical high-dimensional applications.

## Examples

An airline schedule can be produced by a deterministic integer program with tuned buffers for weather and congestion uncertainty.

## What It Is

A cost function approximation (CFA) is a policy that solves an optimization model whose objective or constraints have been modified with tunable approximations. In Powell's taxonomy, CFAs are a major policy class used widely in practice, often without being named.

## How To Implement

Start with a deterministic or myopic optimization model, then add tunable penalties, bonuses, shadow prices, buffers, risk terms, or constraint relaxations. Tune those parameters by simulation or learning so the one-period optimization behaves well over time.

## Pros

- Uses familiar optimization solvers and business constraints.
- Can be interpretable through penalties and shadow prices.
- Often strong for vector decisions such as allocation across many SKUs or locations.

## Cons

- Tuning the correction terms can be hard.
- A poorly chosen approximation may encode the wrong future consequences.
- Solver speed and feasibility repairs can limit experimentation.

## Supply Chain Policy Discovery Use

Build CFAs by adding shortage penalties, terminal inventory values, safety-stock buffers, service-level multipliers, or future-demand prices to a replenishment or allocation optimizer. Tune the parameters with stochastic search.

## Further Reading

- Powell 2022: Chapters 11 and 13 on cost function approximations.
- Wikipedia: [Mathematical optimization](https://en.wikipedia.org/wiki/Mathematical_optimization).

## Common Misconceptions

- A cost function approximation is not merely a heuristic penalty.
- It can be a serious policy class even when it is underrepresented in some research literatures.

## Related Concepts

- [Policy](../model-elements/policy.md)
- [Policy Design](policy-design.md)
- [Stochastic Programming](../problem-classes/stochastic-programming.md)
- [Robust Optimization](../problem-classes/robust-optimization.md)
