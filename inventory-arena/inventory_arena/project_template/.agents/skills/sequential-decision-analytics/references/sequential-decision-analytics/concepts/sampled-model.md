---
related_to:
  - "[[problem-classes/stochastic-search|Stochastic Search]]"
  - "[[concepts/uncertainty-modeling|Uncertainty Modeling]]"
  - "[[concepts/monte-carlo-simulation|Monte Carlo Simulation]]"
---

# Sampled Model

## Summary

A sampled model replaces an uncertain problem with a deterministic problem built from sampled scenarios or observations.

## Key Ideas

- It can approximate expectations or chance constraints.
- It is different from iterative sampling, where new samples drive repeated updates.
- It may converge as sample size grows under appropriate assumptions.

## Examples

A stochastic linear program can be approximated by solving a deterministic model over sampled scenarios.

## What It Is

A sampled model replaces an expectation or uncertain future with a finite sample of scenarios. It turns an analytically intractable stochastic problem into a deterministic optimization or estimation problem conditioned on sampled outcomes.

## How To Implement

Generate scenarios for uncertain demand, lead times, prices, or disruptions; embed them in an optimization model or simulation estimator; solve the sampled problem; and test the resulting policy on fresh samples. Control sample size and random seeds explicitly.

## Pros

- Makes stochastic optimization operational with ordinary solvers or simulation loops.
- Supports scenario analysis and stress testing.
- Can approximate expectations without deriving closed-form distributions.

## Cons

- Policies can overfit sampled scenarios.
- Large scenario sets can make optimization models too slow.
- Missing rare events produces fragile policies.

## Supply Chain Policy Discovery Use

Use sampled models for lookahead policies, stochastic programming baselines, robust evaluation sets, and simulation-based parameter tuning. Always evaluate on out-of-sample demand paths.

## Further Reading

- Powell 2022: Chapters 4 and 10 on sampled models and sampling versus sampled-model optimization.
- Wikipedia: [Stochastic programming](https://en.wikipedia.org/wiki/Stochastic_programming), [Monte Carlo method](https://en.wikipedia.org/wiki/Monte_Carlo_method).

## Common Misconceptions

- A sampled model is not the same as a sample path simulation.
- Solving the sampled model exactly does not guarantee the original uncertain problem is solved exactly.

## Related Concepts

- [Stochastic Search](../problem-classes/stochastic-search.md)
- [Uncertainty Modeling](uncertainty-modeling.md)
- [Monte Carlo Simulation](monte-carlo-simulation.md)
