---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[problem-classes/derivative-based-stochastic-search|Derivative-Based Stochastic Search]]"
  - "[[problem-classes/derivative-free-stochastic-search|Derivative-Free Stochastic Search]]"
  - "[[concepts/sampled-model|Sampled Model]]"
---

# Stochastic Search

## Summary

Stochastic search studies how to optimize when observations, gradients, simulations, or sampled models involve uncertainty.

## Key Ideas

- It includes derivative-based and derivative-free methods.
- It can be used to optimize policies or parameters.
- It often blends learning from samples with optimization.

## Examples

Tuning the parameters of a policy using noisy simulation output is a stochastic search problem.

## What It Is

Stochastic search is optimization when objective observations, gradients, or constraints are noisy because they come from samples, simulation, or uncertain systems. It includes derivative-based and derivative-free methods.

## How To Implement

Define the tunable decision or parameter vector, the noisy evaluation process, the update or search rule, and a validation protocol. Use repeated simulations, common random numbers, confidence intervals, and held-out seeds to manage noise.

## Pros

- Directly matches simulator-based policy tuning.
- Works across many policy classes.
- Provides practical tools before expensive RL is justified.

## Cons

- Noise can hide real progress and create false winners.
- Search cost grows with parameter dimension.
- Results depend heavily on evaluation design.

## Supply Chain Policy Discovery Use

Use stochastic search to tune base-stock levels, reorder points, safety factors, CFA penalties, MPC terminal values, and neural hyperparameters. It should be a default tool in the discovery loop.

## Further Reading

- Powell 2022: Chapters 4-7 on stochastic search.
- Wikipedia: [Stochastic optimization](https://en.wikipedia.org/wiki/Stochastic_optimization).
- SciPy docs: [scipy.optimize](https://docs.scipy.org/doc/scipy/reference/optimize.html) for optimization routines that can serve as local or global search baselines.

## Common Misconceptions

- Stochastic search is not only reinforcement learning.
- It is not limited to continuous variables.

## Related Concepts

- [Derivative-Based Stochastic Search](derivative-based-stochastic-search.md)
- [Derivative-Free Stochastic Search](derivative-free-stochastic-search.md)
- [Sampled Model](../concepts/sampled-model.md)
