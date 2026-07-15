---
part_of:
  - "[[problem-classes/stochastic-search|Stochastic Search]]"
related_to:
  - "[[problem-classes/multiarmed-bandit-problem|Multiarmed Bandit Problem]]"
  - "[[concepts/knowledge-gradient|Knowledge Gradient]]"
  - "[[concepts/online-learning|Online Learning]]"
---

# Derivative-Free Stochastic Search

## Summary

Derivative-free stochastic search optimizes choices when performance must be learned from noisy observations and gradients are unavailable or unhelpful.

## Key Ideas

- It covers passive learning, active learning, bandit problems, and simulation optimization.
- It must balance learning about choices with exploiting the best-known choice.
- Belief models often represent uncertainty about each choice.

## Examples

Testing alternative manufacturing settings to find the best process is a derivative-free stochastic search problem.

## What It Is

Derivative-free stochastic search optimizes decisions or parameters when gradients are unavailable, unreliable, or unnecessary. It includes ranking-and-selection, bandits, simulation optimization, Bayesian optimization, perturbation methods, and other black-box strategies.

## How To Implement

Define the parameter or alternative set, sample candidate policies, evaluate them through noisy simulation, update beliefs or search distribution, and allocate more budget to promising regions. Use common random numbers and validation seeds for fair comparisons.

## Pros

- Works with arbitrary policy code and non-differentiable simulators.
- Natural for tuning thresholds, reorder points, safety factors, and solver penalties.
- Can be highly practical for small to medium parameter spaces.

## Cons

- Sample cost grows quickly with dimension.
- Noisy evaluations can misrank candidates.
- Search can overfit the scenario set used for tuning.

## Supply Chain Policy Discovery Use

Use derivative-free search as the default tuner for structured inventory policies and CFAs. It is often the fastest path to strong baselines before attempting complex RL.

## Further Reading

- Powell 2022: Chapter 7 on derivative-free stochastic search.
- Wikipedia: [Derivative-free optimization](https://en.wikipedia.org/wiki/Derivative-free_optimization), [Multi-armed bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit).
- SciPy docs: [scipy.optimize](https://docs.scipy.org/doc/scipy/reference/optimize.html) for derivative-free and global optimization routines such as Nelder-Mead, Powell, differential evolution, and SHGO.

## Common Misconceptions

- Derivative-free does not mean model-free.
- It is not limited to simple finite choice sets.

## Related Concepts

- [Multiarmed Bandit Problem](multiarmed-bandit-problem.md)
- [Knowledge Gradient](../concepts/knowledge-gradient.md)
- [Online Learning](../concepts/online-learning.md)
