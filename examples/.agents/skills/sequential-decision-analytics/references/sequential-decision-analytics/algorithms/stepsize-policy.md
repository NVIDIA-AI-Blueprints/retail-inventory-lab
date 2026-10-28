---
part_of:
  - "[[algorithms/stochastic-gradient-method|Stochastic Gradient Method]]"
related_to:
  - "[[problem-classes/derivative-based-stochastic-search|Derivative-Based Stochastic Search]]"
  - "[[concepts/online-learning|Online Learning]]"
---

# Stepsize Policy

## Summary

A stepsize policy determines how strongly a learning or stochastic approximation update responds to new information.

## Key Ideas

- Deterministic stepsizes follow a preset sequence.
- Adaptive stepsizes respond to observed behavior during learning.
- Stepsizes create a tradeoff between responsiveness and stability.

## Examples

Constant learning rates, harmonic stepsizes, AdaGrad, RMSProp, and ADAM are stepsize policies.

## What It Is

A stepsize policy controls how aggressively an iterative learning or optimization method updates its estimates. In stochastic approximation, the stepsize is often as important as the update formula because it sets the balance between adaptation and noise suppression.

## How To Implement

Choose a deterministic schedule, an adaptive optimizer, or a domain-specific rule. Track update variance, objective progress, and validation performance. For nonstationary demand, consider slower decay, constant stepsizes, recency weighting, or reset mechanisms.

## Pros

- Often improves an existing algorithm without changing the policy class.
- Provides a direct lever for stability, responsiveness, and convergence speed.
- Adaptive choices such as Adam, RMSProp, or problem-specific rules can reduce manual tuning.

## Cons

- Too-large stepsizes create oscillation or policy collapse.
- Too-small stepsizes freeze early mistakes into the learned policy.
- Schedules that converge in theory may adapt too slowly for drifting supply-chain data.

## Supply Chain Policy Discovery Use

Treat stepsize policy as a first-class hyperparameter for demand learning, value approximation, policy search, and simulation optimization. Report it with every experiment because policy quality can change dramatically with the update schedule.

## Further Reading

- Powell 2022: Chapter 6 on deterministic, adaptive, and optimal stepsize policies.
- Wikipedia: [Learning rate](https://en.wikipedia.org/wiki/Learning_rate), [Stochastic gradient descent](https://en.wikipedia.org/wiki/Stochastic_gradient_descent).
- PyTorch docs: [torch.optim](https://docs.pytorch.org/docs/stable/optim.html) for optimizer parameter groups, schedulers, and learning-rate behavior.

## Common Misconceptions

- Smaller is not always better.
- A stepsize policy is not a substitute for a good model or policy class.

## Related Concepts

- [Stochastic Gradient Method](stochastic-gradient-method.md)
- [Derivative-Based Stochastic Search](../problem-classes/derivative-based-stochastic-search.md)
- [Online Learning](../concepts/online-learning.md)
