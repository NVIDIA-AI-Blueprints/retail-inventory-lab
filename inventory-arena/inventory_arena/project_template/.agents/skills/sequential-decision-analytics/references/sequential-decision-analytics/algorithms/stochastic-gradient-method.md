---
part_of:
  - "[[problem-classes/derivative-based-stochastic-search|Derivative-Based Stochastic Search]]"
depends_on:
  - "[[algorithms/stepsize-policy|Stepsize Policy]]"
related_to:
  - "[[algorithms/gradient-descent|Gradient Descent]]"
---

# Stochastic Gradient Method

## Summary

A stochastic gradient method updates parameters using noisy gradient estimates rather than exact gradients.

## Key Ideas

- It is an iterative learning and optimization method.
- Stepsizes determine how much weight each new gradient estimate receives.
- It can be viewed as a sequential decision process because each update is a decision based on current information.

## Examples

Updating neural network weights from mini-batch gradients is a stochastic gradient method.

## What It Is

A stochastic gradient method updates parameters using noisy gradient estimates from samples rather than exact full-information gradients. It is a core bridge between simulation, machine learning, and policy tuning.

## How To Implement

Sample trajectories, demand scenarios, or mini-batches; compute a gradient estimate for the loss or objective; update parameters with a stepsize policy; and evaluate on held-out simulation seeds. Use variance reduction, baselines, batching, or common random numbers when gradient noise dominates.

## Pros

- Scales to large datasets and large neural models.
- Naturally fits simulation batches and online data arrival.
- Can optimize policy parameters, forecast models, and value approximators in one framework.

## Cons

- Noisy gradients can make progress hard to diagnose.
- Biased objective estimates can tune a policy toward simulator artifacts.
- Constraints and integer order decisions often require projections, relaxations, or surrogate gradients.

## Supply Chain Policy Discovery Use

Use stochastic gradients when the candidate policy is differentiable or when a differentiable surrogate approximates inventory performance. Compare against derivative-free tuning for threshold, base-stock, and mixed discrete policies.

## Further Reading

- Powell 2022: Chapter 5 on derivative-based stochastic search and stochastic gradients.
- Wikipedia: [Stochastic gradient descent](https://en.wikipedia.org/wiki/Stochastic_gradient_descent).
- PyTorch docs: [torch.optim](https://docs.pytorch.org/docs/stable/optim.html) for SGD, Adam-style optimizers, and optimizer state handling.

## Common Misconceptions

- Stochastic gradients are not automatically unbiased or low variance.
- Convergence depends on assumptions and stepsize behavior.

## Related Concepts

- [Derivative-Based Stochastic Search](../problem-classes/derivative-based-stochastic-search.md)
- [Stepsize Policy](stepsize-policy.md)
- [Gradient Descent](gradient-descent.md)
