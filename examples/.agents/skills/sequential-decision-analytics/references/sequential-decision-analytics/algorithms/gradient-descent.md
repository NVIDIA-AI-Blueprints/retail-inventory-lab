---
depends_on:
  - "[[concepts/loss-function|Loss Function]]"
related_to:
  - "[[algorithms/backpropagation|Backpropagation]]"
  - "[[algorithms/stochastic-gradient-method|Stochastic Gradient Method]]"
---

# Gradient Descent

## Summary

Gradient descent is an optimization method that updates parameters in the direction that reduces a loss function.

## Key Ideas

- It uses gradients to choose an update direction.
- The learning rate controls the size of each update.
- It can be applied to many differentiable optimization problems.

## Examples

After backpropagation computes gradients for a neural network, gradient descent can update the network's weights.

## What It Is

Gradient descent is an iterative optimization method that moves parameters in the direction that locally reduces a differentiable loss or cost. In sequential decision work, it tunes model parameters, policy parameters, value-function weights, and sometimes simulator-calibrated objective approximations.

## How To Implement

Define parameters, compute a differentiable objective or sampled loss, estimate the gradient, choose a stepsize or optimizer, update parameters, and repeat until validation performance or policy evaluation stops improving. Batch, mini-batch, and stochastic versions differ in how much data is used per gradient estimate.

## Pros

- Simple, broadly available, and supported by automatic differentiation libraries.
- Scales well to large neural policies and forecasting models.
- Works naturally with regularization, constraints through projections, and validation loops.

## Cons

- Needs a useful gradient; discontinuous inventory decisions and service-level penalties often do not provide one directly.
- Can converge to poor local optima or overfit sampled scenarios.
- Stepsize choices strongly affect stability and speed.

## Supply Chain Policy Discovery Use

Use gradient descent to tune differentiable policy parameters, demand models, neural critics, or smooth surrogate objectives. For discrete order quantities or simulator-only objectives, compare it against derivative-free search and simulation optimization.

## Further Reading

- Powell 2022: Chapters 5-6 on stochastic gradients and stepsize policies.
- Wikipedia: [Gradient descent](https://en.wikipedia.org/wiki/Gradient_descent).
- PyTorch docs: [torch.optim](https://docs.pytorch.org/docs/stable/optim.html) for gradient-based optimizers and learning-rate controls.
- SciPy docs: [scipy.optimize](https://docs.scipy.org/doc/scipy/reference/optimize.html) for deterministic local and global optimization routines useful for smooth surrogate tuning.

## Common Misconceptions

- Gradient descent is not the same thing as backpropagation.
- A larger learning rate does not always mean faster learning.

## Related Concepts

- [Loss Function](../concepts/loss-function.md)
- [Backpropagation](backpropagation.md)
- [Stochastic Gradient Method](stochastic-gradient-method.md)
