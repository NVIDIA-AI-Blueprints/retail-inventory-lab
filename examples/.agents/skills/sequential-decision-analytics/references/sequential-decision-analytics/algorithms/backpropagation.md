---
part_of:
  - "[[concepts/neural-network|Neural Network]]"
depends_on:
  - "[[concepts/chain-rule|Chain Rule]]"
related_to:
  - "[[algorithms/gradient-descent|Gradient Descent]]"
---

# Backpropagation

## Summary

Backpropagation is an algorithm for computing how a neural network's loss changes with respect to its parameters.

## Key Ideas

- It applies the chain rule from the output layer back through earlier layers.
- It produces gradients that an optimizer can use to update weights.
- It separates gradient calculation from the actual update step.

## Examples

A neural network predicts a value, computes a loss, and then uses backpropagation to find how each weight contributed to that loss.

## What It Is

Backpropagation is the efficient application of the chain rule to compute gradients through layered computational graphs. In policy discovery it is not a policy by itself; it is an enabling algorithm for training neural forecasts, neural policies, neural value functions, and differentiable surrogate objectives.

## How To Implement

Represent the model in an automatic differentiation framework, define a scalar loss or objective estimate, run a forward pass through the network or differentiable simulator components, and call the framework's backward pass to accumulate parameter gradients. Use optimizers such as SGD or Adam to update parameters.

## Pros

- Makes high-dimensional parametric policies and value approximations trainable.
- Supports end-to-end learning from simulation batches or logged trajectories.
- Works with many architectures, including MLPs, graph neural networks, and recurrent models.

## Cons

- Requires differentiable components or surrogate losses; discrete simulator events break direct gradients.
- Gradients can be unstable, biased, or uninformative when rewards are delayed.
- Neural training can hide modeling mistakes behind apparently decreasing loss curves.

## Supply Chain Policy Discovery Use

Use backpropagation for neural demand models, differentiable policy approximators, actor-critic components, or learned cost/value surrogates. Keep non-differentiable inventory simulation evaluation separate from the training loss unless the experiment intentionally builds a differentiable surrogate.

## Further Reading

- Powell 2022: Sections on neural networks, stochastic gradients, and policy/value approximation.
- Wikipedia: [Backpropagation](https://en.wikipedia.org/wiki/Backpropagation), [Artificial neural network](https://en.wikipedia.org/wiki/Artificial_neural_network).
- PyTorch docs: [torch.autograd](https://docs.pytorch.org/docs/stable/autograd.html) for automatic differentiation used by backpropagation.

## Common Misconceptions

- Backpropagation is not the optimizer itself.
- Backpropagation does not require a specific loss function, but it does require differentiable operations.

## Related Concepts

- [Chain Rule](../concepts/chain-rule.md)
- [Gradient Descent](gradient-descent.md)
- [Neural Network](../concepts/neural-network.md)
