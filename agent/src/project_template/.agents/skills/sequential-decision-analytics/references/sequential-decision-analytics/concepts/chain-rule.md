---
prerequisite_for:
  - "[[algorithms/backpropagation|Backpropagation]]"
related_to:
  - "[[algorithms/gradient-descent|Gradient Descent]]"
---

# Chain Rule

## Summary

The chain rule describes how to differentiate a composition of functions.

## Key Ideas

- It breaks a nested derivative into a product of simpler derivatives.
- It is the mathematical basis for passing gradients through layered computations.
- It is useful whenever one quantity changes through intermediate quantities.

## Examples

If `z = f(g(x))`, then the derivative of `z` with respect to `x` depends on both `f` changing with `g(x)` and `g` changing with `x`.

## What It Is

The chain rule explains how derivatives compose through nested functions. In policy discovery it underlies backpropagation and any differentiable pipeline where parameters affect forecasts, decisions, state transitions, and losses.

## How To Implement

Use automatic differentiation when possible. When implementing custom differentiable components, define forward computations and ensure gradients pass through every operation that should influence parameters. For non-differentiable simulator steps, use surrogate losses, policy-gradient estimators, or derivative-free optimization instead.

## Pros

- Enables efficient gradient computation through large neural models.
- Makes end-to-end differentiable approximations practical.
- Helps reason about where policy parameters actually influence performance.

## Cons

- Exact gradients are unavailable through many discrete inventory decisions.
- Differentiable surrogates may optimize a softened problem rather than the real simulator.
- Long horizons can create vanishing, exploding, or high-variance gradients.

## Supply Chain Policy Discovery Use

Use chain-rule reasoning when deciding whether a candidate policy can be trained with backpropagation. If order rounding, stockout clipping, or event queues block gradients, document the approximation or use a search method that does not require gradients.

## Further Reading

- Powell 2022: Sections on neural networks, gradients, and policy search.
- Wikipedia: [Chain rule](https://en.wikipedia.org/wiki/Chain_rule), [Backpropagation](https://en.wikipedia.org/wiki/Backpropagation).
- PyTorch docs: [torch.autograd](https://docs.pytorch.org/docs/stable/autograd.html) for chain-rule-based automatic differentiation in tensor programs.

## Common Misconceptions

- The chain rule is not specific to machine learning.
- It applies to scalar and vector-valued functions, though notation changes.

## Related Concepts

- [Backpropagation](../algorithms/backpropagation.md)
- [Gradient Descent](../algorithms/gradient-descent.md)
