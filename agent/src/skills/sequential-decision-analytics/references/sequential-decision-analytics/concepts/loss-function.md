---
part_of:
  - "[[concepts/neural-network|Neural Network]]"
related_to:
  - "[[algorithms/gradient-descent|Gradient Descent]]"
---

# Loss Function

## Summary

A loss function measures how far a model's prediction is from the desired output.

## Key Ideas

- It turns prediction quality into a number that can be minimized.
- Different tasks use different losses.
- Optimization methods use the loss to guide parameter updates.

## Examples

Mean squared error is a common loss for regression problems.

## What It Is

A loss function turns prediction, value estimation, or policy-training error into a scalar objective for learning. In decision analytics, the loss used for training may differ from the simulator objective used for final policy evaluation.

## How To Implement

Choose a loss that matches the learned object: forecast error for demand models, Bellman error for value functions, negative reward or policy-gradient surrogate for policies, and constraint penalties for feasibility. Track both training loss and decision performance because low predictive loss does not guarantee good replenishment decisions.

## Pros

- Provides a clear target for optimization and model selection.
- Can encode asymmetry, risk, service penalties, and regularization.
- Makes training repeatable and comparable across models.

## Cons

- A convenient loss can misalign with business cost.
- Smooth losses may hide rare stockouts or capacity violations.
- Multiobjective supply-chain goals may require careful weighting.

## Supply Chain Policy Discovery Use

Define losses as hypotheses. For example, compare MSE demand forecasts against quantile losses, service-level penalties, and direct inventory-cost surrogates to see which one improves simulated policy performance.

## Further Reading

- Powell 2022: Chapters 3-5 on learning objectives and stochastic optimization.
- Wikipedia: [Loss function](https://en.wikipedia.org/wiki/Loss_function).
- PyTorch docs: [torch.nn](https://docs.pytorch.org/docs/stable/nn.html#loss-functions) for common differentiable training objectives and loss modules.
- TorchRL docs: [objectives API](https://docs.pytorch.org/rl/stable/reference/objectives.html) for RL loss modules such as policy-gradient, actor-critic, and value-based objectives.

## Common Misconceptions

- A loss function is not the same thing as an evaluation metric.
- A low training loss does not always mean the model generalizes well.

## Related Concepts

- [Gradient Descent](../algorithms/gradient-descent.md)
- [Neural Network](neural-network.md)
