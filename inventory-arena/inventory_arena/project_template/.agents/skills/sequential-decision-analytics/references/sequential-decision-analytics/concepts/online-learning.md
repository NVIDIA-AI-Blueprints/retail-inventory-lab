---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[model-elements/belief-state|Belief State]]"
  - "[[problem-classes/derivative-free-stochastic-search|Derivative-Free Stochastic Search]]"
  - "[[algorithms/stepsize-policy|Stepsize Policy]]"
---

# Online Learning

## Summary

Online learning updates estimates or beliefs as observations arrive sequentially.

## Key Ideas

- It contrasts with batch learning, where a fixed dataset is processed offline.
- It is common in adaptive decision problems.
- Recursive updates allow learning while decisions continue.

## Examples

Updating demand estimates after each day of sales is online learning.

## What It Is

Online learning updates estimates as data arrives over time. In sequential decisions, learning is interleaved with action: the policy acts, observes outcomes, updates beliefs or parameters, and acts again.

## How To Implement

Define the data item observed after each decision, the estimate or belief being updated, the update rule, and how the updated estimate affects future decisions. Use recursive estimators, Bayesian updates, stochastic gradients, or replay buffers depending on the model.

## Pros

- Adapts to changing demand, supplier performance, and seasonality.
- Avoids retraining from scratch after every observation.
- Supports policies that improve during simulation or deployment.

## Cons

- Exploration can harm short-term performance.
- Nonstationarity can be confused with noise without careful diagnostics.
- Online updates complicate reproducibility and evaluation.

## Supply Chain Policy Discovery Use

Use online learning for adaptive demand forecasts, supplier lead-time beliefs, dynamic safety stock, and policies that tune themselves across episodes. Evaluate both cold-start and after-learning performance.

## Further Reading

- Powell 2022: Chapter 3 on online learning and adaptive estimation.
- Wikipedia: [Online machine learning](https://en.wikipedia.org/wiki/Online_machine_learning).
- TorchRL docs: [collectors API](https://docs.pytorch.org/rl/stable/reference/collectors.html), [data API](https://docs.pytorch.org/rl/stable/reference/data.html), and [replay buffer tutorial](https://docs.pytorch.org/rl/stable/tutorials/rb_tutorial.html) for streaming experience and replay.

## Common Misconceptions

- Online learning does not necessarily mean internet-based learning.
- It does not require reinforcement learning, though reinforcement learning often uses online learning.

## Related Concepts

- [Belief State](../model-elements/belief-state.md)
- [Derivative-Free Stochastic Search](../problem-classes/derivative-free-stochastic-search.md)
- [Stepsize Policy](../algorithms/stepsize-policy.md)
