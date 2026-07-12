---
part_of:
  - "[[model-elements/policy|Policy]]"
related_to:
  - "[[algorithms/approximate-dynamic-programming|Approximate Dynamic Programming]]"
  - "[[algorithms/temporal-difference-learning|Temporal Difference Learning]]"
  - "[[algorithms/q-learning|Q-Learning]]"
---

# Value Function Approximation

## Summary

A value function approximation estimates the downstream value of being in a state, then uses that estimate to guide current decisions.

## Key Ideas

- It is useful when future consequences can be represented by a learnable value function.
- It can work with lookup tables, linear models, monotone approximations, or other function approximators.
- It is central to approximate dynamic programming and many reinforcement learning methods.

## Examples

In routing, a value function can estimate the value of being at each node before choosing the next link.

## What It Is

A value function approximation estimates downstream value as a function of state or state-action. A policy can then choose the decision that maximizes immediate contribution plus estimated future value.

## How To Implement

Choose pre-decision or post-decision state, define value targets, collect simulated trajectories, fit a table or approximator, and embed the estimate in a one-step decision rule. Use ADP, TD learning, Q-learning, fitted value iteration, or actor-critic methods depending on state/action structure.

## Pros

- Directly addresses delayed consequences of inventory decisions.
- Can produce strong policies when future value has learnable structure.
- Connects classic dynamic programming, ADP, and RL.

## Cons

- Value approximation is difficult in high-dimensional continuous systems.
- Learning targets are noisy and may be biased.
- Decision-time optimization can still be hard for vector actions.

## Supply Chain Policy Discovery Use

Use VFAs to estimate the future cost of inventory position, backlog, pipeline stock, and capacity. Try post-decision value functions for replenishment because they can simplify the uncertainty timing.

## Further Reading

- Powell 2022: Chapters 14-18 on dynamic programming and ADP.
- Wikipedia: [Dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming), [Temporal difference learning](https://en.wikipedia.org/wiki/Temporal_difference_learning).
- TorchRL docs: [DQN trainer tutorial](https://docs.pytorch.org/rl/stable/tutorials/coding_dqn.html) and [objectives API](https://docs.pytorch.org/rl/stable/reference/objectives.html) for value-based losses and value-estimation training loops.

## Common Misconceptions

- Value functions are powerful but not appropriate for every sequential decision problem.
- High dimensionality alone does not rule them out; value structure matters.

## Related Concepts

- [Approximate Dynamic Programming](../algorithms/approximate-dynamic-programming.md)
- [Temporal Difference Learning](../algorithms/temporal-difference-learning.md)
- [Q-Learning](../algorithms/q-learning.md)
