---
part_of:
  - "[[algorithms/approximate-dynamic-programming|Approximate Dynamic Programming]]"
related_to:
  - "[[policy-classes/value-function-approximation|Value Function Approximation]]"
  - "[[problem-classes/reinforcement-learning|Reinforcement Learning]]"
---

# Temporal Difference Learning

## Summary

Temporal difference learning updates value estimates using sampled transitions and bootstrapped estimates of future value.

## Key Ideas

- It learns from the difference between a current estimate and a one-step-ahead target.
- It is a forward approximate dynamic programming method.
- It is used for policy evaluation and related learning tasks.

## Examples

TD(0) updates a state's value estimate after observing a reward and the next state.

## What It Is

Temporal difference learning estimates value by bootstrapping from later value estimates instead of waiting for complete trajectory returns. It sits between Monte Carlo policy evaluation and dynamic programming, using sampled experience to improve a value model.

## How To Implement

Simulate or observe a transition, compute a TD target from immediate contribution plus estimated next-state value, and update the current-state value estimate. Use tables, linear models, or neural critics; choose discounting and eligibility traces according to horizon and reward timing.

## Pros

- Learns from incomplete trajectories and online experience.
- Can be more sample-efficient than pure Monte Carlo returns.
- Provides critics for actor-critic replenishment policies.

## Cons

- Bootstrapping can propagate approximation errors.
- Off-policy TD with function approximation can be unstable.
- Value estimates may optimize the wrong behavior if rewards omit service-level or constraint penalties.

## Supply Chain Policy Discovery Use

Use TD learning to evaluate a fixed replenishment policy, train a value baseline for policy gradients, or build a critic that estimates downstream inventory value after an order is placed.

## Further Reading

- Powell 2022: Chapter 16 on forward ADP and temporal difference updates.
- Wikipedia: [Temporal difference learning](https://en.wikipedia.org/wiki/Temporal_difference_learning).
- TorchRL docs: [DQN trainer tutorial](https://docs.pytorch.org/rl/stable/tutorials/coding_dqn.html) for TD-style value targets in an off-policy training loop.

## Common Misconceptions

- Temporal difference learning is not only for games.
- It is not the same as Monte Carlo policy evaluation.

## Related Concepts

- [Value Function Approximation](../policy-classes/value-function-approximation.md)
- [Approximate Dynamic Programming](approximate-dynamic-programming.md)
- [Reinforcement Learning](../problem-classes/reinforcement-learning.md)
