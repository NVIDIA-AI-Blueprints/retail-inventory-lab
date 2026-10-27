---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[policy-classes/value-function-approximation|Value Function Approximation]]"
  - "[[algorithms/temporal-difference-learning|Temporal Difference Learning]]"
  - "[[algorithms/q-learning|Q-Learning]]"
---

# Approximate Dynamic Programming

## Summary

Approximate dynamic programming uses approximations to make dynamic programming ideas practical for larger or more complex sequential decision problems.

## Key Ideas

- It often approximates value functions.
- It can work backward from terminal states or forward using sampled experience.
- It is closely connected to reinforcement learning.

## Examples

A high-dimensional resource allocation problem may use approximate value functions instead of exact dynamic programming tables.

## What It Is

Approximate dynamic programming (ADP) is the use of dynamic programming ideas when exact state enumeration, exact expectations, or exact value functions are too large to compute. In Powell's framing, it is mainly a family of value-function approximation methods, but it also overlaps with reinforcement learning and simulation-based optimization.

## How To Implement

Choose a state representation, define a post-decision or pre-decision value target, simulate trajectories, and fit an approximation to downstream value. Implementations commonly use lookup tables, linear models, monotone/piecewise-linear approximations, or neural networks, then use the learned value estimate inside a one-step lookahead decision rule.

## Pros

- Gives a principled way to price future inventory, backlog, capacity, or cash consequences.
- Can exploit simulator rollouts without needing closed-form transition probabilities.
- Often works well when the value structure is smooth, monotone, convex, or otherwise compressible.

## Cons

- Value targets can be noisy, biased, and hard to stabilize.
- Poor state features produce attractive-looking but wrong value estimates.
- High-dimensional continuous inventory networks can make training and policy extraction expensive.

## Supply Chain Policy Discovery Use

Use ADP when a replenishment decision has important downstream effects that a myopic policy misses. Candidate policies include base-stock rules with learned value corrections, post-decision inventory value tables, and neural critics used to rank order quantities in simulation.

## Further Reading

- Powell 2022: Chapters 14-18, especially backward ADP, forward ADP, Q-learning, and resource allocation value approximations.
- Wikipedia: [Dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming), [Bellman equation](https://en.wikipedia.org/wiki/Bellman_equation).

## Common Misconceptions

- Approximate dynamic programming is not a single algorithm.
- Approximation is not only a computational shortcut; it changes the policy design problem.

## Related Concepts

- [Value Function Approximation](../policy-classes/value-function-approximation.md)
- [Temporal Difference Learning](temporal-difference-learning.md)
- [Q-Learning](q-learning.md)
