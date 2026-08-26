---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[problem-classes/reinforcement-learning|Reinforcement Learning]]"
  - "[[algorithms/approximate-dynamic-programming|Approximate Dynamic Programming]]"
  - "[[policy-classes/value-function-approximation|Value Function Approximation]]"
---

# Markov Decision Process

## Summary

A Markov decision process is a sequential decision model where transition behavior depends on the current state and decision.

## Key Ideas

- It is a canonical framework for state-dependent decision problems.
- Classical solution methods often rely on dynamic programming and Bellman equations.
- The framework can become computationally difficult when states or actions are large.

## Examples

A stochastic shortest path problem with random link costs can be modeled as a Markov decision process.

## What It Is

A Markov decision process (MDP) is a sequential decision model where the current state contains enough information for future dynamics and rewards. It is a common formalization for dynamic programming and reinforcement learning.

## How To Implement

Define state space, action space, transition law or simulator, reward/cost, horizon or discounting, and policy. Exact MDP methods enumerate states and transitions; approximate methods use simulation, function approximation, or sampled actions.

## Pros

- Provides a precise mathematical foundation for value-based methods.
- Clarifies the role of state sufficiency.
- Connects directly to RL, ADP, and dynamic programming algorithms.

## Cons

- Exact transition matrices are infeasible for realistic inventory systems.
- The Markov assumption fails if important history or beliefs are omitted.
- Standard MDP notation can obscure policy construction and timing details.

## Supply Chain Policy Discovery Use

Use MDP framing for small inventory problems, reduced-state baselines, and value-function experiments. For larger simulators, use the universal modeling framework and simulation rather than trying to enumerate the MDP.

## Further Reading

- Powell 2022: Sections 2.1.3, 2.2.3, and Chapters 14-17.
- Wikipedia: [Markov decision process](https://en.wikipedia.org/wiki/Markov_decision_process).
- Gymnasium docs: [Env API](https://gymnasium.farama.org/api/env/) for observation/action spaces plus reset/step semantics in RL-style simulators.
- TorchRL docs: [environments API](https://docs.pytorch.org/rl/stable/reference/envs.html) for implementing MDP-like simulator interfaces, specs, transforms, and step semantics.

## Common Misconceptions

- Not every sequential decision problem should be forced into a small tabular MDP.
- MDP notation is one modeling style, not the only universal language.

## Related Concepts

- [Reinforcement Learning](reinforcement-learning.md)
- [Approximate Dynamic Programming](../algorithms/approximate-dynamic-programming.md)
- [Value Function Approximation](../policy-classes/value-function-approximation.md)
