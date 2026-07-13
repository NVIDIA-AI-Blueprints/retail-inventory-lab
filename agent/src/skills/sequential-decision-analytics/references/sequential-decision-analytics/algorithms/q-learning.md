---
part_of:
  - "[[problem-classes/reinforcement-learning|Reinforcement Learning]]"
related_to:
  - "[[policy-classes/value-function-approximation|Value Function Approximation]]"
  - "[[algorithms/approximate-dynamic-programming|Approximate Dynamic Programming]]"
---

# Q-Learning

## Summary

Q-learning estimates the value of taking an action in a state and then following a future policy implied by those estimates.

## Key Ideas

- It is a lookup-table value learning method in its simplest form.
- It can be viewed as approximate value iteration.
- It faces exploration and approximation challenges in large problems.

## Examples

A gridworld agent can update Q-values after moving, receiving a reward, and observing the next state.

## What It Is

Q-learning estimates the value of taking a decision in a state and then continuing with a learned policy. It is an off-policy value-function approximation method: it can learn action values from exploratory experience without requiring the behavior policy to already be optimal.

## How To Implement

Define a discrete or sampled action set, simulate transitions, observe reward plus next state, and update a table or function approximator toward reward plus discounted next-state action value. For continuous inventory decisions, discretize order quantities, sample candidate orders, or use a neural Q-function with an action optimizer.

## Pros

- Directly ranks state-action pairs, which can make policy extraction straightforward.
- Supports offline replay buffers and exploratory simulation.
- Useful as a baseline for small discrete replenishment problems.

## Cons

- Large continuous action spaces make max-over-actions expensive or unstable.
- The max operator can introduce positive bias and noisy learning targets.
- Sample efficiency can be poor when stock states, demand regimes, and lead times produce sparse coverage.

## Supply Chain Policy Discovery Use

Try Q-learning on simplified inventory environments with discrete orders, small SKU counts, or aggregated states. Use it to test whether value-based learning is promising before moving to actor-critic methods or ADP approximations tailored to resource allocation.

## Further Reading

- Powell 2022: Chapter 17 on forward ADP and Q-learning.
- Wikipedia: [Q-learning](https://en.wikipedia.org/wiki/Q-learning), [Reinforcement learning](https://en.wikipedia.org/wiki/Reinforcement_learning).
- TorchRL docs: [DQN trainer tutorial](https://docs.pytorch.org/rl/stable/tutorials/coding_dqn.html), [recurrent DQN tutorial](https://docs.pytorch.org/rl/stable/tutorials/dqn_with_rnn.html), and [replay buffer tutorial](https://docs.pytorch.org/rl/stable/tutorials/rb_tutorial.html).

## Common Misconceptions

- Q-learning is not all of reinforcement learning.
- Tabular Q-learning does not scale automatically to large state spaces.

## Related Concepts

- [Reinforcement Learning](../problem-classes/reinforcement-learning.md)
- [Value Function Approximation](../policy-classes/value-function-approximation.md)
- [Approximate Dynamic Programming](approximate-dynamic-programming.md)
