---
part_of:
  - "[[problem-classes/derivative-free-stochastic-search|Derivative-Free Stochastic Search]]"
related_to:
  - "[[concepts/knowledge-gradient|Knowledge Gradient]]"
  - "[[concepts/online-learning|Online Learning]]"
---

# Multiarmed Bandit Problem

## Summary

The multiarmed bandit problem is a learning problem where a decision maker repeatedly chooses among alternatives with uncertain rewards.

## Key Ideas

- It formalizes the exploration-exploitation tradeoff.
- Beliefs about each alternative are updated as observations arrive.
- It is a canonical derivative-free stochastic search problem.

## Examples

Choosing which treatment, ad, or design to test next can be modeled as a bandit problem.

## What It Is

A multiarmed bandit problem is a sequential learning problem where the agent chooses among alternatives, observes uncertain rewards, and balances exploration against exploitation. It is the cleanest model of learning which policy, parameter, or experiment is best.

## How To Implement

Maintain reward estimates or beliefs for each arm, choose an exploration policy such as epsilon-greedy, UCB, Thompson sampling, interval estimation, or knowledge gradient, observe reward, and update beliefs. Contextual bandits add state features before choosing.

## Pros

- Simple framework for adaptive experiment allocation.
- Useful when decisions mainly gather information about alternatives.
- Provides strong budget-allocation tools for simulation tuning.

## Cons

- Ignores long-term state transitions unless extended.
- Arm definitions can become huge for continuous policy parameters.
- Reward noise and nonstationarity can mislead exploration.

## Supply Chain Policy Discovery Use

Use bandits to choose among candidate policies, tune discrete parameter sets, allocate simulation budget, or adapt store/SKU policy variants online. For full inventory dynamics, treat bandits as a tuner rather than the whole model.

## Further Reading

- Powell 2022: Chapters 2 and 7 on bandits and derivative-free search.
- Wikipedia: [Multi-armed bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit).

## Common Misconceptions

- Bandit problems are not only toy examples.
- They do not always assume independent arms or stationary rewards.

## Related Concepts

- [Derivative-Free Stochastic Search](derivative-free-stochastic-search.md)
- [Knowledge Gradient](../concepts/knowledge-gradient.md)
- [Online Learning](../concepts/online-learning.md)
