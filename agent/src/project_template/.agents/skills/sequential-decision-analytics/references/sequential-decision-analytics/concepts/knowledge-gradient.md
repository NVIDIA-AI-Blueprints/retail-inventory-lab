---
part_of:
  - "[[problem-classes/derivative-free-stochastic-search|Derivative-Free Stochastic Search]]"
related_to:
  - "[[problem-classes/multiarmed-bandit-problem|Multiarmed Bandit Problem]]"
  - "[[model-elements/belief-state|Belief State]]"
---

# Knowledge Gradient

## Summary

The knowledge gradient is a policy idea that values a measurement by the improvement in future decision quality that the measurement is expected to create.

## Key Ideas

- It is often used in active learning and bandit settings.
- It explicitly accounts for the value of information.
- It can be adapted for final-reward or cumulative-reward objectives.

## Examples

In experimental design, the knowledge gradient can choose the next experiment by estimating how much it will improve the final recommended choice.

## What It Is

Knowledge gradient is a policy for choosing an information-gathering action by estimating how much the new information could improve future decisions. It is especially relevant in ranking, sampling, experiment design, and bandit-style policy discovery.

## How To Implement

Maintain a belief model over uncertain alternatives or parameters. For each candidate measurement or experiment, estimate the expected value of the posterior improvement after observing the result, then choose the action with the largest information value net of immediate cost.

## Pros

- Makes exploration purposeful rather than random.
- Works naturally with Bayesian beliefs and correlated alternatives.
- Useful when experiments are expensive and each simulation or field test matters.

## Cons

- Requires a belief model that is calibrated enough to value information.
- Computing expected posterior improvement can be expensive.
- May be overkill when cheap simulation allows broad random or grid search.

## Supply Chain Policy Discovery Use

Use knowledge-gradient thinking to allocate simulation budget across candidate policies, tune base-stock parameters efficiently, or decide which demand regimes to sample next when the best policy is uncertain.

## Further Reading

- Powell 2022: Chapter 7 on derivative-free stochastic search and knowledge gradient.
- Wikipedia: [Multi-armed bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit).

## Common Misconceptions

- It is not just choosing the option with the highest uncertainty.
- Its behavior depends on the belief model and objective.

## Related Concepts

- [Multiarmed Bandit Problem](../problem-classes/multiarmed-bandit-problem.md)
- [Belief State](../model-elements/belief-state.md)
- [Derivative-Free Stochastic Search](../problem-classes/derivative-free-stochastic-search.md)
