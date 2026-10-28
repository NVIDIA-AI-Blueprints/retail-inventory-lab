---
part_of:
  - "[[model-elements/state-variable|State Variable]]"
related_to:
  - "[[concepts/online-learning|Online Learning]]"
  - "[[concepts/uncertainty-modeling|Uncertainty Modeling]]"
  - "[[concepts/knowledge-gradient|Knowledge Gradient]]"
---

# Belief State

## Summary

A belief state represents information about uncertain quantities, often as a probability distribution or parameters of a distribution.

## Key Ideas

- It lets learning become part of the state.
- It may describe unknown model parameters, treatment effects, demand rates, or response functions.
- Updating the belief state is handled by the transition function.

## Examples

In a bandit problem, the belief state may store estimated means and uncertainty for each choice.

## What It Is

A belief state stores what the agent currently believes about uncertain quantities that are not perfectly observed. It is part of the state because it affects future decisions and evolves as new information arrives.

## How To Implement

Represent beliefs as parameters, distributions, samples, confidence intervals, or learned embeddings. Update them after observations using Bayesian updating, recursive estimation, filters, or online learning. Include only beliefs that the policy can actually use at decision time.

## Pros

- Makes learning explicit in the state representation.
- Supports adaptive policies for unknown demand, lead times, or supplier reliability.
- Helps avoid leaking future information into decisions.

## Cons

- Belief updates can be misspecified or computationally heavy.
- High-dimensional beliefs can make policies difficult to train.
- Poor calibration can mislead exploration and safety-stock decisions.

## Supply Chain Policy Discovery Use

Use belief states for unknown demand parameters, seasonality, promotion effects, lead-time reliability, or substitution rates. Test whether adaptive beliefs beat fixed forecasts and static safety factors.

## Further Reading

- Powell 2022: Chapters 3 and 9 on beliefs, learning, and state variables.
- Wikipedia: [Partially observable Markov decision process](https://en.wikipedia.org/wiki/Partially_observable_Markov_decision_process), [Bayesian inference](https://en.wikipedia.org/wiki/Bayesian_inference).

## Common Misconceptions

- A belief state is not merely a subjective opinion.
- It is not needed for every problem, but it is central when decisions affect what is learned.

## Related Concepts

- [State Variable](state-variable.md)
- [Online Learning](../concepts/online-learning.md)
- [Uncertainty Modeling](../concepts/uncertainty-modeling.md)
- [Knowledge Gradient](../concepts/knowledge-gradient.md)
