---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[model-elements/belief-state|Belief State]]"
  - "[[problem-classes/multiarmed-bandit-problem|Multiarmed Bandit Problem]]"
  - "[[concepts/online-learning|Online Learning]]"
---

# Medical Decision Making

## Summary

Medical decision making is an application where treatments, tests, or interventions are selected over time while patient response remains uncertain.

## Key Ideas

- Patient attributes and clinical history can be part of the state.
- Beliefs may represent uncertain treatment effects.
- Decisions can create both immediate outcomes and new information.

## Examples

Choosing a medication dose and updating beliefs from patient response is a sequential learning problem.

## What It Is

Medical decision making is a sequential decision application where actions affect future patient state while outcomes reveal uncertain treatment response. It matters here because it highlights belief states, personalization, delayed outcomes, and ethical or risk-sensitive objectives.

## How To Implement

Represent patient attributes, history, current condition, and uncertain treatment-response parameters as state. Decisions choose treatment, dosage, test, or timing. Transitions update health state and beliefs after outcomes arrive.

## Pros

- Clarifies the difference between physical state and belief state.
- Encourages policies that learn while acting under uncertainty.
- Provides strong examples of risk, constraints, and delayed feedback.

## Cons

- Domain constraints and ethics do not transfer directly to inventory experiments.
- Observational data can introduce confounding that a simulator may not represent.
- Objectives are often multiattribute and harder than simple cost minimization.

## Supply Chain Policy Discovery Use

Borrow personalization and belief-update ideas for SKU/store-specific demand learning, supplier reliability estimates, and adaptive service-level policies.

## Further Reading

- Powell 2022: Chapters 2, 8, and 20 include medical decision examples.
- Wikipedia: [Medical decision making](https://en.wikipedia.org/wiki/Medical_decision_making).

## Common Misconceptions

- A medical decision model is not only a prediction model.
- Learning about a patient and acting for that patient may happen at the same time.

## Related Concepts

- [Belief State](../model-elements/belief-state.md)
- [Multiarmed Bandit Problem](../problem-classes/multiarmed-bandit-problem.md)
- [Online Learning](../concepts/online-learning.md)
