---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
depends_on:
  - "[[model-elements/state-variable|State Variable]]"
  - "[[model-elements/decision-variable|Decision Variable]]"
  - "[[model-elements/exogenous-information|Exogenous Information]]"
  - "[[model-elements/transition-function|Transition Function]]"
  - "[[model-elements/objective-function|Objective Function]]"
  - "[[model-elements/policy|Policy]]"
---

# Sequential Decision Problem

## Summary

A sequential decision problem is a problem where decisions are made repeatedly, new information arrives after decisions, and later outcomes depend on earlier choices.

## Key Ideas

- The basic rhythm is state, decision, new information, updated state.
- Decisions are made using policies.
- Uncertainty can enter through initial conditions, exogenous information, model parameters, or implementation.

## Examples

Choosing inventory orders over time is a sequential decision problem because each order affects future inventory and future demand is uncertain.

## What It Is

A sequential decision problem is a model where decisions are made repeatedly, new information arrives over time, and each decision can affect later states and rewards. The central design problem is choosing a policy, not merely choosing one action.

## How To Implement

Formalize state, decision, exogenous information, transition, objective, and policy. Then implement a simulator loop that applies the policy, samples new information, updates state, records contribution, and repeats over the horizon.

## Pros

- Captures delayed consequences of replenishment, allocation, and learning.
- Provides a shared structure for many algorithm families.
- Makes simulator design and policy evaluation explicit.

## Cons

- Modeling timing incorrectly can invalidate experiments.
- Long horizons increase variance and computational cost.
- State representation choices can dominate algorithm choices.

## Supply Chain Policy Discovery Use

Use this article as the model checklist before implementing any novel supply-chain policy. If the policy idea cannot be expressed in this loop, refine the idea before coding.

## Further Reading

- Powell 2022: Chapters 1, 2, and 9.
- Wikipedia: [Markov decision process](https://en.wikipedia.org/wiki/Markov_decision_process), [Stochastic optimization](https://en.wikipedia.org/wiki/Stochastic_optimization).
- Gymnasium docs: [Env API](https://gymnasium.farama.org/api/env/) for packaging sequential decision loops as reset/step environments.

## Common Misconceptions

- A sequential decision problem is not defined by the algorithm used to solve it.
- It does not have to use time; some problems use counters such as experiment number or customer arrival number.

## Related Concepts

- [State Variable](state-variable.md)
- [Decision Variable](decision-variable.md)
- [Exogenous Information](exogenous-information.md)
- [Transition Function](transition-function.md)
- [Objective Function](objective-function.md)
- [Policy](policy.md)
