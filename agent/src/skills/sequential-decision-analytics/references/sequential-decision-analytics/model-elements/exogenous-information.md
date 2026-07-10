---
part_of:
  - "[[frameworks/universal-modeling-framework|Universal Modeling Framework]]"
related_to:
  - "[[concepts/uncertainty-modeling|Uncertainty Modeling]]"
  - "[[model-elements/transition-function|Transition Function]]"
---

# Exogenous Information

## Summary

Exogenous information is information that becomes known after a decision and comes from outside the modeled decision process.

## Key Ideas

- It captures uncertainty revealed over time.
- It may include demand, prices, weather, treatment response, travel time, or experiment results.
- It is an input to the transition function.

## Examples

After ordering inventory, realized customer demand is exogenous information.

## What It Is

Exogenous information is new information that becomes available after a decision and is not directly controlled by the policy. It includes demand, lead-time arrivals, prices, disruptions, forecast revisions, and observation noise.

## How To Implement

Define what is random, when it is revealed, what it may depend on, and how it is sampled. Keep the timing convention clear: variables indexed by the future should not be available to the current policy unless they are forecasts already in state.

## Pros

- Makes uncertainty explicit and testable.
- Prevents future-information leakage in policy code.
- Supports scenario generation and stress testing.

## Cons

- Exogenous processes are often hard to calibrate.
- Correlation and state-action dependence can be missed.
- Simulator shortcuts can accidentally make information too predictable.

## Supply Chain Policy Discovery Use

Model demand, arrivals, lost sales, supplier delays, returns, promotions, and forecast updates as exogenous information. Use separate training and evaluation generators to check policy robustness.

## Further Reading

- Powell 2022: Chapters 9 and 10 on exogenous information and uncertainty modeling.
- Gymnasium docs: [Env API](https://gymnasium.farama.org/api/env/) for handling stochastic transitions and random seeds through environment reset/step APIs.

## Common Misconceptions

- Exogenous information is not chosen by the decision maker.
- It is not always independent of the state or decision.

## Related Concepts

- [Uncertainty Modeling](../concepts/uncertainty-modeling.md)
- [Transition Function](transition-function.md)
- [Sequential Decision Problem](sequential-decision-problem.md)
