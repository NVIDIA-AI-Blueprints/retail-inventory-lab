---
part_of:
  - "[[policy-classes/direct-lookahead-policy|Direct Lookahead Policy]]"
related_to:
  - "[[concepts/uncertainty-modeling|Uncertainty Modeling]]"
  - "[[policy-classes/cost-function-approximation|Cost Function Approximation]]"
---

# Robust Optimization

## Summary

Robust optimization chooses decisions that perform well against adverse outcomes within an uncertainty set.

## Key Ideas

- The uncertainty set defines which uncertain outcomes are considered.
- Worst-case solutions can be conservative if the uncertainty set is too broad.
- In sequential settings, robust optimization models can be used as lookahead policies.

## Examples

Designing a structure to withstand worst-case wind conditions is a robust optimization problem.

## What It Is

Robust optimization chooses decisions that perform well across an uncertainty set rather than optimizing expected performance under a probability model. In sequential use, a robust optimization solved repeatedly over time is a direct lookahead policy.

## How To Implement

Define uncertain parameters, build an uncertainty set, formulate worst-case or risk-adjusted constraints/objective, solve the optimization model, apply the first decision, and replan after new information. Tune uncertainty-set size by simulation.

## Pros

- Protects against misspecified distributions and adverse scenarios.
- Often produces interpretable safety buffers.
- Useful when probability estimates are weak but plausible ranges are known.

## Cons

- Can be overly conservative.
- Uncertainty-set design is itself a modeling problem.
- Worst-case optimization may sacrifice average performance unnecessarily.

## Supply Chain Policy Discovery Use

Use robust optimization for service-level protection, supply disruption planning, uncertain lead times, and conservative replenishment. Compare robust policies against stochastic and risk-neutral policies across stress scenarios.

## Further Reading

- Powell 2022: Section 2.1.14 and discussion of robust optimization as lookahead policy.
- Wikipedia: [Robust optimization](https://en.wikipedia.org/wiki/Robust_optimization).

## Common Misconceptions

- Robust optimization is not the same as stochastic programming.
- Worst-case modeling is only as useful as the uncertainty set.

## Related Concepts

- [Direct Lookahead Policy](../policy-classes/direct-lookahead-policy.md)
- [Uncertainty Modeling](../concepts/uncertainty-modeling.md)
- [Cost Function Approximation](../policy-classes/cost-function-approximation.md)
