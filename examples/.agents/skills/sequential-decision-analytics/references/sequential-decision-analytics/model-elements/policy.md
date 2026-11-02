---
part_of:
  - "[[frameworks/universal-modeling-framework|Universal Modeling Framework]]"
depends_on:
  - "[[model-elements/state-variable|State Variable]]"
  - "[[model-elements/decision-variable|Decision Variable]]"
related_to:
  - "[[policy-classes/policy-design|Policy Design]]"
  - "[[policy-classes/policy-function-approximation|Policy Function Approximation]]"
  - "[[policy-classes/cost-function-approximation|Cost Function Approximation]]"
  - "[[policy-classes/value-function-approximation|Value Function Approximation]]"
  - "[[policy-classes/direct-lookahead-policy|Direct Lookahead Policy]]"
---

# Policy

## Summary

A policy is a rule or procedure that maps a state to a feasible decision.

## Key Ideas

- Policies can be simple functions, parameterized rules, optimization models, value-based procedures, or lookahead models.
- The goal of sequential decision optimization is often to find the best policy.
- Policies may have tunable parameters.

## Examples

A buy-low, sell-high battery control rule is a policy. So is solving a rolling-horizon optimization model at each decision time.

## What It Is

A policy is the rule, function, optimization model, or learned system that maps the current state to a feasible decision. It is the object being designed, tuned, learned, and evaluated.

## How To Implement

Create a policy interface that receives state and returns a decision. Implement baselines, parameterized functions, solver-backed policies, value-based policies, lookahead policies, and hybrids behind the same interface so evaluation remains fair.

## Pros

- Separates decision logic from simulator dynamics.
- Makes experimentation modular and comparable.
- Supports tuning and learning without rewriting the environment.

## Cons

- Policies can accidentally use hidden simulator information if interfaces are sloppy.
- A powerful policy interface can hide infeasibility repairs and side effects.
- Complex policies may be harder to debug than the simulator itself.

## Supply Chain Policy Discovery Use

Every candidate replenishment method should become a policy object with clear state inputs, decision outputs, parameters, random seeds, and evaluation metadata.

## Further Reading

- Powell 2022: Chapters 1, 9, and 11 on policies and policy classes.
- Wikipedia: [Policy gradient method](https://en.wikipedia.org/wiki/Policy_gradient_method) for one learned-policy family.
- TorchRL docs: [modules API](https://docs.pytorch.org/rl/stable/reference/modules.html) for policy, actor, value, and exploration modules.

## Common Misconceptions

- A policy is not necessarily a neural network.
- A policy is not necessarily optimal just because it uses lookahead.

## Related Concepts

- [Policy Design](../policy-classes/policy-design.md)
- [Policy Function Approximation](../policy-classes/policy-function-approximation.md)
- [Cost Function Approximation](../policy-classes/cost-function-approximation.md)
- [Value Function Approximation](../policy-classes/value-function-approximation.md)
- [Direct Lookahead Policy](../policy-classes/direct-lookahead-policy.md)
