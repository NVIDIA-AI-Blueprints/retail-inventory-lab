---
part_of:
  - "[[policy-classes/direct-lookahead-policy|Direct Lookahead Policy]]"
related_to:
  - "[[concepts/sampled-model|Sampled Model]]"
  - "[[policy-classes/cost-function-approximation|Cost Function Approximation]]"
---

# Stochastic Programming

## Summary

Stochastic programming optimizes decisions using explicit models of uncertain future scenarios.

## Key Ideas

- Two-stage models separate first-stage decisions from recourse decisions after uncertainty is revealed.
- Scenario-based sampled models are common.
- In sequential settings, stochastic programs can act as lookahead policies.

## Examples

A two-stage resource allocation model can choose current allocations while accounting for sampled future demand scenarios.

## What It Is

Stochastic programming optimizes decisions using explicit future scenarios and recourse decisions after uncertainty is revealed. In sequential settings, repeatedly solving a stochastic program is a direct lookahead policy.

## How To Implement

Generate demand or lead-time scenarios, define first-stage current decisions and recourse decisions, build the objective over scenarios, enforce nonanticipativity, solve the model, and implement the first-stage decision. Re-run at the next state with updated information.

## Pros

- Represents uncertainty and recourse explicitly.
- Handles vector decisions and constraints well.
- Provides strong baselines for rolling replenishment and allocation.

## Cons

- Scenario trees grow quickly with horizon and uncertainty dimension.
- Sample quality strongly affects decisions.
- Solver time can dominate simulation evaluation.

## Supply Chain Policy Discovery Use

Use stochastic programming for rolling replenishment under sampled demand and lead times, especially when allocation, capacity, or service constraints matter. Test small scenario counts first, then scale only when the policy shows promise.

## Further Reading

- Powell 2022: Sections 2.1.8, 4.3, and 19.9.
- Wikipedia: [Stochastic programming](https://en.wikipedia.org/wiki/Stochastic_programming).

## Common Misconceptions

- A stochastic program used repeatedly over time is often functioning as a policy.
- Scenario optimization does not remove model risk.

## Related Concepts

- [Direct Lookahead Policy](../policy-classes/direct-lookahead-policy.md)
- [Sampled Model](../concepts/sampled-model.md)
- [Cost Function Approximation](../policy-classes/cost-function-approximation.md)
