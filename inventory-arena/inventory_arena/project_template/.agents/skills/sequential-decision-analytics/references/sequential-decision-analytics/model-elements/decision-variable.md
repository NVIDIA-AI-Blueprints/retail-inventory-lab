---
part_of:
  - "[[frameworks/universal-modeling-framework|Universal Modeling Framework]]"
related_to:
  - "[[model-elements/policy|Policy]]"
  - "[[policy-classes/cost-function-approximation|Cost Function Approximation]]"
---

# Decision Variable

## Summary

A decision variable describes what can be controlled at a decision point.

## Key Ideas

- Decisions may be binary, discrete, continuous, or vector-valued.
- Feasible decisions are usually restricted by constraints.
- A policy maps the current state to a decision.

## Examples

An inventory order quantity, a route choice, a treatment assignment, and a price are all decision variables.

## What It Is

A decision variable is the controllable choice made by the policy at a decision epoch. It can be binary, discrete, continuous, vector-valued, constrained, or a mix of these.

## How To Implement

Define the decision data structure, units, feasible set, bounds, integrality, timing, and any coupling constraints. In code, validate every policy output before applying the transition function so infeasible orders or allocations are caught early.

## Pros

- Clarifies what the policy is actually responsible for choosing.
- Exposes constraints that can shape the policy class.
- Helps compare policies with different internal logic but identical action spaces.

## Cons

- Overly coarse decisions can hide useful control.
- Overly rich decision vectors can make learning and optimization expensive.
- Feasibility repairs can mask bad policies if not reported.

## Supply Chain Policy Discovery Use

For inventory, decision variables include order quantities, allocations, expedite choices, transshipments, substitutions, and pricing or rationing actions. Start with the smallest decision set that tests the policy idea.

## Further Reading

- Powell 2022: Chapter 9 on modeling decisions and constraints.
- Wikipedia: [Mathematical optimization](https://en.wikipedia.org/wiki/Mathematical_optimization).
- Gymnasium docs: [Env API](https://gymnasium.farama.org/api/env/) for action spaces and the step contract that receives decisions.

## Common Misconceptions

- The decision variable is not the same as exogenous information.
- High-dimensional decisions often need policies with embedded optimization.

## Related Concepts

- [Policy](policy.md)
- [Cost Function Approximation](../policy-classes/cost-function-approximation.md)
- [Sequential Decision Problem](sequential-decision-problem.md)
