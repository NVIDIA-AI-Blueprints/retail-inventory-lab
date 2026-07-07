---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
depends_on:
  - "[[model-elements/state-variable|State Variable]]"
  - "[[model-elements/decision-variable|Decision Variable]]"
  - "[[model-elements/exogenous-information|Exogenous Information]]"
  - "[[model-elements/transition-function|Transition Function]]"
  - "[[model-elements/objective-function|Objective Function]]"
related_to:
  - "[[frameworks/model-first-then-solve|Model First, Then Solve]]"
---

# Universal Modeling Framework

## Summary

The universal modeling framework represents sequential decision problems using a small set of reusable elements before choosing a policy or algorithm.

## Key Ideas

- The core model includes state variables, decision variables, exogenous information, a transition function, and an objective function.
- The framework separates modeling from solution strategy.
- It can describe problems from many communities using a common notation.

## Examples

An energy storage model can be described with battery state, charge or discharge decisions, price information, a state transition, and a reward or cost objective.

## What It Is

The universal modeling framework is Powell's common language for sequential decisions: state, decision, exogenous information, transition function, objective, and policy. It is meant to describe any sequential decision problem before selecting a solution method.

## How To Implement

Create explicit data structures for state, decision, new information, transition, and contribution. Enforce the timing convention that the policy only uses information available in the current state. Then implement policies as functions or optimization models that map state to decision.

## Pros

- Gives agents a checklist that prevents missing core model pieces.
- Translates directly into simulator interfaces and policy adapters.
- Allows RL, stochastic programming, robust optimization, and heuristics to be compared under one vocabulary.

## Cons

- Does not choose the policy class for you.
- Requires judgment about what information belongs in the state.
- Overly large states can make every downstream method harder.

## Supply Chain Policy Discovery Use

Use this framework to audit every replenishment experiment. If a proposed policy cannot state its state variables, decision variables, exogenous information, transition, and objective, it is not ready for implementation.

## Further Reading

- Powell 2022: Sections 1.3, 2.2, and Chapter 9.

## Common Misconceptions

- The framework is not a single solver.
- The framework does not imply that Bellman's equation is always tractable.

## Related Concepts

- [Model First, Then Solve](model-first-then-solve.md)
- [Sequential Decision Problem](../model-elements/sequential-decision-problem.md)
- [Policy Design](../policy-classes/policy-design.md)
