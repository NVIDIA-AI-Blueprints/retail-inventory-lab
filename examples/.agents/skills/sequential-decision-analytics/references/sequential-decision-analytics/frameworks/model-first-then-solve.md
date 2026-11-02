---
related_to:
  - "[[frameworks/universal-modeling-framework|Universal Modeling Framework]]"
  - "[[policy-classes/policy-design|Policy Design]]"
  - "[[model-elements/policy|Policy]]"
---

# Model First, Then Solve

## Summary

Model first, then solve is the discipline of fully specifying the sequential decision problem before selecting a policy class or algorithm.

## Key Ideas

- Modeling identifies what is known, what can be decided, what is learned, how the system changes, and what is being optimized.
- Policy design comes after the base model is clear.
- This reduces the risk of forcing a problem into a familiar method too early.

## Examples

Before applying reinforcement learning, one should define the state, decision, exogenous information, transition function, and objective.

## What It Is

Model first, then solve is a discipline: formulate the sequential decision problem before choosing an algorithm. It separates the question of what the system is from the question of which policy class or optimizer should control it.

## How To Implement

Write the state, decision, exogenous information, transition, objective, and policy placeholder before coding. Then choose a policy class and implementation strategy that matches the model's structure, constraints, and uncertainty.

## Pros

- Prevents premature commitment to reinforcement learning, optimization, or heuristics.
- Produces implementation variables that map cleanly to simulator code.
- Makes policy comparisons fair because every method solves the same model.

## Cons

- Slower than jumping straight into a familiar algorithm.
- Requires discipline to keep model assumptions explicit.
- A too-abstract model can miss simulator details that determine performance.

## Supply Chain Policy Discovery Use

Use this as the first step for every novel policy: write the inventory model, then identify which policy classes could exploit its structure. Keep the model note with the experiment so future agents know why the implementation exists.

## Further Reading

- Powell 2022: Chapters 1, 2, and 9 on the universal modeling framework.

## Common Misconceptions

- This is not a refusal to solve the problem.
- It is not extra formality; it is a way to avoid choosing the wrong policy class.

## Related Concepts

- [Universal Modeling Framework](universal-modeling-framework.md)
- [Policy Design](../policy-classes/policy-design.md)
- [Policy](../model-elements/policy.md)
