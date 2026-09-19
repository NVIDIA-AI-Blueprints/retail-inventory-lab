---
part_of:
  - "[[frameworks/universal-modeling-framework|Universal Modeling Framework]]"
related_to:
  - "[[model-elements/belief-state|Belief State]]"
  - "[[model-elements/transition-function|Transition Function]]"
---

# State Variable

## Summary

A state variable contains the information needed to make a decision and model the future evolution of the system.

## Key Ideas

- It should include everything needed and only what is needed.
- It can include physical resources, known contextual information, and beliefs about unknown quantities.
- A good state representation connects the mathematical model to software implementation.

## Examples

In inventory control, the current inventory level is part of the state. In learning problems, current beliefs about uncertain parameters may also be part of the state.

## What It Is

A state variable contains the information needed, and only the information needed, to make a decision and model the system forward from the current time. Powell emphasizes physical state, information state, and belief state as distinct pieces.

## How To Implement

Define a typed state object with on-hand quantities, pipeline orders, time, forecasts, costs, constraints, and belief parameters as needed. Ensure the policy sees only current information and that the transition function can compute the next state from current state, decision, and new information.

## Pros

- Good state design simplifies every policy class.
- Prevents history from growing without purpose.
- Makes nonanticipativity enforceable in code.

## Cons

- Missing state creates non-Markov behavior and bad policies.
- Bloated state increases sample complexity and optimizer size.
- Hidden state in the simulator can make experiments unreproducible.

## Supply Chain Policy Discovery Use

Inventory state often includes on-hand stock, inventory position, pipeline orders by age, backlog, forecast features, calendar features, and learned beliefs. Audit state features before blaming an algorithm.

## Further Reading

- Powell 2022: Chapter 9 on state variables and the programmer's perspective.
- Wikipedia: [State variable](https://en.wikipedia.org/wiki/State_variable).
- Gymnasium docs: [Env API](https://gymnasium.farama.org/api/env/) for observation spaces and reset/step returns when exposing simulator state to an agent.

## Common Misconceptions

- The state is not always just a physical condition.
- Adding irrelevant information can make the problem harder without improving decisions.

## Related Concepts

- [Belief State](belief-state.md)
- [Transition Function](transition-function.md)
- [Sequential Decision Problem](sequential-decision-problem.md)
