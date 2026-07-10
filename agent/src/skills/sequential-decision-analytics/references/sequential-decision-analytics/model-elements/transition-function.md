---
part_of:
  - "[[frameworks/universal-modeling-framework|Universal Modeling Framework]]"
depends_on:
  - "[[model-elements/state-variable|State Variable]]"
  - "[[model-elements/decision-variable|Decision Variable]]"
  - "[[model-elements/exogenous-information|Exogenous Information]]"
---

# Transition Function

## Summary

The transition function updates the state after a decision is made and new information arrives.

## Key Ideas

- It encodes the system dynamics.
- It may update physical resources, contextual information, and belief states.
- It is a core part of both simulation and policy evaluation.

## Examples

Inventory after demand is computed from prior inventory, the order quantity, and realized demand.

## What It Is

The transition function updates the state after a decision and new information are applied. It is the simulator's causal engine: current state plus decision plus exogenous information produces next state.

## How To Implement

Write deterministic update equations or code for every state component. Apply decisions, sample or accept exogenous information, update physical stock and beliefs, enforce constraints, and record contributions in a consistent order.

## Pros

- Makes system dynamics transparent and testable.
- Provides the shared simulator for policy comparison.
- Helps identify where lead times, delays, and stochastic effects enter.

## Cons

- Small timing mistakes can produce large policy errors.
- Complex transitions can make differentiable training difficult.
- Hidden side effects make debugging and reproducibility harder.

## Supply Chain Policy Discovery Use

Implement transitions for order placement, pipeline aging, receipts, demand fulfillment, backlog/lost sales, expiration, transshipment, and belief updates. Unit-test transitions before running policy search.

## Further Reading

- Powell 2022: Chapters 2 and 9 on transition functions and state models.
- Wikipedia: [Markov decision process](https://en.wikipedia.org/wiki/Markov_decision_process).
- Gymnasium docs: [Env API](https://gymnasium.farama.org/api/env/) for reset/step signatures, termination/truncation flags, and environment state transitions.
- TorchRL docs: [environments API](https://docs.pytorch.org/rl/stable/reference/envs.html) for simulator step semantics, transforms, and environment specs.

## Common Misconceptions

- The transition function is not always known perfectly.
- It is not the policy; it describes what happens after the policy chooses a decision.

## Related Concepts

- [State Variable](state-variable.md)
- [Decision Variable](decision-variable.md)
- [Exogenous Information](exogenous-information.md)
