---
part_of:
  - "[[policy-classes/direct-lookahead-policy|Direct Lookahead Policy]]"
related_to:
  - "[[policy-classes/policy-design|Policy Design]]"
  - "[[concepts/uncertainty-modeling|Uncertainty Modeling]]"
---

# Model Predictive Control

## Summary

Model predictive control repeatedly solves a finite-horizon lookahead model, implements the current decision, then replans after new information arrives.

## Key Ideas

- It is also called rolling horizon or receding horizon control.
- It is often based on deterministic lookahead approximations.
- It can be effective when future planning structure is important and the lookahead model is tractable.

## Examples

An energy storage controller may solve a daily lookahead optimization using a price forecast, apply one action, then re-solve later.

## What It Is

Model predictive control (MPC) is a rolling-horizon direct lookahead policy. It repeatedly solves a finite-horizon planning model, executes the first action, observes the new state, and replans.

## How To Implement

Define a horizon, forecast model, constraints, costs, terminal term, and solver. At each step, build the planning problem from the current inventory state, solve it, apply the first replenishment or allocation decision, and roll the horizon forward.

## Pros

- Practical and intuitive for planning systems.
- Handles constraints, forecasts, capacity, and multi-period coupling.
- Easy to hybridize with learned terminal values or tuned penalties.

## Cons

- Deterministic MPC may ignore uncertainty unless scenarios or robust terms are added.
- Short horizons can create end effects.
- Solver latency matters when evaluating many simulation episodes.

## Supply Chain Policy Discovery Use

Use MPC as a strong baseline for multi-period replenishment with lead times, capacity, and forecasts. Compare deterministic MPC, stochastic MPC, robust MPC, and MPC with learned cost/value corrections.

## Further Reading

- Powell 2022: Sections on model predictive control and direct lookahead policies.
- Wikipedia: [Model predictive control](https://en.wikipedia.org/wiki/Model_predictive_control).

## Common Misconceptions

- Model predictive control is not always deterministic, but deterministic lookaheads are common.
- Replanning does not make the lookahead model exact.

## Related Concepts

- [Direct Lookahead Policy](direct-lookahead-policy.md)
- [Policy Design](policy-design.md)
- [Uncertainty Modeling](../concepts/uncertainty-modeling.md)
