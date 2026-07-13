---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[policy-classes/policy-function-approximation|Policy Function Approximation]]"
  - "[[policy-classes/value-function-approximation|Value Function Approximation]]"
  - "[[policy-classes/direct-lookahead-policy|Direct Lookahead Policy]]"
---

# Energy Storage

## Summary

Energy storage is an application where a controller decides when to charge or discharge a battery under uncertain prices and demand.

## Key Ideas

- The battery level is a physical state variable.
- Price forecasts and realized prices shape policy choice.
- Simple threshold policies, value functions, and lookahead policies can all be relevant.

## Examples

A buy-low, sell-high threshold policy is a policy function approximation for battery control.

## What It Is

Energy storage is a resource allocation application where the state is stored energy, prices, forecasts, and physical limits, and the decision controls charging, discharging, or holding. It is structurally close to inventory control, which makes it a useful analogy for supply-chain policy discovery.

## How To Implement

Model storage level as the physical state, prices and forecasts as information state, and charge/discharge quantities as constrained decisions. The transition updates storage after decisions and uncertain demand or prices. Policies include thresholds, lookahead optimization, value approximations, and hybrids.

## Pros

- Clear physical dynamics make state and transition modeling concrete.
- Captures arbitrage, capacity limits, forecasts, and risk in a compact example.
- Transfers well to inventory with perishability, capacity, or substitution constraints.

## Cons

- Energy examples can overemphasize continuous decisions compared with integer replenishment.
- Price arbitrage objectives differ from service-level and stockout penalties.
- Forecast processes may be simpler than real demand and lead-time uncertainty.

## Supply Chain Policy Discovery Use

Use energy storage as a template for inventory-as-storage policies: threshold rules, model predictive control, lookahead with terminal value, and value-of-inventory approximations.

## Further Reading

- Powell 2022: Chapters 9 and 11 use energy storage to illustrate modeling and policy classes.
- Wikipedia: [Energy storage](https://en.wikipedia.org/wiki/Energy_storage).

## Common Misconceptions

- A deterministic price forecast is not always enough.
- More complicated policies are not always better if the simple policy matches the structure.

## Related Concepts

- [Policy Function Approximation](../policy-classes/policy-function-approximation.md)
- [Value Function Approximation](../policy-classes/value-function-approximation.md)
- [Direct Lookahead Policy](../policy-classes/direct-lookahead-policy.md)
