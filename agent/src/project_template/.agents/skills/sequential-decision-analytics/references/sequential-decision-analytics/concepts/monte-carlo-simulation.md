---
part_of:
  - "[[concepts/uncertainty-modeling|Uncertainty Modeling]]"
related_to:
  - "[[concepts/sampled-model|Sampled Model]]"
  - "[[policy-classes/policy-design|Policy Design]]"
---

# Monte Carlo Simulation

## Summary

Monte Carlo simulation uses random samples to evaluate uncertainty-dependent models, policies, or objectives.

## Key Ideas

- It can generate sample paths of exogenous information.
- It is often used for policy evaluation.
- It can support sampled approximations to stochastic optimization problems.

## Examples

A simulator can test an inventory policy across many demand paths.

## What It Is

Monte Carlo simulation estimates uncertain quantities by repeatedly sampling random outcomes. For policy discovery, it is the primary way to evaluate policies when demand, lead times, or other exogenous processes make exact expectations unavailable.

## How To Implement

Define random seed control, scenario generation, simulator rollout length, evaluation metrics, and confidence intervals. Run each candidate policy over many independent scenarios, compare against baselines, and separate training seeds from evaluation seeds.

## Pros

- Works with complex simulators and arbitrary policy code.
- Produces empirical distributions, not just mean performance.
- Supports fair policy comparison through common random numbers.

## Cons

- Expensive policies and long horizons can make evaluation slow.
- Too few scenarios produce noisy rankings.
- Simulation faithfully measures only the model encoded in the simulator.

## Supply Chain Policy Discovery Use

Use Monte Carlo evaluation for every policy candidate. Report mean cost, service metrics, tail outcomes, seed count, and confidence intervals before trusting apparent improvements.

## Further Reading

- Powell 2022: Chapter 10 on uncertainty modeling and Monte Carlo simulation.
- Wikipedia: [Monte Carlo method](https://en.wikipedia.org/wiki/Monte_Carlo_method).

## Common Misconceptions

- Simulation is not optimization by itself.
- More samples reduce sampling error but do not fix a bad model.

## Related Concepts

- [Uncertainty Modeling](uncertainty-modeling.md)
- [Sampled Model](sampled-model.md)
- [Policy Design](../policy-classes/policy-design.md)
