---
part_of:
  - "[[frameworks/universal-modeling-framework|Universal Modeling Framework]]"
related_to:
  - "[[model-elements/exogenous-information|Exogenous Information]]"
  - "[[concepts/monte-carlo-simulation|Monte Carlo Simulation]]"
  - "[[concepts/sampled-model|Sampled Model]]"
---

# Uncertainty Modeling

## Summary

Uncertainty modeling describes unknown quantities and information processes that affect a sequential decision problem.

## Key Ideas

- Uncertainty can come from observation error, exogenous events, forecasts, inference, experiments, model error, and implementation.
- Some uncertainty is represented in the initial state, while other uncertainty arrives over time.
- Simulation and sampled models are common tools for using uncertainty models.

## Examples

Electricity prices can be modeled with time series, jumps, regimes, or quantile distributions.

## What It Is

Uncertainty modeling describes what is unknown, how it evolves, and how it is sampled or inferred. In Powell's framework, uncertainty can enter initial state, exogenous information, model parameters, transitions, implementation, and even goals.

## How To Implement

List uncertainty sources, choose distributions or empirical generators, model dependence over time and across items, and decide which quantities are known, estimated, or learned. Validate sampled paths against domain expectations before using them for policy search.

## Pros

- Often improves policy quality more than switching algorithms.
- Reveals whether a policy is robust to demand spikes, lead-time delays, and forecast errors.
- Supports fair and repeatable simulation experiments.

## Cons

- Bad uncertainty models can make sophisticated policies worse than simple baselines.
- Correlations and rare events are easy to omit.
- More detailed models increase calibration and compute burden.

## Supply Chain Policy Discovery Use

Build uncertainty models for demand, lead times, supply disruptions, forecast revisions, costs, and implementation errors. Use them to create training, validation, stress, and out-of-distribution evaluation scenario sets.

## Further Reading

- Powell 2022: Chapter 10 on uncertainty modeling and simulation.
- Wikipedia: [Uncertainty quantification](https://en.wikipedia.org/wiki/Uncertainty_quantification).

## Common Misconceptions

- Uncertainty is not always simple independent noise.
- Avoiding an uncertainty model is only possible when the real system can be observed directly during learning or evaluation.

## Related Concepts

- [Exogenous Information](../model-elements/exogenous-information.md)
- [Monte Carlo Simulation](monte-carlo-simulation.md)
- [Sampled Model](sampled-model.md)
