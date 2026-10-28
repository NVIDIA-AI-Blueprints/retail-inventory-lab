---
part_of:
  - "[[model-elements/policy|Policy]]"
related_to:
  - "[[policy-classes/policy-design|Policy Design]]"
  - "[[concepts/online-learning|Online Learning]]"
---

# Policy Function Approximation

## Summary

A policy function approximation directly maps a state to a decision using a lookup table, parametric function, or nonparametric function.

## Key Ideas

- It is often useful when the structure of a good policy is understandable.
- It can be tuned through policy search.
- It may struggle with high-dimensional vector decisions or strong time and state dependence.

## Examples

A battery policy that charges below one price threshold and discharges above another is a policy function approximation.

## What It Is

A policy function approximation (PFA) directly maps state to decision using a lookup table, rule, parametric function, neural network, or local/nonparametric function. It is often the simplest policy class to implement and evaluate.

## How To Implement

Choose state features, a functional form, parameters, and a feasibility wrapper. Examples include reorder-point/base-stock rules, threshold policies, linear decision rules, monotone policies, contextual policies, and neural policies. Tune parameters by simulation, gradients, or derivative-free search.

## Pros

- Fast at decision time and easy to plug into a simulator.
- Can be interpretable when structured as thresholds or base-stock rules.
- Good first policy class for rapid experimentation.

## Cons

- Pushes future consequences into parameters that may be hard to tune.
- Can be too rigid if the chosen functional form misses important structure.
- Neural PFAs may need lots of data and strong safeguards for feasibility.

## Supply Chain Policy Discovery Use

Start with PFAs such as order-up-to, reorder-point, forecast-plus-safety-stock, and context-aware neural order rules. Use them as baselines and as components in hybrid policies.

## Further Reading

- Powell 2022: Chapters 11-12 on policy function approximations and policy search.
- Wikipedia: [Policy gradient method](https://en.wikipedia.org/wiki/Policy_gradient_method) for one neural PFA training family.
- PyTorch docs: [torch.nn](https://docs.pytorch.org/docs/stable/nn.html) and [torch.optim](https://docs.pytorch.org/docs/stable/optim.html) for neural PFA modules and optimizer loops outside an RL-specific stack.
- TorchRL docs: [modules API](https://docs.pytorch.org/rl/stable/reference/modules.html) and [PPO tutorial](https://docs.pytorch.org/rl/stable/tutorials/coding_ppo.html) for neural policy modules and actor-style training.

## Common Misconceptions

- A policy function approximation does not have to be a neural network.
- Simple policies can perform well when they match the problem structure.

## Related Concepts

- [Policy](../model-elements/policy.md)
- [Policy Design](policy-design.md)
- [Online Learning](../concepts/online-learning.md)
