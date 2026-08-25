---
part_of:
  - "[[index|Sequential Decision Analytics Index]]"
related_to:
  - "[[model-elements/policy|Policy]]"
  - "[[concepts/uncertainty-modeling|Uncertainty Modeling]]"
---

# Multiagent System

## Summary

A multiagent system models decisions, information, and learning when multiple agents interact or coordinate.

## Key Ideas

- Agents may be cooperative, independent, competitive, or partially informed.
- Communication structure matters.
- Policies may be centralized, decentralized, or hybrid.

## Examples

Distributed blood management, epidemic mitigation, and building controllers can be modeled as multiagent systems.

## What It Is

A multiagent system has multiple decision makers or distributed controllers whose actions interact through shared state, resources, information, or rewards. Agents may be cooperative, competitive, centralized, decentralized, or hierarchical.

## How To Implement

Define each agent's state view, decision, communication, shared constraints, and objective. Decide whether training and control are centralized, decentralized, or hybrid. Simulate interactions carefully because one agent's transition may be another agent's exogenous information.

## Pros

- Models distributed warehouses, stores, suppliers, carriers, and planners.
- Enables local policies with coordination mechanisms.
- Can represent realistic decentralized supply-chain operations.

## Cons

- Nonstationarity appears when agents learn simultaneously.
- Credit assignment and coordination can be difficult.
- Multiagent experiments are harder to debug and evaluate than single-policy systems.

## Supply Chain Policy Discovery Use

Use multiagent ideas for store-level ordering with central allocation, supplier negotiation, transshipment networks, or decentralized replenishment. Start with centralized baselines before splitting control across agents.

## Further Reading

- Powell 2022: Chapter 20 on multiagent modeling and learning.
- Wikipedia: [Multi-agent system](https://en.wikipedia.org/wiki/Multi-agent_system).
- TorchRL docs: [multi-agent PPO tutorial](https://docs.pytorch.org/rl/stable/tutorials/multiagent_ppo.html) and [competitive DDPG tutorial](https://docs.pytorch.org/rl/stable/tutorials/multiagent_competitive_ddpg.html).

## Common Misconceptions

- Multiagent modeling is not only game theory.
- More agents can change the information structure, not just the size of the problem.

## Related Concepts

- [Sequential Decision Analytics Index](../index.md)
- [Policy](../model-elements/policy.md)
- [Uncertainty Modeling](../concepts/uncertainty-modeling.md)
