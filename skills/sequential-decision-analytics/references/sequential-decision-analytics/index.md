---
topic_index:
  - "[[frameworks/index|Frameworks Index]]"
  - "[[model-elements/index|Model Elements Index]]"
  - "[[applications/index|Applications Index]]"
  - "[[concepts/index|Concepts Index]]"
  - "[[policy-classes/index|Policy Classes Index]]"
  - "[[problem-classes/index|Problem Classes Index]]"
  - "[[algorithms/index|Algorithms Index]]"
---

# Sequential Decision Analytics Index

## Summary

Sequential decision analytics is a framework for designing agents that take actions over time to optimize a long-run objective. This root node routes through the Markdown decision-policy graph; use it as an entry point, not as a complete article.

The corpus connects [model-first sequential decision formulation](./frameworks/model-first-then-solve.md), [policy classes](./policy-classes/index.md), [method communities](./problem-classes/index.md), and application anchors such as [inventory control](./applications/inventory-control.md) for supply chain replenishment policy research.

## Topic Indices

- [Frameworks Index](./frameworks/index.md)
- [Model Elements Index](./model-elements/index.md)
- [Applications Index](./applications/index.md)
- [Concepts Index](./concepts/index.md)
- [Policy Classes Index](./policy-classes/index.md)
- [Problem Classes Index](./problem-classes/index.md)
- [Algorithms Index](./algorithms/index.md)

## The 5 Components

Every [sequential decision problem](./model-elements/sequential-decision-problem.md) can be described with five modeling elements. The [policy](./model-elements/policy.md) is the decision rule that uses these elements to choose actions over time.

- [State](./model-elements/state-variable.md) - everything the agent knows at decision time, such as inventory levels, prices, forecasts, queue depths, or learned beliefs.
- [Decision](./model-elements/decision-variable.md) - the action chosen by the policy, such as order quantity, allocation, price, treatment, dispatch, or hold.
- [Exogenous Information](./model-elements/exogenous-information.md) - new information arriving from outside the system, such as demand, weather, lead-time arrivals, market prices, or updated forecasts.
- [Transition](./model-elements/transition-function.md) - how the state evolves after a decision is made and new information arrives.
- [Objective](./model-elements/objective-function.md) - what the process is maximizing or minimizing over time, including reward, cost, risk, service, and terminal effects.

## The 4 Policy Classes

### PFA - Policy Function Approximation

A [policy function approximation](./policy-classes/policy-function-approximation.md) is a direct mapping from state to action. A lookup table, threshold rule, linear rule, neural network, or feasibility-wrapped function learns or encodes `policy(state) -> decision`. The policy itself is the artifact, with no explicit downstream value estimate needed inside the decision rule.

Examples include neural policies, behavior cloning, policy-gradient actors, contextual reorder rules, and simple lookup-table policies. Actor-critic methods combine this class with a learned value estimate.

### CFA - Cost Function Approximation

A [cost function approximation](./policy-classes/cost-function-approximation.md) uses known domain structure with tunable parameters, penalties, or proxy costs. The policy form is fixed by modeling judgment, and optimization searches for parameter values that perform well under simulation or sampled scenarios.

Examples include `(s, S)` inventory policies, newsvendor-style replenishment rules, parametric reorder rules, safety-stock penalties, and solver objectives tuned by [stochastic search](./problem-classes/stochastic-search.md).

### VFA - Value Function Approximation

A [value function approximation](./policy-classes/value-function-approximation.md) estimates the expected downstream value or cost of a state, post-decision state, or state-action pair. Decisions are then made by choosing the action that leads to the best immediate contribution plus estimated future value.

Examples include [approximate dynamic programming](./algorithms/approximate-dynamic-programming.md), [Q-learning](./algorithms/q-learning.md), fitted value iteration, and [temporal difference learning](./algorithms/temporal-difference-learning.md).

### LA - Lookahead Policy

A [direct lookahead policy](./policy-classes/direct-lookahead-policy.md) solves an approximate future problem at each decision point, implements the first decision, observes new information, and replans. Offline training is not required, but inference-time computation can be substantial.

Examples include [model predictive control](./policy-classes/model-predictive-control.md), tree search, [stochastic programming](./problem-classes/stochastic-programming.md), robust lookahead, and scenario-based planning with a [sampled model](./concepts/sampled-model.md).

## Combining Policy Classes

Policies can be layered. A powerful supply chain pattern is:

```text
LA outer loop + VFA terminal cost
```

The lookahead policy simulates or optimizes over a short horizon where the model is accurate and cheap. The value function estimates long-run cost beyond that horizon, avoiding the need to simulate to the end of every episode while still accounting for downstream consequences.

Other hybrids are also common: a CFA can tune the penalties inside a lookahead model, a PFA can propose candidate actions for a lookahead search, and actor-critic reinforcement learning combines a direct policy with a learned value estimate.

## How To Choose

Do not pick a policy class first and force the problem to fit it. Start with the [model-first route](./frameworks/model-first-then-solve.md), build the simplest viable policy, benchmark it, and add complexity only in response to a diagnosed failure mode.

1. Start with the simplest policy that works, often a PFA or CFA.
2. Benchmark it against inventory baselines under shared [Monte Carlo simulation](./concepts/monte-carlo-simulation.md) scenarios.
3. Identify where it fails.
4. Match the failure mode to the policy class that addresses it.

| Failure Mode | Try |
|---|---|
| Wrong action given current state | [Direct Lookahead Policy](./policy-classes/direct-lookahead-policy.md) |
| Cannot see far enough ahead | [Value Function Approximation](./policy-classes/value-function-approximation.md) or LA + VFA hybrid |
| Ignores known domain structure | [Cost Function Approximation](./policy-classes/cost-function-approximation.md) |
| Simulation is too expensive to generate enough experience | [Value Function Approximation](./policy-classes/value-function-approximation.md) or [Cost Function Approximation](./policy-classes/cost-function-approximation.md) |
| Needs very fast online decisions after training or tuning | [Policy Function Approximation](./policy-classes/policy-function-approximation.md) or [Cost Function Approximation](./policy-classes/cost-function-approximation.md) |

Complexity should be added because a policy has failed in a specific, measured way, not because a method is fashionable.
