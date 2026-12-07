# Inventory Lab

**NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Inventory Lab is the simulation and evaluation component of the
[Inventory Simulation and Optimization Blueprint](../README.md). Its Python
package provides multi-echelon, multi-SKU inventory simulation,
Gymnasium-compatible environments, and Monte Carlo evaluation. Heuristic
policies run directly; learned policies can train through TorchRL.

In plain language, a policy decides how much of each product to send from
suppliers through distribution centers to stores. The simulator tests the cost
and service consequences when demand and shipment times vary. Start with the
[inventory concepts guide](../docs/lab/getting-started.md#inventory-concepts)
for terms such as SKU, multi-echelon, lead time, and dispatch capacity.

- [Install and run a baseline](../docs/lab/getting-started.md)
- [Use the environment](../docs/lab/environment.md)
- [Implement a policy](../docs/lab/policies.md)
- [Train a policy](../docs/lab/training.md)
- [Walk through recorded experiments with Arena](../examples/README.md)
- [Evaluate policies](../docs/lab/evaluation.md)
- [Create a scenario](../docs/lab/scenarios.md)
- [API reference](../docs/lab/reference.md) and [simulator mathematics](../docs/lab/mathematics.md)

The simulator owns transitions, feasibility, costs, rewards, and KPIs. Immutable
scenario bundles own simulator configuration; callers supply runtime, policies,
protocols, tracking, and output routing separately.

For source development, see [Contributing](../CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).

## Portable policy evaluation

Evaluate an exported `policy.py` module and its inference assets independently
of training. See the [evaluation guide](../docs/lab/evaluation.md#explicit-portable-bundle-evaluation)
for the CLI, policy interface, and Arena handoff requirements.

## Packaged scenario

`constrained_economic_sku_classes` is the only built-in scenario. Its complete
network, capacity calendar, economics, demand, and initial state ship with the
package; no preparation script is required.

```python
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components

components = load_scenario_components(DEFAULT_SCENARIO_ID, device="cpu")
```

See the [bundle assumptions](inventory_lab/scenarios/constrained_economic_sku_classes/README.md).
