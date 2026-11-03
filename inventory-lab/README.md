# Inventory Lab

Python package for multi-echelon, multi-SKU inventory simulation,
Gymnasium-compatible environments, and Monte Carlo evaluation. Heuristic
policies run directly; learned policies can train through TorchRL.

- [Install and run a baseline](../docs/lab/getting-started.md)
- [Use the environment](../docs/lab/environment.md)
- [Implement a policy](../docs/lab/policies.md)
- [Train a policy](../docs/lab/training.md)
- [Explore policy examples](../examples/README.md)
- [Evaluate policies](../docs/lab/evaluation.md)
- [Create a scenario](../docs/lab/scenarios.md)
- [API reference](../docs/lab/reference.md) and [simulator mathematics](../docs/lab/mathematics.md)

The simulator owns transitions, feasibility, costs, rewards, and KPIs. Immutable
scenario bundles own simulator configuration; callers supply runtime, policies,
protocols, tracking, and output routing separately.

For source development, see [Contributing](../CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).

## Packaged scenario

`constrained_economic_sku_classes` is the only built-in scenario. Its complete
network, capacity calendar, economics, demand, and initial state ship with the
package; no preparation script is required.

```python
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components

components = load_scenario_components(DEFAULT_SCENARIO_ID, device="cpu")
```

See the [bundle assumptions](inventory_lab/scenarios/constrained_economic_sku_classes/README.md).
