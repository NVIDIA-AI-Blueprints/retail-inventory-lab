# Documentation

Inventory Lab is organized around agent-driven policy discovery. Agents bring or
generate a supply-chain topology, Inventory Lab compiles it into a Network Graph
and simulator, TorchRL supplies the training framework, and policies are
evaluated against simulator-owned costs, rewards, and KPIs.

Start with the top-level [`README.md`](../README.md) for the project overview
and shared responsibility model.

## Inventory Lab

- [Lab documentation](lab/README.md) - installation, direct environment use,
  networks, scenarios, configuration, and simulator semantics.

## Inventory Agent

- [Inventory Agent documentation](agent/README.md) - installation, CLI usage, VS Code,
  configuration, architecture, experiment lifecycle, ACPx, and scheduling.

## Policy Discovery

- [Inventory Agent manager skill](../agent/src/project_template/.agents/skills/inventory-agent-manager/SKILL.md) -
  manager role, delegation boundaries, task routing, and Arena lifecycle and
  recovery procedures.
- [Inventory policy development skill](../agent/src/project_template/.agents/skills/inventory-policy-development/SKILL.md) -
  agent-facing policy design, training, portability, validation, and comparison
  standards.
- [Sequential decision analytics skill](../agent/src/project_template/.agents/skills/sequential-decision-analytics/SKILL.md) -
  concepts, algorithms, and graph navigation for experiment design.

## Testing

- [`../inventory-lab/tests/README.md`](../inventory-lab/tests/README.md) - test tiers, acceptance groups,
  simulator invariants, and closeout guidance for agents changing behavior.
