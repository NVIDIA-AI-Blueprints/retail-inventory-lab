# Documentation

Inventory Lab is organized around agent-driven policy discovery. Agents bring or
generate a supply-chain topology, Inventory Lab compiles it into a Network Graph
and simulator, TorchRL supplies the training framework, and policies are
evaluated against simulator-owned costs, rewards, and KPIs.

Start with the top-level [`README.md`](../README.md) for installation and the
shared responsibility model.

## Configuration

- [`config_schema.md`](config_schema.md) - experiment YAML and sub-config
  contracts for scenarios, simulator scale, training, evaluation, and tracking.

## Simulator Contract

- [`math_appendix.md`](math_appendix.md) - formal MDP, simulator state/action
  semantics, transition order, cost equations, rewards, constraints, and tensor
  shapes.

## Policy Discovery And Training

- [`inventory_lab_assistant_architecture.md`](inventory_lab_assistant_architecture.md) -
  system architecture for Inventory Lab Assistant frontends, manager loop,
  services, registries, and external subagents.
- [`agent_experiment_process.md`](agent_experiment_process.md) - lifecycle,
  state transitions, jobs, artifacts, and report expectations for agent-run
  experiments.
- [Self-evolving assistant skill](../agent/src/skills/self-evolving-assistant/SKILL.md) -
  rules for turning durable experiment, workflow, and user-feedback lessons into
  reusable assistant skills.
- [Inventory policy training rules](../agent/src/skills/inventory-policy-discovery/references/training-rules.md) -
  agent-facing rules for RL integration, observation/action design, PPO scope,
  logging, reproducibility, and training.
- [`agent_acpx.md`](agent_acpx.md) - running Inventory Lab Assistant through
  acpx and the Agent Client Protocol.
- [`agent_vscode.md`](agent_vscode.md) - running and debugging the built-in
  Inventory Lab Assistant from VS Code.
- [`scheduling_agent_runs.md`](scheduling_agent_runs.md) - scheduling one-shot
  assistant prompts with cron or systemd timers.

## Testing

- [`../tests/README.md`](../tests/README.md) - test tiers, acceptance groups,
  simulator invariants, and closeout guidance for agents changing behavior.
