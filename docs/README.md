# Documentation Index

## Core Project References

- `agent_governance.md` - canonical agent workflow, simulator boundaries, and
  validation rules.
- `math_appendix.md` - formal MDP, simulator state/action semantics, transition
  order, and cost equations.
- `config_schema.md` - validated configuration design and schema guidance.
- `data_contract.md` - node/SKU mappings, supplier model, and broadcasting
  rules.
- `simulator_tests.md` - testing layers and simulator acceptance guidance.
- `training_rules.md` - RL integration, PPO scope, observation/action rules.
- `agent_roles_and_routing.md` - canonical agent policy, remote model routing,
  Deep Agents production boundaries, and historical compatibility notes.
- `multi-agent-architecture.md` - Deep Agents architecture, legacy
  compatibility appendix, diagrams, artifact schemas, and CLI/config
  integration notes.
- `researcher_ui_contract.md` - UI Phase 0 contract for the researcher cockpit,
  artifact inventory, seed redaction, audit records, and dashboard reuse.

## Operations And Analysis

- `multi_node.md` - multi-node DDP launch, shared filesystem, and NCCL runbook.
- `future-work.md` - deferred validation, modeling, performance, policy tuning,
  observation, and regularization follow-ups.
- `mlflow-instructions.md` - MLflow usage notes.
- `overhead-analysis.md` - TS2 memory diagnostic and minibatch-generator fix
  notes.

## Algorithmic Discovery

Compact paper distillations and operating guidance for algorithm-discovery
workflows live in `algorithmic-discovery/`:

- `algorithmic-discovery/alphaevolve.md`
- `algorithmic-discovery/barbarians-gate.md`
- `algorithmic-discovery/ai-research-automation.md`
- `algorithmic-discovery/discovery-subsystem.md` - canonical discovery
  subsystem contract, including the runtime-neutral candidate workspace,
  Deep Agents candidate harness, candidate metadata, evaluator artifacts, seed
  policy, TS1/TS2 targets, and promotion rules.

## Researcher UI

- `researcher_ui_contract.md` - product contract for read-only artifact
  browsing, dashboard integration, launch previews, agent action cards,
  promotion review, and ops telemetry.
- `../src/inventory_lab/researcher_ui/` - Phase 1 read-only artifact browser
  implementation for discovery and dashboard-ready evaluation artifacts.
