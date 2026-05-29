# Plan

## Current Phase

**Current Phase:** None - all phases complete

**Status:** complete

**Next Phase:** None

**Approval Gate:** No further roadmap phase.

The discovery runtime migration is complete. Production discovery now uses
Deep Agents for agent orchestration and the repo-owned candidate harness for
generated candidate work. The retired orchestration and candidate-CLI paths,
including their historical readers, tests, scripts, and operator docs, are no
longer part of the working-tree contract.

## Active Discovery Contract

- Deep Agents is the only configured production agent runtime.
- The candidate workspace boundary is owned by
  `src/inventory_lab/discovery/candidate_workspace_contract.py` and implemented
  by `src/inventory_lab/discovery/deep_agents_candidate_harness.py`.
- Discovery workflow configuration lives under `configs/discovery/deep_agents/`.
- Discovery documentation guardrails live in `scripts/check_discovery_docs.py`.
- Agent runtime and candidate-harness config are validated by
  `src/inventory_lab/config/discovery.py`.
- Search, validation, and promotion seed split wiring remains under
  `configs/discovery/seeds/`.

## Required Reads For Agent Work

- `docs/agent_governance.md`
- `README.md`
- `docs/README.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `docs/researcher_ui_contract.md`
- `docs/config_schema.md`
- `docs/math_appendix.md`
- `docs/simulator_tests.md`
- `docs/training_rules.md`
- `configs/runtime/compute.yaml`
- `configs/discovery/baseline.yaml`
- `configs/discovery/deep_agents/`
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/discovery/agent_runtime.py`
- `src/inventory_lab/discovery/deep_agents_runner.py`
- `src/inventory_lab/discovery/deep_agents_tools.py`
- `src/inventory_lab/discovery/deep_agents_candidate_harness.py`
- `src/inventory_lab/discovery/candidate_workspace_contract.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/contract_check.py`

## Validation

Use evidence proportional to the change. For runtime and docs closeout work,
prefer:

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_discovery_deep_agents_config.py tests/regression/test_discovery_candidate_harness.py tests/regression/test_discovery_contract_check.py tests/regression/test_agent_governance_docs.py -q
uv run python -m ruff check src/inventory_lab/config/discovery.py src/inventory_lab/discovery/models.py src/inventory_lab/discovery/contract_check.py tests/regression/test_discovery_contract_check.py tests/regression/test_agent_governance_docs.py scripts/check_discovery_docs.py
```
