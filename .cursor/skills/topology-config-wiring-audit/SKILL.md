---
name: topology-config-wiring-audit
description: Audit a compiled network and its companion YAMLs for consistency before runtime. Use when adding or editing files under configs/networks, configs/experiments, demand, lead times, costs, or policies for larger or more complex topologies.
---

# Topology Config Wiring Audit

## Purpose

Use this skill to verify that a network is not only valid in isolation, but also correctly wired into the full experiment.

This skill is for catching the class of failures where:
- CSVs look valid
- YAMLs load individually
- runtime still fails because the graph and configs disagree

## Read First

Read these before auditing:
- `docs/agent_governance.md`
- `docs/config_schema.md`
- `docs/data_contract.md`
- `configs/networks/COMPILED_GRAPH_SPEC.md`
- `src/inventory_lab/config/experiment.py`

If the network is scaled or newly added, also read:
- `PLAN.md`
- `tests/unit/test_config.py`
- `tests/performance/test_ts1_structure.py`
- `tests/performance/test_ts2_structure.py` when present

## When To Use

Use this skill when changing:
- `configs/networks/<name>/`
- `configs/experiments/*.yaml`
- `configs/demand/*.yaml`
- `configs/lead_times/*.yaml`
- `configs/costs/*.yaml`
- `configs/policies/*.yaml`

## Audit Checklist

### Network Directory

Confirm the compiled network directory has the required CSV set expected by `COMPILED_GRAPH_SPEC.md`.

Check:
- node IDs are stable and unique
- edge IDs are stable and unique
- endpoints reference valid nodes
- SKU references are valid
- capacity membership rows reference valid pools and edges

### Graph Dimensions

Establish the intended dimensions:
- `N`
- `E`
- `K`
- `N_ret`
- `|F|`

Call out whether they are unchanged, intentionally changed, or uncertain.

### Lead-Time Coverage

Verify every lane type used by the compiled graph is covered by the lead-time config.

Do not stop at "the YAML has valid group names".
Also ask:
- does every graph lane type map to a lead-time group?
- are overrides using valid edge IDs?
- is `L_max` still sensible for the scaled network?

### Demand Coverage

Verify demand config matches retailer structure.

Check:
- every retailer requiring demand is covered
- no non-retailer nodes appear in retailer demand sections
- SKU coverage matches intended stocking assumptions
- the demand layout is plausible for the network size

### Cost Coverage

Verify the cost config matches the graph and node names.

Check:
- node names referenced in holding or fixed-order sections exist
- retailer shortage or lost-sales entries align with retailer nodes
- edge or lane-specific costs refer to valid graph entities
- no topology-specific assumptions are hardcoded outside config

### Policy Coverage

Verify the baseline policy config matches controllable nodes and SKUs.

Check:
- node names exist in the graph
- per-node or per-SKU sections target valid entities
- no retailer/DC/warehouse mix-up exists
- `(s, S)` assumptions still make sense for the topology tiering

### Experiment Composition

Verify the experiment YAML references the intended network and companion YAMLs.

Check:
- the composed experiment points to the right network directory
- the scaled scenario has a full experiment manifest, not just piecemeal sub-configs
- execution intent is clear and not misleading

## Required Output

Summarize findings under:
- critical mismatches
- likely runtime failures
- suspicious assumptions
- safe items

For each mismatch, name:
- the graph side
- the YAML side
- the likely failure mode

## Stop Conditions

Stop and escalate if:
- a lane type appears in the graph with no lead-time coverage
- demand cardinality does not match retailers
- policy or cost sections reference nodes not present in the graph
- the experiment manifest is missing or clearly inconsistent
- the topology appears partially encoded in code instead of config

## Repo-Specific Rule

Configuration defines the model in this repo.
Do not "paper over" graph/config mismatches in runtime code.
Fix the source config or validator instead.
