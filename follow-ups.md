# Follow-ups

## Baseline Formatter Cleanup

`uv run python -m ruff format --check src/ tests/` still reports formatter drift in untouched baseline files:

- `src/inventory_lab/config/compute.py`
- `src/inventory_lab/discovery/context_pack.py`
- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/planning.py`
- `src/inventory_lab/discovery/task_packets.py`
- `tests/regression/test_agent_governance_docs.py`
- `tests/unit/test_config.py`

Follow-up: handle this in a dedicated formatting-only cleanup so it stays separate from the discovery console implementation.

## Manual Live UI Smoke Evidence

Manual live UI smoke evidence was not recorded for the discovery console because `inf_key` was unavailable and GPU-visible hardware was not present in the working environment. OpenCode was detected at `/opt/homebrew/bin/opencode`.

Follow-up: rerun the manual live UI smoke after NAT/OpenCode credentials, including `inf_key`, and GPU-visible hardware are available.

