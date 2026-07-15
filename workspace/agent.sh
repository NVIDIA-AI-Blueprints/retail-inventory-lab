#!/usr/bin/env bash

set -euo pipefail

agent_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$agent_root/.." && pwd)"
work_dir="$agent_root/work"

export AGENT_ROOT="$agent_root"
mkdir -p "$work_dir"
cd "$work_dir"

project_state_root="$(
    uv run --project "$repo_root/agent" python -c \
        'from inventory_lab_assistant.config import PROJECT_STATE_ROOT; print(PROJECT_STATE_ROOT)'
)"

for registry in experiments subagents; do
    fixture="$agent_root/fixtures/$registry/cache.db"
    destination="$project_state_root/$registry/cache.db"
    if [[ -f "$fixture" && ! -f "$destination" ]]; then
        cp "$fixture" "$destination"
    fi
done

exec uv run --project "$repo_root/agent" inventory-lab-assistant "$@"
