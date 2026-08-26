"""Tests for the complete judge system prompt."""

from __future__ import annotations

from pathlib import Path

from inventory_agent import config
from inventory_agent.agent.prompts import build_judge_system_prompt


def test_judge_prompt_includes_worker_capabilities_and_paths(tmp_path: Path) -> None:
    """Judge prompt construction owns its static and configured context."""
    runtime_config = config.get_config()
    requested_cwd = tmp_path / "requested"

    prompt = build_judge_system_prompt(
        tmp_path,
        runtime_config.subagents,
        requested_cwd,
    )

    assert prompt.startswith("# Inventory Agent Experiment Judge")
    assert "## Configured Subagents" in prompt
    assert "Do not dispatch a disabled role" in prompt
    assert str(tmp_path) in prompt
    assert str(requested_cwd) in prompt
    assert "return plan changes as structured `update_plan` actions" in prompt
    assert "Return an empty action list when no mutation or intervention is needed" in " ".join(prompt.split())
    assert "Every action object uses an `action` discriminator, never `type`" in prompt
    assert '{"rationale": "...", "actions": [...]}' in prompt
    assert "Never return an action object directly" in " ".join(prompt.split())
    assert '"action": "finalize"' in prompt
    assert '"cvar_95_total_cost"' in prompt
    assert "make at most one `read_file` call" in " ".join(prompt.split())
    assert "## Experiment Management" not in prompt
