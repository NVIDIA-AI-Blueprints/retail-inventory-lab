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
    normalized_prompt = " ".join(prompt.split())
    assert "use the `read_file` tool to read the experiment plan" in normalized_prompt
    assert "resulting experiment report at `report_md_path`" in normalized_prompt
    assert "Do not assess the quality of the code" in normalized_prompt
    assert "Do not reject completed work because you would have done it differently" in normalized_prompt
    assert "obtain every reported KPI value from the Inventory Lab experiment report" in normalized_prompt
    assert "do not infer KPI values from the chat log" in normalized_prompt
    assert "do not edit project files" in normalized_prompt
    assert "Repeated failures should result in blocking the experiment" in normalized_prompt
    assert "Every action object uses an `action` discriminator, never `type`" in prompt
    assert '{"rationale": "...", "action": {...}}' in prompt
    assert "Never return an action object directly" in normalized_prompt
    assert '"action": "finalize"' in prompt
    assert '"report_markdown"' not in prompt
    assert '"cvar_95_total_cost"' in prompt
    assert "the pipeline uses that persisted file" in normalized_prompt
    assert "## Experiment Management" not in prompt
