"""Tests for the independent ACP judge's review contract."""

from __future__ import annotations

from pathlib import Path

from inventory_agent import config
from inventory_agent.agent.prompts import build_judge_system_prompt


def test_judge_prompt_includes_worker_capabilities_and_paths(tmp_path: Path) -> None:
    """The prompt preserves evidence-based review and declares a single JSON decision."""
    runtime_config = config.get_config()
    requested_cwd = tmp_path / "requested"
    prompt = build_judge_system_prompt(tmp_path, runtime_config.subagents, requested_cwd)

    assert prompt.startswith("# Inventory Agent Experiment Judge")
    assert "## Configured Subagents" in prompt
    assert "developer (development assistant" in prompt
    assert str(tmp_path) in prompt and str(requested_cwd) in prompt
    normalized = " ".join(prompt.split())
    assert "Do not assess the quality of the code" in normalized
    assert "Do not reject completed work because you would have done it differently" in normalized
    assert "full numeric values" in normalized
    assert "millions" in normalized
    assert "call Arena MCP tools, dispatch agents yourself, or edit project files" in normalized
    assert "Cancel after repeated redispatches fail to make meaningful progress" in normalized
    assert "JSON" in prompt
    assert "plan_markdown" in prompt and "report_markdown" in prompt and "metric_definitions" in prompt
    for action in ("dispatch", "finish", "cancel", "block"):
        assert f'"{action}"' in prompt
    assert "Do not return a JSON decision" not in prompt
    assert "successfully calling exactly one lifecycle tool" not in normalized
    assert "## Experiment Management" not in prompt
