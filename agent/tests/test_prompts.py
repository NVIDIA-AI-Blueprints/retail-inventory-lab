"""Tests for complete role-specific system prompts."""

from __future__ import annotations

from pathlib import Path

from inventory_agent import config
from inventory_agent.agent.prompts import (
    build_judge_system_prompt,
    build_manager_system_prompt,
)
from inventory_agent.config import APIConfig
from inventory_agent.services.experiments import ExperimentStatus


def test_manager_prompt_includes_service_guidance() -> None:
    """Manager prompt construction replaces service middleware injection."""
    runtime_config = config.get_config()

    prompt = build_manager_system_prompt(
        runtime_config.subagents,
        APIConfig(host="0.0.0.0", port=9123),
    )

    assert "## Experiment Management" in prompt
    assert "## Subagent Service" in prompt
    assert "## Judge Inbox Recovery" in prompt
    assert "## Dashboard and API" in prompt
    assert "Dashboard: http://127.0.0.1:9123/" in prompt
    assert "After the first experiment, `parent_id` is required" in prompt
    assert "Keep the experiment in DRAFT until the user approves" in prompt
    assert "return control to the user without waiting, polling" in prompt
    assert "Do not repeatedly call status tools while a job is running" in " ".join(prompt.split())
    for status in ExperimentStatus:
        assert f"- {status.value}: {status.description}" in prompt
    for tool_name in (
        "list_experiments",
        "get_experiment",
        "get_experiment_activity",
        "create_experiment",
        "update_experiment",
        "pause_experiment",
        "cancel_experiment",
        "dispatch_experiment_research",
        "dispatch_experiment_development",
        "continue_experiment_job",
        "list_subagent_jobs",
        "get_subagent_job",
        "stop_subagent",
    ):
        assert f"`{tool_name}`" in prompt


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
