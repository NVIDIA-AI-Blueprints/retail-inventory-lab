# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the complete judge system prompt."""

from __future__ import annotations

from pathlib import Path

from inventory_arena import config
from inventory_arena.agent.prompts import build_judge_system_prompt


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
    assert "developer (development assistant" in prompt
    assert str(tmp_path) in prompt
    assert str(requested_cwd) in prompt
    normalized_prompt = " ".join(prompt.split())
    assert "use `read_file` to read the experiment plan" in normalized_prompt
    assert "call `list_experiment_metrics`" in normalized_prompt
    assert "resulting experiment report" in normalized_prompt
    assert "Do not assess the quality of the code" in normalized_prompt
    assert "Do not reject completed work because you would have done it differently" in normalized_prompt
    assert "persisted evaluation receipt" in normalized_prompt
    assert "JSON final response" in normalized_prompt
    assert "full numeric values" in normalized_prompt
    assert "do not edit project files" in normalized_prompt
    assert "Cancel after repeated redispatches fail to make meaningful progress" in normalized_prompt
    assert "During every review, call exactly one lifecycle tool:" in normalized_prompt
    assert "Make no further tool calls." in normalized_prompt
    assert "finish_experiment" in prompt
    assert "`dispatch_experiment`" in prompt
    assert 'subagent="developer"' in prompt
    assert 'subagent="evaluator"' in prompt
    assert "Every dispatched agent receives the saved conversation" in normalized_prompt
    assert "Use the optional `message` on `dispatch_experiment`" in normalized_prompt
    assert "developer must run and document its own native development evaluation" in normalized_prompt
    assert "Development seeds must be separate from the reserved official protocol" in normalized_prompt
    assert "executes outside the developer job after it finishes" in normalized_prompt
    assert "Only its official receipt may supply final Arena metrics" in normalized_prompt
    assert "without training, tuning, or modifying it" in normalized_prompt
    assert "Evaluation uses explicit code execution without an agent or model" in normalized_prompt
    assert "configured project runner" in normalized_prompt
    assert '`experiment_id` and `subagent="evaluator"`' in normalized_prompt
    assert "`<experiment.run_dir_path>/policy-bundle`" in normalized_prompt
    assert "`policy.py` defining `load_policy(bundle_dir)`" in normalized_prompt
    assert "For the installed Inventory Lab adapter" in normalized_prompt
    assert "Other tools define their own folder contents and artifact shapes" in normalized_prompt
    assert "two absolute arguments: the experiment run and source directories" in normalized_prompt
    assert "`metadata.settings`" in normalized_prompt
    assert "`inputs`" not in prompt
    assert "project's root `evaluation/` directory" in normalized_prompt
    assert "`evaluation/run.sh`" in normalized_prompt
    assert "supply scenario, horizon, runtime, or protocol settings per experiment" in normalized_prompt
    assert "No separate evaluator configuration file is required" in normalized_prompt
    assert "Do not select an input path" in normalized_prompt
    assert "independently hashes the evaluation directory and candidate files" in normalized_prompt
    assert "the backend does not interpret candidate files" in normalized_prompt
    assert "inventory_lab.evaluation" not in prompt
    assert "policy_bundle" not in prompt
    assert "config_path" not in prompt
    assert "dispatch_experiment_development" not in prompt
    assert "dispatch_experiment_evaluation" not in prompt
    assert "does not need to copy the receipt's final numbers" in normalized_prompt
    assert "cancel_experiment" in prompt
    assert "block_experiment" in prompt
    assert '"report_markdown"' not in prompt
    assert "## Experiment Management" not in prompt
