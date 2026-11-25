# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify backend invocation renders agent context and preserves process work."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from inventory_arena.config import ACPSubagentConfig
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.subagents.backends.acp import ACPSubagentBackend
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.protocol import SubagentTurnResult
from inventory_arena.services.subagents.models import SubagentJob


def _acp_backend(name: str = "developer") -> ACPSubagentBackend:
    """Create a disconnected agent backend for prompt rendering checks."""
    return ACPSubagentBackend(
        name=name,
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Run a project task",
    )


def test_acp_invoke_builds_developer_context_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raw user instructions stay persisted while each invocation adds context."""
    backend = _acp_backend()
    job = SubagentJob(
        subagent="developer",
        thread_id="session-1",
        prompt="Train a simple policy.",
        launch_metadata={
            "experiment_stage": "DEVELOP",
            "experiment_id": "experiment-1",
            "run_dir": "runs/simple-policy",
            "src_dir": "src/simple-policy",
            "plan_path": "plans/simple-policy.md",
            "report_path": "reports/simple-policy.md",
        },
    )
    result = SubagentTurnResult(thread_id="session-1", state="completed", output="Finished")
    prompt = AsyncMock(return_value=result)
    monkeypatch.setattr(ACPSubagentBackend, "prompt", prompt)

    assert asyncio.run(backend.invoke(job)) == result
    assert asyncio.run(backend.invoke(job)) == result

    first, second = prompt.await_args_list
    assert first == second
    thread_id, message = first.args
    assert thread_id == job.thread_id
    assert message.startswith("You are a developer agent working for Inventory Agent.\n")
    assert f"Your persisted Arena job ID is {job.run_id}." in message
    assert "Experiment ID: experiment-1" in message
    assert "Run directory: runs/simple-policy" in message
    assert "Source directory: src/simple-policy" in message
    assert "Plan: plans/simple-policy.md" in message
    assert "Report: reports/simple-policy.md" in message
    assert "Write the full experiment report to reports/simple-policy.md." in message
    assert "Publish the final model and all files required to load it at runs/simple-policy/policy-bundle." in message
    assert "do not use symlinks" in message
    assert message.count("Your persisted Arena job ID") == 1
    assert message.count(job.prompt) == 1
    assert job.prompt == "Train a simple policy."


def test_acp_invoke_preserves_direct_job_header(monkeypatch: pytest.MonkeyPatch) -> None:
    """Jobs without experiment metadata retain the original developer wrapper."""
    backend = _acp_backend()
    job = SubagentJob(subagent="developer", thread_id="session-1", prompt="Inspect this project.")
    prompt = AsyncMock()
    monkeypatch.setattr(ACPSubagentBackend, "prompt", prompt)

    asyncio.run(backend.invoke(job))

    prompt.assert_awaited_once_with(
        "session-1",
        "You are a developer agent working for Inventory Agent.\n"
        f"Your persisted Arena job ID is {job.run_id}.\n\nInspect this project.",
    )


def test_acp_invoke_receives_ordered_conversation_with_authors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every worker sees the same user, worker, and judge conversation."""
    backend = _acp_backend()
    messages = [
        ConversationMessage(author="user", content="Train a simple policy."),
        ConversationMessage(author="developer", content="The first model is exported."),
        ConversationMessage(author="judge", content="Please improve its validation score."),
        ConversationMessage(author="user", content="Keep the model small."),
    ]
    job = SubagentJob(subagent="developer", thread_id="session-1", messages=messages)
    prompt = AsyncMock()
    monkeypatch.setattr(ACPSubagentBackend, "prompt", prompt)

    asyncio.run(backend.invoke(job))

    rendered = prompt.await_args.args[1]
    expected_history = "\n\n".join(f"{message.author}:\n{message.content}" for message in messages)
    assert f"Experiment conversation, oldest first:\n\n{expected_history}" in rendered
    assert job.messages == messages
    assert job.prompt == ""


@pytest.mark.parametrize("stage", ["DEVELOP", "EVALUATE", None])
def test_acp_invoke_follows_the_job_stage_for_any_backend_name(
    stage: str | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage instructions follow the job's saved stage, never the configured backend name."""
    backend = _acp_backend(name="policy-worker")
    job = SubagentJob(
        subagent="policy-worker",
        thread_id="session-1",
        prompt="Inspect this project.",
        launch_metadata={"run_dir": "runs/candidate", **({} if stage is None else {"experiment_stage": stage})},
    )
    prompt = AsyncMock()
    monkeypatch.setattr(ACPSubagentBackend, "prompt", prompt)

    asyncio.run(backend.invoke(job))

    message = prompt.await_args.args[1]
    assert message.startswith("You are a policy-worker agent")
    assert ("Publish the final model" in message) == (stage == "DEVELOP")
    assert "runs/candidate" in message


def test_evaluation_invoke_uses_saved_request_without_rebuilding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Request whitespace and attempt identity reach execution unchanged."""
    backend = EvaluationProcessBackend()
    saved_request = '{\n  "request_id": "saved-attempt", "runner": ["the-saved-runner"]\n}\n'
    job = SubagentJob(
        subagent="evaluator",
        thread_id="evaluation-1",
        prompt=saved_request,
        messages=[ConversationMessage(author="user", content="This history must not become a shell argument.")],
        launch_metadata={"run_dir": "runs/a-different-candidate"},
    )
    result = SubagentTurnResult(thread_id="evaluation-1", state="completed", output="{}")
    prompt = AsyncMock(return_value=result)
    monkeypatch.setattr(EvaluationProcessBackend, "prompt", prompt)

    assert asyncio.run(backend.invoke(job)) == result

    prompt.assert_awaited_once_with("evaluation-1", saved_request)
    assert job.prompt == saved_request


@pytest.mark.parametrize("backend", [_acp_backend(), EvaluationProcessBackend()])
def test_backend_invoke_requires_saved_thread(
    backend: ACPSubagentBackend | EvaluationProcessBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incomplete jobs fail before an agent or evaluator can receive work."""
    job = SubagentJob(subagent=backend.name, prompt="Saved task")
    prompt = AsyncMock()
    monkeypatch.setattr(type(backend), "prompt", prompt)

    with pytest.raises(ValueError, match="has no thread ID"):
        asyncio.run(backend.invoke(job))

    prompt.assert_not_awaited()
