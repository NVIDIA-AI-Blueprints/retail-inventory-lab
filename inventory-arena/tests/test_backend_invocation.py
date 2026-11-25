# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify backend invocation renders agent instructions and preserves process work."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, call

import pytest

from inventory_arena.config import ACPSubagentConfig
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.subagents.backends.acp import ACPSubagentBackend
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.protocol import SubagentTurnResult
from inventory_arena.services.subagents.models import SubagentJob
from inventory_arena.services.subagents.prompts import build_subagent_prompt


def _acp_backend() -> ACPSubagentBackend:
    """Create a disconnected agent backend for invocation checks."""
    return ACPSubagentBackend(
        name="developer", config=ACPSubagentConfig(type="acp", command="agent"), description="Run a project task",
    )


def test_acp_invoke_prompts_with_the_instructions_built_from_the_saved_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every invocation renders the saved job afresh, so retries never wrap or change it."""
    backend = _acp_backend()
    job = SubagentJob(
        subagent="developer",
        thread_id="session-1",
        messages=[ConversationMessage(author="user", content="Train a simple policy.")],
        launch_metadata={"experiment_stage": "DEVELOP", "experiment_id": "experiment-1", "run_dir": "runs/a"},
    )
    saved = job.model_copy(deep=True)
    result = SubagentTurnResult(thread_id="session-1", state="completed", output="Finished")
    prompt = AsyncMock(return_value=result)
    monkeypatch.setattr(ACPSubagentBackend, "prompt", prompt)

    assert asyncio.run(backend.invoke(job)) == result
    assert asyncio.run(backend.invoke(job)) == result

    assert prompt.await_args_list == [call("session-1", build_subagent_prompt(saved))] * 2
    assert job == saved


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
