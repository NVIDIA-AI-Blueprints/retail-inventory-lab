# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversation persistence and shared context across experiment workers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from eventbus_test_utils import wait_for_callbacks
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import ExperimentActionRejectedError, ExperimentService, ExperimentStatus
from inventory_arena.services.experiments.conversation import (
    MAX_CONVERSATION_CHARS,
    ConversationMessage,
    format_conversation,
)
from inventory_arena.services.experiments.operations import ExperimentOperations
from inventory_arena.services.subagents import SubagentJobStatus
from inventory_arena.services.subagents.events import JobEnd
from pipeline_test_utils import FakeSubagents, build_service, end_run, reach_judge


def _service(
    tmp_path: Path, event_bus: EventBus | None = None, subagents: FakeSubagents | None = None,
) -> ExperimentService:
    """Build a progressing experiment service for conversation tests."""
    return build_service(tmp_path, subagents, event_bus=event_bus)


def test_prompt_history_preserves_latest_user_and_recent_whole_messages() -> None:
    """Older content is omitted without losing the latest user instruction."""
    messages = [ConversationMessage(author="user", content="Keep the baseline fixed.")]
    messages.extend(
        ConversationMessage(author="developer", content=f"Result {index}: " + "x" * 1_000)
        for index in range(60)
    )
    history = format_conversation(messages)

    assert len(history) <= MAX_CONVERSATION_CHARS
    assert "Keep the baseline fixed." in history
    assert "Result 0:" not in history
    assert messages[-1].content in history
    assert history.index("Result 58:") < history.index("Result 59:")
    assert "get_experiment_messages" in history
    assert len(messages) == 61


@pytest.mark.parametrize("author", ["user", "evaluator"])
def test_oversized_message_is_explicitly_truncated_for_prompts(author: str) -> None:
    """A single large message cannot bypass the budget or change saved content."""
    message = ConversationMessage(author=author, content="Important context. " + "x" * 80_000)

    history = format_conversation([message])

    assert len(history) == MAX_CONVERSATION_CHARS
    assert f"{author}:\nImportant context." in history
    assert "Message truncated" in history
    assert len(message.content) > MAX_CONVERSATION_CHARS


def test_conversation_pages_reconstruct_oversized_messages(tmp_path: Path) -> None:
    """Character pages expose every saved character, even within one large reply."""
    service = _service(tmp_path)
    experiment = service.create(name="Long conversation", slug="long-conversation")
    service.add_message(experiment.id, "λ" * 45_000)
    service.add_message(experiment.id, "A later result.", author="developer")
    operations = ExperimentOperations(service, FakeSubagents(tmp_path))  # type: ignore[arg-type]

    async def read_pages() -> str:
        """Collect each bounded page without dropping any saved characters."""
        chunks = []
        offset = 0
        while True:
            page = json.loads(await operations.get_experiment_messages(experiment.id, offset, 10_000))
            assert page["offset"] == offset
            assert len(page["text"]) <= 10_000
            chunks.append(page["text"])
            if page["next_offset"] is None:
                assert page["total_characters"] == len("".join(chunks))
                return "".join(chunks)
            offset = page["next_offset"]

    assert asyncio.run(read_pages()) == format_conversation(service.get_messages(experiment.id), max_chars=None)
    assert len(service.get_messages(experiment.id)[0].content) == 45_000


def test_experiment_queries_do_not_reload_unbounded_conversations(tmp_path: Path) -> None:
    """Ordinary MCP queries avoid full histories and duplicate worker responses."""

    async def scenario() -> None:
        """Create an oversized final and inspect each ordinary query response."""
        subagents = FakeSubagents(tmp_path)
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Long result", slug="long-result")
        _experiment, job = await service.move(experiment.id, ExperimentStatus.DEVELOP, message="Keep it small.")
        assert job is not None
        job.status = SubagentJobStatus.DONE
        job.response = "x" * 80_000
        operations = ExperimentOperations(service, subagents)  # type: ignore[arg-type]

        listing = json.loads(await operations.list_experiments())
        detail = json.loads(await operations.get_experiment(experiment.id))
        activity = json.loads(await operations.get_experiment_activity(experiment.id))
        assert "messages" not in listing[0]
        assert "messages" not in detail
        assert len(detail["conversation"]) <= MAX_CONVERSATION_CHARS
        assert len(activity["conversation"]) <= MAX_CONVERSATION_CHARS
        assert "messages" not in activity["experiment"]
        assert "messages" not in activity["developer_jobs"][0]
        assert "response" not in activity["developer_jobs"][0]
        assert service.get_messages(experiment.id)[-1].content == job.response

    asyncio.run(scenario())


def test_messages_survive_reload_and_retries_without_changing_authorship(tmp_path: Path) -> None:
    """The record retains exact text and rejects reuse of another message's ID."""
    service = _service(tmp_path)
    experiment = service.create(name="Conversation", slug="conversation")
    content = "  Keep the existing baseline.\n\nTry one additional hidden layer.\n"
    message = service.add_message(experiment.id, content, message_id="user-message-1")

    assert service.add_message(experiment.id, content, message_id=message.id) == message
    reloaded = _service(tmp_path)
    assert reloaded.get_messages(experiment.id) == [message]
    assert message.author == "user"
    assert message.content == content
    with pytest.raises(ExperimentActionRejectedError, match="different message"):
        service.add_message(experiment.id, "Different instructions", message_id=message.id)
    with pytest.raises(ExperimentActionRejectedError, match="different message"):
        service.add_message(experiment.id, content, message_id=message.id, author="judge")


def test_worker_history_contains_prior_finals_and_excludes_other_experiments(tmp_path: Path) -> None:
    """Every run snapshots its own complete conversation when its stage starts."""

    async def scenario() -> None:
        subagents = FakeSubagents(tmp_path)
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Conversation", slug="conversation")
        other = service.create(name="Other", slug="other", parent_id=experiment.id)
        service.add_message(other.id, "Private to the other experiment.")
        _experiment, first = await service.move(
            experiment.id, ExperimentStatus.DEVELOP, message="Train a small policy.",
        )
        assert first is not None

        await end_run(service, first, response="The selected policy is exported.")

        evaluation = subagents.latest("evaluator")
        assert [message.content for message in evaluation.messages] == [
            "Train a small policy.",
            "The selected policy is exported.",
        ]
        assert [message.author for message in evaluation.messages] == ["user", "developer"]
        assert evaluation.messages[1].run_id == first.run_id
        assert all("other experiment" not in message.content for message in evaluation.messages)
        assert evaluation.prompt.startswith("{")
        service.add_message(experiment.id, "A note for the next run.")
        assert evaluation.messages[-1].content == "The selected policy is exported."
        assert len(service.get_messages(experiment.id)) == 3

    asyncio.run(scenario())


def test_job_completion_is_recorded_once_and_recovered_after_restart(tmp_path: Path) -> None:
    """Event replay and a missed completion cannot duplicate a worker reply."""

    async def scenario() -> None:
        bus = EventBus()
        subagents = FakeSubagents(tmp_path)
        service = _service(tmp_path, event_bus=bus, subagents=subagents)
        experiment = service.create(name="Conversation", slug="conversation")
        _experiment, job = await service.move(experiment.id, ExperimentStatus.DEVELOP, message="Train a policy.")
        assert job is not None
        service.stop_progression()
        job.status = SubagentJobStatus.DONE
        job.response = "# Finished\n\nThe final bundle is ready.\n"
        try:
            for _ in range(2):
                JobEnd({"run_id": job.run_id, "launch_metadata": job.launch_metadata}).publish(bus)
            await wait_for_callbacks(bus)
            messages = service.get_messages(experiment.id)
            assert [message.author for message in messages] == ["user", "developer"]
            assert messages[-1].content == job.response
            assert messages[-1].run_id == job.run_id

            service.start_progression()
            _experiment, second = await service.move(
                experiment.id, ExperimentStatus.DEVELOP, message="Add an export check.",
            )
            assert second is not None
            second.status = SubagentJobStatus.DONE
            second.response = "Export check passed."
            reloaded = _service(tmp_path, subagents=subagents)
            recovered = reloaded.get_messages(experiment.id)
            assert [message.content for message in recovered][-2:] == ["Add an export check.", "Export check passed."]
            assert reloaded.get_messages(experiment.id) == recovered
        finally:
            await service.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("status", "output", "expected"),
    [
        (
            SubagentJobStatus.DONE, '{"metrics":{"score":2}}',
            'The evaluation completed successfully:\n\n```json\n{\n  "metrics": {\n    "score": 2\n  }\n}\n```',
        ),
        (
            SubagentJobStatus.DONE, "Unexpected stdout",
            "The evaluation completed successfully:\n\n```text\nUnexpected stdout\n```",
        ),
        (
            SubagentJobStatus.DONE, "",
            "The evaluation completed successfully:\n\n```text\nNo output was captured.\n```",
        ),
        (
            SubagentJobStatus.FAIL, "Invalid input\n```\n<script>alert(1)</script>",
            "The evaluation failed:\n\n````text\nInvalid input\n```\n<script>alert(1)</script>\n````",
        ),
        (
            SubagentJobStatus.CANCELLED, "Cancelled by user.",
            "The evaluation was cancelled:\n\n```text\nCancelled by user.\n```",
        ),
        (
            SubagentJobStatus.INTERRUPTED, "Process interrupted.",
            "The evaluation was interrupted:\n\n```text\nProcess interrupted.\n```",
        ),
    ],
)
def test_evaluation_chat_formats_output_without_rewriting_job_response(
    tmp_path: Path, status: SubagentJobStatus, output: str, expected: str,
) -> None:
    """Chat stores a readable, replay-safe summary independently of raw results."""

    async def scenario() -> None:
        subagents = FakeSubagents(tmp_path)
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Evaluation reply", slug="evaluation-reply")
        _experiment, job = await service.move(experiment.id, ExperimentStatus.EVALUATE)
        assert job is not None

        await end_run(service, job, status, output)
        messages = service.get_messages(experiment.id)
        assert messages[0].content == expected
        assert messages[0].author == "evaluator"
        assert messages[0].run_id == job.run_id
        assert job.response == output
        assert _service(tmp_path, subagents=subagents).get_messages(experiment.id) == messages

    asyncio.run(scenario())


def test_recorded_cached_final_is_independent_of_the_original_artifact(tmp_path: Path) -> None:
    """Editing or deleting a legacy response cache cannot rewrite conversation history."""

    async def scenario() -> None:
        subagents = FakeSubagents(tmp_path)
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Cached final", slug="cached-final")
        _experiment, job = await service.move(experiment.id, ExperimentStatus.DEVELOP, message="Train it.")
        assert job is not None
        cache = tmp_path / "cached-response.md"
        cache.write_text("The selected model is exported.\n", encoding="utf-8")
        job.status = SubagentJobStatus.DONE
        job.response_path = cache.name
        job.response = f"Subagent result saved to {cache.name}."

        original = service.get_messages(experiment.id)
        assert original[-1].content == "The selected model is exported.\n"
        cache.write_text("Changed artifact", encoding="utf-8")
        assert service.get_messages(experiment.id) == original
        cache.unlink()
        assert _service(tmp_path, subagents=subagents).get_messages(experiment.id) == original

    asyncio.run(scenario())


def test_judge_sees_the_conversation_and_adds_its_final_reply(tmp_path: Path) -> None:
    """The judge receives public history, and its decision and final reply are attributed to it."""

    async def scenario() -> None:
        subagents = FakeSubagents(tmp_path)
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Conversation", slug="conversation")

        judge = await reach_judge(service, subagents, experiment.id)

        history = [(message.author, message.content) for message in judge.messages]
        assert history[:2] == [("user", "Build the policy."), ("developer", "The policy is ready.")]
        assert history[-1][0] == "evaluator"
        await service.move(
            experiment.id, ExperimentStatus.SUCCESS, message="Checks pass.", actor_run_id=judge.run_id,
        )
        await end_run(service, judge, response="I finished the experiment.")
        messages = service.get_messages(experiment.id)
        assert [(message.author, message.content) for message in messages][-2:] == [
            ("judge", "Checks pass."), ("judge", "I finished the experiment."),
        ]
        assert messages[-1].run_id == judge.run_id

    asyncio.run(scenario())
