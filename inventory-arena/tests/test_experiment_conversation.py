# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversation persistence and shared context across experiment workers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

import pytest
from langchain_core.messages import AIMessage

from eventbus_test_utils import wait_for_callbacks
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import ExperimentActionRejectedError, ExperimentStatus
from inventory_arena.services.experiments.conversation import (
    MAX_CONVERSATION_CHARS,
    ConversationMessage,
    format_conversation,
)
from inventory_arena.services.experiments.operations import ExperimentOperations
from inventory_arena.services.inbox import JudgeInboxService
from inventory_arena.services.subagents import SubagentJobStatus
from inventory_arena.services.subagents.events import JobEnd
from inventory_arena.services.subagents.runner import job_event_payload
from test_experiment_service import _evaluation_inputs, _FakeSubagents, _service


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
    operations = ExperimentOperations(service, _FakeSubagents())  # type: ignore[arg-type]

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
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Long result", slug="long-result")
        job = await service.dispatch(experiment.id, "developer", message="Keep it small.")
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
    """Every invocation snapshots its own complete conversation at dispatch."""

    async def scenario() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Conversation", slug="conversation")
        other = service.create(name="Other", slug="other", parent_id=experiment.id)
        service.add_message(other.id, "Private to the other experiment.")
        first = await service.dispatch(experiment.id, "developer", message="Train a small policy.")
        first.status = SubagentJobStatus.DONE
        first.response = "The selected policy is exported."
        service.add_message(experiment.id, "Please run official evaluation.", author="judge")
        _evaluation_inputs(tmp_path)

        evaluation = await service.dispatch(experiment.id, "evaluator", message="Use the published candidate.")
        assert [message.content for message in evaluation.messages] == [
            "Train a small policy.",
            "The selected policy is exported.",
            "Please run official evaluation.",
            "Use the published candidate.",
        ]
        assert [message.author for message in evaluation.messages] == ["user", "developer", "judge", "user"]
        assert evaluation.messages[1].run_id == first.run_id
        assert all("other experiment" not in message.content for message in evaluation.messages)
        assert evaluation.prompt.startswith("{")
        service.add_message(experiment.id, "A note for the next run.")
        assert evaluation.messages[-1].content == "Use the published candidate."
        assert len(service.get_messages(experiment.id)) == 5

    asyncio.run(scenario())


def test_job_completion_is_recorded_once_and_recovered_after_restart(tmp_path: Path) -> None:
    """Event replay and a missed completion cannot duplicate a worker reply."""

    async def scenario() -> None:
        bus = EventBus()
        subagents = _FakeSubagents()
        service = _service(tmp_path, event_bus=bus, subagents=subagents)
        experiment = service.create(name="Conversation", slug="conversation")
        job = await service.dispatch(experiment.id, "developer", message="Train a policy.")
        job.status = SubagentJobStatus.DONE
        job.response = "# Finished\n\nThe final bundle is ready.\n"
        try:
            for _ in range(2):
                JobEnd(job_event_payload(job)).publish(bus)
            await wait_for_callbacks(bus)
            messages = service.get_messages(experiment.id)
            assert [message.author for message in messages] == ["user", "developer"]
            assert messages[-1].content == job.response
            assert messages[-1].run_id == job.run_id

            second = await service.dispatch(experiment.id, "developer", message="Add an export check.")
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
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Evaluation reply", slug="evaluation-reply")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        _evaluation_inputs(tmp_path)
        job = await service.dispatch(experiment.id, "evaluator")
        job.status = status
        job.response = output

        await service.handle_events(JobEnd(job_event_payload(job)))
        messages = service.get_messages(experiment.id)
        assert len(messages) == 1
        assert messages[0].content == expected
        assert messages[0].author == "evaluator"
        assert messages[0].run_id == job.run_id
        assert job.response == output
        assert _service(tmp_path, subagents=subagents).get_messages(experiment.id) == messages

    asyncio.run(scenario())


def test_dispatch_retry_reuses_latest_attempt_and_rejects_changed_text(tmp_path: Path) -> None:
    """Retrying a failed request cannot duplicate its replacement worker or message."""

    async def scenario() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Retry", slug="retry")
        first = await service.dispatch(experiment.id, "developer", message="Train it.", message_id="user-1")
        first.status = SubagentJobStatus.FAIL
        replacement = await service.dispatch(experiment.id, "developer", message="Train it.", message_id="user-1")
        replay = await service.dispatch(experiment.id, "developer", message="Train it.", message_id="user-1")

        assert replacement.run_id != first.run_id
        assert replay.run_id == replacement.run_id
        assert len(subagents.dispatches) == 2
        assert len(service.get_messages(experiment.id)) == 1
        with pytest.raises(ExperimentActionRejectedError, match="different message"):
            await service.dispatch(experiment.id, "developer", message="Different text.", message_id="user-1")
        assert len(subagents.dispatches) == 2

    asyncio.run(scenario())


def test_recorded_cached_final_is_independent_of_the_original_artifact(tmp_path: Path) -> None:
    """Editing or deleting a legacy response cache cannot rewrite conversation history."""

    async def scenario() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Cached final", slug="cached-final")
        job = await service.dispatch(experiment.id, "developer", message="Train it.")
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
    """The current judge shares public history and records its own attributed final."""

    async def scenario() -> None:
        bus = EventBus()
        subagents = _FakeSubagents()
        service = _service(tmp_path, event_bus=bus, subagents=subagents)
        experiment = service.create(name="Conversation", slug="conversation")
        job = await service.dispatch(experiment.id, "developer", message="Train the small policy.")
        job.status = SubagentJobStatus.DONE
        job.response = "The bundle is ready for review."

        class JudgeGraph:
            """Inspect public context and simulate one existing lifecycle action."""

            async def ainvoke(self, inputs: dict[str, object], config: dict[str, object]) -> dict[str, object]:
                """Confirm prior final output is present before making a decision."""
                messages = cast(list[dict[str, str]], inputs["messages"])
                assert "Train the small policy." in messages[0]["content"]
                assert "The bundle is ready for review." in messages[0]["content"]
                with inbox.apply_judge_action(experiment.id):
                    service.set_status(experiment.id, ExperimentStatus.EVALUATE)
                return {"messages": [AIMessage(content="Proceed to official evaluation.")]}

        inbox = JudgeInboxService.from_config(
            graph=JudgeGraph(),  # type: ignore[arg-type]
            experiments=service, event_bus=bus, max_concurrent=1, registry_path=tmp_path / "inbox",
        )
        try:
            await inbox.handle_events(JobEnd(job_event_payload(job)))
            async with asyncio.timeout(2):
                while inbox.is_judging(experiment.id):
                    await asyncio.sleep(0.001)
            messages = service.get_messages(experiment.id)
            assert [message.author for message in messages] == ["user", "developer", "judge"]
            assert messages[-1].content == "Proceed to official evaluation."
            assert messages[-1].run_id == job.run_id
            await inbox.reconcile()
            assert service.get_messages(experiment.id) == messages
            service.delete(experiment.id)
            await inbox.reconcile()
        finally:
            await inbox.close()
            await service.close()

    asyncio.run(scenario())
