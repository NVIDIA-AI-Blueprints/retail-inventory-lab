# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for isolated DeepAgents judge construction."""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

import httpx2
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool, tool
from openai import APIStatusError, DefaultAsyncHttpxClient, DefaultHttpxClient

from inventory_agent.agent import judge
from inventory_agent.agent.middleware import MutationLimitError, MutationLimitsMiddleware, ToolFilterMiddleware


def _mcp_client_factory(tools: list[BaseTool], captured: dict[str, object] | None = None) -> type:
    """Build an MCP client test double returning the selected tools."""
    client_state = captured if captured is not None else {}

    class FakeMCPClient:
        def __init__(
            self,
            connections: dict[str, object],
        ) -> None:
            client_state["connections"] = connections

        async def get_tools(self, *, server_name: str | None = None) -> list[BaseTool]:
            client_state["server_name"] = server_name
            return tools

    return FakeMCPClient


def test_build_judge_graph_accepts_discovered_lifecycle_tools() -> None:
    """The judge graph receives tools discovered through MCP."""
    assert list(inspect.signature(judge.build_judge_graph).parameters) == [
        "mcp_server_url",
        "cwd",
    ]


def test_build_judge_graph_uses_tools_without_structured_output(monkeypatch) -> None:
    """The judge selects lifecycle tools instead of returning a decision schema."""
    runtime_config = judge.config.get_config()
    captured: dict[str, object] = {}
    built_models: list[dict[str, object]] = []
    registered_profiles: list[tuple[str, object]] = []
    graph = object()

    monkeypatch.setattr(judge.config, "get_config", lambda: runtime_config)
    monkeypatch.setattr(judge, "ChatOpenAI", lambda **kwargs: built_models.append(kwargs) or object())
    monkeypatch.setattr(judge, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or graph)

    monkeypatch.setattr(judge, "MultiServerMCPClient", _mcp_client_factory([]))
    monkeypatch.setattr(
        judge,
        "register_harness_profile",
        lambda key, profile: registered_profiles.append((key, profile)),
    )

    assert asyncio.run(judge.build_judge_graph("http://127.0.0.1:57341/mcp")) is graph
    assert registered_profiles[0][0] == "openai"
    profile = registered_profiles[0][1]
    assert isinstance(profile, judge.HarnessProfile)
    assert profile.excluded_middleware == frozenset()
    assert profile.general_purpose_subagent == judge.GeneralPurposeSubagentProfile(enabled=False)
    assert built_models[0]["model"] == runtime_config.judge.model.name
    assert built_models[0]["base_url"] == runtime_config.judge.model.url
    assert built_models[0]["max_retries"] == runtime_config.judge.model.max_retries
    sync_client = built_models[0]["http_client"]
    async_client = built_models[0]["http_async_client"]
    assert isinstance(sync_client, DefaultHttpxClient)
    assert isinstance(async_client, DefaultAsyncHttpxClient)
    assert sync_client.event_hooks["response"] == [judge._normalize_error_response]
    assert async_client.event_hooks["response"] == [judge._normalize_error_response_async]
    sync_client.close()
    asyncio.run(async_client.aclose())
    assert "response_format" not in captured
    assert "checkpointer" not in captured
    assert captured["name"] == "inventory_judge"
    assert captured["subagents"] == []

    prompt = " ".join(str(captured["system_prompt"]).split())
    assert "use `read_file` to read the experiment plan" in prompt
    assert "resulting experiment report" in prompt
    assert "During every evaluation, call exactly one lifecycle tool:" in prompt
    assert "Once a lifecycle tool succeeds, end the evaluation" in prompt
    assert "Make no further tool calls." in prompt
    assert "finish_experiment" in prompt
    assert "cancel_experiment" in prompt
    assert "block_experiment" in prompt
    assert "full numeric values" in prompt
    assert "structured decision" not in prompt


def test_build_judge_graph_configures_discovered_lifecycle_tools(monkeypatch) -> None:
    """The judge receives all tools while middleware limits model visibility."""
    captured: dict[str, object] = {}
    monkeypatch.setattr(judge, "ChatOpenAI", lambda **kwargs: object())
    monkeypatch.setattr(judge, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    @tool
    def finish_experiment(experiment_id: str) -> str:
        """Finish an experiment."""
        return experiment_id

    @tool
    def delete_experiment(experiment_id: str) -> str:
        """Delete an experiment."""
        return experiment_id

    monkeypatch.setattr(
        judge,
        "MultiServerMCPClient",
        _mcp_client_factory([finish_experiment, delete_experiment]),
    )

    asyncio.run(judge.build_judge_graph("http://127.0.0.1:57341/mcp"))

    assert captured["tools"] == [finish_experiment, delete_experiment]
    assert any(isinstance(item, MutationLimitsMiddleware) for item in captured["middleware"])
    tool_filter = next(item for item in captured["middleware"] if isinstance(item, ToolFilterMiddleware))
    assert tool_filter._allowed_tool_names == (judge.JUDGE_LIFECYCLE_TOOL_NAMES | judge.JUDGE_READ_ONLY_TOOL_NAMES)


def test_build_judge_graph_mounts_full_project_paths(monkeypatch, tmp_path: Path) -> None:
    """Absolute persisted paths resolve through the project backend."""
    project_file = tmp_path / "README.md"
    project_file.write_text("project\n")
    captured: dict[str, object] = {}
    monkeypatch.setattr(judge.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(judge, "ChatOpenAI", lambda **kwargs: object())
    monkeypatch.setattr(judge, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    monkeypatch.setattr(judge, "MultiServerMCPClient", _mcp_client_factory([]))

    asyncio.run(judge.build_judge_graph("http://127.0.0.1:57341/mcp"))

    backend = captured["backend"]
    assert backend.read(str(project_file)).file_data["content"] == "project\n"  # type: ignore[index]
    assert backend.virtual_mode is False  # type: ignore[attr-defined]
    assert str(tmp_path) in str(captured["system_prompt"])


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("repeat_violation", [False, True], ids=["complies", "repeats"])
def test_build_judge_graph_with_real_deepagents(
    monkeypatch, tmp_path: Path, async_mode: bool, repeat_violation: bool
) -> None:
    """Compile the installed harness and exercise its restrictions without model I/O."""
    visible_tools: list[set[str]] = []
    completed: list[str] = []

    @tool
    def finish_experiment(experiment_id: str) -> str:
        """Finish an experiment."""
        completed.append(experiment_id)
        return experiment_id

    finish_experiment.metadata = {"_meta": {"fastmcp": {"tags": ["mutation"]}}}

    @tool
    def delete_experiment(experiment_id: str) -> str:
        """Delete an experiment."""
        raise AssertionError("The judge must never execute a prohibited tool")

    responses = iter(
        [
            AIMessage(content="", tool_calls=[{"name": "delete_experiment", "args": {}, "id": "bad"}]),
            AIMessage(
                content="",
                tool_calls=[{"name": "finish_experiment", "args": {"experiment_id": "test"}, "id": "finish"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "finish_experiment", "args": {"experiment_id": "again"}, "id": "excess"}],
            ),
            *[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "finish_experiment",
                            "args": {"experiment_id": "again"},
                            "id": f"retry-{index}",
                        }
                    ],
                )
                for index in range(2)
            ],
            AIMessage(
                content="",
                tool_calls=[{"name": "finish_experiment", "args": {"experiment_id": "again"}, "id": "last"}],
            )
            if repeat_violation
            else AIMessage(content="done"),
        ]
        * 2
    )

    def bind_tools(self, tools, **kwargs):
        visible_tools.append({item.name for item in tools})
        return RunnableLambda(lambda messages: next(responses))

    monkeypatch.setattr(judge.ChatOpenAI, "bind_tools", bind_tools)
    monkeypatch.setattr(judge.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(judge, "MultiServerMCPClient", _mcp_client_factory([finish_experiment, delete_experiment]))

    async def run():
        graph = await judge.build_judge_graph("http://127.0.0.1:57341/mcp")
        # Check the assembled tool node too: disabling the general-purpose
        # subagent must remove task, rather than merely hide it from the model.
        assert "task" not in graph.nodes["tools"].bound.tools_by_name
        results = []
        for _ in range(2):
            inputs = {"messages": [{"role": "user", "content": "Review the experiment."}]}
            if repeat_violation:
                with pytest.raises(
                    MutationLimitError,
                    match=r"again after 3 corrective retries; stopping the run\. "
                    r"Rejected mutation tools: finish_experiment\.",
                ):
                    if async_mode:
                        await graph.ainvoke(inputs)
                    else:
                        graph.invoke(inputs)
            else:
                results.append(await graph.ainvoke(inputs) if async_mode else graph.invoke(inputs))
        return results

    results = asyncio.run(run())

    assert completed == ["test", "test"]
    read_tools = {"ls", "read_file", "glob", "grep"}
    expected_run = [read_tools | {"finish_experiment"}] * 2 + [read_tools] * 4
    assert visible_tools == expected_run * 2
    for result in results:
        for call_id in ("bad", "excess"):
            rejected = next(
                message for message in result["messages"] if getattr(message, "tool_call_id", None) == call_id
            )
            assert rejected.status == "error"


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("status", "error_code", "failures", "expected_calls", "expected_error"),
    [
        (200, None, 0, 1, None),
        (200, 503, 1, 2, None),
        (200, 429, 1, 2, None),
        (503, 503, 1, 2, None),
        (200, 401, 1, 1, 401),
        (200, 503, 3, 3, 503),
    ],
    ids=["success", "body-overload", "body-rate-limit", "http-overload", "unauthorized", "exhausted"],
)
def test_judge_body_errors_use_sdk_retries(
    monkeypatch,
    async_mode: bool,
    status: int,
    error_code: int | None,
    failures: int,
    expected_calls: int,
    expected_error: int | None,
) -> None:
    """Body errors use the existing SDK policy and retry limit on both paths."""
    monkeypatch.setattr("openai._base_client.BaseClient._calculate_retry_timeout", lambda *args, **kwargs: 0)
    calls = 0
    error = {"error": {"code": error_code, "message": "upstream error"}}

    def respond(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls <= failures:
            return httpx2.Response(status, json=error, headers={"x-request-id": "test-request"})
        return httpx2.Response(
            200,
            json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    async def invoke():
        transport = httpx2.MockTransport(respond)
        async with DefaultAsyncHttpxClient(
            transport=transport,
            event_hooks={"response": [judge._normalize_error_response_async]},
        ) as async_client:
            with DefaultHttpxClient(
                transport=transport,
                event_hooks={"response": [judge._normalize_error_response]},
            ) as sync_client:
                model = judge.ChatOpenAI(
                    model="test-model",
                    api_key="test-key",
                    base_url="https://example.invalid/v1",
                    max_retries=2,
                    http_client=sync_client,
                    http_async_client=async_client,
                )
                return await model.ainvoke("test") if async_mode else model.invoke("test")

    if expected_error is None:
        assert asyncio.run(invoke()).content == "ok"
    else:
        with pytest.raises(APIStatusError) as caught:
            asyncio.run(invoke())
        assert caught.value.status_code == expected_error
        assert caught.value.response.json() == error
        assert caught.value.response.headers["x-request-id"] == "test-request"
    assert calls == expected_calls


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "body",
    [
        b'{"choices": []}',
        b"not JSON",
        b"[]",
        b'{"error": "overloaded"}',
        b'{"error": {}}',
        b'{"error": {"code": "503"}}',
        b'{"error": {"code": 399}}',
        b'{"error": {"code": 600}}',
        b'{"error": {"code": true}}',
    ],
)
def test_judge_does_not_reclassify_other_json_responses(async_mode: bool, body: bytes) -> None:
    """Malformed or unrecognized envelopes keep their original status and body."""
    response = httpx2.Response(200, content=body, headers={"content-type": "application/json"})
    if async_mode:
        asyncio.run(judge._normalize_error_response_async(response))
    else:
        judge._normalize_error_response(response)
    assert response.status_code == 200
    assert response.content == body


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_judge_reads_unbuffered_json_errors(async_mode: bool) -> None:
    """HTTP response hooks read the body before inspecting its error code."""
    body = b'{"error": {"code": 503, "message": "upstream overloaded"}}'

    class JSONStream(httpx2.SyncByteStream, httpx2.AsyncByteStream):
        def __iter__(self):
            yield body

        async def __aiter__(self):
            yield body

    response = httpx2.Response(200, stream=JSONStream(), headers={"content-type": "application/json; charset=utf-8"})
    assert not response.is_stream_consumed
    if async_mode:
        asyncio.run(judge._normalize_error_response_async(response))
    else:
        judge._normalize_error_response(response)
    assert response.status_code == 503
    assert response.content == body


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_judge_does_not_consume_event_streams(async_mode: bool) -> None:
    """Normalizing JSON errors must not buffer a streaming model response."""

    class UnreadStream(httpx2.SyncByteStream, httpx2.AsyncByteStream):
        def __iter__(self):
            raise AssertionError("The response hook must not consume event streams")

        async def __aiter__(self):
            raise AssertionError("The response hook must not consume event streams")
            yield b""  # Make this an asynchronous iterator without consuming data.

    response = httpx2.Response(200, stream=UnreadStream(), headers={"content-type": "text/event-stream"})
    if async_mode:
        asyncio.run(judge._normalize_error_response_async(response))
    else:
        judge._normalize_error_response(response)
    assert response.status_code == 200
    assert not response.is_stream_consumed


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_judge_retries_domain_rejection_before_consuming_mutation(
    monkeypatch, tmp_path: Path, async_mode: bool
) -> None:
    """The assembled judge can correct a transport-successful domain rejection."""
    attempts: list[str] = []
    visible_tools: list[set[str]] = []

    @tool
    def finish_experiment(experiment_id: str) -> str:
        """Reject incomplete metrics once, then accept the corrected request."""
        attempts.append(experiment_id)
        if experiment_id == "incomplete":
            return '{"finalized": false, "error": "Missing required metrics", "suggested_action": "Correct and retry."}'
        return "success"

    finish_experiment.metadata = {"_meta": {"fastmcp": {"tags": ["mutation"]}}}
    responses = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "finish_experiment",
                        "args": {"experiment_id": "incomplete"},
                        "id": "rejected",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "finish_experiment",
                        "args": {"experiment_id": "corrected"},
                        "id": "accepted",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )

    def bind_tools(self, tools, **kwargs):
        visible_tools.append({item.name for item in tools})
        return RunnableLambda(lambda messages: next(responses))

    monkeypatch.setattr(judge.ChatOpenAI, "bind_tools", bind_tools)
    monkeypatch.setattr(judge.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(judge, "MultiServerMCPClient", _mcp_client_factory([finish_experiment]))

    async def run():
        graph = await judge.build_judge_graph("http://127.0.0.1:57341/mcp")
        inputs = {"messages": [{"role": "user", "content": "Review the experiment."}]}
        return await graph.ainvoke(inputs) if async_mode else graph.invoke(inputs)

    result = asyncio.run(run())
    assert attempts == ["incomplete", "corrected"]
    assert ["finish_experiment" in names for names in visible_tools] == [True, True, False]
    assert result["messages"][-1].content == "done"
    assert result.get("mutation_maximum_retry_count", 0) == 0
