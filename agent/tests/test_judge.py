# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for isolated DeepAgents judge construction."""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool, tool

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
    assert "response_format" not in captured
    assert "checkpointer" not in captured
    assert captured["name"] == "inventory_judge"
    assert captured["subagents"] == []

    prompt = " ".join(str(captured["system_prompt"]).split())
    assert "use `read_file` to read the experiment plan" in prompt
    assert "resulting experiment report" in prompt
    assert "successfully calling exactly one lifecycle tool" in prompt
    assert "finish_experiment" in prompt
    assert "cancel_experiment" in prompt
    assert "block_experiment" in prompt
    assert "full numeric values" in prompt
    assert "Do not return a JSON decision" in prompt
    assert "Once that call succeeds, the evaluation is complete." in prompt
    assert "Return a brief final acknowledgment with no further tool calls." in prompt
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
