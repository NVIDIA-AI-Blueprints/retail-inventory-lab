"""Contract tests for the FastMCP API transport."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastmcp import Client

from inventory_agent.services.api.mcp import (
    ASSISTANT_THREAD_ID_HEADER,
    ASSISTANT_WORKSPACE_ROOT_HEADER,
    _assistant_launch_metadata_from_headers,
    build_mcp_server,
)
from inventory_agent.services.experiments.operations import ExperimentOperations
from inventory_agent.services.subagents.events import (
    ASSISTANT_THREAD_ID_METADATA_KEY,
    ASSISTANT_WORKSPACE_ROOT_METADATA_KEY,
)

_EXPECTED_TOOLS = {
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
    "list_subagents",
    "get_subagent_status",
    "get_subagent_job",
    "list_subagent_jobs",
    "stop_subagent",
}


def _services() -> tuple[MagicMock, MagicMock]:
    experiments = MagicMock()
    experiments.list_all.return_value = []
    subagents = MagicMock()
    subagents.list_jobs.return_value = []
    subagents.list_subagents.return_value = []
    return experiments, subagents


def test_mcp_lists_stable_tool_surface_and_tags() -> None:
    """FastMCP publishes the manager tools with query and mutation tags."""
    experiments, subagents = _services()

    async def inspect_tools() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            tools = await client.list_tools()

        tool_names = {item.name for item in tools}
        assert tool_names == _EXPECTED_TOOLS
        assert "finalize_experiment" not in tool_names
        tags = {
            item.name: set(item.meta["fastmcp"]["tags"])  # type: ignore[index]
            for item in tools
        }
        assert tags["list_experiments"] == {"query"}
        assert tags["create_experiment"] == {"mutation"}
        dispatch = next(
            item for item in tools if item.name == "dispatch_experiment_development"
        )
        assert set(dispatch.inputSchema["properties"]) == {
            "experiment_id",
            "prompt",
            "thread_id",
        }

    asyncio.run(inspect_tools())


def test_mcp_and_shared_operation_return_identical_results() -> None:
    """MCP preserves the shared JSON-string operation result."""
    experiments, subagents = _services()
    operations = ExperimentOperations(experiments, subagents)

    async def compare_results() -> None:
        expected = await operations.list_experiments()
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool("list_experiments", {})
        assert result.data == expected
        assert json.loads(result.data) == []

    asyncio.run(compare_results())


def test_mcp_preserves_corrective_domain_results() -> None:
    """Expected service validation errors remain successful structured tool results."""
    experiments, subagents = _services()
    experiments.create.side_effect = ValueError("invalid slug")

    async def call_tool() -> None:
        async with Client(build_mcp_server(experiments, subagents)) as client:
            result = await client.call_tool(
                "create_experiment",
                {"name": "Invalid", "slug": "../invalid"},
            )
        assert result.is_error is False
        assert json.loads(result.data)["created"] is False

    asyncio.run(call_tool())


def test_mcp_headers_create_validated_routing_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only the two validated routing headers become launch metadata."""
    monkeypatch.setattr(
        "inventory_agent.services.api.mcp.get_http_headers",
        lambda: {
            ASSISTANT_THREAD_ID_HEADER: "assistant-thread",
            ASSISTANT_WORKSPACE_ROOT_HEADER: str(tmp_path),
            "authorization": "secret",
        },
    )

    metadata = _assistant_launch_metadata_from_headers()

    assert metadata == {
        ASSISTANT_THREAD_ID_METADATA_KEY: "assistant-thread",
        ASSISTANT_WORKSPACE_ROOT_METADATA_KEY: str(tmp_path.resolve()),
    }


def test_mcp_workspace_header_requires_thread(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Workspace routing cannot be supplied without an assistant thread."""
    monkeypatch.setattr(
        "inventory_agent.services.api.mcp.get_http_headers",
        lambda: {ASSISTANT_WORKSPACE_ROOT_HEADER: str(tmp_path)},
    )

    with pytest.raises(ValueError, match="requires"):
        _assistant_launch_metadata_from_headers()
