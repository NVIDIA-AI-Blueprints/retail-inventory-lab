"""Tests for the judge's read-only subagent middleware."""

from __future__ import annotations

from unittest.mock import MagicMock

from inventory_agent.services.subagents.middleware import SubagentReadToolsMiddleware


def test_subagent_read_middleware_exposes_only_queries() -> None:
    """The adapter cannot stop or dispatch subagent work."""
    middleware = SubagentReadToolsMiddleware(MagicMock())

    assert [tool.name for tool in middleware.tools] == [
        "list_subagents",
        "get_subagent_status",
        "get_subagent_job",
        "list_subagent_jobs",
    ]
