"""Tests for the judge's read-only experiment middleware."""

from __future__ import annotations

from unittest.mock import MagicMock

from inventory_agent.services.experiments.middleware import (
    ExperimentReadToolsMiddleware,
    create_experiment_read_middleware,
)
from inventory_agent.services.subagents.middleware import SubagentReadToolsMiddleware


def test_create_experiment_read_middleware_exposes_only_queries() -> None:
    """The judge receives paired experiment and subagent query adapters."""
    experiments = MagicMock()
    subagents = MagicMock()

    middleware = create_experiment_read_middleware(experiments, subagents)

    assert [type(item) for item in middleware] == [
        ExperimentReadToolsMiddleware,
        SubagentReadToolsMiddleware,
    ]
    assert {tool.name for item in middleware for tool in item.tools} == {
        "list_experiments",
        "get_experiment",
        "get_experiment_activity",
        "list_subagents",
        "get_subagent_status",
        "get_subagent_job",
        "list_subagent_jobs",
    }
