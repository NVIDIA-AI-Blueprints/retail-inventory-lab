"""Tests for generic Pydantic record persistence."""

from __future__ import annotations

from pathlib import Path

from inventory_agent.services.experiments import Experiment
from inventory_agent.services.registry import Registry
from inventory_agent.services.subagents import SubagentJob


def test_registry_round_trips_experiments_and_reopens_store(tmp_path: Path) -> None:
    """Experiment records retain their concrete type across registry instances."""
    path = tmp_path / "experiments"
    registry = Registry(path, record_type=Experiment, key=lambda experiment: experiment.id)
    second = Experiment(id="experiment-2", name="Second")
    first = Experiment(id="experiment-1", name="First", plan_md_path=Path("plans/first.md"))

    registry.save(second)
    registry.save(first)

    reopened = Registry(path, record_type=Experiment, key=lambda experiment: experiment.id)
    assert reopened.get(first.id) == first
    assert reopened.get("missing") is None
    assert reopened.list_all() == [first, second]
    assert reopened.delete(first.id) is True
    assert reopened.delete(first.id) is False
    assert reopened.list_all() == [second]


def test_registry_uses_configured_subagent_job_key(tmp_path: Path) -> None:
    """Subagent records are keyed and ordered by run ID."""
    registry = Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id)
    second = SubagentJob(run_id="subagent-run-2", subagent="researcher", prompt="research")
    first = SubagentJob(run_id="subagent-run-1", subagent="developer", prompt="develop")

    registry.save(second)
    registry.save(first)

    assert registry.get(first.run_id) == first
    assert registry.list_all() == [first, second]
