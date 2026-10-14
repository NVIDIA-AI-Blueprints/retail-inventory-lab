# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for generic Pydantic record persistence."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from inventory_agent.services.experiments import Experiment
from inventory_agent.services.inbox.models import JudgeInboxItem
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
    assert Registry(path, record_type=Experiment, key=lambda experiment: experiment.id).list_all() == [second]


def test_registry_uses_configured_subagent_job_key(tmp_path: Path) -> None:
    """Subagent records are keyed and ordered by run ID."""
    registry = Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id)
    second = SubagentJob(run_id="subagent-run-2", subagent="developer", prompt="evaluate")
    first = SubagentJob(run_id="subagent-run-1", subagent="developer", prompt="develop")

    registry.save(second)
    registry.save(first)

    assert registry.get(first.run_id) == first
    assert registry.list_all() == [first, second]


def test_registry_reads_from_memory_and_returns_independent_records(tmp_path: Path) -> None:
    """Reads avoid disk and modifications do not persist until save is called."""
    registry = Registry(tmp_path, record_type=Experiment, key=lambda record: record.id)
    original = Experiment(id="one", name="Original", metrics={"reward": 1})
    registry.save(original)
    original.metrics["reward"] = 99
    with patch.object(Path, "read_text", side_effect=AssertionError("Unexpected disk read")):
        retrieved = registry.get("one")
        assert retrieved is not None
        retrieved.metrics["reward"] = 42
        listed = registry.list_all()
        assert listed[0].metrics == {"reward": 1}
        listed[0].name = "Changed"
        assert registry.get("one").name == "Original"


def test_failed_save_preserves_file_and_memory(tmp_path: Path) -> None:
    """A failed replacement must leave the prior committed record intact."""
    registry = Registry(tmp_path, record_type=Experiment, key=lambda record: record.id)
    registry.save(Experiment(id="one", name="Original"))
    previous = (tmp_path / "one.json").read_text()
    with (
        patch("inventory_agent.services.registry.os.replace", side_effect=OSError("disk error")),
        pytest.raises(OSError, match="disk error"),
    ):
        registry.save(Experiment(id="one", name="Changed"))
    assert (tmp_path / "one.json").read_text() == previous
    assert registry.get("one").name == "Original"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["one.json"]


def test_failed_delete_preserves_memory(tmp_path: Path) -> None:
    """Do not forget a record when removing its file fails."""
    registry = Registry(tmp_path, record_type=Experiment, key=lambda record: record.id)
    registry.save(Experiment(id="one", name="Original"))
    with (
        patch.object(Path, "unlink", side_effect=OSError("disk error")),
        pytest.raises(OSError, match="disk error"),
    ):
        registry.delete("one")
    assert registry.get("one") is not None
    assert (tmp_path / "one.json").exists()


def test_registry_encodes_ids_and_preserves_excluded_fields(tmp_path: Path) -> None:
    """Event IDs remain safe filenames and excluded state is not cached either."""
    registry = Registry(tmp_path, record_type=JudgeInboxItem, key=lambda record: record.event_id)
    item = JudgeInboxItem(
        event_id="../event:one",
        experiment_id="experiment",
        sequence=1,
        payload={"nested": [1]},
        decision={"transient": True},
    )
    registry.save(item)
    assert (tmp_path / "..%2Fevent%3Aone.json").exists()
    restored = Registry(tmp_path, record_type=JudgeInboxItem, key=lambda record: record.event_id)
    assert restored.get(item.event_id) == registry.get(item.event_id)
    assert registry.get(item.event_id).decision is None


def test_registry_ignores_legacy_storage_without_migrating(tmp_path: Path) -> None:
    """Only JSON files are loaded, leaving any prior database untouched."""
    legacy = tmp_path / "cache.db"
    legacy.write_bytes(b"legacy database")
    (tmp_path / "unfinished.tmp").write_text("partial")
    registry = Registry(tmp_path, record_type=Experiment, key=lambda record: record.id)
    assert registry.list_all() == []
    assert legacy.read_bytes() == b"legacy database"


def test_registry_rejects_corrupt_or_misnamed_records(tmp_path: Path) -> None:
    """Startup fails visibly instead of silently dropping persisted records."""
    record_path = tmp_path / "one.json"
    record_path.write_text("{")
    with pytest.raises(ValidationError):
        Registry(tmp_path, record_type=Experiment, key=lambda record: record.id)
    record_path.write_text(Experiment(id="other", name="Other").model_dump_json())
    with pytest.raises(ValueError, match="filename does not match"):
        Registry(tmp_path, record_type=Experiment, key=lambda record: record.id)
