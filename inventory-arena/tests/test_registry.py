# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for generic Pydantic record persistence."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import BaseModel, Field, ValidationError

from inventory_arena.services.experiments import Experiment
from inventory_arena.services.registry import AppendLog, Registry, _contained_path
from inventory_arena.services.subagents import SubagentActivity, SubagentActivityKind, SubagentJob

_PATHS = {
    "plan_md_path": Path("plans/a.md"),
    "src_dir_path": Path("src/a"),
    "run_dir_path": Path("runs/a"),
    "report_md_path": Path("src/a/README.md"),
}


def _activity(sequence: int, message: str = "step") -> SubagentActivity:
    """Build one activity record for append-log tests."""
    return SubagentActivity(
        run_id="run-1",
        thread_id="thread-1",
        sequence=sequence,
        kind=SubagentActivityKind.TOOL,
        message=message,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_registry_round_trips_experiments_and_reopens_store(tmp_path: Path) -> None:
    """Experiment records retain their concrete type across registry instances."""
    path = tmp_path / "experiments"
    registry = Registry(path, record_type=Experiment, key=lambda experiment: experiment.id)
    second = Experiment(id="experiment-2", name="Second", **_PATHS)
    first = Experiment(id="experiment-1", name="First", **{**_PATHS, "plan_md_path": Path("plans/first.md")})

    registry.save(second)
    registry.save(first)

    reopened = Registry(path, record_type=Experiment, key=lambda experiment: experiment.id)
    assert reopened.path == path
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
    original = Experiment(id="one", name="Original", metrics={"reward": 1}, **_PATHS)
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
    registry.save(Experiment(id="one", name="Original", **_PATHS))
    previous = (tmp_path / "one.json").read_text()
    with (
        patch("inventory_arena.services.registry.os.replace", side_effect=OSError("disk error")),
        pytest.raises(OSError, match="disk error"),
    ):
        registry.save(Experiment(id="one", name="Changed", **_PATHS))
    assert (tmp_path / "one.json").read_text() == previous
    assert registry.get("one").name == "Original"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["one.json"]


def test_failed_delete_preserves_memory(tmp_path: Path) -> None:
    """Do not forget a record when removing its file fails."""
    registry = Registry(tmp_path, record_type=Experiment, key=lambda record: record.id)
    registry.save(Experiment(id="one", name="Original", **_PATHS))
    with (
        patch.object(Path, "unlink", side_effect=OSError("disk error")),
        pytest.raises(OSError, match="disk error"),
    ):
        registry.delete("one")
    assert registry.get("one") is not None
    assert (tmp_path / "one.json").exists()


class _RecordWithTransientState(BaseModel):
    """Record whose excluded field must not survive persistence."""

    event_id: str
    payload: dict[str, object]
    transient: dict[str, object] | None = Field(default=None, exclude=True)


def test_registry_encodes_ids_and_preserves_excluded_fields(tmp_path: Path) -> None:
    """Event IDs remain safe filenames and excluded state is not cached either."""
    registry = Registry(tmp_path, record_type=_RecordWithTransientState, key=lambda record: record.event_id)
    item = _RecordWithTransientState(event_id="../event:one", payload={"nested": [1]}, transient={"cached": True})
    registry.save(item)
    assert (tmp_path / "..%2Fevent%3Aone.json").exists()
    restored = Registry(tmp_path, record_type=_RecordWithTransientState, key=lambda record: record.event_id)
    assert restored.get(item.event_id) == registry.get(item.event_id)
    saved = registry.get(item.event_id)
    assert saved is not None
    assert saved.transient is None
    assert saved.payload == {"nested": [1]}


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
    record_path.write_text(Experiment(id="other", name="Other", **_PATHS).model_dump_json())
    with pytest.raises(ValueError, match="filename does not match"):
        Registry(tmp_path, record_type=Experiment, key=lambda record: record.id)


def test_append_log_round_trips_batches_in_order_and_reopens(tmp_path: Path) -> None:
    """Appended batches survive a new instance and keep their order."""
    log = AppendLog(tmp_path, record_type=SubagentActivity)
    assert log.read("run-1") == []

    log.append("run-1", [])
    assert not (tmp_path / "run-1.jsonl").exists()

    log.append("run-1", [_activity(1, "first"), _activity(2, "second")])
    AppendLog(tmp_path, record_type=SubagentActivity).append("run-1", [_activity(2, "second, updated")])

    assert AppendLog(tmp_path, record_type=SubagentActivity).read("run-1") == [
        _activity(1, "first"),
        _activity(2, "second"),
        _activity(2, "second, updated"),
    ]
    assert log.read("run-2") == []


def test_append_log_reads_from_disk_without_caching(tmp_path: Path) -> None:
    """Reads reflect the file, so long logs are not retained in memory."""
    log = AppendLog(tmp_path, record_type=SubagentActivity)
    log.append("run-1", [_activity(1)])
    (tmp_path / "run-1.jsonl").unlink()
    assert log.read("run-1") == []


def test_append_log_encodes_keys_as_single_filenames(tmp_path: Path) -> None:
    """Keys containing separators cannot escape the log directory."""
    log = AppendLog(tmp_path, record_type=SubagentActivity)
    log.append("../run:one", [_activity(1)])
    assert (tmp_path / "..%2Frun%3Aone.jsonl").exists()
    assert log.read("../run:one") == [_activity(1)]
    assert log.read("..") == []
    assert not log.delete("../../outside")


def test_storage_paths_refuse_filenames_outside_the_directory(tmp_path: Path) -> None:
    """The containment check rejects any filename that would resolve outside the directory."""
    root = tmp_path / "store"
    root.mkdir()
    (tmp_path / "outside.jsonl").write_text("secret\n", encoding="utf-8")
    (root / "linked.jsonl").symlink_to(tmp_path / "outside.jsonl")
    assert _contained_path(root, "run-1.jsonl").parent == root.resolve()
    for filename in ("../outside.jsonl", "nested/run.jsonl", "linked.jsonl", ".."):
        with pytest.raises(ValueError, match="escapes"):
            _contained_path(root, filename)


def test_registry_reopens_through_a_symlinked_directory(tmp_path: Path) -> None:
    """Resolving storage paths keeps filenames matching record IDs behind a symlink."""
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    registry = Registry(tmp_path / "link", record_type=Experiment, key=lambda e: e.id)
    registry.save(Experiment(id="experiment-1", name="A", **_PATHS))
    reopened = Registry(tmp_path / "link", record_type=Experiment, key=lambda e: e.id)
    assert [experiment.id for experiment in reopened.list_all()] == ["experiment-1"]


def test_append_log_ignores_then_replaces_an_interrupted_final_line(tmp_path: Path) -> None:
    """A partial final line is not read and is dropped before the next append."""
    log = AppendLog(tmp_path, record_type=SubagentActivity)
    log.append("run-1", [_activity(1)])
    path = tmp_path / "run-1.jsonl"
    with path.open("a", encoding="utf-8") as file:
        file.write(_activity(2).model_dump_json()[:20])

    assert log.read("run-1") == [_activity(1)]

    log.append("run-1", [_activity(3)])
    assert log.read("run-1") == [_activity(1), _activity(3)]
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_append_log_skips_damaged_complete_lines(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Each damaged line costs only itself, and one warning names the file and count."""
    log = AppendLog(tmp_path, record_type=SubagentActivity)
    log.append("run-1", [_activity(1)])
    path = tmp_path / "run-1.jsonl"
    with path.open("ab") as file:
        file.write(b"{\n")  # Invalid JSON.
        file.write(b'{"sequence": 2}\n')  # Valid JSON that is not a record.
        file.write(b"\xff\xfe\n")  # Invalid UTF-8.
    log.append("run-1", [_activity(3)])
    with path.open("ab") as file:
        file.write(_activity(4).model_dump_json().encode()[:20])  # Interrupted final append.

    with caplog.at_level(logging.WARNING, logger="inventory_arena.services.registry"):
        assert log.read("run-1") == [_activity(1), _activity(3)]

    warnings = [record.getMessage() for record in caplog.records if record.name == "inventory_arena.services.registry"]
    assert warnings == [f"Skipped 3 unreadable line(s) in {path}."]


def test_append_log_delete_reports_whether_a_log_existed(tmp_path: Path) -> None:
    """Deleting removes the file and a second delete is a no-op."""
    log = AppendLog(tmp_path, record_type=SubagentActivity)
    log.append("run-1", [_activity(1)])
    assert log.delete("run-1") is True
    assert log.delete("run-1") is False
    assert log.read("run-1") == []
