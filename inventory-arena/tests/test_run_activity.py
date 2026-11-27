# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for run activity on its own, without a subagent service."""

from __future__ import annotations

import asyncio
from pathlib import Path

from inventory_arena.services.subagents import (
    SubagentActivityKind,
    SubagentActivityUpdate,
    SubagentPermissionOption,
)
from inventory_arena.services.subagents.activity import RunActivity

_TOOL = SubagentActivityUpdate(SubagentActivityKind.TOOL, "Run tests", tool_status="completed")


def _permission(status: str) -> SubagentActivityUpdate:
    """Build a permission request, or its answer when given another status."""
    options = (SubagentPermissionOption(option_id="once", name="Allow once", kind="allow_once"),)
    return SubagentActivityUpdate(
        SubagentActivityKind.PERMISSION, "Install dependency", tool_status=status, permission_id="permission-1",
        permission_options=options if status == "pending" else (),
    )


def test_a_threads_activity_belongs_to_its_linked_run_until_the_run_closes(tmp_path: Path) -> None:
    """Reports before the link, for another subagent's thread, or after the close are ignored; the log keeps one."""

    async def scenario() -> None:
        activity = RunActivity(tmp_path / "activity", on_waiting=lambda _run_id, _waiting: None)
        activity.record("developer", "thread-1", _TOOL)
        activity.link("developer", "thread-1", "run-1")
        activity.record("developer", "thread-1", _TOOL)
        activity.record("judge", "thread-1", _TOOL)
        activity.close("run-1")
        activity.record("developer", "thread-1", _TOOL)

        assert [(item.sequence, item.message) for item in activity.page("run-1")] == [(1, "Run tests")]
        assert (tmp_path / "activity" / ".gitignore").read_text(encoding="utf-8") == "*\n!.gitignore\n"

    asyncio.run(scenario())


def test_a_permission_request_reports_waiting_until_it_is_answered(tmp_path: Path) -> None:
    """The run waits while its request is pending, and an answer or the run's close ends the request."""

    async def scenario() -> None:
        waiting: list[tuple[str, bool]] = []
        activity = RunActivity(tmp_path / "activity", on_waiting=lambda run_id, value: waiting.append((run_id, value)))
        activity.link("developer", "thread-1", "run-1")

        activity.record("developer", "thread-1", _permission("pending"))
        assert [item.permission_id for item in activity.pending_permissions("run-1")] == ["permission-1"]
        activity.record("developer", "thread-1", _permission("allowed_once"))
        assert activity.pending_permissions() == []
        activity.record("developer", "thread-1", _permission("pending"))
        activity.close("run-1")

        assert waiting == [("run-1", True), ("run-1", False), ("run-1", True)]
        assert activity.pending_permissions() == []

    asyncio.run(scenario())
