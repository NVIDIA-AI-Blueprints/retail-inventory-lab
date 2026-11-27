# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live activity of subagent runs.

Backends report what their agents do by thread. ``RunActivity`` attributes
each report to the run that owns the thread, numbers it, merges streamed text,
keeps the run's latest entries in memory while the run lasts, and saves and
publishes changed entries in batches. It also tracks the run's unanswered
permission requests, which live only in this process.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from ..eventbus import EventBus
from ..registry import AppendLog
from .backends import SubagentActivityUpdate
from .events import JobActivity
from .models import SubagentActivity, SubagentActivityKind

ACTIVITY_PAGE_SIZE = 100
"""Entries kept in memory for a live run, saved at most per batch, and returned per page."""

_MAX_MESSAGE_CHARS = 4_000
_FLUSH_INTERVAL_SECONDS = 1.0
# Run logs are bulky local diagnostics; keep them out of Git while the rest of
# .arena/ can be committed. The file keeps itself tracked so the rule travels.
_LOG_GITIGNORE = "*\n!.gitignore\n"
_LOGGER = logging.getLogger(__name__)


class RunActivity:
    """Collect, save, and publish the activity of subagent runs.

    Each backend reports to ``record``. A thread's activity belongs to the run
    linked to it, from ``link`` until that run is closed. ``on_waiting``
    receives a run's ID, and whether the run now waits for a permission
    choice, whenever a permission entry arrives.
    """

    def __init__(
        self,
        log_dir: Path,
        *,
        on_waiting: Callable[[str, bool], object],
        event_bus: EventBus | None = None,
    ) -> None:
        self._log: AppendLog[SubagentActivity] = AppendLog(log_dir, record_type=SubagentActivity)
        gitignore = log_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(_LOG_GITIGNORE, encoding="utf-8")
        self._on_waiting: Callable[[str, bool], object] = on_waiting
        self._event_bus: EventBus | None = event_bus
        self._runs_by_thread: dict[tuple[str, str], str] = {}
        self._items: dict[str, deque[SubagentActivity]] = {}
        self._sequences: dict[str, int] = {}
        self._unsaved: dict[str, dict[int, SubagentActivity]] = {}
        self._flush_handles: dict[str, asyncio.TimerHandle] = {}
        # Unresolved permission requests by run and permission ID. They live only
        # in this process, which is the only one that can deliver a choice.
        self._permissions: dict[str, dict[str, SubagentActivity]] = {}

    def link(self, subagent_name: str, thread_id: str, run_id: str) -> None:
        """Attribute a thread's activity to a run until the run is closed."""
        self._runs_by_thread[(subagent_name, thread_id)] = run_id

    def record(self, subagent_name: str, thread_id: str, update: SubagentActivityUpdate) -> None:
        """Record one update that a backend reported for a thread, for the run that owns the thread.

        Activity on a thread that no run owns, for example while a resumed
        session replays its history, is ignored.
        """
        run_id = self._runs_by_thread.get((subagent_name, thread_id))
        if run_id is None:
            return
        if update.kind is SubagentActivityKind.ASSISTANT:
            # Whitespace between streamed chunks is part of the text, but alone it
            # cannot start a new entry.
            items = self._items.get(run_id)
            continues_text = bool(items and items[-1].kind is SubagentActivityKind.ASSISTANT)
            if not update.message or (not update.message.strip() and not continues_text):
                return
            message = update.message
        else:
            if not update.message.strip():
                return
            message = update.message.strip()
        changed = self._append(run_id, thread_id, update, message)
        if update.kind is SubagentActivityKind.PERMISSION:
            self._track_permission(run_id, changed[-1])
            self._on_waiting(run_id, update.tool_status == "pending" or run_id in self._permissions)
        self._queue(run_id, changed)

    def notice(self, run_id: str, message: str) -> None:
        """Record a notice about a run that belongs to no thread, such as a fallback to the host."""
        update = SubagentActivityUpdate(kind=SubagentActivityKind.NOTICE, message=message)
        self._queue(run_id, self._append(run_id, None, update, message.strip()))

    def _queue(self, run_id: str, changed: list[SubagentActivity]) -> None:
        """Save and publish every created or extended entry, in batches; none is dropped."""
        for activity in changed:
            unsaved = self._unsaved.setdefault(run_id, {})
            unsaved[activity.sequence] = activity
            if len(unsaved) >= ACTIVITY_PAGE_SIZE:
                # Save and publish a full batch now instead of dropping unsaved entries.
                self.flush(run_id)
        if run_id in self._unsaved and run_id not in self._flush_handles:
            self._flush_handles[run_id] = asyncio.get_running_loop().call_later(
                _FLUSH_INTERVAL_SECONDS, self.flush, run_id,
            )

    def flush(self, run_id: str) -> None:
        """Save, then publish, a run's changed entries.

        Streamed assistant text is saved again under the same sequence as it
        grows, so the last saved line for a sequence is its current state.
        """
        handle = self._flush_handles.pop(run_id, None)
        if handle is not None:
            handle.cancel()
        unsaved = self._unsaved.pop(run_id, {})
        if not unsaved:
            return
        batch = [unsaved[sequence] for sequence in sorted(unsaved)]
        try:
            self._log.append(run_id, batch)
        except Exception:
            # Lifecycle changes flush before publishing job events; a failed write must not block them.
            _LOGGER.warning("Unable to save activity for subagent job %s.", run_id, exc_info=True)
        if self._event_bus is not None:
            activity = [item.model_dump(mode="json") for item in batch]
            JobActivity({"run_id": run_id, "activity": activity}).publish(self._event_bus)

    def flush_all(self) -> None:
        """Save, then publish, every run's changed entries."""
        for run_id in tuple(self._unsaved):
            self.flush(run_id)

    def close(self, run_id: str) -> None:
        """Save an ended run's remaining activity and drop its live state; its log keeps the activity."""
        for key in [key for key, owner in self._runs_by_thread.items() if owner == run_id]:
            del self._runs_by_thread[key]
        self._permissions.pop(run_id, None)
        self.flush(run_id)
        self._items.pop(run_id, None)
        self._sequences.pop(run_id, None)

    def page(
        self, run_id: str, *, before: int | None = None, limit: int = ACTIVITY_PAGE_SIZE,
    ) -> list[SubagentActivity]:
        """Return one page of a run's activity in sequence order.

        The page holds the latest ``limit`` entries, or the latest entries with
        a sequence below ``before``. Saved entries are combined with this
        process's newer in-memory copies; a run without a log has none saved.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        try:
            saved = self._log.read(run_id)
        except Exception:
            # A damaged log must not hide the run or its live activity.
            _LOGGER.warning("Unable to read saved activity for subagent job %s.", run_id, exc_info=True)
            saved = []
        # Later lines and in-memory copies hold the current state of each sequence.
        latest = {item.sequence: item for item in saved}
        latest.update((item.sequence, item) for item in self._items.get(run_id, ()))
        sequences = sorted(sequence for sequence in latest if before is None or sequence < before)
        return [latest[sequence] for sequence in sequences[-limit:]]

    def pending_permissions(self, run_id: str | None = None) -> list[SubagentActivity]:
        """Return unanswered permission requests, oldest first, optionally for one run.

        Requests are tracked as they arrive in this process and dropped when
        their run is closed. A request saved by an earlier process is never pending.
        """
        runs = [self._permissions.get(run_id, {})] if run_id is not None else list(self._permissions.values())
        return sorted((request for requests in runs for request in requests.values()), key=lambda item: item.created_at)

    def _track_permission(self, run_id: str, activity: SubagentActivity) -> None:
        """Record a live permission request, or resolve it with a later entry for the same ID."""
        if activity.permission_id is None:
            return
        requests = self._permissions.setdefault(run_id, {})
        if activity.tool_status == "pending" and activity.permission_options:
            requests[activity.permission_id] = activity
        else:
            requests.pop(activity.permission_id, None)
        if not requests:
            del self._permissions[run_id]

    def _append(
        self, run_id: str, thread_id: str | None, update: SubagentActivityUpdate, message: str,
    ) -> list[SubagentActivity]:
        """Append an update and return each entry it created or changed.

        Streamed assistant text extends the latest assistant entry only while
        that entry stays within the message limit, then continues in new
        entries, so the entries concatenate to the exact text. Other updates
        are bounded.
        """
        items = self._items.setdefault(run_id, deque(maxlen=ACTIVITY_PAGE_SIZE))
        changed: list[SubagentActivity] = []
        if update.kind is not SubagentActivityKind.ASSISTANT:
            messages = [_bounded_message(message)]
        else:
            if items and items[-1].kind is update.kind and len(items[-1].message) < _MAX_MESSAGE_CHARS:
                previous = items[-1]
                room = _MAX_MESSAGE_CHARS - len(previous.message)
                items[-1] = previous.model_copy(
                    update={"message": previous.message + message[:room], "created_at": datetime.now(UTC)}
                )
                changed.append(items[-1])
                message = message[room:]
            messages = [
                message[start : start + _MAX_MESSAGE_CHARS] for start in range(0, len(message), _MAX_MESSAGE_CHARS)
            ]
        for part in messages:
            # A run reports activity in one process only, so the counter lives in memory.
            sequence = self._sequences[run_id] = self._sequences.get(run_id, 0) + 1
            activity = SubagentActivity(
                run_id=run_id,
                thread_id=thread_id,
                sequence=sequence,
                kind=update.kind,
                message=part,
                tool_call_id=update.tool_call_id,
                tool_status=update.tool_status,
                permission_id=update.permission_id,
                permission_options=list(update.permission_options),
            )
            items.append(activity)
            changed.append(activity)
        return changed


def _bounded_message(message: str) -> str:
    """Keep the end of an oversized update after a marker counting the omitted characters."""
    if len(message) <= _MAX_MESSAGE_CHARS:
        return message
    # Reserve room for the longest marker this message could need, then report the exact count.
    kept = _MAX_MESSAGE_CHARS - len(f"[{len(message)} earlier characters omitted] ")
    return f"[{len(message) - kept} earlier characters omitted] {message[-kept:]}"
