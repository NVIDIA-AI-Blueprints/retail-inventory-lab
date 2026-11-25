# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic records persisted as individual JSON files or append-only JSON Lines logs."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from threading import RLock
from typing import Generic, TypeVar
from urllib.parse import quote

from pydantic import BaseModel, ValidationError

RecordT = TypeVar("RecordT", bound=BaseModel)
_LOGGER = logging.getLogger(__name__)


class Registry(Generic[RecordT]):
    """Load records once and persist each change before updating memory."""

    def __init__(
        self,
        path: Path | str,
        *,
        record_type: type[RecordT],
        key: Callable[[RecordT], str],
    ) -> None:
        self._path: Path = Path(path)
        self._record_type: type[RecordT] = record_type
        self._key: Callable[[RecordT], str] = key
        self._lock: RLock = RLock()
        self._records: dict[str, RecordT] = {}

        # JSON is the only storage format; legacy database files are left untouched.
        self._path.mkdir(parents=True, exist_ok=True)
        for record_path in sorted(self._path.glob("*.json")):
            record = self._record_type.model_validate_json(record_path.read_text(encoding="utf-8"))
            record_id = self._key(record)
            if record_path.name != self._record_path(record_id).name:
                raise ValueError(f"Registry filename does not match record ID: {record_path}")
            self._records[record_id] = record

    @property
    def path(self) -> Path:
        """Return the directory that holds this registry's record files."""
        return self._path

    def _record_path(self, record_id: str) -> Path:
        """Encode IDs as single filenames, including IDs containing path separators."""
        return _contained_path(self._path, f"{quote(record_id, safe='')}.json")

    def get(self, record_id: str) -> RecordT | None:
        """Return a validated record by ID."""
        # Callers must save explicitly rather than mutating the cached instance.
        with self._lock:
            record = self._records.get(record_id)
            return record.model_copy(deep=True) if record is not None else None

    def save(self, record: RecordT) -> None:
        """Persist a record."""
        # Round-trip the persisted representation so excluded fields stay excluded.
        payload = json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False) + "\n"
        stored = self._record_type.model_validate_json(payload)
        record_id = self._key(stored)
        # Stage on the same filesystem so replacement is atomic and cleanup is automatic.
        with self._lock, tempfile.TemporaryDirectory(dir=self._path, prefix=".registry-") as staging:
            temporary_path = Path(staging) / "record.tmp"
            with temporary_path.open("w", encoding="utf-8") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, self._record_path(record_id))
            self._records[record_id] = stored

    def delete(self, record_id: str) -> bool:
        """Delete one record and report whether it existed."""
        with self._lock:
            if record_id not in self._records:
                return False
            self._record_path(record_id).unlink()
            del self._records[record_id]
            return True

    def list_all(self) -> list[RecordT]:
        """Return every validated record in stable key order."""
        with self._lock:
            return [self._records[record_id].model_copy(deep=True) for record_id in sorted(self._records)]


class AppendLog(Generic[RecordT]):
    """Append records to one JSON Lines file per key and read them on demand.

    Unlike ``Registry``, nothing is cached in memory, so long logs do not
    accumulate in the process. Each append writes complete lines and syncs
    them before returning. A damaged line costs only that line when read.
    """

    def __init__(self, path: Path | str, *, record_type: type[RecordT]) -> None:
        self._path: Path = Path(path)
        self._record_type: type[RecordT] = record_type
        self._lock: RLock = RLock()
        self._path.mkdir(parents=True, exist_ok=True)

    def _log_path(self, key: str) -> Path:
        """Encode keys as single filenames, including keys containing path separators."""
        return _contained_path(self._path, f"{quote(key, safe='')}.jsonl")

    def append(self, key: str, records: Iterable[RecordT]) -> None:
        """Persist records in order after the complete lines already logged."""
        payload = "".join(
            json.dumps(record.model_dump(mode="json"), sort_keys=True, allow_nan=False) + "\n" for record in records
        )
        if not payload:
            return
        path = self._log_path(key)
        with self._lock:
            _drop_incomplete_line(path)
            with path.open("a", encoding="utf-8") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())

    def read(self, key: str) -> list[RecordT]:
        """Return logged records in append order; a key without a log has none.

        Complete lines that are not valid records are skipped with one warning.
        """
        path = self._log_path(key)
        try:
            with self._lock:
                content = path.read_bytes()
        except FileNotFoundError:
            return []
        records: list[RecordT] = []
        skipped = 0
        # Every complete line ends with a newline; an interrupted append can
        # leave one final partial line, which is not part of the log. Lines are
        # validated as bytes so invalid UTF-8 also costs only its own line.
        for line in content.split(b"\n")[:-1]:
            try:
                records.append(self._record_type.model_validate_json(line))
            except ValidationError:
                skipped += 1
        if skipped:
            _LOGGER.warning("Skipped %d unreadable line(s) in %s.", skipped, path)
        return records

    def delete(self, key: str) -> bool:
        """Delete one log and report whether it existed."""
        with self._lock:
            try:
                self._log_path(key).unlink()
            except FileNotFoundError:
                return False
            return True


def _contained_path(directory: Path, filename: str) -> Path:
    """Join an encoded filename to a storage directory, refusing any path outside it.

    Keys arrive from API requests. Percent-encoding already turns every key into a single
    filename; this check makes the containment explicit, so a future change to the encoding
    cannot reach files outside the directory.
    """
    root = os.path.realpath(directory)
    path = os.path.realpath(os.path.join(root, filename))
    if os.path.dirname(path) != root or not path.startswith(root + os.sep):
        raise ValueError(f"Storage filename escapes {directory}: {filename!r}")
    return Path(path)


def _drop_incomplete_line(path: Path) -> None:
    """Truncate a final line that an interrupted append left without its newline."""
    try:
        with path.open("rb+") as file:
            if file.seek(0, os.SEEK_END) == 0:
                return
            file.seek(-1, os.SEEK_END)
            if file.read(1) == b"\n":
                return
            file.seek(0)
            file.truncate(file.read().rfind(b"\n") + 1)
    except FileNotFoundError:
        return
