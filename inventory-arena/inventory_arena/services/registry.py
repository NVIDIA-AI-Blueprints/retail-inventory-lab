# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-memory Pydantic records persisted as individual JSON files."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from threading import RLock
from typing import Generic, TypeVar
from urllib.parse import quote

from pydantic import BaseModel

RecordT = TypeVar("RecordT", bound=BaseModel)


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
            if record_path != self._record_path(record_id):
                raise ValueError(f"Registry filename does not match record ID: {record_path}")
            self._records[record_id] = record

    def _record_path(self, record_id: str) -> Path:
        """Encode IDs as single filenames, including IDs containing path separators."""
        return self._path / f"{quote(record_id, safe='')}.json"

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
