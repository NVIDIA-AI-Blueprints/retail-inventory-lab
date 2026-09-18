"""Generic Pydantic record persistence backed by diskcache."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Generic, TypeVar

from diskcache import Index  # type: ignore[import-untyped]  # pyright: ignore[reportMissingTypeStubs]
from pydantic import BaseModel

RecordT = TypeVar("RecordT", bound=BaseModel)


class Registry(Generic[RecordT]):
    """Apply Pydantic serialization and validation around a diskcache index."""

    def __init__(
        self,
        path: Path | str,
        *,
        record_type: type[RecordT],
        key: Callable[[RecordT], str],
    ) -> None:
        self._records: Index = Index(str(Path(path)))
        self._record_type: type[RecordT] = record_type
        self._key: Callable[[RecordT], str] = key

    def get(self, record_id: str) -> RecordT | None:
        """Return a validated record by ID."""
        payload = self._records.get(record_id)  # pyright: ignore[reportUnknownMemberType]
        return self._record_type.model_validate(payload) if isinstance(payload, dict) else None

    def save(self, record: RecordT) -> None:
        """Persist a record."""
        self._records[self._key(record)] = record.model_dump(mode="json")

    def delete(self, record_id: str) -> bool:
        """Delete one record and report whether it existed."""
        if record_id not in self._records:
            return False
        del self._records[record_id]
        return True

    def list_all(self) -> list[RecordT]:
        """Return every validated record in stable key order."""
        records = [
            self._record_type.model_validate(payload)
            for payload in self._records.values()
            if isinstance(payload, dict)
        ]
        return sorted(records, key=self._key)
