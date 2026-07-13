"""Persistent experiment registry backed by diskcache."""

from __future__ import annotations

from pathlib import Path

from diskcache import Index  # type: ignore[import-untyped]

from .models import Experiment


class ExperimentRegistry:
    """Apply Pydantic serialization and validation around a persistent, dictionary-like diskcache Index."""

    def __init__(self, path: Path | str) -> None:
        self._records: Index = Index(str(Path(path)))

    def get(self, experiment_id: str) -> Experiment | None:
        """Return an experiment by id."""
        payload = self._records.get(experiment_id)
        return Experiment.model_validate(payload) if isinstance(payload, dict) else None

    def save(self, experiment: Experiment) -> None:
        """Persist an experiment."""
        self._records[experiment.id] = experiment.model_dump(mode="json")

    def list_all(self) -> list[Experiment]:
        """Return all experiments in stable order."""
        records = [
            Experiment.model_validate(payload) for payload in self._records.values() if isinstance(payload, dict)
        ]
        return sorted(records, key=lambda record: record.id)
