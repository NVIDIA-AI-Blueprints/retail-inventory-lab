"""Persistent experiment registry backed by diskcache."""

from __future__ import annotations

from pathlib import Path

from diskcache import Index  # type: ignore[import-untyped]

from .models import Experiment, ExperimentStatus


class ExperimentRegistry:
    """diskcache-backed experiment registry."""

    def __init__(self, path: Path | str) -> None:
        self._records: Index = Index(str(Path(path)))

    def create(
        self,
        *,
        name: str,
        parent_id: str | None = None,
        plan_md_path: Path | None = None,
        src_dir_path: Path | None = None,
        run_dir_path: Path | None = None,
        report_md_path: Path | None = None,
    ) -> Experiment:
        """Create and persist a draft experiment."""
        experiment = Experiment(
            name=name,
            parent_id=parent_id,
            plan_md_path=plan_md_path,
            src_dir_path=src_dir_path,
            run_dir_path=run_dir_path,
            report_md_path=report_md_path,
        )
        self.save(experiment)
        return experiment

    def get(self, experiment_id: str) -> Experiment | None:
        """Return an experiment by id."""
        payload = self._records.get(experiment_id)
        return Experiment.model_validate(payload) if isinstance(payload, dict) else None

    def __getitem__(self, experiment_id: str) -> Experiment:
        """Return an experiment by id or raise KeyError."""
        experiment = self.get(experiment_id)
        if experiment is None:
            raise KeyError(experiment_id)
        return experiment

    def save(self, experiment: Experiment) -> None:
        """Persist an experiment."""
        self._records[experiment.id] = experiment.model_dump(mode="json")

    def list_all(self) -> list[Experiment]:
        """Return all experiments in stable order."""
        records = [
            Experiment.model_validate(payload) for payload in self._records.values() if isinstance(payload, dict)
        ]
        return sorted(records, key=lambda record: record.id)

    def set_status(self, experiment_id: str, status: ExperimentStatus) -> Experiment:
        """Persist an experiment status change."""
        experiment = self[experiment_id]
        experiment.status = status
        self.save(experiment)
        return experiment

    def add_researcher_job(self, experiment_id: str, run_id: str) -> Experiment:
        """Attach a researcher job to an experiment."""
        experiment = self[experiment_id]
        if run_id not in experiment.researcher_jobs:
            experiment.researcher_jobs.append(run_id)
        self.save(experiment)
        return experiment

    def set_developer_job(self, experiment_id: str, run_id: str | None) -> Experiment:
        """Attach or clear the active developer job for an experiment."""
        experiment = self[experiment_id]
        experiment.developer_job = run_id
        self.save(experiment)
        return experiment
