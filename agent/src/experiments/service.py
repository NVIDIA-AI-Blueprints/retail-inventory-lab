"""Experiment service for tracking assistant-run policy experiments."""

from __future__ import annotations

from pathlib import Path

from ..config import EXPERIMENT_STORE
from ..utilities.eventbus import AssistantService, EventBus
from .events import ExperimentCreated, ExperimentStatusChanged, ExperimentUpdated, Stop
from .models import Experiment, ExperimentStatus
from .registry import ExperimentRegistry

_ALLOWED_TRANSITIONS: dict[ExperimentStatus, frozenset[ExperimentStatus]] = {
    ExperimentStatus.DRAFT: frozenset({ExperimentStatus.RESEARCH}),
    ExperimentStatus.RESEARCH: frozenset({ExperimentStatus.DEVELOP}),
    ExperimentStatus.DEVELOP: frozenset({ExperimentStatus.EVALUATE}),
    ExperimentStatus.EVALUATE: frozenset(
        {
            ExperimentStatus.RESEARCH,
            ExperimentStatus.DEVELOP,
            ExperimentStatus.SUCCESS,
            ExperimentStatus.FAIL,
        }
    ),
    ExperimentStatus.SUCCESS: frozenset(),
    ExperimentStatus.FAIL: frozenset(),
}


class InvalidExperimentTransitionError(ValueError):
    """Raised when an experiment lifecycle transition is not allowed."""

    def __init__(self, experiment_id: str, current: ExperimentStatus, requested: ExperimentStatus) -> None:
        self.experiment_id = experiment_id
        self.current = current
        self.requested = requested
        super().__init__(f"Experiment {experiment_id} cannot transition from {current} to {requested}.")


class ExperimentService(AssistantService):
    """Manage experiment records and their persisted state."""

    service_name = "experiments"

    def __init__(
        self,
        *,
        registry: ExperimentRegistry,
        event_bus: EventBus | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._registry = registry

    @classmethod
    def from_config(
        cls,
        *,
        registry_path: Path | str | None = None,
        event_bus: EventBus | None = None,
    ) -> ExperimentService:
        """Build a service from default experiment configuration."""
        return cls(
            registry=ExperimentRegistry(EXPERIMENT_STORE if registry_path is None else registry_path),
            event_bus=event_bus,
        )

    def create(
        self,
        *,
        name: str,
        slug: str,
        repo_root: Path | None = None,
        parent_id: str | None = None,
    ) -> Experiment:
        """Create a draft experiment and its standard artifact paths."""
        if parent_id is not None:
            self.get(parent_id)
        slug_path = Path(slug)
        if not slug or slug_path.is_absolute() or len(slug_path.parts) != 1 or slug in {".", ".."}:
            raise ValueError("Experiment slug must be one non-empty relative path segment.")

        root = (repo_root or Path.cwd()).expanduser().resolve()
        src_dir_path = root / "src" / slug
        plan_md_path = root / "plans" / f"{slug}.md"
        run_dir_path = root / "runs" / slug
        report_md_path = src_dir_path / "README.md"

        artifact_paths = (src_dir_path, plan_md_path, run_dir_path, report_md_path)
        existing_paths = [path for path in artifact_paths if path.exists()]
        if existing_paths:
            paths = ", ".join(str(path) for path in existing_paths)
            raise FileExistsError(f"Experiment slug {slug!r} is not unique; artifact paths already exist: {paths}")

        src_dir_path.mkdir(parents=True)
        run_dir_path.mkdir(parents=True)
        plan_md_path.parent.mkdir(parents=True, exist_ok=True)
        plan_md_path.touch()
        report_md_path.touch()

        experiment = Experiment(
            name=name,
            parent_id=parent_id,
            plan_md_path=plan_md_path,
            src_dir_path=src_dir_path,
            run_dir_path=run_dir_path,
            report_md_path=report_md_path,
        )
        self._registry.save(experiment)
        self._publish(ExperimentCreated(_experiment_payload(experiment)))
        return experiment

    def get(self, experiment_id: str) -> Experiment:
        """Return an experiment by id."""
        experiment = self._registry.get(experiment_id)
        if experiment is None:
            raise KeyError(experiment_id)
        return experiment

    def list_all(self) -> list[Experiment]:
        """Return all experiments."""
        return self._registry.list_all()

    def set_status(self, experiment_id: str, status: ExperimentStatus) -> Experiment:
        """Update an experiment lifecycle status."""
        current = self.get(experiment_id)
        if current.status is status:
            return current
        if status not in _ALLOWED_TRANSITIONS[current.status]:
            raise InvalidExperimentTransitionError(experiment_id, current.status, status)
        previous_status = current.status
        current.status = status
        self._registry.save(current)
        payload = _experiment_payload(current)
        payload["previous_status"] = previous_status.value
        self._publish(ExperimentStatusChanged(payload))
        return current

    def add_researcher_job(self, experiment_id: str, run_id: str) -> Experiment:
        """Attach a researcher subagent job to an experiment."""
        experiment = self.get(experiment_id)
        if run_id not in experiment.researcher_jobs:
            experiment.researcher_jobs.append(run_id)
        self._registry.save(experiment)
        self._publish(ExperimentUpdated(_experiment_payload(experiment)))
        return experiment

    def set_developer_job(self, experiment_id: str, run_id: str | None) -> Experiment:
        """Attach or clear an experiment developer subagent job."""
        experiment = self.get(experiment_id)
        experiment.developer_job = run_id
        self._registry.save(experiment)
        self._publish(ExperimentUpdated(_experiment_payload(experiment)))
        return experiment

    async def close(self) -> None:
        """Close the service and publish an experiments stop event."""
        await super().close()
        if self._event_bus is not None:
            Stop().publish(self._event_bus)

    def _publish(self, event: ExperimentCreated | ExperimentUpdated | ExperimentStatusChanged) -> None:
        """Publish an experiment event when the service has an event bus."""
        if self._event_bus is not None:
            event.publish(self._event_bus)


def _experiment_payload(experiment: Experiment) -> dict[str, object]:
    """Return the standard event payload for an experiment record."""
    return experiment.model_dump(mode="json")
