"""Experiment service for tracking assistant-run policy experiments."""

from __future__ import annotations

from pathlib import Path

from ..config import EXPERIMENT_STORE
from ..utilities.eventbus import AssistantService, EventBus
from .events import ExperimentCreated, ExperimentStatusChanged, ExperimentUpdated, Stop
from .models import Experiment, ExperimentStatus
from .registry import ExperimentRegistry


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

    async def reconcile(self) -> dict[str, int]:
        """Reconcile persisted experiments after startup."""
        return {"experiments": len(self._registry.list_all())}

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
        """Create a new draft experiment."""
        experiment = self._registry.create(
            name=name,
            parent_id=parent_id,
            plan_md_path=plan_md_path,
            src_dir_path=src_dir_path,
            run_dir_path=run_dir_path,
            report_md_path=report_md_path,
        )
        self._publish(ExperimentCreated(_experiment_payload(experiment)))
        return experiment

    def get(self, experiment_id: str) -> Experiment:
        """Return an experiment by id."""
        return self._registry[experiment_id]

    def list_all(self) -> list[Experiment]:
        """Return all experiments."""
        return self._registry.list_all()

    def set_status(self, experiment_id: str, status: ExperimentStatus) -> Experiment:
        """Update an experiment lifecycle status."""
        experiment = self._registry.set_status(experiment_id, status)
        self._publish(ExperimentStatusChanged(_experiment_payload(experiment)))
        return experiment

    def add_researcher_job(self, experiment_id: str, run_id: str) -> Experiment:
        """Attach a researcher subagent job to an experiment."""
        experiment = self._registry.add_researcher_job(experiment_id, run_id)
        self._publish(ExperimentUpdated(_experiment_payload(experiment)))
        return experiment

    def set_developer_job(self, experiment_id: str, run_id: str | None) -> Experiment:
        """Attach or clear an experiment developer subagent job."""
        experiment = self._registry.set_developer_job(experiment_id, run_id)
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
