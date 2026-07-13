"""Tests for experiment registry and service behavior."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from inventory_lab_assistant.experiments import (
    Experiment,
    ExperimentService,
    ExperimentStatus,
    InvalidExperimentTransitionError,
)
from inventory_lab_assistant.experiments.events import ExperimentStatusChanged, Stop
from inventory_lab_assistant.experiments.registry import ExperimentRegistry
from inventory_lab_assistant.utilities.eventbus import EventBus


def _service(tmp_path: Path, event_bus: EventBus | None = None) -> ExperimentService:
    """Build an isolated experiment service."""
    return ExperimentService(registry=ExperimentRegistry(tmp_path / "experiments"), event_bus=event_bus)


def test_registry_persists_experiment_state(tmp_path: Path) -> None:
    """Experiment state survives reconstruction of the registry."""
    registry = ExperimentRegistry(tmp_path / "experiments")
    experiment = Experiment(
        name="Baseline",
        plan_md_path=Path("plan.md"),
        researcher_jobs=["research-1"],
        developer_job="develop-1",
    )
    registry.save(experiment)

    restored = ExperimentRegistry(tmp_path / "experiments").get(experiment.id)

    assert restored is not None
    assert restored.name == "Baseline"
    assert restored.plan_md_path == Path("plan.md")
    assert restored.researcher_jobs == ["research-1"]
    assert restored.developer_job == "develop-1"


def test_service_enforces_experiment_lifecycle(tmp_path: Path) -> None:
    """Only documented lifecycle transitions are accepted."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search", repo_root=tmp_path)

    with pytest.raises(InvalidExperimentTransitionError, match="DRAFT to DEVELOP"):
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)

    expected = [
        ExperimentStatus.RESEARCH,
        ExperimentStatus.DEVELOP,
        ExperimentStatus.EVALUATE,
        ExperimentStatus.RESEARCH,
        ExperimentStatus.DEVELOP,
        ExperimentStatus.EVALUATE,
        ExperimentStatus.SUCCESS,
    ]
    for status in expected:
        assert service.set_status(experiment.id, status).status is status

    with pytest.raises(InvalidExperimentTransitionError, match="SUCCESS to RESEARCH"):
        service.set_status(experiment.id, ExperimentStatus.RESEARCH)


def test_setting_current_status_is_idempotent(tmp_path: Path) -> None:
    """Reapplying the current status returns the existing record."""
    service = _service(tmp_path)
    experiment = service.create(name="Baseline", slug="baseline", repo_root=tmp_path)

    unchanged = service.set_status(experiment.id, ExperimentStatus.DRAFT)

    assert unchanged == experiment


def test_child_experiment_requires_existing_parent(tmp_path: Path) -> None:
    """Experiment lineage cannot reference a missing parent."""
    service = _service(tmp_path)

    with pytest.raises(KeyError, match="missing-parent"):
        service.create(name="Child", slug="child", repo_root=tmp_path, parent_id="missing-parent")

    parent = service.create(name="Parent", slug="parent", repo_root=tmp_path)
    child = service.create(name="Child", slug="child", repo_root=tmp_path, parent_id=parent.id)
    assert child.parent_id == parent.id


def test_service_creates_artifacts_and_updates_jobs(tmp_path: Path) -> None:
    """Creation materializes standard artifacts and job links remain mutable."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search", repo_root=tmp_path)

    service.add_researcher_job(experiment.id, "research-1")
    updated = service.set_developer_job(experiment.id, "develop-1")

    assert updated.researcher_jobs == ["research-1"]
    assert updated.developer_job == "develop-1"
    assert updated.src_dir_path == tmp_path / "src" / "policy-search"
    assert updated.plan_md_path == tmp_path / "plans" / "policy-search.md"
    assert updated.run_dir_path == tmp_path / "runs" / "policy-search"
    assert updated.report_md_path == tmp_path / "src" / "policy-search" / "README.md"
    assert updated.src_dir_path.is_dir()
    assert updated.plan_md_path.is_file()
    assert updated.run_dir_path.is_dir()
    assert updated.report_md_path.is_file()

    restored = service.get(experiment.id)
    assert restored.src_dir_path == updated.src_dir_path
    assert restored.plan_md_path == updated.plan_md_path
    assert restored.run_dir_path == updated.run_dir_path
    assert restored.report_md_path == updated.report_md_path


@pytest.mark.parametrize("slug", ["", ".", "..", "nested/experiment"])
def test_service_rejects_invalid_slugs(tmp_path: Path, slug: str) -> None:
    """Experiment slugs must stay within the standard artifact directories."""
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="one non-empty relative path segment"):
        service.create(name="Invalid", slug=slug, repo_root=tmp_path)


@pytest.mark.parametrize(
    "existing_path",
    [Path("src/baseline"), Path("plans/baseline.md"), Path("runs/baseline")],
)
def test_service_rejects_slug_with_existing_artifact_path(tmp_path: Path, existing_path: Path) -> None:
    """An existing standard artifact path means the slug is already in use."""
    path = tmp_path / existing_path
    if path.suffix:
        path.parent.mkdir(parents=True)
        path.touch()
    else:
        path.mkdir(parents=True)
    service = _service(tmp_path)

    with pytest.raises(FileExistsError, match="slug 'baseline' is not unique"):
        service.create(name="Baseline", slug="baseline", repo_root=tmp_path)

    assert service.list_all() == []
    assert not (tmp_path / "src" / "baseline").exists() or existing_path == Path("src/baseline")
    assert not (tmp_path / "plans" / "baseline.md").exists() or existing_path == Path("plans/baseline.md")
    assert not (tmp_path / "runs" / "baseline").exists() or existing_path == Path("runs/baseline")


def test_service_defaults_repo_root_to_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Omitting repo_root creates artifacts under the current directory."""
    monkeypatch.chdir(tmp_path)
    service = _service(tmp_path)

    experiment = service.create(name="Baseline", slug="baseline")

    assert experiment.src_dir_path == tmp_path / "src" / "baseline"
    assert experiment.plan_md_path == tmp_path / "plans" / "baseline.md"
    assert experiment.run_dir_path == tmp_path / "runs" / "baseline"
    assert experiment.report_md_path == tmp_path / "src" / "baseline" / "README.md"


def test_status_event_includes_previous_status(tmp_path: Path) -> None:
    """Lifecycle events identify both sides of a transition."""

    async def run_test() -> None:
        event_bus = EventBus()
        service = _service(tmp_path, event_bus)
        experiment = service.create(name="Policy search", slug="policy-search", repo_root=tmp_path)
        event_future = event_bus.wait_for(ExperimentStatusChanged)

        service.set_status(experiment.id, ExperimentStatus.RESEARCH)
        event = await event_future

        assert event.payload["id"] == experiment.id
        assert event.payload["previous_status"] == "DRAFT"
        assert event.payload["status"] == "RESEARCH"

    asyncio.run(run_test())


def test_service_uses_default_reconcile_and_closes(tmp_path: Path) -> None:
    """Experiment startup needs no reconciliation and shutdown publishes its stop event."""

    async def run_test() -> None:
        event_bus = EventBus()
        service = _service(tmp_path, event_bus)

        assert await service.reconcile() is None
        stop_future = event_bus.wait_for(Stop)
        await service.close()
        assert isinstance(await stop_future, Stop)

    asyncio.run(run_test())
