"""Tests for combined experiment visibility."""

from __future__ import annotations

from pathlib import Path

from inventory_agent.services.experiments import Experiment, ExperimentService
from inventory_agent.services.experiments.service import EXPERIMENT_ID_METADATA_KEY
from inventory_agent.services.query import ExperimentQueryService
from inventory_agent.services.registry import Registry
from inventory_agent.services.subagents import SubagentJob, SubagentJobStatus
from inventory_agent.services.subagents.models import EXPERIMENT_JOB_ROLE_METADATA_KEY


class _SubagentQueries:
    """Minimal authoritative job source for query aggregation."""

    def __init__(self, jobs: list[SubagentJob]) -> None:
        self.jobs = jobs

    def list_jobs(
        self,
        alive_only: bool = False,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> list[SubagentJob]:
        jobs = self.jobs
        if alive_only:
            jobs = [job for job in jobs if job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING}]
        if launch_metadata is not None:
            jobs = [
                job
                for job in jobs
                if all(job.launch_metadata.get(key) == value for key, value in launch_metadata.items())
            ]
        return jobs


def test_experiment_queries_combine_subagent_and_judge_activity(tmp_path: Path) -> None:
    """One read model reports lifecycle, worker, and judge state."""
    experiments = ExperimentService(
        registry=Registry(
            tmp_path / "experiments",
            record_type=Experiment,
            key=lambda experiment: experiment.id,
        ),
        repo_root=tmp_path,
    )
    experiment = experiments.create(name="Policy", slug="policy")
    job = SubagentJob(
        subagent="developer",
        prompt="Implement",
        status=SubagentJobStatus.RUNNING,
        launch_metadata={
            EXPERIMENT_ID_METADATA_KEY: experiment.id,
            EXPERIMENT_JOB_ROLE_METADATA_KEY: "developer",
        },
    )
    queries = ExperimentQueryService(
        experiments=experiments,
        subagents=_SubagentQueries([job]),  # type: ignore[arg-type]
        is_judging=lambda experiment_id: experiment_id == experiment.id,
    )

    summary = queries.list_experiments()[0]
    activity = queries.get_experiment_activity(experiment.id)

    assert summary.is_running is True
    assert summary.is_judging is True
    assert activity.experiment == summary
    assert activity.developer_jobs == [job]
    assert job.experiment_role == "developer"
