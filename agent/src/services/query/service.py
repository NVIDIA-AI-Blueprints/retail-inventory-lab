"""Stateless application read-model aggregation."""

from __future__ import annotations

from collections.abc import Callable

from ...helpers import file_read_no_fail
from ..experiments.models import ExperimentStatusDetail
from ..experiments.service import (
    EXPERIMENT_ID_METADATA_KEY,
    ExperimentService,
)
from ..subagents import SubagentJob, SubagentService, SubagentStatus
from .models import ExperimentActivity, ExperimentSummary

_RESEARCHER_ROLE = "researcher"
_DEVELOPER_ROLE = "developer"


class ExperimentQueryService:
    """Build experiment views from authoritative owning services."""

    def __init__(
        self,
        *,
        experiments: ExperimentService,
        subagents: SubagentService,
        is_judging: Callable[[str], bool] | None = None,
    ) -> None:
        self._experiments = experiments
        self._subagents = subagents
        self._is_judging = is_judging or (lambda _experiment_id: False)

    @classmethod
    def from_config(
        cls,
        *,
        experiments: ExperimentService,
        subagents: SubagentService,
        is_judging: Callable[[str], bool] | None = None,
    ) -> ExperimentQueryService:
        """Build the query service from configured owning services."""
        return cls(experiments=experiments, subagents=subagents, is_judging=is_judging)

    def list_statuses(self) -> list[ExperimentStatusDetail]:
        """Return lifecycle status metadata."""
        return self._experiments.list_statuses()

    def list_experiments(self) -> list[ExperimentSummary]:
        """Return experiments with combined subagent and judge activity."""
        active_experiment_ids = {
            experiment_id
            for job in self._subagents.list_jobs(alive_only=True)
            if isinstance(experiment_id := job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY), str)
        }
        return [
            ExperimentSummary(
                **experiment.model_dump(),
                is_running=experiment.id in active_experiment_ids,
                is_judging=self._is_judging(experiment.id),
            )
            for experiment in self._experiments.list_all()
        ]

    def get_experiment(self, experiment_id: str) -> ExperimentSummary:
        """Return one experiment with combined runtime activity."""
        experiment = self._experiments.get(experiment_id)
        is_running = bool(
            self._subagents.list_jobs(
                alive_only=True,
                launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
            )
        )
        return ExperimentSummary(
            **experiment.model_dump(),
            is_running=is_running,
            is_judging=self._is_judging(experiment_id),
        )

    def get_experiment_activity(self, experiment_id: str) -> ExperimentActivity:
        """Return an experiment view with all linked jobs and artifacts."""
        experiment = self.get_experiment(experiment_id)
        jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
        researcher_jobs: list[SubagentJob] = []
        developer_jobs: list[SubagentJob] = []
        jobs_by_role = {_RESEARCHER_ROLE: researcher_jobs, _DEVELOPER_ROLE: developer_jobs}
        for job in jobs:
            jobs_by_role[job.experiment_role].append(job)
        return ExperimentActivity(
            experiment=experiment,
            researcher_jobs=researcher_jobs,
            developer_jobs=developer_jobs,
            plan_markdown=file_read_no_fail(experiment.plan_md_path),
            report_markdown=file_read_no_fail(experiment.report_md_path),
        )

    def list_subagents(self) -> list[dict[str, object]]:
        """Return configured subagent descriptions."""
        return self._subagents.list_subagents()

    def get_subagent_status(self, subagent_name: str) -> SubagentStatus:
        """Return runtime status for one configured subagent."""
        return self._subagents.subagent_status(subagent_name)

    def get_subagent_job(self, run_id: str) -> SubagentJob:
        """Return one persisted subagent job."""
        return self._subagents.get_job(run_id)

    def list_subagent_jobs(self, *, alive_only: bool = False) -> list[dict[str, object]]:
        """Return persisted jobs enriched with backend resumability."""
        resumable = {
            str(subagent["name"]): subagent["resumable"] is True for subagent in self._subagents.list_subagents()
        }
        jobs: list[dict[str, object]] = []
        for job in self._subagents.list_jobs(alive_only=alive_only):
            payload = dict[str, object](job.model_dump(mode="json"))
            payload["resumable"] = resumable.get(job.subagent, False)
            jobs.append(payload)
        return jobs
