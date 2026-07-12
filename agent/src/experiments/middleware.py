"""Agent tool wiring for experiment tracking."""

from __future__ import annotations

import json
from pathlib import Path

from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from .models import ExperimentStatus
from .service import ExperimentService


class CreateExperimentArgs(BaseModel):
    """Arguments for creating an experiment."""

    name: str = Field(description="Human-readable experiment name.")
    parent_id: str | None = Field(default=None, description="Optional parent experiment id.")
    plan_md_path: str | None = Field(default=None, description="Optional draft plan Markdown path.")
    src_dir_path: str | None = Field(default=None, description="Optional experiment source directory path.")
    run_dir_path: str | None = Field(default=None, description="Optional experiment run output directory path.")
    report_md_path: str | None = Field(default=None, description="Optional final report Markdown path.")


class SetExperimentStatusArgs(BaseModel):
    """Arguments for setting an experiment status."""

    experiment_id: str = Field(description="Experiment id.")
    status: ExperimentStatus = Field(description="New experiment lifecycle status.")


class ExperimentJobArgs(BaseModel):
    """Arguments for linking a subagent job to an experiment."""

    experiment_id: str = Field(description="Experiment id.")
    run_id: str = Field(description="Subagent job run id.")


class SetDeveloperJobArgs(BaseModel):
    """Arguments for setting an experiment developer job."""

    experiment_id: str = Field(description="Experiment id.")
    run_id: str | None = Field(default=None, description="Developer subagent job run id, or null to clear.")


class ExperimentMiddleware(AgentMiddleware):
    """Expose experiment tracking tools to the manager agent."""

    def __init__(self, service: ExperimentService) -> None:
        self._service = service
        self.tools = _build_experiment_tools(service)


def _build_experiment_tools(service: ExperimentService) -> list[BaseTool]:
    """Build agent tools backed by the experiment service."""

    @tool("list_experiments")
    def list_experiments() -> str:
        """List all tracked experiments."""
        return _to_json([experiment.model_dump(mode="json") for experiment in service.list_all()])

    @tool("get_experiment")
    def get_experiment(experiment_id: str) -> str:
        """Return one tracked experiment by id."""
        return _to_json(service.get(experiment_id).model_dump(mode="json"))

    @tool("create_experiment", args_schema=CreateExperimentArgs)
    def create_experiment(
        name: str,
        parent_id: str | None = None,
        plan_md_path: str | None = None,
        src_dir_path: str | None = None,
        run_dir_path: str | None = None,
        report_md_path: str | None = None,
    ) -> str:
        """Create a draft experiment record."""
        experiment = service.create(
            name=name,
            parent_id=parent_id,
            plan_md_path=_path_or_none(plan_md_path),
            src_dir_path=_path_or_none(src_dir_path),
            run_dir_path=_path_or_none(run_dir_path),
            report_md_path=_path_or_none(report_md_path),
        )
        return _to_json(experiment.model_dump(mode="json"))

    @tool("set_experiment_status", args_schema=SetExperimentStatusArgs)
    def set_experiment_status(experiment_id: str, status: ExperimentStatus) -> str:
        """Set an experiment lifecycle status."""
        return _to_json(service.set_status(experiment_id, status).model_dump(mode="json"))

    @tool("add_experiment_researcher_job", args_schema=ExperimentJobArgs)
    def add_experiment_researcher_job(experiment_id: str, run_id: str) -> str:
        """Attach a researcher job to an experiment."""
        return _to_json(service.add_researcher_job(experiment_id, run_id).model_dump(mode="json"))

    @tool("set_experiment_developer_job", args_schema=SetDeveloperJobArgs)
    def set_experiment_developer_job(experiment_id: str, run_id: str | None = None) -> str:
        """Attach or clear the active developer job for an experiment."""
        return _to_json(service.set_developer_job(experiment_id, run_id).model_dump(mode="json"))

    return [
        list_experiments,
        get_experiment,
        create_experiment,
        set_experiment_status,
        add_experiment_researcher_job,
        set_experiment_developer_job,
    ]


def _to_json(value: object) -> str:
    """Serialize a tool response as stable JSON."""
    return json.dumps(value, indent=2, sort_keys=True)


def _path_or_none(value: str | None) -> Path | None:
    """Return a path for non-empty text."""
    return Path(value) if value else None
