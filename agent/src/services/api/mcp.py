"""FastMCP API transport backed by shared Inventory Agent operations."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastmcp import FastMCP
from fastmcp.server.dependencies import get_http_headers
from pydantic import Field

from ..experiments import ExperimentKPIs, ExperimentService, ExperimentStatus
from ..experiments.operations import ExperimentOperations
from ..subagents import SubagentService
from ..subagents.events import (
    ASSISTANT_THREAD_ID_METADATA_KEY,
    ASSISTANT_WORKSPACE_ROOT_METADATA_KEY,
)
from ..subagents.operations import SubagentOperations

ASSISTANT_THREAD_ID_HEADER = "x-inventory-agent-thread-id"
ASSISTANT_WORKSPACE_ROOT_HEADER = "x-inventory-agent-workspace-root"
_MAX_THREAD_ID_LENGTH = 256
_MAX_WORKSPACE_ROOT_LENGTH = 4096
ExperimentId = Annotated[str, Field(description="Experiment id.")]
ExperimentName = Annotated[str, Field(description="Human-readable experiment name.")]
ExperimentSlug = Annotated[
    str,
    Field(description="Single path segment used for experiment artifact names."),
]
ParentExperimentId = Annotated[
    str | None,
    Field(description="Parent experiment id; required after the first experiment."),
]
Prompt = Annotated[str, Field(description="Task instructions for the subagent.")]
ThreadId = Annotated[
    str | None,
    Field(description="Existing resumable developer thread ID."),
]
RunId = Annotated[str, Field(description="Persisted subagent run ID.")]
SubagentName = Annotated[str, Field(description="Configured subagent name.")]


def build_mcp_server(
    experiments: ExperimentService,
    subagents: SubagentService,
) -> FastMCP:
    """Build the manager-facing MCP server from owning services."""
    server = FastMCP("Inventory Agent Tools")
    experiment_operations = ExperimentOperations(experiments, subagents)
    subagent_operations = SubagentOperations(subagents)

    @server.tool(tags={"query"})
    async def list_experiments() -> str:
        """List all tracked experiments."""
        return await experiment_operations.list_experiments()

    @server.tool(tags={"query"})
    async def get_experiment(experiment_id: ExperimentId) -> str:
        """Return one tracked experiment by id."""
        return await experiment_operations.get_experiment(experiment_id)

    @server.tool(tags={"query"})
    async def get_experiment_activity(experiment_id: ExperimentId) -> str:
        """Return an experiment with all linked researcher and developer jobs."""
        return await experiment_operations.get_experiment_activity(experiment_id)

    @server.tool(tags={"mutation"})
    async def create_experiment(
        name: ExperimentName,
        slug: ExperimentSlug,
        parent_id: ParentExperimentId = None,
    ) -> str:
        """Create a draft experiment record and its standard artifacts."""
        return await experiment_operations.create_experiment(name, slug, parent_id)

    @server.tool(tags={"mutation"})
    async def update_experiment(
        experiment_id: ExperimentId,
        name: str | None = None,
        parent_id: ParentExperimentId = None,
    ) -> str:
        """Update an experiment's editable metadata."""
        return await experiment_operations.update_experiment(
            experiment_id,
            name,
            parent_id,
        )

    @server.tool(tags={"mutation"})
    async def pause_experiment(experiment_id: ExperimentId) -> str:
        """Stop active experiment work and return the experiment to draft."""
        return await experiment_operations.pause_experiment(experiment_id)

    @server.tool(tags={"mutation"})
    async def cancel_experiment(experiment_id: ExperimentId) -> str:
        """Stop active experiment work and finish the experiment as failed."""
        return await experiment_operations.cancel_experiment(experiment_id)

    @server.tool(tags={"mutation"})
    async def finalize_experiment(
        experiment_id: ExperimentId,
        status: ExperimentStatus,
        report_markdown: str,
        kpis: ExperimentKPIs,
    ) -> str:
        """Write the final report, promote KPIs, and finish an experiment."""
        return await experiment_operations.finalize_experiment(
            experiment_id,
            status,
            report_markdown,
            kpis,
        )

    @server.tool(tags={"mutation"})
    async def dispatch_experiment_research(
        experiment_id: ExperimentId,
        prompt: Prompt,
    ) -> str:
        """Request research or return configured disabled-stage guidance."""
        return await experiment_operations.dispatch_experiment_research(
            experiment_id,
            prompt,
            launch_metadata=_assistant_launch_metadata_from_headers(),
        )

    @server.tool(tags={"mutation"})
    async def dispatch_experiment_development(
        experiment_id: ExperimentId,
        prompt: Prompt,
        thread_id: ThreadId = None,
    ) -> str:
        """Dispatch a developer job and link it to an experiment."""
        return await experiment_operations.dispatch_experiment_development(
            experiment_id,
            prompt,
            thread_id,
            launch_metadata=_assistant_launch_metadata_from_headers(),
        )

    @server.tool(tags={"mutation"})
    async def continue_experiment_job(
        experiment_id: ExperimentId,
        run_id: RunId,
        prompt: Prompt,
    ) -> str:
        """Continue an interrupted linked job and preserve experiment history."""
        return await experiment_operations.continue_experiment_job(
            experiment_id,
            run_id,
            prompt,
            launch_metadata=_assistant_launch_metadata_from_headers(),
        )

    @server.tool(tags={"query"})
    async def list_subagents() -> str:
        """List configured subagents by name and backend type."""
        return await subagent_operations.list_subagents()

    @server.tool(tags={"query"})
    async def get_subagent_status(subagent_name: SubagentName) -> str:
        """Return runtime status for a configured subagent."""
        return await subagent_operations.get_subagent_status(subagent_name)

    @server.tool(tags={"query"})
    async def get_subagent_job(run_id: RunId) -> str:
        """Return a persisted subagent job by run ID."""
        return await subagent_operations.get_subagent_job(run_id)

    @server.tool(tags={"query"})
    async def list_subagent_jobs(alive_only: bool = False) -> str:
        """Return persisted subagent jobs, optionally limited to alive jobs."""
        return await subagent_operations.list_subagent_jobs(alive_only)

    @server.tool(tags={"mutation"})
    async def stop_subagent(
        subagent_name: SubagentName,
        thread_id: Annotated[str, Field(description="Subagent backend thread ID to stop.")],
    ) -> str:
        """Stop a running subagent thread."""
        return await subagent_operations.stop_subagent(
            subagent_name,
            thread_id,
            launch_metadata=_assistant_launch_metadata_from_headers(),
        )

    return server


def _assistant_launch_metadata_from_headers() -> dict[str, object] | None:
    """Validate optional MCP headers used for assistant event routing."""
    headers = get_http_headers()
    thread_id = headers.get(ASSISTANT_THREAD_ID_HEADER)
    workspace_root = headers.get(ASSISTANT_WORKSPACE_ROOT_HEADER)
    if workspace_root and not thread_id:
        raise ValueError(f"{ASSISTANT_WORKSPACE_ROOT_HEADER} requires {ASSISTANT_THREAD_ID_HEADER}.")
    if not thread_id:
        return None
    if len(thread_id) > _MAX_THREAD_ID_LENGTH:
        raise ValueError(f"{ASSISTANT_THREAD_ID_HEADER} exceeds {_MAX_THREAD_ID_LENGTH} characters.")
    metadata: dict[str, object] = {ASSISTANT_THREAD_ID_METADATA_KEY: thread_id}
    if workspace_root:
        if len(workspace_root) > _MAX_WORKSPACE_ROOT_LENGTH:
            raise ValueError(f"{ASSISTANT_WORKSPACE_ROOT_HEADER} exceeds {_MAX_WORKSPACE_ROOT_LENGTH} characters.")
        path = Path(workspace_root).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise ValueError(f"{ASSISTANT_WORKSPACE_ROOT_HEADER} must name an existing absolute directory.")
        metadata[ASSISTANT_WORKSPACE_ROOT_METADATA_KEY] = str(path.resolve())
    return metadata
