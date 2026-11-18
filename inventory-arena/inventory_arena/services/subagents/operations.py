# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport-neutral operations backed by the subagent service."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from ...helpers import tool_response_json
from ..errors import OperationError
from .backends import SubagentPermissionError
from .models import EXPERIMENT_JOB_ROLE_METADATA_KEY
from .service import SubagentService

if TYPE_CHECKING:
    from ..inbox import JudgeInboxService


class GetSubagentStatusArgs(BaseModel):
    """Arguments for reading configured subagent status."""

    subagent_name: str = Field(description="Configured subagent name.")


class GetSubagentJobArgs(BaseModel):
    """Arguments for reading a persisted subagent job."""

    run_id: str = Field(description="Persisted subagent run ID.")


class ListSubagentJobsArgs(BaseModel):
    """Arguments for listing persisted subagent jobs."""

    alive_only: bool = Field(
        default=False,
        description="Return only pending or running jobs.",
    )


class SubagentOperations:
    """Expose subagent service behavior without binding it to one transport."""

    def __init__(self, service: SubagentService, judge_inbox: JudgeInboxService) -> None:
        self._service: SubagentService = service
        self._judge_inbox = judge_inbox

    async def list_subagents(self) -> str:
        """List configured subagents by name and backend type."""
        return tool_response_json(self._service.list_subagents())

    async def get_subagent_status(self, subagent_name: str) -> str:
        """Return runtime status for a configured subagent."""
        status = self._service.subagent_status(subagent_name)
        return tool_response_json(
            {
                "name": status.name,
                "type": status.type,
                "state": status.state,
                "active_turn_reasoning": list(status.active_turn_reasoning),
                "detail": status.detail,
            }
        )

    async def get_subagent_job(self, run_id: str) -> str:
        """Return a persisted subagent job by run ID."""
        return tool_response_json(self._service.get_job(run_id).model_dump(mode="json"))

    async def list_subagent_jobs(self, alive_only: bool = False) -> str:
        """Return persisted subagent jobs, optionally limited to alive jobs."""
        resumable = {str(item["name"]): item["resumable"] is True for item in self._service.list_subagents()}
        jobs: list[dict[str, object]] = []
        for job in self._service.list_jobs(alive_only=alive_only):
            payload = dict[str, object](job.model_dump(mode="json"))
            payload["resumable"] = (
                resumable.get(job.subagent, False)
                and job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY) != "evaluator"
            )
            jobs.append(payload)
        return tool_response_json(jobs)

    async def list_pending_subagent_permissions(self, run_id: str | None = None) -> str:
        """Return unresolved permission requests and their offered choices."""
        try:
            permissions = self._service.list_pending_permissions(run_id)
        except KeyError as error:
            raise OperationError({"error": "Subagent job not found.", "run_id": run_id}) from error
        return tool_response_json([permission.model_dump(mode="json") for permission in permissions])

    async def resolve_subagent_permission(self, run_id: str, permission_id: str, option_id: str) -> str:
        """Submit the user's selected option for a pending permission request."""
        try:
            await self._service.resolve_permission(run_id, permission_id, option_id)
        except KeyError as error:
            raise OperationError({"resolved": False, "error": "Subagent job not found.", "run_id": run_id}) from error
        except SubagentPermissionError as error:
            raise OperationError(
                {
                    "resolved": False,
                    "error": str(error),
                    "run_id": run_id,
                    "permission_id": permission_id,
                }
            ) from error
        return "success"

    async def stop_subagent(
        self,
        subagent_name: str,
        thread_id: str,
    ) -> str:
        """Stop a running subagent thread."""
        await self._service.stop_thread(subagent_name, thread_id)
        self._judge_inbox.clear_blocked_for_thread(thread_id)
        return "success"
