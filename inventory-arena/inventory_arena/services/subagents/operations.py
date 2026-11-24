# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared subagent operations that preserve the owning service's exceptions."""

from __future__ import annotations

from ...helpers import tool_response_json
from .backends import SubagentSteeringCapability
from .models import EXPERIMENT_JOB_ROLE_METADATA_KEY
from .service import SubagentService

_STATUS_ACTIVITY_LIMIT = 20
# Evaluations are processes and every judge review starts a fresh session.
_NON_RESUMABLE_ROLES = frozenset({"evaluator", "judge"})


def steering_status_payload(capability: SubagentSteeringCapability) -> dict[str, object]:
    """Return a run's live steering capability as JSON-compatible data."""
    return {
        "supported": capability.supported,
        "connection_generation": capability.connection_generation,
        "reason": capability.reason,
    }


class SubagentOperations:
    """Expose subagent service behavior without binding it to one transport."""

    def __init__(self, service: SubagentService) -> None:
        self._service: SubagentService = service

    async def list_subagents(self) -> str:
        """List configured subagents by name and backend type."""
        return tool_response_json(self._service.list_subagents())

    async def get_subagent_status(self, subagent_name: str) -> str:
        """Return runtime status and the active run's latest activity for a configured subagent."""
        status = self._service.subagent_status(subagent_name)
        active_run_id = next(
            (
                job.run_id
                for job in self._service.list_jobs(alive_only=True)
                if job.subagent == subagent_name
                and status.active_thread_id is not None
                and job.thread_id == status.active_thread_id
            ),
            None,
        )
        # Use the service's public activity channel, which never contains raw agent thoughts.
        recent_activity = (
            []
            if active_run_id is None
            else [
                activity.model_dump(mode="json")
                for activity in self._service.list_job_activity(active_run_id, limit=_STATUS_ACTIVITY_LIMIT)
            ]
        )
        return tool_response_json(
            {
                "name": status.name,
                "type": status.type,
                "state": status.state,
                "active_run_id": active_run_id,
                "recent_activity": recent_activity,
                "detail": status.detail,
            }
        )

    async def get_subagent_job(self, run_id: str) -> str:
        """Return a persisted subagent job by run ID and whether it accepts live steering now."""
        job = self._service.get_job(run_id)
        return tool_response_json({
            **job.model_dump(mode="json"),
            "steering_status": steering_status_payload(self._service.steering_status(run_id)),
        })

    async def list_subagent_jobs(self, alive_only: bool = False) -> str:
        """List job state without repeating saved context or final responses."""
        resumable = {str(item["name"]): item["resumable"] is True for item in self._service.list_subagents()}
        jobs: list[dict[str, object]] = []
        for job in self._service.list_jobs(alive_only=alive_only):
            payload = dict[str, object](job.model_dump(mode="json", exclude={"messages", "response"}))
            payload["resumable"] = (
                resumable.get(job.subagent, False)
                and job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY) not in _NON_RESUMABLE_ROLES
            )
            jobs.append(payload)
        return tool_response_json(jobs)

    async def list_pending_subagent_permissions(self, run_id: str | None = None) -> str:
        """Return unresolved permission requests and their offered choices."""
        permissions = self._service.list_pending_permissions(run_id)
        return tool_response_json([permission.model_dump(mode="json") for permission in permissions])

    async def resolve_subagent_permission(self, run_id: str, permission_id: str, option_id: str) -> str:
        """Submit the user's selected option for a pending permission request."""
        await self._service.resolve_permission(run_id, permission_id, option_id)
        return "success"

    async def stop_subagent(
        self,
        subagent_name: str,
        thread_id: str,
    ) -> str:
        """Stop a running subagent thread."""
        await self._service.stop_thread(subagent_name, thread_id)
        return "success"
