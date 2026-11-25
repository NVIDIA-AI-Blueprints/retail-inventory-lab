# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared experiment operations that preserve the owning services' exceptions."""

from __future__ import annotations

from collections.abc import Iterable

from ...helpers import tool_response_json
from ..subagents import SubagentJob, SubagentService
from ..subagents.models import TERMINAL_SUBAGENT_JOB_STATUSES
from .conversation import MAX_CONVERSATION_CHARS, format_conversation
from .models import Experiment, ExperimentStatus
from .service import EXPERIMENT_ID_METADATA_KEY, STAGES, ExperimentService

_MOVE_RECEIPT = (
    "Arena advances the experiment through its stages automatically. Return control to the user "
    "without waiting or polling."
)


def experiment_flags(
    experiment: Experiment, jobs: Iterable[SubagentJob], pending_permission_run_ids: set[str],
) -> dict[str, bool]:
    """Summarize an experiment's live work, review, block, and pending approvals."""
    judge = STAGES[ExperimentStatus.JUDGE].subagent
    alive = [job for job in jobs if job.status not in TERMINAL_SUBAGENT_JOB_STATUSES]
    return {
        "is_running": any(job.subagent != judge for job in alive),
        "is_judging": any(job.subagent == judge for job in alive),
        "is_blocked": experiment.block is not None,
        "is_awaiting_approval": any(job.run_id in pending_permission_run_ids for job in alive),
    }


def stage_jobs(jobs: Iterable[SubagentJob]) -> dict[str, list[SubagentJob]]:
    """Group an experiment's jobs by the stage subagent that ran them."""
    jobs = list(jobs)
    return {
        f"{stage.subagent}_jobs": [job for job in jobs if job.subagent == stage.subagent]
        for stage in STAGES.values()
        if stage.subagent is not None
    }


class ExperimentOperations:
    """Expose experiment behavior without binding it to one tool transport."""

    def __init__(self, experiments: ExperimentService, subagents: SubagentService) -> None:
        self._experiments: ExperimentService = experiments
        self._subagents: SubagentService = subagents

    def _summary(self, experiment: Experiment, jobs: Iterable[SubagentJob]) -> dict[str, object]:
        """Return an experiment without its conversation, with its activity flags."""
        pending = {permission.run_id for permission in self._subagents.list_pending_permissions()}
        return {
            **experiment.model_dump(mode="json", exclude={"messages"}),
            **experiment_flags(experiment, jobs, pending),
        }

    async def list_experiments(self) -> str:
        """List experiment state without repeating every conversation."""
        jobs = self._subagents.list_jobs(alive_only=True)
        return tool_response_json([
            self._summary(
                experiment,
                [job for job in jobs if job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY) == experiment.id],
            )
            for experiment in self._experiments.list_all()
        ])

    async def list_experiment_metrics(self) -> str:
        """List configured experiment metric definitions."""
        return tool_response_json(
            [definition.model_dump(mode="json") for definition in self._experiments.list_metric_definitions()]
        )

    async def get_experiment(self, experiment_id: str) -> str:
        """Return one tracked experiment with its bounded conversation."""
        messages = self._experiments.get_messages(experiment_id)
        experiment = self._experiments.get(experiment_id)
        jobs = self._subagents.list_jobs(alive_only=True, launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
        return tool_response_json({**self._summary(experiment, jobs), "conversation": format_conversation(messages)})

    async def get_experiment_activity(self, experiment_id: str) -> str:
        """Return bounded conversation context and linked worker summaries."""
        messages = self._experiments.get_messages(experiment_id)
        experiment = self._experiments.get(experiment_id)
        jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
        return tool_response_json({
            "experiment": self._summary(experiment, jobs),
            "conversation": format_conversation(messages),
            # Job snapshots and raw finals would repeat the full conversation.
            # Individual results remain available through get_subagent_job.
            **{
                key: [job.model_dump(mode="json", exclude={"messages", "response"}) for job in grouped]
                for key, grouped in stage_jobs(jobs).items()
            },
            "plan_markdown": self._experiments.read_artifact(experiment.plan_md_path),
            "report_markdown": self._experiments.read_artifact(experiment.report_md_path),
        })

    async def add_experiment_message(
        self,
        experiment_id: str,
        content: str,
        message_id: str | None = None,
    ) -> str:
        """Append user instructions to the experiment's shared conversation."""
        message = self._experiments.add_message(experiment_id, content, message_id=message_id)
        return tool_response_json(message.model_dump(mode="json"))

    async def get_experiment_messages(
        self, experiment_id: str, offset: int = 0, limit: int = MAX_CONVERSATION_CHARS,
    ) -> str:
        """Read the full attributed transcript in bounded character pages.

        Character offsets also allow reading a single oversized message across
        multiple pages. Follow ``next_offset`` until it is null.
        """
        if offset < 0 or not 1 <= limit <= MAX_CONVERSATION_CHARS:
            raise ValueError(f"offset must be nonnegative and limit must be between 1 and {MAX_CONVERSATION_CHARS}.")
        # Slice the full transcript so omitted and oversized messages remain
        # readable. Prompt selection never changes the saved conversation.
        transcript = format_conversation(self._experiments.get_messages(experiment_id), max_chars=None)
        end = min(offset + limit, len(transcript))
        return tool_response_json({
            "experiment_id": experiment_id,
            "text": transcript[offset:end],
            "offset": offset,
            "next_offset": end if end < len(transcript) else None,
            "total_characters": len(transcript),
        })

    async def create_experiment(
        self,
        name: str,
        slug: str,
        parent_id: str | None = None,
    ) -> str:
        """Create a draft experiment record and its standard artifacts."""
        experiment = self._experiments.create(
            name=name,
            slug=slug,
            parent_id=parent_id,
        )
        return tool_response_json(experiment.model_dump(mode="json"))

    async def update_experiment(
        self,
        experiment_id: str,
        name: str | None = None,
        parent_id: str | None = None,
    ) -> str:
        """Update an experiment's editable metadata."""
        self._experiments.update(
            experiment_id,
            name=name,
            parent_id=parent_id,
        )
        return "success"

    async def delete_experiment(self, experiment_id: str) -> str:
        """Remove an experiment record while preserving associated artifacts."""
        self._experiments.delete(experiment_id)
        return "success"

    async def move_experiment(
        self,
        experiment_id: str,
        column: ExperimentStatus,
        message: str | None = None,
        message_id: str | None = None,
        *,
        actor_run_id: str | None = None,
    ) -> str:
        """Move an experiment to a column and report its state and new run."""
        experiment, job = await self._experiments.move(
            experiment_id, column, message=message, message_id=message_id, actor_run_id=actor_run_id,
        )
        return tool_response_json({
            "experiment": self._summary(experiment, [] if job is None else [job]),
            "job": None if job is None else job.model_dump(mode="json", exclude={"messages"}),
            "message": _MOVE_RECEIPT,
        })

    async def block_experiment(self, experiment_id: str, reason: str, *, actor_run_id: str | None = None) -> str:
        """Stop an experiment's work and hold its stage until someone moves it."""
        experiment = await self._experiments.block(experiment_id, reason, actor_run_id=actor_run_id)
        return tool_response_json(self._summary(experiment, []))
