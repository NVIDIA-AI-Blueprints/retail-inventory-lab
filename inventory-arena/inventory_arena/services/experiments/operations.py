# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared experiment operations that preserve the owning services' exceptions."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from ...helpers import tool_response_json
from ..subagents import (
    SubagentJob,
    SubagentJobStatus,
    SubagentService,
)
from ..subagents.models import EXPERIMENT_JOB_ROLE_METADATA_KEY
from .conversation import MAX_CONVERSATION_CHARS, format_conversation
from .models import Experiment, ExperimentSubagent
from .service import (
    EXPERIMENT_ID_METADATA_KEY,
    ExperimentService,
)

_DISPATCH_RECEIPT_TEMPLATE = (
    "{label} is running asynchronously and linked to the experiment. Return control to the user "
    "without waiting or polling. Arena advances the experiment when the job ends: completed development "
    "is evaluated, a valid evaluation is reviewed by the judge, and a stage that cannot continue is "
    "blocked until it is retried."
)
_STAGE_LABELS = {"developer": "Development", "evaluator": "Evaluation", "judge": "Judge review"}
_ALIVE_STATUSES = frozenset({SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING})
_REVIEWING_STATUSES = frozenset({SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING})


def experiment_activity_flags(
    experiment: Experiment,
    jobs: Iterable[SubagentJob],
    pending_permission_run_ids: Iterable[str] | None = None,
) -> dict[str, bool]:
    """Summarize an experiment's linked work for list and detail views.

    ``is_running`` covers developer and evaluator work, which can change the
    candidate or its evidence. A judge review is reported by ``is_judging``
    only while it is the experiment's current run and running or waiting,
    and by ``is_review_queued`` while it is the current run and still pending,
    for example behind ``subagents.max_concurrent``. ``is_awaiting_approval``
    is included when pending permissions are given.
    """
    alive = [job for job in jobs if job.status in _ALIVE_STATUSES]
    flags = {
        "is_running": any(_job_role(job) != "judge" for job in alive),
        "is_judging": any(
            _job_role(job) == "judge"
            and job.run_id == experiment.current_run_id
            and job.status in _REVIEWING_STATUSES
            for job in alive
        ),
        "is_review_queued": any(
            _job_role(job) == "judge"
            and job.run_id == experiment.current_run_id
            and job.status is SubagentJobStatus.PENDING
            for job in alive
        ),
        "is_blocked": experiment.block is not None,
    }
    if pending_permission_run_ids is not None:
        awaiting = set(pending_permission_run_ids)
        flags["is_awaiting_approval"] = any(job.run_id in awaiting for job in alive)
    return flags


class ExperimentOperations:
    """Expose experiment behavior without binding it to one tool transport."""

    def __init__(self, experiments: ExperimentService, subagents: SubagentService) -> None:
        self._experiments: ExperimentService = experiments
        self._subagents: SubagentService = subagents

    async def list_experiments(self) -> str:
        """List experiment state without repeating every conversation."""
        jobs_by_experiment: dict[str, list[SubagentJob]] = {}
        for job in self._subagents.list_jobs(alive_only=True):
            experiment_id = job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY)
            if isinstance(experiment_id, str):
                jobs_by_experiment.setdefault(experiment_id, []).append(job)
        payloads = [
            {
                **experiment.model_dump(mode="json", exclude={"messages"}),
                **experiment_activity_flags(experiment, jobs_by_experiment.get(experiment.id, ())),
            }
            for experiment in self._experiments.list_all()
        ]
        return tool_response_json(payloads)

    async def list_experiment_metrics(self) -> str:
        """List configured experiment metric definitions."""
        return tool_response_json(
            [definition.model_dump(mode="json") for definition in self._experiments.list_metric_definitions()]
        )

    async def get_experiment(self, experiment_id: str) -> str:
        """Return one tracked experiment by id."""
        self._experiments.get_messages(experiment_id)
        experiment = self._experiments.get(experiment_id)
        jobs = self._subagents.list_jobs(
            alive_only=True,
            launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
        )
        return tool_response_json({
            **experiment.model_dump(mode="json", exclude={"messages"}),
            "conversation": format_conversation(experiment.messages),
            **experiment_activity_flags(experiment, jobs),
        })

    async def get_experiment_activity(self, experiment_id: str) -> str:
        """Return bounded conversation context and linked worker summaries."""
        messages = self._experiments.get_messages(experiment_id)
        experiment = self._experiments.get(experiment_id)
        jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})

        def summaries(role: str) -> list[dict[str, object]]:
            # Job snapshots and raw finals would repeat the full conversation.
            # Individual results remain available through get_subagent_job.
            return [
                job.model_dump(mode="json", exclude={"messages", "response"})
                for job in jobs if _job_role(job) == role
            ]

        payload = {
            "experiment": {
                **experiment.model_dump(mode="json", exclude={"messages"}),
                **experiment_activity_flags(experiment, jobs),
            },
            "conversation": format_conversation(messages),
            "developer_jobs": summaries("developer"),
            "evaluator_jobs": summaries("evaluator"),
            "judge_jobs": summaries("judge"),
            "plan_markdown": self._experiments.read_artifact(experiment.plan_md_path),
            "report_markdown": self._experiments.read_artifact(experiment.report_md_path),
        }
        return tool_response_json(payload)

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

    async def pause_experiment(self, experiment_id: str) -> str:
        """Stop active experiment work and return the experiment to draft."""
        await self._experiments.pause(experiment_id)
        return "success"

    async def restart_experiment(self, experiment_id: str) -> str:
        """Stop linked work and reset an experiment to a clean draft."""
        await self._experiments.restart(experiment_id)
        return "success"

    async def delete_experiment(self, experiment_id: str) -> str:
        """Remove an experiment record while preserving associated artifacts."""
        await self._experiments.delete(experiment_id)
        return "success"

    async def cancel_experiment(self, experiment_id: str) -> str:
        """Stop active experiment work and finish the experiment as failed."""
        await self._experiments.cancel(experiment_id)
        return "success"

    async def finish_experiment(self, experiment_id: str) -> str:
        """Promote the evaluation's provisional metrics and mark an experiment successful."""
        await self._experiments.finish(experiment_id)
        return "success"

    async def block_experiment(self, experiment_id: str, message: str) -> str:
        """Hold the experiment's current stage until a retry or another manual action."""
        await self._experiments.block(experiment_id, message)
        return "success"

    async def retry_experiment(
        self, experiment_id: str, *, expected_block_created_at: datetime | None = None,
    ) -> str:
        """Clear a block and dispatch the role its stage needs, optionally only for the reviewed block."""
        job = await self._experiments.retry(experiment_id, expected_block_created_at=expected_block_created_at)
        return _dispatch_response(self._experiments, experiment_id, job)

    async def dispatch_experiment(
        self,
        experiment_id: str,
        subagent: ExperimentSubagent,
        message: str | None = None,
        thread_id: str | None = None,
        *,
        message_id: str | None = None,
    ) -> str:
        """Dispatch one worker role through the experiment's owning service."""
        job = await self._experiments.dispatch(
            experiment_id,
            subagent,
            message=message,
            thread_id=thread_id,
            message_id=message_id,
        )
        return _dispatch_response(self._experiments, experiment_id, job, _STAGE_LABELS[subagent])

    async def continue_experiment_job(
        self,
        experiment_id: str,
        run_id: str,
        message: str,
    ) -> str:
        """Continue an interrupted linked job."""
        job = await self._experiments.continue_job(
            experiment_id,
            run_id,
            message,
        )
        return _dispatch_response(self._experiments, experiment_id, job, "Continuation")

    async def steer_subagent(self, run_id: str, message: str, message_id: str) -> str:
        """Send a user message to a running developer or judge without stopping it."""
        delivery = await self._experiments.steer(run_id, content=message, message_id=message_id)
        return tool_response_json(delivery.model_dump(mode="json"))

    async def stop_and_send_subagent(self, run_id: str, message: str, message_id: str) -> str:
        """Stop a running developer or judge and send the message to a new run of its role."""
        job = await self._experiments.stop_and_send(run_id, content=message, message_id=message_id)
        return _dispatch_response(self._experiments, str(job.launch_metadata[EXPERIMENT_ID_METADATA_KEY]), job)


def _job_role(job: SubagentJob) -> object:
    """Return a job's experiment role without rejecting legacy metadata."""
    return job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY)


def _dispatch_response(
    service: ExperimentService,
    experiment_id: str,
    job: SubagentJob,
    label: str | None = None,
) -> str:
    role = _job_role(job)
    return tool_response_json(
        {
            "experiment": service.get(experiment_id).model_dump(mode="json"),
            "job": job.model_dump(mode="json"),
            "message": _DISPATCH_RECEIPT_TEMPLATE.format(
                label=label or _STAGE_LABELS.get(role if isinstance(role, str) else "", "The job"),
            ),
        }
    )
