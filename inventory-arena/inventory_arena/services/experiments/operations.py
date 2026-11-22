# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared experiment operations that preserve the owning services' exceptions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...helpers import tool_response_json
from ..subagents import (
    SubagentJob,
    SubagentJobStatus,
    SubagentService,
)
from .conversation import MAX_CONVERSATION_CHARS, format_conversation
from .models import ExperimentStatus, ExperimentSubagent, MetricValue
from .service import (
    EXPERIMENT_ID_METADATA_KEY,
    ExperimentService,
)

if TYPE_CHECKING:
    from ..inbox import JudgeInboxService

_DISPATCH_RECEIPT_TEMPLATE = (
    "{label} is running asynchronously and linked to the experiment. Return control to the user "
    "without waiting or polling. The judge will evaluate the completed job, and owning services "
    "will apply the next action."
)


class ExperimentOperations:
    """Expose experiment behavior without binding it to one tool transport."""

    def __init__(
        self,
        experiments: ExperimentService,
        subagents: SubagentService,
        judge_inbox: JudgeInboxService | None = None,
    ) -> None:
        self._experiments: ExperimentService = experiments
        self._subagents: SubagentService = subagents
        self._judge_inbox: JudgeInboxService | None = judge_inbox

    async def list_experiments(self) -> str:
        """List experiment state without repeating every conversation."""
        active_experiment_ids = {
            experiment_id
            for job in self._subagents.list_jobs(alive_only=True)
            if isinstance(
                experiment_id := job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY),
                str,
            )
        }
        payloads = [
            {
                **experiment.model_dump(mode="json", exclude={"messages"}),
                "is_running": experiment.id in active_experiment_ids,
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
        is_running = bool(
            self._subagents.list_jobs(
                alive_only=True,
                launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
            )
        )
        return tool_response_json({
            **experiment.model_dump(mode="json", exclude={"messages"}),
            "conversation": format_conversation(experiment.messages),
            "is_running": is_running,
        })

    async def get_experiment_activity(self, experiment_id: str) -> str:
        """Return bounded conversation context and linked worker summaries."""
        messages = self._experiments.get_messages(experiment_id)
        experiment = self._experiments.get(experiment_id)
        jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
        payload = {
            "experiment": {
                **experiment.model_dump(mode="json", exclude={"messages"}),
                "is_running": any(
                    job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}
                    for job in jobs
                ),
            },
            "conversation": format_conversation(messages),
            # Job snapshots and raw finals would repeat the full conversation.
            # Individual results remain available through get_subagent_job.
            "developer_jobs": [
                job.model_dump(mode="json", exclude={"messages", "response"})
                for job in jobs if job.experiment_role == "developer"
            ],
            "evaluator_jobs": [
                job.model_dump(mode="json", exclude={"messages", "response"})
                for job in jobs if job.experiment_role == "evaluator"
            ],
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
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def restart_experiment(self, experiment_id: str) -> str:
        """Stop linked work and reset an experiment to a clean draft."""
        await self._experiments.restart(experiment_id)
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def delete_experiment(self, experiment_id: str) -> str:
        """Remove an experiment record while preserving associated artifacts."""
        self._experiments.delete(experiment_id)
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def cancel_experiment(self, experiment_id: str) -> str:
        """Stop active experiment work and finish the experiment as failed."""
        await self._experiments.cancel(experiment_id)
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def finish_experiment(
        self,
        experiment_id: str,
        metrics: dict[str, MetricValue],
    ) -> str:
        """Use the persisted report and mark an experiment successful."""
        self._experiments.finalize(
            experiment_id,
            status=ExperimentStatus.SUCCESS,
            metrics=metrics,
        )
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def block_experiment(self, experiment_id: str, message: str) -> str:
        """Block the pending judge item for an experiment."""
        if self._judge_inbox is None:
            raise ValueError("Judge inbox service is unavailable.")
        self._judge_inbox.block_experiment(experiment_id, message)
        return "success"

    async def dispatch_experiment(
        self,
        experiment_id: str,
        subagent: ExperimentSubagent,
        message: str | None = None,
        thread_id: str | None = None,
        *,
        action_id: str | None = None,
        message_author: str = "user",
        message_id: str | None = None,
    ) -> str:
        """Dispatch one worker role through the experiment's owning service."""
        stage = "development" if subagent == "developer" else "evaluation"
        job = await self._experiments.dispatch(
            experiment_id,
            subagent,
            message=message,
            thread_id=thread_id,
            action_id=action_id,
            message_author=message_author,
            message_id=message_id,
        )
        if self._judge_inbox is not None:
            if subagent == "evaluator":
                self._judge_inbox.clear_blocked_for_experiment(experiment_id)
            elif thread_id is not None:
                self._judge_inbox.clear_blocked_for_thread(thread_id)
        return _dispatch_response(self._experiments, experiment_id, job, stage.title())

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
        return _dispatch_response(
            self._experiments,
            experiment_id,
            job,
            "Continuation",
        )


def _dispatch_response(
    service: ExperimentService,
    experiment_id: str,
    job: SubagentJob,
    label: str,
) -> str:
    return tool_response_json(
        {
            "experiment": service.get(experiment_id).model_dump(mode="json"),
            "job": job.model_dump(mode="json"),
            "message": _DISPATCH_RECEIPT_TEMPLATE.format(label=label),
        }
    )
