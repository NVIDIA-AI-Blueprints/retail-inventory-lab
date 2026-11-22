# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable judge inbox and lifecycle tool execution."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Literal, cast

from langchain_core.messages import AIMessage
from langsmith import tracing_context
from typing_extensions import override

from ...agent.judge import JudgeGraph
from ...config import JUDGE_INBOX_STORE
from ...helpers import nested_get
from ..eventbus import ApplicationService, AssistantEvent, EventBus
from ..experiments import ExperimentNotFoundError, ExperimentService
from ..experiments.conversation import CONVERSATION_READ_HINT, format_conversation
from ..registry import Registry
from ..subagents.events import JobEnd
from .events import JudgeApplyBlocked, JudgeApplyResumed
from .models import JudgeBlock, JudgeBlockKind, JudgeInboxItem

_LOGGER = logging.getLogger(__name__)


class JudgeInboxService(ApplicationService):
    """Judge completed experiment jobs and track durable recovery boundaries."""

    service_name: ClassVar[str] = "judge-inbox"
    event_sub_topic_glob: ClassVar[str | None] = JobEnd.topic

    def __init__(
        self,
        *,
        registry: Registry[JudgeInboxItem],
        graph: JudgeGraph | None,
        experiments: ExperimentService,
        event_bus: EventBus,
        max_concurrent: int,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._registry: Registry[JudgeInboxItem] = registry
        self._graph: JudgeGraph | None = graph
        self._experiments: ExperimentService = experiments
        self._judge_slots: asyncio.Semaphore = asyncio.Semaphore(max_concurrent)
        self._experiment_tasks: dict[str, asyncio.Task[None]] = {}
        self._stopping: bool = False
        self._judge_actions: dict[str, Literal["pending", "applying", "applied"]] = {}

    @classmethod
    @override
    def from_config(
        cls,
        *,
        graph: JudgeGraph | None = None,
        experiments: ExperimentService,
        event_bus: EventBus,
        max_concurrent: int,
        registry_path: Path | str | None = None,
    ) -> JudgeInboxService:
        """Build the judge inbox from project-scoped configuration."""
        return cls(
            registry=Registry(
                JUDGE_INBOX_STORE if registry_path is None else registry_path,
                record_type=JudgeInboxItem,
                key=lambda item: item.event_id,
            ),
            graph=graph,
            experiments=experiments,
            event_bus=event_bus,
            max_concurrent=max_concurrent,
        )

    def set_graph(self, graph: JudgeGraph) -> None:
        """Attach the judge graph before inbox processing starts."""
        if self._started:
            raise RuntimeError("Judge graph cannot be changed after the inbox starts.")
        if self._graph is not None:
            raise RuntimeError("Judge graph is already configured.")
        self._graph = graph

    @property
    def is_ready(self) -> bool:
        """Return whether the judge is configured and inbox startup completed."""
        return self._started and self._graph is not None and not self._stopping

    @override
    async def reconcile(self) -> None:
        """Resume every experiment with unconsumed completion events."""
        if self._graph is None:
            raise RuntimeError("Judge graph is not configured.")
        for item in self._registry.list_all():
            self._record_judge_message(item)
        for experiment_id in {item.experiment_id for item in self.list_pending()}:
            self._schedule_experiment(experiment_id)

    @override
    async def stop_all(self) -> None:
        """Cancel active judge work while retaining durable progress."""
        self._stopping = True
        tasks = tuple(self._experiment_tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._experiment_tasks.clear()

    @override
    async def handle_events(self, event: AssistantEvent) -> None:
        """Enqueue a routed experiment job completion."""
        if not isinstance(event, JobEnd):
            return
        experiment_id = nested_get(event.payload, ("launch_metadata", "experiment_id"))
        event_id = event.text_value("run_id")
        if not isinstance(experiment_id, str) or not experiment_id or event_id is None:
            return
        if self._registry.get(event_id) is None:
            sequence = max((item.sequence for item in self._registry.list_all()), default=0) + 1
            self._registry.save(
                JudgeInboxItem(
                    event_id=event_id,
                    experiment_id=experiment_id,
                    sequence=sequence,
                    payload=event.payload,
                )
            )
        self._schedule_experiment(experiment_id)

    def list_pending(self, experiment_id: str | None = None) -> list[JudgeInboxItem]:
        """Return unconsumed completion events in FIFO order."""
        items = [
            item
            for item in self._registry.list_all()
            if item.consumed_at is None and (experiment_id is None or item.experiment_id == experiment_id)
        ]
        return sorted(items, key=lambda item: item.sequence)

    def get(self, event_id: str) -> JudgeInboxItem | None:
        """Return the persisted judge item for a completed job, when present."""
        return self._registry.get(event_id)

    def is_judging(self, experiment_id: str) -> bool:
        """Return whether the experiment has an active inbox consumer."""
        return experiment_id in self._experiment_tasks

    @contextmanager
    def apply_judge_action(self, experiment_id: str) -> Iterator[None]:
        """Reserve one lifecycle action for an active review and record its success."""
        action_state = self._judge_actions.get(experiment_id)
        if action_state is None:
            raise ValueError("Experiment is not under review.")
        if action_state == "applying":
            raise ValueError("A lifecycle action is already in progress.")
        if action_state == "applied":
            raise ValueError("This review already applied a lifecycle action.")

        self._judge_actions[experiment_id] = "applying"
        try:
            yield
        except BaseException:
            self._judge_actions[experiment_id] = "pending"
            raise
        else:
            self._judge_actions[experiment_id] = "applied"

    def list_blocked(self, experiment_id: str | None = None) -> list[JudgeInboxItem]:
        """Return blocked inbox items in FIFO order."""
        return [item for item in self.list_pending(experiment_id) if item.block is not None]

    def is_blocked(self, experiment_id: str) -> bool:
        """Return whether an experiment has a blocked judge action."""
        return bool(self.list_blocked(experiment_id))

    def clear_blocked_for_thread(self, thread_id: str) -> int:
        """Consume blocked judge items associated with one recovered or stopped worker thread."""
        items = [item for item in self.list_blocked() if item.payload.get("thread_id") == thread_id]
        return self._clear_blocked(items)

    def clear_blocked_for_experiment(self, experiment_id: str) -> int:
        """Consume every blocked judge item for an experiment after an explicit recovery or lifecycle action."""
        return self._clear_blocked(self.list_blocked(experiment_id))

    def resume(self, event_id: str) -> JudgeInboxItem:
        """Clear one block and resume its experiment queue."""
        item = self._registry.get(event_id)
        if item is None:
            raise KeyError(f"Judge inbox item {event_id!r} does not exist.")
        if item.block is None:
            raise ValueError(f"Judge inbox item {event_id!r} is not blocked.")

        # Every recovery gets a fresh graph thread and retains the completed job payload.
        item.decision_revision += 1
        item.block = None
        item.output = None
        self._registry.save(item)
        if self._event_bus is not None:
            JudgeApplyResumed({"event_id": item.event_id, "experiment_id": item.experiment_id}).publish(self._event_bus)
        self._schedule_experiment(item.experiment_id)
        return item

    def block_experiment(self, experiment_id: str, message: str) -> JudgeInboxItem:
        """Block the oldest pending judge item for an experiment."""
        if not message.strip():
            raise ValueError("Block message must not be empty.")
        pending = self.list_pending(experiment_id)
        if not pending:
            raise KeyError(f"Experiment {experiment_id!r} has no pending judge item.")
        item = pending[0]
        self._block_item(item, kind="judge_requested", message=message)
        return item

    def _schedule_experiment(self, experiment_id: str) -> None:
        """Start one FIFO consumer for an experiment when it is idle."""
        # Recovery events can arrive before startup attaches the judge graph.
        # Keep them queued for reconciliation instead of recording a failure.
        if self._graph is None or self._stopping or experiment_id in self._experiment_tasks:
            return
        task = asyncio.create_task(self._drain_experiment(experiment_id))
        self._experiment_tasks[experiment_id] = task
        task.add_done_callback(lambda completed: self._handle_experiment_done(experiment_id, completed))

    async def _drain_experiment(self, experiment_id: str) -> None:
        """Judge and apply pending events serially for one experiment."""
        while pending := self.list_pending(experiment_id):
            item = pending[0]
            if item.block is not None:
                return
            if item.output is not None:
                # A crash may follow the saved final reply. Retain that reply
                # without asking the judge to repeat its lifecycle action.
                self._record_judge_message(item)
                item.consumed_at = datetime.now(UTC)
                self._registry.save(item)
                continue
            try:
                async with self._judge_slots:
                    output = await self._run_judge(item)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                error_message = str(error) or type(error).__name__
                item.output = None
                item.error = f"{type(error).__name__}: {error_message}"
                self._block_item(
                    item,
                    kind="judge_error",
                    message=error_message,
                    error_type=type(error).__name__,
                )
                _LOGGER.error(
                    "Judge execution blocked experiment %s.",
                    experiment_id,
                    exc_info=(type(error), error, error.__traceback__),
                )
                return

            # MCP mutations update the persisted item through a separate service call.
            persisted_item = self._registry.get(item.event_id)
            if persisted_item is None:
                raise RuntimeError("Judge inbox item disappeared during lifecycle tool execution.")
            item = persisted_item
            item.output = output
            item.error = None
            self._registry.save(item)
            self._record_judge_message(item)
            if item.block is not None:
                return
            item.consumed_at = datetime.now(UTC)
            self._registry.save(item)

    def _record_judge_message(self, item: JudgeInboxItem) -> None:
        """Append a saved judge final once and link it to its review details."""
        if item.output is not None and item.output.strip():
            try:
                message_id = f"judge:{item.event_id}:{item.decision_revision}"
                if any(message.id == message_id for message in self._experiments.get(item.experiment_id).messages):
                    return
                self._experiments.add_message(
                    item.experiment_id,
                    item.output,
                    message_id=message_id,
                    author="judge",
                    run_id=item.event_id,
                )
            except ExperimentNotFoundError:
                # Deleting an experiment retains its job and inbox history.
                return

    async def _run_judge(self, item: JudgeInboxItem) -> str | None:
        """Let the isolated judge apply one lifecycle action through its tools."""
        if self._graph is None:
            raise RuntimeError("Judge graph is not configured.")
        thread_id = f"judge:{item.experiment_id}:{item.event_id}:{item.decision_revision}"
        self._experiments.get_messages(item.experiment_id)
        experiment = self._experiments.get(item.experiment_id)
        completed_job = dict(item.payload)
        completed_job.pop("response", None)
        # Add bounded history separately below. Keeping messages out of the
        # JSON snapshot avoids duplicating or expanding them through escaping.
        snapshot = {
            "experiment": experiment.model_dump(mode="json", exclude={"messages"}),
            "completed_job": completed_job,
        }
        if item.decision_revision > 0:
            prompt = (
                "The user has indicated this problem should be resolved and resumed this task. Please retry. "
                "Read the current experiment state and choose the appropriate next action. If this completion was "
                "blocked because a subagent returned a failed or non-substantive result after an infrastructure or "
                "backend problem, dispatch a fresh subagent of the same role to retry that work. Do not treat the "
                "failed completion as successful evidence, skip the failed stage, or advance the experiment from "
                "it. Do not re-block solely because this persisted completion predates the recovery.\n\n"
                "Re-evaluate this persisted JobEnd event and call the appropriate lifecycle tool.\n\n"
                f"{json.dumps(completed_job, sort_keys=True)}"
            )
        else:
            prompt = "Evaluate the persisted experiment snapshot and call the appropriate lifecycle tool."
        prompt += (
            "\n\nThe snapshot contains persisted service state and artifact paths. "
            "Read the resulting lab report at `experiment.report_md_path` and "
            "the initial plan at `experiment.plan_md_path` for the necessary context.\n\n"
            f"{CONVERSATION_READ_HINT}\n\n"
            f"{json.dumps(snapshot, sort_keys=True)}"
            "\n\nExperiment conversation, oldest first:\n\n"
            f"{format_conversation(experiment.messages)}"
        )
        with tracing_context(
            parent=False,
            tags=["judge"],
            metadata={
                "thread_id": thread_id,
                "experiment_id": item.experiment_id,
                "completion_run_id": item.event_id,
            },
        ):
            self._judge_actions[item.experiment_id] = "pending"
            try:
                result = await self._graph.ainvoke(  # pyright: ignore[reportUnknownMemberType]
                    {"messages": [{"role": "user", "content": prompt}]},
                    config={
                        "configurable": {"thread_id": thread_id},
                        "run_name": "judge_agent",
                    },
                )
                if self._judge_actions[item.experiment_id] != "applied":
                    raise RuntimeError("Judge review ended without a successful lifecycle tool call.")
            finally:
                del self._judge_actions[item.experiment_id]
        messages = cast(Sequence[object], result["messages"])
        last_message = next((message for message in reversed(messages) if isinstance(message, AIMessage)), None)
        return str(last_message.text) if last_message is not None else None

    def _clear_blocked(self, items: list[JudgeInboxItem]) -> int:
        """Clear and consume selected blocks without resuming their judge work."""
        cleared_at = datetime.now(UTC)
        for item in items:
            item.block = None
            item.consumed_at = cleared_at
            self._registry.save(item)
        return len(items)

    def _block_item(
        self,
        item: JudgeInboxItem,
        *,
        kind: JudgeBlockKind,
        message: str,
        error_type: str | None = None,
    ) -> None:
        """Persist one manual-recovery boundary and notify API consumers."""
        item.block = JudgeBlock(
            kind=kind,
            message=message,
            error_type=error_type,
        )
        self._registry.save(item)
        if self._event_bus is not None:
            JudgeApplyBlocked(
                {
                    "event_id": item.event_id,
                    "experiment_id": item.experiment_id,
                    "kind": kind,
                    "message": message,
                }
            ).publish(self._event_bus)

    def _handle_experiment_done(self, experiment_id: str, task: asyncio.Task[None]) -> None:
        """Release experiment ownership, report failures, and close enqueue races."""
        self._experiment_tasks.pop(experiment_id, None)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            _LOGGER.error(
                "Judge processing failed for experiment %s.",
                experiment_id,
                exc_info=(type(error), error, error.__traceback__),
            )
            return
        pending = self.list_pending(experiment_id)
        if pending and pending[0].block is None:
            self._schedule_experiment(experiment_id)
