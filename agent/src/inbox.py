"""Durable judge inbox and idempotent experiment-decision execution."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field

from .agent.judge import (
    DispatchDevelopmentAction,
    DispatchResearchAction,
    FinalizeAction,
    JudgeDecision,
    JudgeGraph,
    SetStatusAction,
    UpdatePlanAction,
    WaitAction,
)
from .config import JUDGE_INBOX_STORE, REPO_ROOT
from .experiments import ExperimentService
from .subagents.events import ASSISTANT_WORKSPACE_ROOT_METADATA_KEY, JobEnd
from .utilities import nested_get
from .utilities.eventbus import AssistantEvent, AssistantService, EventBus
from .utilities.registry import Registry
from .utilities.time import utc_now

_LOGGER = logging.getLogger(__name__)


class JudgeInboxItem(BaseModel):
    """Persist one subagent completion and its judge action progress."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    workspace_root: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    payload: dict[str, object]
    decision: JudgeDecision | None = None
    applied_action_count: int = Field(default=0, ge=0)
    queued_at: datetime = Field(default_factory=utc_now)
    consumed_at: datetime | None = None


class JudgeActivity:
    """Track judge graph invocations active in this core process."""

    def __init__(self) -> None:
        self._active_events: dict[str, str] = {}

    def start(self, item: JudgeInboxItem) -> None:
        """Mark one inbox event as actively being judged."""
        self._active_events[item.event_id] = item.experiment_id

    def finish(self, event_id: str) -> None:
        """Remove one completed or failed judge invocation."""
        self._active_events.pop(event_id, None)

    def is_judging(self, experiment_id: str) -> bool:
        """Return whether a judge graph is evaluating an experiment now."""
        return experiment_id in self._active_events.values()


class JudgeInboxService(AssistantService):
    """Judge completed experiment jobs and durably apply their decisions."""

    service_name = "judge-inbox"
    event_sub_topic_glob = JobEnd.topic

    def __init__(
        self,
        *,
        registry: Registry[JudgeInboxItem],
        graph: JudgeGraph,
        experiments: ExperimentService,
        event_bus: EventBus,
        max_concurrent: int,
        activity: JudgeActivity | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._registry = registry
        self._graph = graph
        self._experiments = experiments
        self._activity = activity or JudgeActivity()
        self._judge_slots = asyncio.Semaphore(max_concurrent)
        self._experiment_locks: dict[str, asyncio.Lock] = {}
        self._experiment_tasks: dict[str, asyncio.Task[None]] = {}
        self._stopping = False

    @classmethod
    def from_config(
        cls,
        *,
        graph: JudgeGraph,
        experiments: ExperimentService,
        event_bus: EventBus,
        max_concurrent: int,
        registry_path: Path | str | None = None,
        activity: JudgeActivity | None = None,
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
            activity=activity,
        )

    async def reconcile(self) -> None:
        """Resume every experiment with unconsumed completion events."""
        for experiment_id in {item.experiment_id for item in self.list_pending()}:
            self._schedule_experiment(experiment_id)

    async def stop_all(self) -> None:
        """Cancel active judge work while retaining durable progress."""
        self._stopping = True
        tasks = tuple(self._experiment_tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._experiment_tasks.clear()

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
                    workspace_root=event.assistant_workspace_root or str(REPO_ROOT),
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

    def _schedule_experiment(self, experiment_id: str) -> None:
        """Start one FIFO consumer for an experiment when it is idle."""
        if self._stopping or experiment_id in self._experiment_tasks:
            return
        task = asyncio.create_task(self._drain_experiment(experiment_id))
        self._experiment_tasks[experiment_id] = task
        task.add_done_callback(lambda completed: self._handle_experiment_done(experiment_id, completed))

    async def _drain_experiment(self, experiment_id: str) -> None:
        """Judge and apply pending events serially for one experiment."""
        lock = self._experiment_locks.setdefault(experiment_id, asyncio.Lock())
        async with lock:
            while pending := self.list_pending(experiment_id):
                item = pending[0]
                if item.decision is None:
                    async with self._judge_slots:
                        self._activity.start(item)
                        try:
                            decision = await self._run_judge(item)
                        finally:
                            self._activity.finish(item.event_id)
                    if decision.completion_run_id != item.event_id or decision.experiment_id != item.experiment_id:
                        raise ValueError("Judge decision does not match its inbox event.")
                    item.decision = decision
                    self._registry.save(item)

                await self._apply_remaining_actions(item)
                item.consumed_at = utc_now()
                self._registry.save(item)

    async def _run_judge(self, item: JudgeInboxItem) -> JudgeDecision:
        """Evaluate one completion in an isolated, event-specific judge thread."""
        thread_id = f"judge:{item.experiment_id}:{item.event_id}"
        prompt = (
            "Evaluate this persisted JobEnd event and return the next experiment decision.\n\n"
            f"{json.dumps(item.payload, sort_keys=True)}"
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
            result = await self._graph.ainvoke(
                {"messages": [{"role": "user", "content": prompt}]},
                config={
                    "configurable": {"thread_id": thread_id},
                    "run_name": "judge_experiment_completion",
                },
            )
        structured_response = cast(dict[str, Any], result).get("structured_response")
        return JudgeDecision.model_validate(structured_response)

    async def _apply_remaining_actions(self, item: JudgeInboxItem) -> None:
        """Apply journaled judge actions from the first incomplete index."""
        if item.decision is None:
            raise RuntimeError("Judge decision must be persisted before applying actions.")
        for index, action in enumerate(item.decision.actions[item.applied_action_count :], item.applied_action_count):
            action_id = f"judge:{item.event_id}:{index}"
            launch_metadata: dict[str, object] = {
                ASSISTANT_WORKSPACE_ROOT_METADATA_KEY: item.workspace_root,
            }
            if isinstance(action, UpdatePlanAction):
                self._experiments.update_plan(item.experiment_id, action.markdown)
            elif isinstance(action, DispatchResearchAction):
                await self._experiments.dispatch_researcher(
                    item.experiment_id,
                    action.prompt,
                    launch_metadata=launch_metadata,
                    action_id=action_id,
                )
            elif isinstance(action, DispatchDevelopmentAction):
                await self._experiments.dispatch_developer(
                    item.experiment_id,
                    action.prompt,
                    thread_id=action.thread_id,
                    launch_metadata=launch_metadata,
                    action_id=action_id,
                )
            elif isinstance(action, SetStatusAction):
                self._experiments.set_status(item.experiment_id, action.status)
            elif isinstance(action, FinalizeAction):
                self._experiments.finalize(
                    item.experiment_id,
                    status=action.status,
                    report_markdown=action.report_markdown,
                    kpis=action.kpis,
                )
            elif not isinstance(action, WaitAction):
                raise TypeError(f"Unsupported judge action: {type(action).__name__}")

            item.applied_action_count = index + 1
            self._registry.save(item)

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
        if self.list_pending(experiment_id):
            self._schedule_experiment(experiment_id)
