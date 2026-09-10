"""Durable judge inbox and idempotent experiment-decision execution."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from langsmith import tracing_context

from ...agent.judge import (
    BlockAction,
    DispatchDevelopmentAction,
    DispatchResearchAction,
    FinalizeAction,
    JudgeDecision,
    JudgeGraph,
    JudgeResponse,
)
from ...config import JUDGE_INBOX_STORE
from ...helpers import nested_get, utc_now
from ..eventbus import ApplicationService, AssistantEvent, EventBus
from ..experiments import ExperimentActionRejectedError, ExperimentService
from ..experiments.models import ExperimentKPIs
from ..registry import Registry
from ..subagents.events import JobEnd
from ..subagents.service import SubagentDisabledError
from .events import JudgeApplyBlocked, JudgeApplyResumed
from .models import JudgeBlock, JudgeBlockKind, JudgeCorrection, JudgeInboxItem

if TYPE_CHECKING:
    from ..subagents import SubagentService

_LOGGER = logging.getLogger(__name__)
_MAX_JUDGE_CORRECTION_ATTEMPTS = 3


class JudgeInboxService(ApplicationService):
    """Judge completed experiment jobs and durably apply their decisions."""

    service_name = "judge-inbox"
    event_sub_topic_glob = JobEnd.topic

    def __init__(
        self,
        *,
        registry: Registry[JudgeInboxItem],
        graph: JudgeGraph,
        experiments: ExperimentService,
        subagents: SubagentService | None,
        event_bus: EventBus,
        max_concurrent: int,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._registry = registry
        self._graph = graph
        self._experiments = experiments
        self._subagents = subagents
        self._judge_slots = asyncio.Semaphore(max_concurrent)
        self._experiment_tasks: dict[str, asyncio.Task[None]] = {}
        self._stopping = False

    @classmethod
    def from_config(
        cls,
        *,
        graph: JudgeGraph,
        experiments: ExperimentService,
        subagents: SubagentService | None = None,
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
            subagents=subagents,
            event_bus=event_bus,
            max_concurrent=max_concurrent,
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

    def list_blocked(self, experiment_id: str | None = None) -> list[JudgeInboxItem]:
        """Return blocked inbox items in FIFO order."""
        return [item for item in self.list_pending(experiment_id) if item.block is not None]

    def is_blocked(self, experiment_id: str) -> bool:
        """Return whether an experiment has a blocked judge action."""
        return bool(self.list_blocked(experiment_id))

    def clear_blocked_for_thread(self, thread_id: str) -> int:
        """Consume blocked judge items associated with one resumed worker thread."""
        items = [item for item in self.list_blocked() if item.payload.get("thread_id") == thread_id]
        return self._clear_blocked(items)

    def clear_blocked_for_experiment(self, experiment_id: str) -> int:
        """Consume every blocked judge item for a terminal experiment."""
        return self._clear_blocked(self.list_blocked(experiment_id))

    def resume(self, event_id: str) -> JudgeInboxItem:
        """Clear one block and resume its experiment queue."""
        item = self._registry.get(event_id)
        if item is None:
            raise KeyError(f"Judge inbox item {event_id!r} does not exist.")
        if item.block is None:
            raise ValueError(f"Judge inbox item {event_id!r} is not blocked.")

        # Model failures and rejected decisions need a fresh graph thread after recovery.
        if item.decision is None or item.block.kind in {"judge_requested", "decision_rejected"}:
            item.decision = None
            item.decision_revision += 1
            item.applied_action_count = 0
            item.correction_attempts = 0
            item.correction = None

        # Error recovery retains durable progress and retries the interrupted boundary.
        item.block = None
        self._registry.save(item)
        if self._event_bus is not None:
            JudgeApplyResumed({"event_id": item.event_id, "experiment_id": item.experiment_id}).publish(self._event_bus)
        self._schedule_experiment(item.experiment_id)
        return item

    def _schedule_experiment(self, experiment_id: str) -> None:
        """Start one FIFO consumer for an experiment when it is idle."""
        if self._stopping or experiment_id in self._experiment_tasks:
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
            if item.decision is None:
                try:
                    async with self._judge_slots:
                        decision = await self._run_judge(item)
                    if decision.completion_run_id != item.event_id or decision.experiment_id != item.experiment_id:
                        raise ValueError("Judge decision does not match its inbox event.")
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    self._block_item(
                        item,
                        kind="judge_error",
                        message=str(error) or type(error).__name__,
                        error_type=type(error).__name__,
                    )
                    _LOGGER.error(
                        "Judge execution blocked experiment %s.",
                        experiment_id,
                        exc_info=(type(error), error, error.__traceback__),
                    )
                    return
                item.decision = decision
                item.correction = None
                self._registry.save(item)

            try:
                await self._apply_action(item)
            except asyncio.CancelledError:
                raise
            except (ExperimentActionRejectedError, SubagentDisabledError) as error:
                if item.decision is None:
                    raise RuntimeError("Judge decision disappeared while applying its action.") from error
                action_index = 0
                action = item.decision.action
                if item.correction_attempts >= _MAX_JUDGE_CORRECTION_ATTEMPTS:
                    self._block_item(
                        item,
                        kind="decision_rejected",
                        message=str(error) or type(error).__name__,
                        action_index=action_index,
                        action=action.model_dump(mode="json"),
                        error_type=type(error).__name__,
                    )
                    _LOGGER.error(
                        "Judge correction limit blocked experiment %s at action %s.",
                        experiment_id,
                        action_index,
                    )
                    return

                # Persist correction feedback before rerunning the judge so recovery survives restarts.
                item.correction_attempts += 1
                item.decision_revision += 1
                item.correction = JudgeCorrection(
                    attempt=item.correction_attempts,
                    action_index=action_index,
                    action=action.model_dump(mode="json"),
                    message=str(error) or type(error).__name__,
                    error_type=type(error).__name__,
                )
                item.decision = None
                item.applied_action_count = 0
                self._registry.save(item)
                _LOGGER.warning(
                    "Requeued rejected judge decision for experiment %s after action %s: %s",
                    experiment_id,
                    action_index,
                    error,
                )
                continue
            except Exception as error:
                if item.decision is None:
                    raise RuntimeError("Judge decision disappeared while applying its action.") from error
                action_index = 0
                action = item.decision.action
                self._block_item(
                    item,
                    kind="apply_error",
                    message=str(error) or type(error).__name__,
                    action_index=action_index,
                    action=action.model_dump(mode="json"),
                    error_type=type(error).__name__,
                )
                _LOGGER.error(
                    "Judge action %s blocked experiment %s.",
                    action_index,
                    experiment_id,
                    exc_info=(type(error), error, error.__traceback__),
                )
                return
            if item.block is not None:
                return
            item.consumed_at = utc_now()
            self._registry.save(item)

    async def _run_judge(self, item: JudgeInboxItem) -> JudgeDecision:
        """Evaluate one completion in an isolated, event-specific judge thread."""
        thread_id = f"judge:{item.experiment_id}:{item.event_id}:{item.decision_revision}"
        experiment = self._experiments.get(item.experiment_id)
        completed_job = dict(item.payload)
        if self._subagents is not None:
            try:
                completed_job["response"] = self._subagents.get_job(item.event_id).response
            except KeyError:
                _LOGGER.warning("Completed subagent job %s is missing from its registry.", item.event_id)
        snapshot = {
            "experiment": experiment.model_dump(mode="json"),
            "completed_job": completed_job,
        }
        if item.correction is not None:
            prompt = (
                "Correct your previous experiment decision. The owning experiment service rejected the action. "
                "Read the current experiment state, then return a replacement decision.\n\n"
                f"Correction feedback:\n{json.dumps(item.correction.model_dump(mode='json'), sort_keys=True)}"
            )
        elif item.decision_revision > 0:
            prompt = (
                "The user has indicated this problem should be resolved and resumed this task. Please retry. "
                "Read the current experiment state and choose the appropriate next action. If this completion was "
                "blocked because a subagent returned a failed or non-substantive result after an infrastructure or "
                "backend problem, dispatch a fresh subagent of the same role to retry that work. Do not treat the "
                "failed completion as successful evidence, skip the failed stage, or advance the experiment from "
                "it. Do not re-block solely because this persisted completion predates the recovery.\n\n"
                "Re-evaluate this persisted JobEnd event and return the next experiment decision.\n\n"
                f"{json.dumps(item.payload, sort_keys=True)}"
            )
        else:
            prompt = "Evaluate the persisted experiment snapshot and return the next experiment decision."
        prompt += (
            "\n\nThe snapshot contains persisted service state, artifact paths, and the completed job's chat log "
            "in `completed_job.response`. Read the resulting lab report at `experiment.report_md_path` and "
            "the initial plan at `experiment.plan_md_path` for the necessary context.\n\n"
            f"{json.dumps(snapshot, sort_keys=True)}"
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
                    "run_name": "judge_agent",
                },
            )
        structured_response = JudgeResponse.model_validate(cast(dict[str, Any], result).get("structured_response"))
        return JudgeDecision(
            completion_run_id=item.event_id,
            experiment_id=item.experiment_id,
            rationale=structured_response.rationale,
            action=structured_response.action,
        )

    async def _apply_action(self, item: JudgeInboxItem) -> None:
        """Apply the journaled judge action when it has not completed."""
        if item.decision is None:
            raise RuntimeError("Judge decision must be persisted before applying its action.")
        if item.applied_action_count > 0:
            return

        # Apply the sole action with a stable id so retries remain idempotent.
        action = item.decision.action
        action_id = f"judge:{item.event_id}:{item.decision_revision}:0"
        if isinstance(action, DispatchResearchAction):
            await self._experiments.dispatch_researcher(
                item.experiment_id,
                action.prompt,
                action_id=action_id,
            )
        elif isinstance(action, DispatchDevelopmentAction):
            await self._experiments.dispatch_developer(
                item.experiment_id,
                action.prompt,
                thread_id=action.thread_id,
                action_id=action_id,
            )
            if action.thread_id is not None:
                self.clear_blocked_for_thread(action.thread_id)
        elif isinstance(action, FinalizeAction):
            self._experiments.finalize(
                item.experiment_id,
                status=action.status,
                kpis=action.kpis or ExperimentKPIs(),
            )
            self.clear_blocked_for_experiment(item.experiment_id)
        elif isinstance(action, BlockAction):
            item.applied_action_count = 1
            self._block_item(
                item,
                kind="judge_requested",
                message=action.message,
                action_index=0,
                action=action.model_dump(mode="json"),
            )
            return
        else:
            raise TypeError(f"Unsupported judge action: {type(action).__name__}")

        item.applied_action_count = 1
        self._registry.save(item)

    def _clear_blocked(self, items: list[JudgeInboxItem]) -> int:
        """Clear and consume selected blocks without resuming their judge work."""
        cleared_at = utc_now()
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
        action_index: int | None = None,
        action: dict[str, object] | None = None,
        error_type: str | None = None,
    ) -> None:
        """Persist one manual-recovery boundary and notify API consumers."""
        item.block = JudgeBlock(
            kind=kind,
            message=message,
            action_index=action_index,
            action=action,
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
