"""Durable judge inbox and idempotent experiment-decision execution."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, cast

from langsmith import tracing_context

from ...agent.judge import (
    BlockAction,
    DispatchDevelopmentAction,
    DispatchResearchAction,
    FinalizeAction,
    JudgeDecision,
    JudgeGraph,
    JudgeResponse,
    UpdatePlanAction,
)
from ...config import JUDGE_INBOX_STORE
from ...helpers import file_read_no_fail, nested_get, utc_now
from ..eventbus import ApplicationService, AssistantEvent, EventBus
from ..experiments import ExperimentActionRejectedError, ExperimentService
from ..experiments.models import ExperimentKPIs
from ..registry import Registry
from ..subagents.events import JobEnd
from .events import JudgeApplyBlocked, JudgeApplyResumed
from .models import JudgeBlock, JudgeBlockKind, JudgeCorrection, JudgeInboxItem

_LOGGER = logging.getLogger(__name__)
_MAX_JUDGE_CORRECTION_ATTEMPTS = 3


class _MixedDispatchDecisionError(ExperimentActionRejectedError):
    """Raised before applying a decision that mixes worker roles."""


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
        event_bus: EventBus,
        max_concurrent: int,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._registry = registry
        self._graph = graph
        self._experiments = experiments
        self._judge_slots = asyncio.Semaphore(max_concurrent)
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
            JudgeApplyResumed({"event_id": item.event_id, "experiment_id": item.experiment_id}).publish(
                self._event_bus
            )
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
                await self._apply_remaining_actions(item)
            except asyncio.CancelledError:
                raise
            except ExperimentActionRejectedError as error:
                if item.decision is None:
                    raise RuntimeError("Judge decision disappeared while applying actions.") from error
                action_index = item.applied_action_count
                action = item.decision.actions[action_index]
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
                    decision=(
                        item.decision.model_dump(mode="json")
                        if isinstance(error, _MixedDispatchDecisionError)
                        else None
                    ),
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
                    raise RuntimeError("Judge decision disappeared while applying actions.") from error
                action_index = item.applied_action_count
                action = item.decision.actions[action_index]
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
        snapshot = {
            "experiment": experiment.model_dump(mode="json"),
            "plan_markdown": file_read_no_fail(experiment.plan_md_path),
            "report_markdown": file_read_no_fail(experiment.report_md_path),
            "completed_job": item.payload,
        }
        if item.correction is not None:
            if item.correction.decision is not None:
                prompt = (
                    "Correct your previous experiment decision. The entire decision was rejected before any "
                    "actions were applied. Read the current experiment state, then return a replacement decision "
                    "that dispatches at most one subagent role.\n\n"
                    f"Correction feedback:\n{json.dumps(item.correction.model_dump(mode='json'), sort_keys=True)}"
                )
            else:
                prompt = (
                    "Correct your previous experiment decision. The owning experiment service rejected one action. "
                    "Actions before the rejected index were already applied and must not be repeated. Read the "
                    "current experiment state, then return a replacement decision containing only actions still "
                    "needed from now.\n\n"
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
            "\n\nThe snapshot contains the normal evidence required for this decision. Do not call tools unless a "
            "specific required evidence item is absent.\n\n"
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
            actions=structured_response.actions,
        )

    async def _apply_remaining_actions(self, item: JudgeInboxItem) -> None:
        """Apply journaled judge actions from the first incomplete index."""
        if item.decision is None:
            raise RuntimeError("Judge decision must be persisted before applying actions.")

        # Reject the complete decision before applying anything when it mixes worker roles.
        has_research_dispatch = any(isinstance(action, DispatchResearchAction) for action in item.decision.actions)
        has_development_dispatch = any(
            isinstance(action, DispatchDevelopmentAction) for action in item.decision.actions
        )
        if has_research_dispatch and has_development_dispatch:
            raise _MixedDispatchDecisionError(
                "A judge decision cannot dispatch both research and development. "
                "Return a replacement decision that uses only one subagent role."
            )

        for index, action in enumerate(item.decision.actions[item.applied_action_count :], item.applied_action_count):
            action_id = f"judge:{item.event_id}:{item.decision_revision}:{index}"
            if isinstance(action, UpdatePlanAction):
                self._experiments.update_plan(item.experiment_id, action.markdown)
            elif isinstance(action, DispatchResearchAction):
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
            elif isinstance(action, FinalizeAction):
                self._experiments.finalize(
                    item.experiment_id,
                    status=action.status,
                    report_markdown=action.report_markdown,
                    kpis=action.kpis or ExperimentKPIs(),
                )
            elif isinstance(action, BlockAction):
                item.applied_action_count = index + 1
                self._block_item(
                    item,
                    kind="judge_requested",
                    message=action.message,
                    action_index=index,
                    action=action.model_dump(mode="json"),
                )
                return
            else:
                raise TypeError(f"Unsupported judge action: {type(action).__name__}")

            item.applied_action_count = index + 1
            self._registry.save(item)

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
