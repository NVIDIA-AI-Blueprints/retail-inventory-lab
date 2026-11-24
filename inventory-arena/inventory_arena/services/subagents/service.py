# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import shutil
import tempfile
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from typing_extensions import override

from ... import config as arena_config
from ...config import REPO_ROOT, SUBAGENT_STORE, EvaluationConfig, SubagentsConfig
from ...helpers import resolve_project_path
from ..eventbus import ApplicationService, EventBus
from ..experiments.conversation import ConversationMessage
from ..registry import AppendLog, Registry
from .backends import (
    SubagentActivityUpdate,
    SubagentBackend,
    SubagentMcpServer,
    SubagentSessionContext,
    SubagentStatus,
    SubagentSteeringCapability,
    SubagentSteeringResult,
    build_subagent_backends,
)
from .backends.evaluation import EvaluationProcessBackend
from .backends.protocol import SubagentTurnState
from .errors import (
    SubagentPermissionError,
    SubagentRunStoppedError,
    SubagentServiceClosingError,
    SubagentSteeringError,
    SubagentThreadBusyError,
)
from .events import JobActivity, JobCancelled, JobEnd, JobScheduled, JobStart, JobSteering, JobStop
from .models import (
    EXPERIMENT_JOB_ROLE_METADATA_KEY,
    TERMINAL_SUBAGENT_JOB_STATUSES,
    SteeringDelivery,
    SubagentActivity,
    SubagentActivityKind,
    SubagentJob,
    SubagentJobStatus,
)
from .reconciler import SubagentServiceReconciler
from .runner import (
    BackendObserved,
    JobFinished,
    PermissionStateChanged,
    SubagentJobRunner,
    SubagentLifecycleUpdate,
    SubmissionStarted,
    job_event_payload,
)
from .task_manager import RunTaskManager

_LOGGER = logging.getLogger(__name__)
_MAX_ACTIVITY_ITEMS = 100
_MAX_ACTIVITY_MESSAGE_CHARS = 4_000
_ACTIVITY_FLUSH_INTERVAL_SECONDS = 1.0
_ACTIVITY_LOG_DIR = "activity"
# Run logs are bulky local diagnostics; keep them out of Git while the rest of
# .arena/ can be committed. The file keeps itself tracked so the rule travels.
_ACTIVITY_LOG_GITIGNORE = "*\n!.gitignore\n"

JUDGE_SUBAGENT_NAME = "judge"
"""The configured subagent whose runs are isolated, single-turn review sessions."""
JUDGE_MCP_SERVER_NAME = "arena_judge"
"""The HTTP MCP server name under which each judge session reaches Arena's judge endpoint."""
JUDGE_TOKEN_HEADER = "X-Arena-Judge-Token"
"""The HTTP header carrying a judge run's in-memory credential to the judge endpoint."""
_ISOLATED_SUBAGENTS = frozenset({JUDGE_SUBAGENT_NAME})
# Only directories with this prefix directly inside the session root are ever deleted.
_SESSION_DIR_PREFIX = "arena-judge-"
# Arena-owned parent of isolated session directories, under AGENT_ROOT and outside the
# project, /tmp, and $TMPDIR, which agents' sandboxes can usually write.
_SESSION_ROOT_NAME = "judge-sessions"
_STEERABLE_STATUSES = frozenset({SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING})
_CLOSING_MESSAGE = "Arena is shutting down; the subagent service accepts no new work."
_NOT_AN_AGENT_REASON = "Only ACP agent runs accept live steering; the process evaluator has no ACP session."
_NOT_RUNNING_REASON = "The run is not running."
_STOPPED_STEERING_REASON = "Arena stopped before the agent confirmed delivery."
_RESTARTED_STEERING_REASON = "Arena restarted before the agent confirmed delivery."
_REDACTED = "[redacted]"


@dataclass(slots=True)
class _IsolatedRun:
    """Resources of a live isolated run; its credential exists only in this process."""

    subagent: str
    session_dir: Path
    token_key: str
    thread_id: str | None = None


class SubagentService(ApplicationService):
    """Manage configured subagents and their persisted job records.

    Runs of the ``judge`` subagent are isolated: each gets a fresh session in
    a new private working directory under ``<AGENT_ROOT>/judge-sessions`` and reaches Arena's judge MCP endpoint
    with a per-run credential held only in memory. The credential, session,
    and directory end with the run, on shutdown, or at the next reconciliation.
    """

    service_name: ClassVar[str] = "subagents"

    ## PROTOCOL BOILERPLATE

    def __init__(
        self,
        *,
        backends: dict[str, SubagentBackend],
        registry: Registry[SubagentJob],
        max_concurrent: int = 4,
        event_bus: EventBus | None = None,
        workspace_root: Path | str = REPO_ROOT,
        evaluation_config: EvaluationConfig | None = None,
        judge_mcp_url: str | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        root = Path(workspace_root).expanduser().resolve()
        self._workspace_root = root
        self._judge_mcp_url: str | None = judge_mcp_url
        # Set first by shutdown; afterwards no dispatch or steering may start backend work.
        self._closing: bool = False
        self._isolated_runs: dict[str, _IsolatedRun] = {}
        self._dispatching_run_ids: set[str] = set()
        # Hashes of live judge credentials mapped to their run IDs.
        self._judge_tokens: dict[str, str] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._run_cleanups: dict[str, asyncio.Task[None]] = {}
        self._steering_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._steering_tasks: set[asyncio.Task[Any]] = set()
        # Threads where the agent answered steering by starting a turn of its own. Arena
        # owns no run for that turn, so the thread stays busy until stop_thread cancels it.
        # The turn ends with the agent process, so this lives only in memory.
        self._unowned_turn_threads: set[tuple[str, str]] = set()
        self._backends: dict[str, SubagentBackend] = dict(backends)
        self._backends.setdefault(
            "evaluator", EvaluationProcessBackend(config=evaluation_config or EvaluationConfig()),
        )
        self._registry: Registry[SubagentJob] = registry
        # Keep run activity beside job records; the registry loads only top-level *.json files.
        activity_dir = registry.path / _ACTIVITY_LOG_DIR
        self._activity_log: AppendLog[SubagentActivity] = AppendLog(activity_dir, record_type=SubagentActivity)
        gitignore = activity_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(_ACTIVITY_LOG_GITIGNORE, encoding="utf-8")
        self._task_manager: RunTaskManager = RunTaskManager()
        self._thread_dispatch_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._active_runs_by_thread: dict[tuple[str, str], str] = {}
        self._activity_by_run: dict[str, deque[SubagentActivity]] = {}
        self._activity_sequences: dict[str, int] = {}
        self._pending_activity_by_run: dict[str, dict[int, SubagentActivity]] = {}
        # Unresolved permission requests by run and permission ID. They live only
        # in this process, which is the only one that can deliver a choice.
        self._pending_permissions_by_run: dict[str, dict[str, SubagentActivity]] = {}
        self._activity_flush_handles: dict[str, asyncio.TimerHandle] = {}
        self._published_job_terminal_run_ids: set[str] = set()
        # Reject external cache destinations before starting any backend.
        for backend in self._backends.values():
            if backend.response_cache is not None:
                resolve_project_path(root, backend.response_cache)
        for subagent_name, backend in self._backends.items():
            backend.set_workspace_root(root)
            backend.set_activity_sink(partial(self._record_activity, subagent_name))
        if _ISOLATED_SUBAGENTS & self._backends.keys():
            _warn_if_session_root_is_shared(root)
        self._runner: SubagentJobRunner = SubagentJobRunner(
            get_job=self.get_job,
            update_lifecycle=self._update_lifecycle,
            max_concurrent=max_concurrent,
            workspace_root=root,
        )
        self._reconciler: SubagentServiceReconciler = SubagentServiceReconciler(
            backends=self._backends,
            list_jobs=self.list_jobs,
            get_job=self.get_job,
            update_lifecycle=self._update_lifecycle,
            task_manager=self._task_manager,
            runner=self._runner,
            isolated_subagents=_ISOLATED_SUBAGENTS,
            dispatching_runs=self._dispatching_run_ids,
        )

    @classmethod
    @override
    def from_config(
        cls,
        config: SubagentsConfig,
        *,
        registry_path: Path | str | None = None,
        max_concurrent: int | None = None,
        event_bus: EventBus | None = None,
        evaluation_config: EvaluationConfig | None = None,
        judge_mcp_url: str | None = None,
    ) -> SubagentService:
        """Build a service from subagent config and a registry path.

        ``judge_mcp_url`` is the judge MCP endpoint that judge sessions reach;
        judge dispatch fails clearly without it.
        """
        return cls(
            backends=build_subagent_backends(config.backend_configs(), config.backend_descriptions()),
            registry=Registry(
                SUBAGENT_STORE if registry_path is None else registry_path,
                record_type=SubagentJob,
                key=lambda job: job.run_id,
            ),
            max_concurrent=config.max_concurrent if max_concurrent is None else max_concurrent,
            event_bus=event_bus,
            evaluation_config=evaluation_config,
            judge_mcp_url=judge_mcp_url,
        )

    @override
    async def reconcile(self) -> None:
        """Reconcile persisted nonterminal jobs after a service restart.

        Steering deliveries still pending from the previous process become
        unconfirmed, isolated runs are interrupted, and leftover session
        directories recorded by jobs that no task owns are deleted.
        """
        if self._started:
            return
        self._settle_pending_steering()
        stats = await self._reconciler.reconcile()
        self._remove_leftover_session_dirs()
        _LOGGER.info("Reconciled subagent jobs: %s.", stats)

    @override
    async def stop_all(self) -> None:
        """Refuse new work, cancel running tasks, release isolated runs, and close all backends.

        Jobs keep their nonterminal status for the next reconciliation, but
        isolated runs lose their credentials, sessions, and directories here.
        """
        self._closing = True
        _LOGGER.info("Stopping subagent tasks and %d backends.", len(self._backends))
        for run_id in tuple(self._pending_activity_by_run):
            self._flush_activity(run_id)
        try:
            await self._task_manager.cancel_all()
            await _cancel_and_wait(self._steering_tasks)
            await self._end_live_isolated_runs()
            for backend in self._backends.values():
                await backend.close()
        finally:
            # Backends can still report activity while their turns and processes shut down.
            for run_id in tuple(self._pending_activity_by_run):
                self._flush_activity(run_id)

    ## SUBAGENT/BACKEND INTERACTIONS

    def _get_backend(self, subagent_name: str) -> SubagentBackend:
        """Return a configured backend or raise a clear error."""
        try:
            return self._backends[subagent_name]
        except KeyError as exc:
            raise KeyError(f"unknown subagent: {subagent_name}") from exc

    def list_subagents(self) -> list[dict[str, str | bool]]:
        """Return configured subagent runtime specs."""
        return [
            {
                "name": name,
                "type": self._backends[name].type,
                "resumable": self._backends[name].resumable,
                "description": self._backends[name].description,
            }
            for name in sorted(self._backends)
        ]

    def subagent_status(self, subagent_name: str) -> SubagentStatus:
        """Return current status for a configured subagent."""
        return self._get_backend(subagent_name).status()

    ## JOB INTERACTIONS

    def list_jobs(
        self,
        alive_only: bool = False,
        *,
        launch_metadata: Mapping[str, object] | None = None,
    ) -> list[SubagentJob]:
        """Return persisted jobs, optionally filtered by state and launch metadata."""
        jobs = self._registry.list_all()
        if alive_only:
            jobs = [job for job in jobs if job.status not in TERMINAL_SUBAGENT_JOB_STATUSES]
        if launch_metadata is None:
            return jobs
        return [
            job for job in jobs if all(job.launch_metadata.get(key) == value for key, value in launch_metadata.items())
        ]

    def get_job(self, run_id: str) -> SubagentJob:
        """Return a persisted subagent job by run ID."""
        job = self._registry.get(run_id)
        if job is None:
            raise KeyError(run_id)
        return job

    def list_job_activity(
        self,
        run_id: str,
        *,
        before: int | None = None,
        limit: int = _MAX_ACTIVITY_ITEMS,
    ) -> list[SubagentActivity]:
        """Return one page of a job's activity in sequence order.

        The page holds the latest ``limit`` entries, or the latest entries with
        a sequence below ``before``. Saved entries are combined with this
        process's newer in-memory copies; a job without a log has none saved.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        self.get_job(run_id)
        try:
            saved = self._activity_log.read(run_id)
        except Exception:
            # A damaged log must not hide the job or its live activity.
            _LOGGER.warning("Unable to read saved activity for subagent job %s.", run_id, exc_info=True)
            saved = []
        # Later lines and in-memory copies hold the current state of each sequence.
        latest = {item.sequence: item for item in saved}
        latest.update((item.sequence, item) for item in self._activity_by_run.get(run_id, ()))
        sequences = sorted(sequence for sequence in latest if before is None or sequence < before)
        return [latest[sequence] for sequence in sequences[-limit:]]

    def list_pending_permissions(self, run_id: str | None = None) -> list[SubagentActivity]:
        """Return unresolved permission requests, oldest first, optionally for one job.

        Requests are tracked as they arrive in this process and dropped when
        their job ends. A request saved by an earlier process is never pending.
        """
        if run_id is not None:
            self.get_job(run_id)
            requests = list(self._pending_permissions_by_run.get(run_id, {}).values())
        else:
            requests = [
                request for pending in self._pending_permissions_by_run.values() for request in pending.values()
            ]
        return sorted(requests, key=lambda activity: activity.created_at)

    async def resolve_permission(self, run_id: str, permission_id: str, option_id: str) -> None:
        """Send a user's permission choice to the backend running the job."""
        job = self.get_job(run_id)
        if job.status not in {
            SubagentJobStatus.PENDING,
            SubagentJobStatus.RUNNING,
            SubagentJobStatus.WAITING,
        } or job.thread_id is None:
            raise SubagentPermissionError("Subagent job is not awaiting a permission decision.")
        backend = self._get_backend(job.subagent)
        await backend.resolve_permission(job.thread_id, permission_id, option_id)

    def resolve_judge_token(self, token: str | None) -> str | None:
        """Return the live judge run that a per-run MCP credential belongs to, if any.

        A credential is valid in this process only, from just before its run's
        session is created until the run ends; any other value resolves to
        ``None``. Resolution takes no lock, so it never waits on dispatch.
        """
        if not token:
            return None
        run_id = self._judge_tokens.get(_token_key(token))
        if run_id is None:
            return None
        job = self._registry.get(run_id)
        if job is None or job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return None
        return run_id

    ## LIVE STEERING

    def steering_status(self, run_id: str) -> SubagentSteeringCapability:
        """Return whether a run can receive a live steering message now, and why not otherwise."""
        job = self.get_job(run_id)
        if self._closing:
            return SubagentSteeringCapability(supported=False, reason="Arena is shutting down.")
        backend = self._backends.get(job.subagent)
        if backend is None:
            return SubagentSteeringCapability(
                supported=False, reason=f"Subagent {job.subagent} is no longer configured.",
            )
        if backend.type != "acp" or job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY) == "evaluator":
            return SubagentSteeringCapability(supported=False, reason=_NOT_AN_AGENT_REASON)
        if (
            job.status not in _STEERABLE_STATUSES
            or job.thread_id is None
            or self._active_runs_by_thread.get((job.subagent, job.thread_id)) != run_id
        ):
            return SubagentSteeringCapability(supported=False, reason=_NOT_RUNNING_REASON)
        return backend.steering_capability(job.thread_id)

    def has_unowned_turn(self, subagent_name: str, thread_id: str) -> bool:
        """Return whether a thread may be running a turn that its agent started for a steering message.

        Such a turn has no Arena run. Dispatches to the thread are refused
        until ``stop_thread`` cancels it.
        """
        return (subagent_name, thread_id) in self._unowned_turn_threads

    async def steer(self, run_id: str, *, message_id: str, content: str) -> SteeringDelivery:
        """Send a message to a run's active turn and return its delivery record.

        A repeated message ID returns the existing record without sending again.
        The run is validated again at send time and a pending record is saved
        before sending; the outcome replaces it, including an answer that
        arrives after the bounded wait. Messages to one session are sent in
        order, and a delivery in progress never blocks stopping the run.

        Raises ``SubagentSteeringError``, before anything is recorded, when the
        run cannot accept steering.
        """
        if not message_id.strip():
            raise ValueError("Steering requires a message ID.")
        if not content.strip():
            raise ValueError("Steering requires a nonblank message.")
        existing = _find_delivery(self.get_job(run_id), message_id)
        if existing is not None:
            return existing
        self._raise_if_closing()
        self._require_steerable(run_id)
        delivery = asyncio.create_task(self._deliver_steering(run_id, message_id, content))
        self._track_steering_task(delivery)
        # Finish recording the outcome even when the caller's request is cancelled.
        return await asyncio.shield(delivery)

    async def _deliver_steering(self, run_id: str, message_id: str, content: str) -> SteeringDelivery:
        """Send one steering message in session order and record its outcome."""
        job = self.get_job(run_id)
        if job.thread_id is None:
            raise SubagentSteeringError(_NOT_RUNNING_REASON)
        thread_id = job.thread_id
        # A separate lock from dispatch and stop keeps session order without blocking either.
        lock = self._steering_locks.setdefault((job.subagent, thread_id), asyncio.Lock())
        async with lock:
            existing = _find_delivery(self.get_job(run_id), message_id)
            if existing is not None:
                return existing
            self._raise_if_closing()
            capability = self._require_steerable(run_id)
            backend = self._get_backend(job.subagent)
            generation = capability.connection_generation
            self._add_delivery(
                run_id,
                SteeringDelivery(message_id=message_id, content=content, connection_generation=generation),
            )
            try:
                result = await backend.steer(thread_id, content)
            except asyncio.CancelledError:
                self._record_delivery_outcome(
                    run_id, message_id, SubagentSteeringResult("unconfirmed", _STOPPED_STEERING_REASON, generation),
                )
                raise
            except Exception as exc:
                _LOGGER.warning("Steering job %s failed after its message was recorded.", run_id, exc_info=True)
                result = SubagentSteeringResult(
                    "unconfirmed", f"Steering failed after the message was recorded: {exc}", generation,
                )
            delivery = self._record_delivery_outcome(run_id, message_id, result)
        late_result = result.late_result
        if result.outcome == "unconfirmed" and late_result is not None:
            self._track_steering_task(asyncio.create_task(self._apply_late_steering(run_id, message_id, late_result)))
        return delivery

    async def _apply_late_steering(
        self, run_id: str, message_id: str, late_result: asyncio.Future[SubagentSteeringResult],
    ) -> None:
        """Replace an unconfirmed delivery with the agent's eventual answer."""
        try:
            result = await late_result
        except Exception:
            _LOGGER.debug("No late steering outcome for subagent job %s.", run_id, exc_info=True)
            return
        if result.outcome == "unconfirmed":
            return
        current = _find_delivery(self.get_job(run_id), message_id)
        if current is not None and current.outcome == "unconfirmed":
            self._record_delivery_outcome(run_id, message_id, result)

    def _require_steerable(self, run_id: str) -> SubagentSteeringCapability:
        """Return the run's steering capability or raise with the reason it cannot be steered."""
        capability = self.steering_status(run_id)
        if not capability.supported:
            raise SubagentSteeringError(capability.reason or "The run cannot accept live steering.")
        return capability

    def _add_delivery(self, run_id: str, delivery: SteeringDelivery) -> None:
        """Save a new delivery record on its job and publish it."""
        job = self.get_job(run_id)
        job.steering = [*job.steering, delivery]
        job.updated_at = delivery.updated_at
        self._registry.save(job)
        self._publish_steering(job, delivery)

    def _record_delivery_outcome(
        self, run_id: str, message_id: str, result: SubagentSteeringResult,
    ) -> SteeringDelivery:
        """Save a delivery's outcome on its original job, whatever the job's state, and publish it.

        A ``startedNewTurn`` outcome marks the job's thread as running a turn
        that Arena does not own before the outcome is published.
        """
        job = self.get_job(run_id)
        now = datetime.now(UTC)
        steering = list(job.steering)
        index = next((index for index, delivery in enumerate(steering) if delivery.message_id == message_id), None)
        if index is None:
            raise KeyError(f"Subagent job {run_id} has no steering delivery for message {message_id}.")
        current = steering[index]
        updated = SteeringDelivery(
            message_id=current.message_id,
            content=current.content,
            outcome=result.outcome,
            reason=result.reason,
            connection_generation=(
                current.connection_generation if result.connection_generation is None
                else result.connection_generation
            ),
            created_at=current.created_at,
            updated_at=now,
        )
        steering[index] = updated
        job.steering = steering
        job.updated_at = now
        self._registry.save(job)
        if result.outcome == "startedNewTurn" and job.thread_id is not None:
            _LOGGER.warning(
                "The agent of subagent job %s started a turn of its own for steering message %s; "
                "thread %s stays busy until it is stopped.",
                run_id, message_id, job.thread_id,
            )
            self._unowned_turn_threads.add((job.subagent, job.thread_id))
        self._publish_steering(job, updated)
        return updated

    def _publish_steering(self, job: SubagentJob, delivery: SteeringDelivery) -> None:
        """Publish a delivery change for live views; the job record holds the durable state."""
        if self._event_bus is None:
            return
        JobSteering(
            {
                "run_id": job.run_id,
                "subagent": job.subagent,
                "thread_id": job.thread_id,
                "experiment_id": job.launch_metadata.get("experiment_id"),
                "delivery": delivery.model_dump(mode="json"),
            }
        ).publish(self._event_bus)

    def _track_steering_task(self, task: asyncio.Task[Any]) -> None:
        """Keep a steering task until it ends so shutdown can cancel it."""
        self._steering_tasks.add(task)
        task.add_done_callback(self._steering_tasks.discard)
        task.add_done_callback(_retrieve_task_exception)

    def _settle_pending_steering(self) -> None:
        """Mark deliveries that a previous process left pending as unconfirmed; they are never resent."""
        now = datetime.now(UTC)
        for job in self._registry.list_all():
            if not any(delivery.outcome == "pending" for delivery in job.steering):
                continue
            job.steering = [
                delivery if delivery.outcome != "pending" else SteeringDelivery(
                    message_id=delivery.message_id,
                    content=delivery.content,
                    outcome="unconfirmed",
                    reason=_RESTARTED_STEERING_REASON,
                    connection_generation=delivery.connection_generation,
                    created_at=delivery.created_at,
                    updated_at=now,
                )
                for delivery in job.steering
            ]
            self._registry.save(job)

    async def dispatch(
        self,
        subagent_name: str,
        prompt: str | None = None,
        *,
        messages: Sequence[ConversationMessage] | None = None,
        experiment_id: str | None = None,
        run_dir: Path | None = None,
        src_dir: Path | None = None,
        report_path: Path | None = None,
        plan_path: Path | None = None,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
    ) -> SubagentJob:
        """Snapshot new conversation context and dispatch it with experiment metadata.

        Agent backends receive the saved job and build their own instructions.
        Reuse the experiment's thread when resumable, omitting confirmed
        prior context and the worker's own previous final response.
        Standalone callers may supply a prompt instead of a conversation.
        Evaluation stores the history but executes its exact process request.
        Judge runs never resume: each starts an isolated session, see
        ``_dispatch_isolated``. A resumed thread is not sent messages that its
        earlier runs already received through live steering.
        After scheduling, return without yielding so the experiment service can
        persist its lifecycle state before the backend invokes the job.
        Raises ``SubagentServiceClosingError`` once shutdown has begun.
        """
        self._raise_if_closing()
        backend = self._get_backend(subagent_name)
        saved_messages = [message.model_copy(deep=True) for message in messages or ()]
        metadata = dict(launch_metadata or {})
        if experiment_id is not None:
            if not experiment_id.strip() or run_dir is None or src_dir is None:
                raise ValueError("Experiment dispatch requires an ID, run_dir, and src_dir.")
            metadata["experiment_id"] = experiment_id
            metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] = subagent_name
        paths = {
            "run_dir": run_dir,
            "src_dir": src_dir,
            "report_path": report_path,
            "plan_path": plan_path,
        }
        for name, path in paths.items():
            if path is not None:
                # Validate metadata paths before scheduling external work.
                resolve_project_path(self._workspace_root, path)
                metadata[name] = Path(path).as_posix()
        if isinstance(backend, EvaluationProcessBackend):
            if prompt is not None or thread_id is not None:
                raise ValueError("Evaluator dispatch does not accept a prompt or thread_id.")
            saved_run_dir = metadata.get("run_dir")
            saved_src_dir = metadata.get("src_dir")
            if not isinstance(saved_run_dir, str) or not isinstance(saved_src_dir, str):
                raise ValueError("Evaluator dispatch requires experiment run and source directories.")
            request = backend.prepare_request(Path(saved_run_dir), Path(saved_src_dir))
            task = request.model_dump_json()
            metadata.update(
                evaluation_request_id=request.request_id,
                evaluation_log_path=request.log_path.as_posix(),
            )
        else:
            if messages is None and (prompt is None or not prompt.strip()):
                raise ValueError(f"{subagent_name.capitalize()} dispatch requires a nonblank prompt.")
            task = prompt or ""
        launch_metadata = metadata
        if subagent_name in _ISOLATED_SUBAGENTS:
            if thread_id is not None:
                raise ValueError(
                    f"{subagent_name.capitalize()} dispatch starts a new session and does not accept a thread_id."
                )
            return await self._dispatch_isolated(
                subagent_name, backend, task, saved_messages, launch_metadata, parent_run_id,
            )
        # One experiment keeps one session per resumable worker. Stopping a turn
        # does not replace that session; an active session hits the busy guard.
        saved_experiment_id = metadata.get("experiment_id")
        experiment_jobs = []
        if isinstance(saved_experiment_id, str):
            experiment_jobs = [
                job for job in self.list_jobs(launch_metadata={"experiment_id": saved_experiment_id})
                if job.subagent == subagent_name
            ]
        if backend.resumable and experiment_jobs:
            latest = max(
                (job for job in experiment_jobs if job.thread_id is not None),
                key=lambda job: job.created_at, default=None,
            )
            if latest is not None:
                if thread_id is not None and thread_id != latest.thread_id:
                    raise ValueError(
                        f"Experiment {saved_experiment_id} already uses {subagent_name} thread {latest.thread_id}."
                    )
                thread_id = latest.thread_id
        if thread_id is not None and backend.resumable:
            lock = self._thread_dispatch_locks.setdefault((subagent_name, thread_id), asyncio.Lock())
            async with lock:
                active_run_ids = tuple(
                    job.run_id
                    for job in self._registry.list_all()
                    if job.subagent == subagent_name
                    if job.thread_id == thread_id and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES
                )
                if active_run_ids:
                    raise SubagentThreadBusyError(subagent_name, thread_id, active_run_ids)
                if (subagent_name, thread_id) in self._unowned_turn_threads:
                    raise SubagentThreadBusyError(subagent_name, thread_id, (), unowned_turn=True)
                active_thread_id = await backend.resume(thread_id)
                await self._abort_if_closing(backend)
                # Only omit prior messages when the same thread actually resumes.
                # A fresh session still needs its bounded experiment history.
                previous = max(
                    (job for job in experiment_jobs if job.thread_id == active_thread_id),
                    key=lambda job: job.created_at, default=None,
                )
                if previous is not None and active_thread_id == thread_id:
                    # A successful turn confirms its input was delivered. Other
                    # terminal states may have stopped before delivery, so replay
                    # that turn's input as well as messages saved while it ran.
                    if previous.messages:
                        replay_previous = previous.status is not SubagentJobStatus.DONE
                        boundary = previous.messages[0 if replay_previous else -1].id
                        start = next(
                            (index + (0 if replay_previous else 1) for index, message in enumerate(saved_messages)
                             if message.id == boundary),
                            0,
                        )
                    else:
                        # Empty turns have no message ID to use as a boundary.
                        start = next(
                            (index for index, message in enumerate(saved_messages)
                             if message.created_at >= previous.created_at),
                            len(saved_messages),
                        )
                    # The session already holds messages that live steering injected into it.
                    injected = self._injected_message_ids(subagent_name, active_thread_id)
                    saved_messages = [
                        message for message in saved_messages[start:]
                        if message.id != f"worker:{previous.run_id}" and message.id not in injected
                    ]
                job = self._create_job(
                    subagent_name,
                    task,
                    messages=saved_messages,
                    thread_id=active_thread_id,
                    launch_metadata=launch_metadata,
                    parent_run_id=parent_run_id,
                )
        else:
            active_thread_id = await backend.new()
            await self._abort_if_closing(backend)
            job = self._create_job(
                subagent_name,
                task,
                messages=saved_messages,
                thread_id=active_thread_id,
                launch_metadata=launch_metadata,
                parent_run_id=parent_run_id,
            )
        return self._schedule(job, backend, active_thread_id)

    async def _dispatch_isolated(
        self,
        subagent_name: str,
        backend: SubagentBackend,
        task: str,
        messages: list[ConversationMessage],
        launch_metadata: dict[str, object],
        parent_run_id: str | None,
    ) -> SubagentJob:
        """Dispatch a run in a fresh session with its own directory and judge MCP credential.

        The job is saved before its session exists, so the credential already
        resolves while the agent starts the injected MCP server. A failure
        before scheduling fails the job, publishes its end, and releases the
        credential, session, and directory. A run stopped while its session
        was being created releases that session and raises
        ``SubagentRunStoppedError``.
        """
        url = self._judge_mcp_url
        if url is None:
            raise RuntimeError(
                f"{subagent_name.capitalize()} dispatch requires the Arena judge MCP endpoint URL "
                "(judge_mcp_url), which is not configured."
            )
        session_dir = _create_session_dir()
        try:
            job = self._create_job(
                subagent_name,
                task,
                messages=messages,
                launch_metadata=launch_metadata,
                parent_run_id=parent_run_id,
                session_cwd=str(session_dir),
            )
        except BaseException:
            _remove_session_dir(session_dir)
            raise
        run_id = job.run_id
        token = secrets.token_urlsafe(32)
        run = _IsolatedRun(subagent=subagent_name, session_dir=session_dir, token_key=_token_key(token))
        self._isolated_runs[run_id] = run
        self._judge_tokens[run.token_key] = run_id
        self._dispatching_run_ids.add(run_id)
        created: list[str] = []

        def session_created(session_id: str) -> None:
            # Route activity that the agent reports while Arena configures the
            # session, such as MCP startup failures, to this run.
            created.append(session_id)
            self._active_runs_by_thread[(subagent_name, session_id)] = run_id

        context = SubagentSessionContext(
            cwd=session_dir,
            mcp_servers=(
                SubagentMcpServer(name=JUDGE_MCP_SERVER_NAME, url=url, headers=((JUDGE_TOKEN_HEADER, token),)),
            ),
            title=f"Arena {subagent_name} {run_id}",
            on_created=session_created,
        )
        scheduled = False
        try:
            try:
                thread_id = await backend.new(context)
            except BaseException as exc:
                detail = str(exc) or type(exc).__name__
                reason = _redact(f"The {subagent_name} session could not start: {detail}", token)
                await self._fail_isolated_dispatch(run_id, reason)
                if self._closing:
                    await backend.close()
                if token in str(exc):
                    raise RuntimeError(reason) from None
                raise
            run.thread_id = thread_id
            stopped = self.get_job(run_id).status in TERMINAL_SUBAGENT_JOB_STATUSES
            if stopped or self._closing:
                # The new session never runs; release it before reporting why.
                await self._release_isolated_session(subagent_name, thread_id, str(session_dir))
                if not stopped:
                    await self._fail_isolated_dispatch(
                        run_id, f"The {subagent_name} session could not start: {_CLOSING_MESSAGE}",
                    )
                if self._closing:
                    # Shutdown may have closed the backend while it started this session.
                    await backend.close()
                if stopped:
                    raise SubagentRunStoppedError(f"Subagent run {run_id} was stopped before its session started.")
                raise SubagentServiceClosingError(_CLOSING_MESSAGE)
            job = self.get_job(run_id)
            job.thread_id = thread_id
            job.updated_at = datetime.now(UTC)
            self._registry.save(job)
            scheduled = True
            return self._schedule(job, backend, thread_id)
        finally:
            self._dispatching_run_ids.discard(run_id)
            if not scheduled:
                for session_id in created:
                    if self._active_runs_by_thread.get((subagent_name, session_id)) == run_id:
                        del self._active_runs_by_thread[(subagent_name, session_id)]
                # Save activity that arrived while the session was being created.
                self._flush_activity(run_id)

    def _schedule(self, job: SubagentJob, backend: SubagentBackend, thread_id: str) -> SubagentJob:
        """Publish and schedule an accepted job, returning without yielding to the event loop."""
        self._active_runs_by_thread[(job.subagent, thread_id)] = job.run_id
        if self._event_bus is not None:
            JobScheduled(job_event_payload(job)).publish(self._event_bus)

        self._task_manager.schedule(job.run_id, self._runner.run_job(job.run_id, backend, thread_id))
        _LOGGER.info(
            "Scheduled subagent job %s for %s on thread %s.",
            job.run_id,
            job.subagent,
            thread_id,
        )
        return self.get_job(job.run_id)

    async def _fail_isolated_dispatch(self, run_id: str, reason: str) -> None:
        """Fail an isolated run that could not start and wait for its resources to be released."""
        if self.get_job(run_id).status not in TERMINAL_SUBAGENT_JOB_STATUSES:
            _ = self._update_lifecycle(run_id, BackendObserved(status=SubagentJobStatus.FAIL, response=reason))
        cleanup = self._run_cleanups.get(run_id)
        if cleanup is not None:
            await asyncio.gather(cleanup, return_exceptions=True)

    async def _abort_if_closing(self, backend: SubagentBackend) -> None:
        """Stop work that a backend began while shutdown closed it, then refuse the dispatch."""
        if self._closing:
            # Shutdown may have closed this backend while it was starting a process.
            await backend.close()
            raise SubagentServiceClosingError(_CLOSING_MESSAGE)

    def _raise_if_closing(self) -> None:
        """Refuse new work once shutdown has begun."""
        if self._closing:
            raise SubagentServiceClosingError(_CLOSING_MESSAGE)

    def _injected_message_ids(self, subagent_name: str, thread_id: str) -> set[str]:
        """Return conversation message IDs that earlier runs of a thread received through steering.

        A ``startedNewTurn`` answer also counts: the agent used the message as
        its own turn's prompt.
        """
        return {
            delivery.message_id
            for job in self._registry.list_all()
            if job.subagent == subagent_name and job.thread_id == thread_id
            for delivery in job.steering
            if delivery.outcome in {"injected", "startedNewTurn"}
        }

    async def continue_interrupted_job(
        self,
        run_id: str,
        prompt: str | None = None,
        *,
        messages: Sequence[ConversationMessage] | None = None,
        launch_metadata: dict[str, object] | None = None,
    ) -> SubagentJob:
        """Continue an interrupted job as a new run on its existing subagent thread."""
        interrupted_job = self.get_job(run_id)
        if (
            interrupted_job.subagent == "evaluator"
            or interrupted_job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY) == "evaluator"
        ):
            raise ValueError("Evaluation processes cannot be continued; dispatch a new evaluation attempt.")
        if interrupted_job.subagent in _ISOLATED_SUBAGENTS:
            raise ValueError(
                f"{interrupted_job.subagent.capitalize()} runs cannot be continued; "
                "retry the work from the experiment as a new run."
            )
        if interrupted_job.status is not SubagentJobStatus.INTERRUPTED:
            raise ValueError(
                f"Only interrupted jobs can be continued. Job {run_id} has status {interrupted_job.status.value}."
            )
        if interrupted_job.resolution_run_id is not None:
            raise ValueError(f"Subagent job was already continued by {interrupted_job.resolution_run_id}")
        if interrupted_job.thread_id is None:
            raise ValueError(f"Interrupted subagent job has no thread ID: {run_id}")
        continued_job = await self.dispatch(
            interrupted_job.subagent,
            prompt,
            messages=messages,
            thread_id=interrupted_job.thread_id,
            launch_metadata={
                **interrupted_job.launch_metadata,
                **(launch_metadata or {}),
            },
            parent_run_id=interrupted_job.run_id,
        )
        interrupted_job.resolution_run_id = continued_job.run_id
        interrupted_job.updated_at = datetime.now(UTC)
        self._registry.save(interrupted_job)
        return continued_job

    async def stop_thread(
        self,
        subagent_name: str,
        thread_id: str,
        *,
        superseded: bool = False,
    ) -> None:
        """Interrupt a running subagent thread and cancel its active jobs.

        ``superseded`` records that Arena stopped the jobs because a lifecycle
        action replaced them, such as Stop and send; their end must not drive
        experiment progression. It is saved before any cancellation is published.
        Stopping also cancels a turn that the agent started on its own for a
        steering message, so the thread accepts new work again.
        """
        backend = self._get_backend(subagent_name)
        # Serialize stopping with dispatches targeting the same thread.
        lock = self._thread_dispatch_locks.setdefault((subagent_name, thread_id), asyncio.Lock())
        async with lock:
            # A queued invocation must not start while backend cancellation
            # yields, for example when rolling back an unaccepted dispatch.
            for job in self._registry.list_all():
                if (
                    job.subagent == subagent_name
                    and job.thread_id == thread_id
                    and job.status is SubagentJobStatus.PENDING
                    and not job.submission_started
                ):
                    self._task_manager.cancel(job.run_id)
            # Stop backend work before recording its active jobs as cancelled.
            await backend.stop(thread_id)
            self._unowned_turn_threads.discard((subagent_name, thread_id))
            cancelled_jobs: list[SubagentJob] = []
            cleanups: list[asyncio.Task[None]] = []
            for job in self._registry.list_all():
                if job.subagent != subagent_name:
                    continue
                if job.thread_id == thread_id and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
                    self._mark_stopped(job, superseded=superseded)
                    cancelled_jobs.append(job)
                    self._active_runs_by_thread.pop((job.subagent, thread_id), None)
                    self._close_run_activity(job.run_id)
                    if (cleanup := self._end_isolated_run(job)) is not None:
                        cleanups.append(cleanup)
                    # The backend has stopped, so its local watcher is no longer needed.
                    self._task_manager.cancel(job.run_id)
            # Finish the old turn's local cleanup before another dispatch can
            # acquire this thread lock and reuse the same agent session.
            for job in self._registry.list_all():
                if (
                    job.subagent == subagent_name and job.thread_id == thread_id
                    and self._task_manager.owns(job.run_id)
                ):
                    await asyncio.gather(self._task_manager[job.run_id], return_exceptions=True)
        # Isolated sessions end with their runs; release them before reporting the stop.
        await asyncio.gather(*cleanups, return_exceptions=True)
        self._publish_stop(subagent_name, thread_id, cancelled_jobs)

    async def stop_run(self, run_id: str, *, superseded: bool = False) -> None:
        """Stop one run, including a judge run whose session is still being created.

        A run with a thread stops through ``stop_thread``. A run without one
        was never scheduled: it is cancelled at once, its credential and
        directory are released, and a session that its dispatch is still
        creating is released when creation returns, without ever running.
        ``superseded`` is saved before the cancellation is published.
        """
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return
        if job.thread_id is not None:
            await self.stop_thread(job.subagent, job.thread_id, superseded=superseded)
            return
        self._task_manager.cancel(run_id)
        self._mark_stopped(job, superseded=superseded)
        self._close_run_activity(run_id)
        cleanup = self._end_isolated_run(job)
        if cleanup is not None:
            await asyncio.gather(cleanup, return_exceptions=True)
        self._publish_stop(job.subagent, None, [job])

    def _mark_stopped(self, job: SubagentJob, *, superseded: bool) -> None:
        """Save a job as cancelled by a stop, marking whether a lifecycle action superseded it."""
        now = datetime.now(UTC)
        job.status = SubagentJobStatus.CANCELLED
        job.superseded = superseded
        target = job.thread_id or job.run_id
        job.response = (
            f"superseded and stopped by Arena for {target}" if superseded
            else f"cancelled by stop_subagent for {target}"
        )
        job.updated_at = now
        job.finished_at = now
        self._registry.save(job)

    def _publish_stop(self, subagent_name: str, thread_id: str | None, cancelled_jobs: list[SubagentJob]) -> None:
        """Publish each cancelled job's end, then the stop itself."""
        # Notify subscribers after every affected registry record is terminal.
        for job in cancelled_jobs:
            self._publish_job_terminal(job)
        if self._event_bus is not None:
            JobStop(
                {
                    "subagent": subagent_name,
                    "status": SubagentJobStatus.CANCELLED.value,
                    "thread_id": thread_id,
                    "run_ids": [job.run_id for job in cancelled_jobs],
                }
            ).publish(self._event_bus)
        _LOGGER.info(
            "Stopped subagent %s on thread %s; cancelled %d jobs.",
            subagent_name,
            thread_id,
            len(cancelled_jobs),
        )

    ## JOB STATE UPDATE CALLBACK FOR THE JOB RUNNER

    def _update_lifecycle(self, run_id: str, update: SubagentLifecycleUpdate) -> SubagentJob:
        """Persist one lifecycle update and publish its resulting event."""
        root = self._workspace_root
        job = self.get_job(run_id)
        if job.thread_id is not None and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
            self._active_runs_by_thread[(job.subagent, job.thread_id)] = run_id
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            # An ended job cannot still be waiting for a permission choice.
            self._pending_permissions_by_run.pop(run_id, None)
            # Preserve a result that races behind a terminal backend observation.
            if isinstance(update, JobFinished):
                now = datetime.now(UTC)
                job.response = job.response or update.response
                response_path = job.response_path or update.response_path
                job.response_path = (
                    None
                    if response_path is None
                    else resolve_project_path(root, response_path).relative_to(root).as_posix()
                )
                job.updated_at = now
                job.finished_at = job.finished_at or now
                self._registry.save(job)

            # A terminal record found through reconciliation may not have emitted
            # its event in this service process, so publish it through the guard.
            if isinstance(update, JobFinished) or (
                isinstance(update, BackendObserved) and update.status in TERMINAL_SUBAGENT_JOB_STATUSES
            ):
                self._publish_job_terminal(job)
            return job

        if isinstance(update, SubmissionStarted):
            now = datetime.now(UTC)
            job.submission_started = True
            job.started_at = job.started_at or now
            job.updated_at = now
            self._registry.save(job)
            _LOGGER.info("Started backend submission for subagent job %s.", run_id)
            return job

        if isinstance(update, JobFinished):
            now = datetime.now(UTC)
            job.status = _job_status_from_turn_state(update.result.state)
            job.response = update.response
            job.response_path = (
                None
                if update.response_path is None
                else resolve_project_path(root, update.response_path).relative_to(root).as_posix()
            )
            job.updated_at = now
            job.finished_at = now
            self._registry.save(job)
            if job.thread_id is not None:
                self._active_runs_by_thread.pop((job.subagent, job.thread_id), None)
            self._close_run_activity(run_id)
            self._end_isolated_run(job)
            self._publish_job_terminal(job)
            _LOGGER.info("Subagent job %s finished with status %s.", run_id, job.status.value)
            return job

        if isinstance(update, PermissionStateChanged):
            previous_status = job.status
            if update.waiting and job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING}:
                job.status = SubagentJobStatus.WAITING
            elif not update.waiting and job.status is SubagentJobStatus.WAITING:
                job.status = SubagentJobStatus.RUNNING
            now = datetime.now(UTC)
            job.started_at = job.started_at or now
            job.updated_at = now
            self._registry.save(job)
            if previous_status is SubagentJobStatus.PENDING and self._event_bus is not None:
                JobStart(job_event_payload(job)).publish(self._event_bus)
            if job.status is not previous_status:
                _LOGGER.info(
                    "Subagent job %s transitioned from %s to %s.",
                    run_id,
                    previous_status.value,
                    job.status.value,
                )
            return job

        if update.thread_id is not None:
            job.thread_id = update.thread_id
        if update.remote_job_id is not None:
            job.remote_job_id = update.remote_job_id

        previous_status = job.status
        publish_start = False
        publish_end = False
        now = datetime.now(UTC)
        if update.status in {SubagentJobStatus.RUNNING, SubagentJobStatus.DONE}:
            if job.status is SubagentJobStatus.PENDING:
                job.status = SubagentJobStatus.RUNNING
                job.started_at = now
                publish_start = True
        elif update.status is not None:
            job.status = update.status
            job.response = update.response
            if update.status in TERMINAL_SUBAGENT_JOB_STATUSES:
                job.finished_at = now
            publish_end = update.status in TERMINAL_SUBAGENT_JOB_STATUSES

        job.updated_at = now
        self._registry.save(job)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            if job.thread_id is not None:
                self._active_runs_by_thread.pop((job.subagent, job.thread_id), None)
            self._close_run_activity(run_id)
            self._end_isolated_run(job)
        if job.status is not previous_status:
            _LOGGER.info(
                "Subagent job %s transitioned from %s to %s.",
                run_id,
                previous_status.value,
                job.status.value,
            )
        if self._event_bus is not None:
            if publish_start:
                JobStart(job_event_payload(job)).publish(self._event_bus)
            if publish_end:
                self._publish_job_terminal(job)
        return job

    def _publish_job_terminal(self, job: SubagentJob) -> None:
        """Publish one terminal event per job for this service process."""
        if self._event_bus is None or job.run_id in self._published_job_terminal_run_ids:
            return
        self._published_job_terminal_run_ids.add(job.run_id)
        event_type = JobCancelled if job.status is SubagentJobStatus.CANCELLED else JobEnd
        event_type(job_event_payload(job)).publish(self._event_bus)

    ## ISOLATED RUN RESOURCES

    def _end_isolated_run(self, job: SubagentJob) -> asyncio.Task[None] | None:
        """Revoke an ended isolated run's credential now; release its session and directory next.

        Jobs without a recorded session directory own no isolated resources.
        Returns the cleanup task, which callers may await.
        """
        run = self._isolated_runs.pop(job.run_id, None)
        if run is not None:
            self._judge_tokens.pop(run.token_key, None)
        session_dir = job.session_cwd or (None if run is None else str(run.session_dir))
        if session_dir is None:
            return None
        thread_id = job.thread_id or (None if run is None else run.thread_id)
        if thread_id is not None:
            # Isolated threads never run again; holders keep their lock objects.
            self._thread_dispatch_locks.pop((job.subagent, thread_id), None)
            self._steering_locks.pop((job.subagent, thread_id), None)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Without an event loop there is no session to release, only a directory.
            _remove_session_dir(session_dir)
            return None
        cleanup = loop.create_task(self._release_isolated_session(job.subagent, thread_id, session_dir))
        self._cleanup_tasks.add(cleanup)
        self._run_cleanups[job.run_id] = cleanup
        cleanup.add_done_callback(partial(self._forget_cleanup, job.run_id))
        return cleanup

    def _forget_cleanup(self, run_id: str, cleanup: asyncio.Task[None]) -> None:
        """Drop a finished cleanup task from the service's records."""
        self._cleanup_tasks.discard(cleanup)
        if self._run_cleanups.get(run_id) is cleanup:
            del self._run_cleanups[run_id]

    async def _release_isolated_session(self, subagent_name: str, thread_id: str | None, session_dir: str) -> None:
        """Release an isolated session in its backend, then delete its working directory."""
        backend = self._backends.get(subagent_name)
        if backend is not None and thread_id is not None:
            try:
                await backend.release(thread_id)
            except Exception:
                _LOGGER.warning("Unable to release session %s of subagent %s.", thread_id, subagent_name, exc_info=True)
        _remove_session_dir(session_dir)

    async def _end_live_isolated_runs(self) -> None:
        """Revoke every live isolated run's credential and release its session and directory."""
        for run_id in tuple(self._isolated_runs):
            job = self._registry.get(run_id)
            if job is None:
                run = self._isolated_runs.pop(run_id)
                self._judge_tokens.pop(run.token_key, None)
                _remove_session_dir(run.session_dir)
                continue
            self._end_isolated_run(job)
        await self._wait_for_cleanup()

    async def _wait_for_cleanup(self) -> None:
        """Wait for scheduled isolated-run cleanups; their failures are already logged."""
        if self._cleanup_tasks:
            await asyncio.gather(*tuple(self._cleanup_tasks), return_exceptions=True)

    def _remove_leftover_session_dirs(self) -> None:
        """Delete recorded session directories of runs that this process no longer owns."""
        for job in self._registry.list_all():
            if job.session_cwd is None or job.run_id in self._isolated_runs:
                continue
            if job.status in TERMINAL_SUBAGENT_JOB_STATUSES or not self._task_manager.owns(job.run_id):
                _remove_session_dir(job.session_cwd)

    def _record_activity(
        self,
        subagent_name: str,
        thread_id: str,
        update: SubagentActivityUpdate,
    ) -> None:
        """Associate backend activity with its active job and publish it."""
        run_id = self._active_runs_by_thread.get((subagent_name, thread_id))
        if run_id is None:
            active_jobs = [
                job
                for job in self._registry.list_all()
                if job.subagent == subagent_name
                and job.thread_id == thread_id
                and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES
            ]
            if not active_jobs:
                return
            run_id = max(active_jobs, key=lambda job: job.created_at).run_id
            self._active_runs_by_thread[(subagent_name, thread_id)] = run_id

        if update.kind is SubagentActivityKind.ASSISTANT:
            # Whitespace between streamed chunks is part of the text, but alone it
            # cannot start a new entry.
            items = self._activity_by_run.get(run_id)
            continues_text = items is not None and bool(items) and items[-1].kind is SubagentActivityKind.ASSISTANT
            if not update.message or (not update.message.strip() and not continues_text):
                return
            message = update.message
        else:
            if not update.message.strip():
                return
            message = update.message.strip()
        changed = self._append_activity(run_id, thread_id, update, message)
        if update.kind is SubagentActivityKind.PERMISSION:
            self._track_permission(run_id, changed[-1])
            waiting = update.tool_status == "pending" or run_id in self._pending_permissions_by_run
            _ = self._update_lifecycle(run_id, PermissionStateChanged(waiting=waiting))
        # Every created or extended entry is saved and published; none is dropped.
        for activity in changed:
            pending = self._pending_activity_by_run.setdefault(run_id, {})
            pending[activity.sequence] = activity
            if len(pending) >= _MAX_ACTIVITY_ITEMS:
                # Save and publish a full batch now instead of dropping unsaved entries.
                self._flush_activity(run_id)
        if run_id in self._pending_activity_by_run and run_id not in self._activity_flush_handles:
            # flush cached events periodically.
            loop = asyncio.get_running_loop()
            self._activity_flush_handles[run_id] = loop.call_later(
                _ACTIVITY_FLUSH_INTERVAL_SECONDS,
                self._flush_activity,
                run_id,
            )

    def _track_permission(self, run_id: str, activity: SubagentActivity) -> None:
        """Record a live permission request, or resolve it with a later entry for the same ID."""
        if activity.permission_id is None:
            return
        requests = self._pending_permissions_by_run.setdefault(run_id, {})
        if activity.tool_status == "pending" and activity.permission_options:
            requests[activity.permission_id] = activity
        else:
            requests.pop(activity.permission_id, None)
        if not requests:
            del self._pending_permissions_by_run[run_id]

    def _close_run_activity(self, run_id: str) -> None:
        """Drop an ended job's unresolved permission requests and save its remaining activity."""
        self._pending_permissions_by_run.pop(run_id, None)
        self._flush_activity(run_id)

    def _flush_activity(self, run_id: str) -> None:
        """Save, then publish, one batch of changed activity entries for a job.

        Streamed assistant text is saved again under the same sequence as it
        grows, so the last saved line for a sequence is its current state.
        """
        handle = self._activity_flush_handles.pop(run_id, None)
        if handle is not None:
            handle.cancel()
        pending = self._pending_activity_by_run.pop(run_id, {})
        if not pending:
            return
        batch = [pending[sequence] for sequence in sorted(pending)]
        try:
            self._activity_log.append(run_id, batch)
        except Exception:
            # Lifecycle changes flush before publishing job events; a failed write must not block them.
            _LOGGER.warning("Unable to save activity for subagent job %s.", run_id, exc_info=True)
        if self._event_bus is not None:
            activity = [item.model_dump(mode="json") for item in batch]
            JobActivity({"run_id": run_id, "activity": activity}).publish(self._event_bus)

    def _append_activity(
        self,
        run_id: str,
        thread_id: str,
        update: SubagentActivityUpdate,
        message: str,
    ) -> list[SubagentActivity]:
        """Append an update and return each activity item it created or changed.

        Streamed assistant text extends the latest assistant item only while
        that item stays within the message limit, then continues in new items,
        so the items concatenate to the exact text. Other updates are bounded.
        """
        items = self._activity_by_run.setdefault(run_id, deque(maxlen=_MAX_ACTIVITY_ITEMS))
        changed: list[SubagentActivity] = []
        if update.kind is not SubagentActivityKind.ASSISTANT:
            messages = [_bounded_activity_message(message)]
        else:
            if items and items[-1].kind is update.kind and len(items[-1].message) < _MAX_ACTIVITY_MESSAGE_CHARS:
                previous = items[-1]
                room = _MAX_ACTIVITY_MESSAGE_CHARS - len(previous.message)
                items[-1] = previous.model_copy(
                    update={"message": previous.message + message[:room], "created_at": datetime.now(UTC)}
                )
                changed.append(items[-1])
                message = message[room:]
            messages = [
                message[start : start + _MAX_ACTIVITY_MESSAGE_CHARS]
                for start in range(0, len(message), _MAX_ACTIVITY_MESSAGE_CHARS)
            ]

        for part in messages:
            activity = SubagentActivity(
                run_id=run_id,
                thread_id=thread_id,
                sequence=self._next_activity_sequence(run_id),
                kind=update.kind,
                message=part,
                tool_call_id=update.tool_call_id,
                tool_status=update.tool_status,
                permission_id=update.permission_id,
                permission_options=list(update.permission_options),
            )
            items.append(activity)
            changed.append(activity)
        return changed

    def _next_activity_sequence(self, run_id: str) -> int:
        """Return a run's next activity sequence, continuing after any saved entries.

        Recovery can run a job again under the same run ID in a new process;
        restarting at 1 would replace its saved entries in the log.
        """
        sequence = self._activity_sequences.get(run_id)
        if sequence is None:
            try:
                sequence = max((item.sequence for item in self._activity_log.read(run_id)), default=0)
            except Exception:
                _LOGGER.warning("Unable to read saved activity sequences for subagent job %s.", run_id, exc_info=True)
                sequence = 0
        self._activity_sequences[run_id] = sequence + 1
        return sequence + 1

    def _create_job(
        self,
        subagent_name: str,
        task: str,
        *,
        messages: list[ConversationMessage] | None = None,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
        session_cwd: str | None = None,
    ) -> SubagentJob:
        """Create and persist a pending subagent job."""
        now = datetime.now(UTC)
        job = SubagentJob(
            subagent=subagent_name,
            thread_id=thread_id,
            prompt=task,
            messages=messages or [],
            launch_metadata=launch_metadata or {},
            parent_run_id=parent_run_id,
            submission_started=False,
            session_cwd=session_cwd,
            created_at=now,
            updated_at=now,
        )
        self._registry.save(job)
        return job


def _job_status_from_turn_state(state: SubagentTurnState) -> SubagentJobStatus:
    """Map a backend turn state to a persisted job status."""
    if state == "completed":
        return SubagentJobStatus.DONE
    if state == "cancelled":
        return SubagentJobStatus.CANCELLED
    return SubagentJobStatus.FAIL


def _bounded_activity_message(message: str) -> str:
    """Keep the end of an oversized update after a marker counting the omitted characters."""
    if len(message) <= _MAX_ACTIVITY_MESSAGE_CHARS:
        return message
    # Reserve room for the longest marker this message could need, then report the exact count.
    kept = _MAX_ACTIVITY_MESSAGE_CHARS - len(f"[{len(message)} earlier characters omitted] ")
    return f"[{len(message) - kept} earlier characters omitted] {message[-kept:]}"


def _token_key(token: str) -> str:
    """Return the lookup key for a credential, so the raw value is never kept as a key."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _redact(text: str, secret: str) -> str:
    """Remove a secret from text that may be saved, published, or raised."""
    return text.replace(secret, _REDACTED)


def _temporary_root() -> Path:
    """Return the resolved Arena-owned directory where isolated session directories are created.

    It is ``<AGENT_ROOT>/judge-sessions``, created private to this user, so
    agents whose sandboxes can write the project, /tmp, or $TMPDIR cannot
    place files in a judge's working directory.
    """
    root = Path(arena_config.AGENT_ROOT) / _SESSION_ROOT_NAME
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved = Path(os.path.realpath(root))
    if resolved.stat().st_mode & 0o077:
        resolved.chmod(0o700)
    return resolved


def _warn_if_session_root_is_shared(workspace_root: Path) -> None:
    """Warn when the judge session root lies where agents can usually write."""
    try:
        root = _temporary_root()
    except OSError:
        _LOGGER.warning("Unable to create the judge session directory root.", exc_info=True)
        return
    shared = {
        "the project root": workspace_root,
        "/tmp": Path("/tmp"),
        "$TMPDIR": Path(os.environ["TMPDIR"]) if os.environ.get("TMPDIR") else None,
    }
    for label, location in shared.items():
        if location is None:
            continue
        resolved = Path(os.path.realpath(location))
        if root == resolved or resolved in root.parents:
            _LOGGER.warning(
                "Judge session directories are created in %s, inside %s, where agents' sandboxes can usually "
                "write files; set AGENT_ROOT to a private directory outside it.",
                root, label,
            )


def _create_session_dir() -> Path:
    """Create a private, empty working directory for one isolated session."""
    return Path(os.path.realpath(tempfile.mkdtemp(prefix=_SESSION_DIR_PREFIX, dir=_temporary_root())))


def _remove_session_dir(session_dir: str | Path) -> None:
    """Delete an isolated session directory that Arena created, refusing every other path.

    Paths come from job records, which can be edited, so only a real
    directory with Arena's prefix directly inside the session root and owned
    by this user is ever removed.
    """
    path = Path(session_dir)
    if not os.path.lexists(path):
        return
    if (
        not path.is_absolute()
        or not path.name.startswith(_SESSION_DIR_PREFIX)
        or path.parent != _temporary_root()
        or path.is_symlink()
        or not path.is_dir()
    ):
        _LOGGER.warning("Refusing to remove a session directory that Arena did not create: %s", path)
        return
    try:
        if path.stat().st_uid != os.getuid():
            _LOGGER.warning("Refusing to remove a session directory owned by another user: %s", path)
            return
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError:
        _LOGGER.warning("Unable to remove session directory %s.", path, exc_info=True)


def _find_delivery(job: SubagentJob, message_id: str) -> SteeringDelivery | None:
    """Return a job's delivery record for a message ID."""
    return next((delivery for delivery in job.steering if delivery.message_id == message_id), None)


async def _cancel_and_wait(tasks: set[asyncio.Task[Any]]) -> None:
    """Cancel tracked tasks and wait until each has finished."""
    pending = tuple(tasks)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def _retrieve_task_exception(task: asyncio.Task[Any]) -> None:
    """Mark a background task's error as observed; callers that awaited it already saw it."""
    if not task.cancelled():
        task.exception()
