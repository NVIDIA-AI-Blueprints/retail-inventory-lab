"""Durable subprocess runner for approved researcher UI batch launches.

The runner is an orchestration layer only. It persists approval, process, tail,
heartbeat, and validation state for existing CLI commands; typed artifacts
remain authoritative for step completion.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from inventory_lab.discovery.seed_visibility import find_seed_id_leaks
from inventory_lab.researcher_ui.discovery_console import (
    CheckFinding,
    StepBlueprint,
    StepContext,
    StepReadiness,
    blueprint_by_id,
    resolve_preflight_checks,
    validate_command_outputs,
)
from inventory_lab.researcher_ui.launch_preview import (
    CommandKind,
    LaunchPreview,
    command_meta_for,
    redact_for_ui,
)

ReservationStatus = Literal[
    "reserved",
    "spawning",
    "running",
    "passed",
    "failed",
    "cancelled",
    "abandoned",
]
ExecutionStatus = Literal[
    "not_started",
    "running",
    "passed",
    "failed",
    "cancelled",
    "abandoned",
]
SelectionEventKind = Literal["ui_idea_selection", "ui_promotion_candidate_selection"]

_ACTIVE_RESERVATION_STATUSES = {"reserved", "spawning", "running"}
_TERMINAL_RESERVATION_STATUSES = {"passed", "failed", "cancelled", "abandoned"}
_ALLOWED_STATUS_TRANSITIONS: dict[ReservationStatus, set[ReservationStatus]] = {
    "reserved": {"spawning", "failed", "abandoned", "cancelled"},
    "spawning": {"running", "failed", "abandoned", "cancelled"},
    "running": {"passed", "failed", "cancelled"},
    "passed": set(),
    "failed": set(),
    "cancelled": set(),
    "abandoned": set(),
}
_IN_PROGRESS_NODE_STATUSES = {
    "pending",
    "queued",
    "running",
    "evaluating",
    "in_progress",
    "generated",
}
_TAIL_LIMIT_CHARS = 12000
_MAX_SNAPSHOT_FILES = 500
_SERVICE_HEALTH_TIMEOUT_SEC = 8.0
_SERVICE_HEALTH_INTERVAL_SEC = 0.2


@dataclass(frozen=True)
class UISelectionEvent:
    """Explicit non-interactive selection provenance persisted with a reservation."""

    event_kind: SelectionEventKind
    selected_ids: tuple[str, ...]
    source_artifact_refs: tuple[dict[str, Any], ...] = ()
    actor: str = "local_user_or_service_identity"
    selection_event_id: str = ""
    created_at: str = ""
    rationale: str | None = None

    def audit_payload(self) -> dict[str, Any]:
        """Return the append-only audit payload."""
        created_at = self.created_at or _utc_now()
        event_id = self.selection_event_id or _stable_selection_id(
            self.event_kind,
            self.selected_ids,
            self.source_artifact_refs,
            created_at,
            self.actor,
        )
        return {
            "schema_version": 1,
            "event_kind": self.event_kind,
            "selection_event_id": event_id,
            "selected_ids": list(self.selected_ids),
            "source_artifact_refs": [dict(ref) for ref in self.source_artifact_refs],
            "actor": self.actor,
            "created_at": created_at,
            "interactive": False,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class StepRunState:
    """Materialized latest state for one durable UI launch reservation."""

    launch_id: str
    artifact_root: str
    reservation_dir: str
    intended_output_root: str
    produced_output_root: str | None
    command_kind: CommandKind
    reservation_status: ReservationStatus = "reserved"
    execution_status: ExecutionStatus = "not_started"
    command_preview: tuple[str, ...] = ()
    replay_command: tuple[str, ...] = ()
    command_meta: dict[str, Any] = field(default_factory=dict)
    launch_kind: str = "batch"
    service_endpoint: dict[str, Any] | None = None
    service_health: dict[str, Any] = field(default_factory=dict)
    service_stop_state: str = "not_service"
    permission_state: str = "approved"
    dry_run_status: str = "passed"
    expected_outputs: tuple[str, ...] = ()
    input_artifact_ids: tuple[str, ...] = ()
    allow_blocked: bool = False
    redaction_applied: bool = False
    redaction_summary: dict[str, Any] = field(default_factory=dict)
    leak_scan_status: str = "not_required"
    approval_event: dict[str, Any] = field(default_factory=dict)
    environment_summary: dict[str, Any] = field(default_factory=dict)
    process: dict[str, Any] = field(default_factory=dict)
    output_offsets: dict[str, int] = field(default_factory=dict)
    stdout_tail: str = ""
    stderr_tail: str = ""
    journal_offsets: dict[str, dict[str, Any]] = field(default_factory=dict)
    journal_tail: tuple[dict[str, Any], ...] = ()
    journal_error: dict[str, Any] | None = None
    artifact_snapshot: dict[str, dict[str, Any]] = field(default_factory=dict)
    artifact_changes: tuple[dict[str, Any], ...] = ()
    output_checks: tuple[dict[str, Any], ...] = ()
    validator_status: str = "not_run"
    blocker_findings: tuple[dict[str, Any], ...] = ()
    blocked_reason: dict[str, Any] | None = None
    returncode: int | None = None
    created_at: str = ""
    updated_at: str = ""
    started_at: str | None = None
    completed_at: str | None = None
    event_hash: str | None = None

    @property
    def pid(self) -> int | None:
        """Return the recorded child PID when present."""
        return _int_or_none(self.process.get("pid"))

    @property
    def pgid(self) -> int | None:
        """Return the recorded process-group id when present."""
        return _int_or_none(self.process.get("pgid"))

    @property
    def is_terminal(self) -> bool:
        """Return whether this reservation reached a terminal lifecycle state."""
        return self.reservation_status in _TERMINAL_RESERVATION_STATUSES

    def to_payload(self) -> dict[str, Any]:
        """Serialize to the stable latest-state JSON contract."""
        is_service = self.launch_kind == "service"
        return {
            "schema_version": 1,
            "record_kind": "ui_launch_latest_state",
            "launch_id": self.launch_id,
            "artifact_root": self.artifact_root,
            "reservation_dir": self.reservation_dir,
            "intended_output_root": self.intended_output_root,
            "produced_output_root": self.produced_output_root,
            "output_root": (
                None if is_service else self.produced_output_root or self.intended_output_root
            ),
            "command_kind": self.command_kind,
            "reservation_status": self.reservation_status,
            "execution_status": self.execution_status,
            "command_preview": list(self.command_preview),
            "replay_command": list(self.replay_command),
            "command_meta": dict(self.command_meta),
            "launch_kind": self.launch_kind,
            "service_endpoint": dict(self.service_endpoint) if self.service_endpoint else None,
            "service_health": dict(self.service_health),
            "service_stop_state": self.service_stop_state,
            "permission_state": self.permission_state,
            "dry_run_status": self.dry_run_status,
            "expected_outputs": [] if is_service else list(self.expected_outputs),
            "input_artifact_ids": list(self.input_artifact_ids),
            "allow_blocked": self.allow_blocked,
            "redaction_applied": self.redaction_applied,
            "redaction_summary": dict(self.redaction_summary),
            "leak_scan_status": self.leak_scan_status,
            "approval_event": dict(self.approval_event),
            "environment_summary": dict(self.environment_summary),
            "process": dict(self.process),
            "output_offsets": dict(self.output_offsets),
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
            "journal_offsets": dict(self.journal_offsets),
            "journal_tail": list(self.journal_tail),
            "journal_error": self.journal_error,
            "artifact_snapshot": dict(self.artifact_snapshot),
            "artifact_changes": list(self.artifact_changes),
            "output_checks": list(self.output_checks),
            "validator_status": self.validator_status,
            "blocker_findings": list(self.blocker_findings),
            "blocked_reason": self.blocked_reason,
            "returncode": self.returncode,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "event_hash": self.event_hash,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> StepRunState:
        """Deserialize a latest-state payload."""
        return cls(
            launch_id=str(payload["launch_id"]),
            artifact_root=str(payload["artifact_root"]),
            reservation_dir=str(payload["reservation_dir"]),
            intended_output_root=str(payload["intended_output_root"]),
            produced_output_root=_str_or_none(payload.get("produced_output_root")),
            command_kind=str(payload["command_kind"]),  # type: ignore[arg-type]
            reservation_status=str(payload.get("reservation_status") or "reserved"),  # type: ignore[arg-type]
            execution_status=str(payload.get("execution_status") or "not_started"),  # type: ignore[arg-type]
            command_preview=tuple(_strings(payload.get("command_preview"))),
            replay_command=tuple(_strings(payload.get("replay_command"))),
            command_meta=_mapping(payload.get("command_meta")),
            launch_kind=str(payload.get("launch_kind") or "batch"),
            service_endpoint=(
                _mapping(payload.get("service_endpoint"))
                if isinstance(payload.get("service_endpoint"), Mapping)
                else None
            ),
            service_health=_mapping(payload.get("service_health")),
            service_stop_state=str(
                payload.get("service_stop_state")
                or ("not_requested" if payload.get("launch_kind") == "service" else "not_service")
            ),
            permission_state=str(payload.get("permission_state") or "approved"),
            dry_run_status=str(payload.get("dry_run_status") or "passed"),
            expected_outputs=tuple(_strings(payload.get("expected_outputs"))),
            input_artifact_ids=tuple(_strings(payload.get("input_artifact_ids"))),
            allow_blocked=payload.get("allow_blocked") is True,
            redaction_applied=payload.get("redaction_applied") is True,
            redaction_summary=_mapping(payload.get("redaction_summary")),
            leak_scan_status=str(payload.get("leak_scan_status") or "not_required"),
            approval_event=_mapping(payload.get("approval_event")),
            environment_summary=_mapping(payload.get("environment_summary")),
            process=_mapping(payload.get("process")),
            output_offsets={
                str(key): int(value)
                for key, value in _mapping(payload.get("output_offsets")).items()
                if _int_or_none(value) is not None
            },
            stdout_tail=str(payload.get("stdout_tail") or ""),
            stderr_tail=str(payload.get("stderr_tail") or ""),
            journal_offsets={
                str(key): _mapping(value)
                for key, value in _mapping(payload.get("journal_offsets")).items()
            },
            journal_tail=tuple(
                dict(row) for row in payload.get("journal_tail", ()) if isinstance(row, Mapping)
            ),
            journal_error=(
                dict(payload["journal_error"])
                if isinstance(payload.get("journal_error"), Mapping)
                else None
            ),
            artifact_snapshot={
                str(key): _mapping(value)
                for key, value in _mapping(payload.get("artifact_snapshot")).items()
            },
            artifact_changes=tuple(
                dict(row) for row in payload.get("artifact_changes", ()) if isinstance(row, Mapping)
            ),
            output_checks=tuple(
                dict(row) for row in payload.get("output_checks", ()) if isinstance(row, Mapping)
            ),
            validator_status=str(payload.get("validator_status") or "not_run"),
            blocker_findings=tuple(
                dict(row) for row in payload.get("blocker_findings", ()) if isinstance(row, Mapping)
            ),
            blocked_reason=(
                dict(payload["blocked_reason"])
                if isinstance(payload.get("blocked_reason"), Mapping)
                else None
            ),
            returncode=_int_or_none(payload.get("returncode")),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or ""),
            started_at=_str_or_none(payload.get("started_at")),
            completed_at=_str_or_none(payload.get("completed_at")),
            event_hash=_str_or_none(payload.get("event_hash")),
        )


@dataclass
class StepRunHandle:
    """Live or reattached handle for a persistent launch."""

    runner: StepRunner
    launch_id: str
    process: subprocess.Popen[bytes] | None = None

    def poll(self) -> StepRunState:
        """Refresh process, tail, artifact, journal, and validation state."""
        return self.runner.poll(self)

    def cancel(self) -> StepRunState:
        """Cancel this launch using its recorded process group."""
        return self.runner.cancel(self.launch_id, handle=self)

    @property
    def state(self) -> StepRunState:
        """Load current durable state."""
        return self.runner.load_state(self.launch_id)


class StepRunner:
    """Persistent registry and subprocess controller for UI-approved batch commands."""

    def __init__(
        self,
        artifact_root: str | Path,
        *,
        stale_reservation_after_sec: float = 300.0,
        journal_staleness_sec: float = 30.0,
        cancel_grace_sec: float = 2.0,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.artifact_root = Path(artifact_root)
        self.registry_root = self.artifact_root / "ui_launches"
        self.stale_reservation_after_sec = stale_reservation_after_sec
        self.journal_staleness_sec = journal_staleness_sec
        self.cancel_grace_sec = cancel_grace_sec
        self.env = dict(env) if env is not None else None

    def reserve_launch(
        self,
        preview: LaunchPreview,
        *,
        launch_id: str | None = None,
        actor: str = "local_user_or_service_identity",
        selection_events: Sequence[UISelectionEvent | Mapping[str, Any]] = (),
    ) -> StepRunState:
        """Create a pre-spawn durable reservation and acquire the axis-1 UI lock."""
        state = self._initial_state(preview, launch_id=launch_id, actor=actor)
        reservation_dir = Path(state.reservation_dir)
        reservation_dir.mkdir(parents=True, exist_ok=False)
        _write_json_atomic(_state_path(reservation_dir), state.to_payload())
        state = self._append_event(state, "reservation_created", _reservation_event_payload(state))
        blocked = (
            self._acquire_service_lock(state)
            if state.launch_kind == "service"
            else self._acquire_axis1_lock(state)
        )
        if blocked is not None:
            return self._fail_before_spawn(state, blocked)
        for event in selection_events:
            state = self.record_selection_event(state.launch_id, event)
        return state

    def launch(
        self,
        preview: LaunchPreview,
        *,
        launch_id: str | None = None,
        actor: str = "local_user_or_service_identity",
        context: StepContext | None = None,
        readiness: StepReadiness | None = None,
        selection_events: Sequence[UISelectionEvent | Mapping[str, Any]] = (),
    ) -> StepRunHandle:
        """Reserve and spawn an approved batch launch using the sealed argv."""
        if preview.launch_kind == "service":
            return self.launch_service(
                preview,
                launch_id=launch_id,
                actor=actor,
                context=context,
                readiness=readiness,
                selection_events=selection_events,
            )
        state = self.reserve_launch(
            preview,
            launch_id=launch_id,
            actor=actor,
            selection_events=selection_events,
        )
        if state.reservation_status == "failed":
            return StepRunHandle(self, state.launch_id)

        blocked = self._runner_entry_block(preview, state, context=context, readiness=readiness)
        if blocked is not None:
            state = self._fail_before_spawn(state, blocked)
            return StepRunHandle(self, state.launch_id)

        freshness_block = probe_runner_freshness(
            self.artifact_root,
            Path(state.intended_output_root),
            journal_staleness_sec=self.journal_staleness_sec,
        )
        if freshness_block is not None:
            state = self._fail_before_spawn(state, freshness_block)
            return StepRunHandle(self, state.launch_id)

        state = self._transition(
            state,
            "spawning",
            execution_status="not_started",
            event_type="launch_spawning",
            payload={
                "approval_event": state.approval_event,
                "sealed_replay_command_present": bool(state.replay_command),
                "produced_output_root": state.produced_output_root,
            },
        )
        try:
            process = subprocess.Popen(
                list(state.replay_command),
                cwd=str(Path.cwd()),
                env=self._process_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            state = self._fail_before_spawn(
                state,
                _blocked(
                    "process",
                    "spawn_failed",
                    "subprocess spawn failed before a child PID was recorded",
                    launch_id=state.launch_id,
                    error=str(exc),
                    errno=getattr(exc, "errno", None),
                ),
            )
            return StepRunHandle(self, state.launch_id)
        _set_nonblocking(process.stdout)
        _set_nonblocking(process.stderr)
        started_at = _utc_now()
        state = replace(
            state,
            reservation_status="running",
            execution_status="running",
            started_at=started_at,
            updated_at=started_at,
            process={
                "pid": process.pid,
                "pgid": _process_group_id(process.pid),
                "started_at": started_at,
                "argv_length": len(state.replay_command),
            },
            artifact_snapshot=_snapshot_artifacts(Path(state.produced_output_root or "")),
        )
        _write_text_atomic(Path(state.reservation_dir) / "process.pid", f"{process.pid}\n")
        state = self._append_event(
            state,
            "process_started",
            {"pid": process.pid, "pgid": state.process.get("pgid")},
        )
        self._write_state(state)
        return StepRunHandle(self, state.launch_id, process=process)

    def launch_service(
        self,
        preview: LaunchPreview,
        *,
        launch_id: str | None = None,
        actor: str = "local_user_or_service_identity",
        context: StepContext | None = None,
        readiness: StepReadiness | None = None,
        selection_events: Sequence[UISelectionEvent | Mapping[str, Any]] = (),
        health_timeout_sec: float = _SERVICE_HEALTH_TIMEOUT_SEC,
    ) -> StepRunHandle:
        """Reserve and spawn an approved long-running service launch."""
        state = self.reserve_launch(
            preview,
            launch_id=launch_id,
            actor=actor,
            selection_events=selection_events,
        )
        if state.reservation_status == "failed":
            return StepRunHandle(self, state.launch_id)

        blocked = self._runner_entry_block(preview, state, context=context, readiness=readiness)
        if blocked is not None:
            state = self._fail_before_spawn(state, blocked)
            return StepRunHandle(self, state.launch_id)

        state = self._transition(
            state,
            "spawning",
            execution_status="not_started",
            event_type="service_launch_spawning",
            payload={
                "approval_event": state.approval_event,
                "sealed_replay_command_present": bool(state.replay_command),
                "service_endpoint": state.service_endpoint,
            },
        )
        try:
            process = subprocess.Popen(
                list(state.replay_command),
                cwd=str(Path.cwd()),
                env=self._process_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            state = self._fail_before_spawn(
                state,
                _blocked(
                    "process",
                    "spawn_failed",
                    "service subprocess spawn failed before a child PID was recorded",
                    launch_id=state.launch_id,
                    error=str(exc),
                    errno=getattr(exc, "errno", None),
                ),
            )
            return StepRunHandle(self, state.launch_id)
        _set_nonblocking(process.stdout)
        _set_nonblocking(process.stderr)
        started_at = _utc_now()
        state = replace(
            state,
            reservation_status="running",
            execution_status="running",
            started_at=started_at,
            updated_at=started_at,
            process={
                "pid": process.pid,
                "pgid": _process_group_id(process.pid),
                "started_at": started_at,
                "argv_length": len(state.replay_command),
            },
            service_health={
                "status": "starting",
                "checked_at": started_at,
                "endpoint": state.service_endpoint,
            },
            service_stop_state="not_requested",
        )
        _write_text_atomic(Path(state.reservation_dir) / "process.pid", f"{process.pid}\n")
        state = self._append_event(
            state,
            "service_process_started",
            {
                "pid": process.pid,
                "pgid": state.process.get("pgid"),
                "service_endpoint": state.service_endpoint,
            },
        )
        self._write_state(state)
        state = self._wait_for_service_health(
            state,
            process,
            timeout_sec=health_timeout_sec,
        )
        return StepRunHandle(self, state.launch_id, process=process)

    def poll(self, handle_or_launch_id: StepRunHandle | str) -> StepRunState:
        """Refresh output tails, heartbeat state, and terminal validation."""
        handle = (
            handle_or_launch_id
            if isinstance(handle_or_launch_id, StepRunHandle)
            else StepRunHandle(self, handle_or_launch_id)
        )
        state = self.load_state(handle.launch_id)
        if state.is_terminal:
            return state

        state = self._refresh_process_liveness(state, process=handle.process)
        if handle.process is not None:
            state = self._drain_process_output(state, handle.process)

        if state.launch_kind == "service":
            return self._poll_service(state, handle.process)

        state = self._refresh_heartbeat(state)
        if state.journal_error is not None and state.reservation_status == "running":
            state = self._complete_running_launch(
                state,
                returncode=state.returncode if state.returncode is not None else 1,
                forced_status="failed",
                completion_reason="journal_rewind_detected",
            )
            return state

        returncode = handle.process.poll() if handle.process is not None else state.returncode
        if returncode is None:
            self._write_state(state)
            return state
        if handle.process is not None:
            state = self._drain_process_output(state, handle.process)
        return self._complete_running_launch(state, returncode=returncode)

    def cancel(
        self,
        launch_id: str,
        *,
        handle: StepRunHandle | None = None,
    ) -> StepRunState:
        """Terminate the recorded process group and persist cancelled state."""
        state = self.load_state(launch_id)
        if state.launch_kind == "service":
            return self.stop_service(launch_id, handle=handle)
        if state.is_terminal:
            return state
        pid = state.pid
        pgid = state.pgid or pid
        if pgid is not None and _pid_is_running(pid):
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                with suppress(OSError):
                    os.kill(pid or pgid, signal.SIGTERM)
            deadline = time.monotonic() + self.cancel_grace_sec
            while time.monotonic() < deadline:
                if handle is not None and handle.process is not None:
                    if handle.process.poll() is not None:
                        break
                elif not _pid_is_running(pid):
                    break
                time.sleep(0.05)
            if handle is not None and handle.process is not None:
                if handle.process.poll() is None:
                    with suppress(OSError):
                        os.killpg(pgid, signal.SIGKILL)
                    with suppress(subprocess.TimeoutExpired):
                        handle.process.wait(timeout=1)
                state = self._drain_process_output(state, handle.process)
            elif _pid_is_running(pid):
                with suppress(OSError):
                    os.killpg(pgid, signal.SIGKILL)

        completed_at = _utc_now()
        state = replace(
            state,
            reservation_status="cancelled",
            execution_status="cancelled",
            completed_at=completed_at,
            updated_at=completed_at,
            returncode=(
                handle.process.returncode
                if handle is not None and handle.process is not None
                else state.returncode
            ),
        )
        self._release_axis1_lock(state)
        state = self._append_event(state, "process_cancelled", {"pid": pid, "pgid": pgid})
        self._write_state(state)
        return state

    def stop_service(
        self,
        launch_id: str,
        *,
        handle: StepRunHandle | None = None,
    ) -> StepRunState:
        """Stop a long-running service and persist explicit stop state."""
        state = self.load_state(launch_id)
        if state.is_terminal:
            return state
        pid = state.pid
        pgid = state.pgid or pid
        state = replace(state, service_stop_state="stopping", updated_at=_utc_now())
        self._write_state(state)
        if pgid is not None and _pid_is_running(pid):
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                with suppress(OSError):
                    os.kill(pid or pgid, signal.SIGTERM)
            deadline = time.monotonic() + self.cancel_grace_sec
            while time.monotonic() < deadline:
                if handle is not None and handle.process is not None:
                    if handle.process.poll() is not None:
                        break
                elif not _pid_is_running(pid):
                    break
                time.sleep(0.05)
            if handle is not None and handle.process is not None:
                if handle.process.poll() is None:
                    with suppress(OSError):
                        os.killpg(pgid, signal.SIGKILL)
                    with suppress(subprocess.TimeoutExpired):
                        handle.process.wait(timeout=1)
                state = self._drain_process_output(state, handle.process)
            elif _pid_is_running(pid):
                with suppress(OSError):
                    os.killpg(pgid, signal.SIGKILL)

        completed_at = _utc_now()
        state = replace(
            state,
            reservation_status="cancelled",
            execution_status="cancelled",
            completed_at=completed_at,
            updated_at=completed_at,
            returncode=(
                handle.process.returncode
                if handle is not None and handle.process is not None
                else state.returncode
            ),
            service_stop_state="stopped",
            service_health={
                **dict(state.service_health),
                "status": "stopped",
                "checked_at": completed_at,
            },
        )
        self._release_service_lock(state)
        state = self._append_event(
            state,
            "service_stopped",
            {"pid": pid, "pgid": pgid, "service_endpoint": state.service_endpoint},
        )
        self._write_state(state)
        return state

    def reattach(self, launch_id: str) -> StepRunHandle:
        """Return a handle backed only by persisted registry state."""
        state = self.load_state(launch_id)
        if self._should_abandon_stuck_reservation(state):
            state = replace(
                state,
                reservation_status="abandoned",
                execution_status="abandoned",
                completed_at=_utc_now(),
                updated_at=_utc_now(),
                blocked_reason={
                    "axis": "axis1",
                    "code": "reservation_abandoned",
                    "message": "reservation was stuck before a child PID was recorded",
                    "launch_id": state.launch_id,
                },
            )
            self._release_axis1_lock(state)
            self._release_service_lock(state)
            state = self._append_event(state, "reservation_abandoned", state.blocked_reason or {})
            self._write_state(state)
        elif state.reservation_status == "running" and not _pid_is_running(state.pid):
            state = replace(
                state,
                reservation_status="failed",
                execution_status="failed",
                completed_at=_utc_now(),
                updated_at=_utc_now(),
                blocked_reason={
                    "axis": "process",
                    "code": "stale_pid",
                    "message": "recorded child PID is no longer running and no handle exists",
                    "pid": state.pid,
                },
            )
            self._release_axis1_lock(state)
            self._release_service_lock(state)
            state = self._append_event(state, "stale_pid_detected", state.blocked_reason or {})
            self._write_state(state)
        return StepRunHandle(self, launch_id)

    def load_state(self, launch_id: str) -> StepRunState:
        """Load a materialized latest-state record."""
        path = self.registry_root / launch_id / "latest_state.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"latest state is not a JSON object: {path}")
        return StepRunState.from_payload(payload)

    def list_states(self) -> tuple[StepRunState, ...]:
        """Return all readable latest-state records under this registry."""
        states: list[StepRunState] = []
        if not self.registry_root.exists():
            return ()
        for path in sorted(self.registry_root.glob("*/latest_state.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, Mapping):
                    states.append(StepRunState.from_payload(payload))
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        return tuple(states)

    def record_selection_event(
        self,
        launch_id: str,
        event: UISelectionEvent | Mapping[str, Any],
    ) -> StepRunState:
        """Append an explicit UI selection event to an existing reservation."""
        state = self.load_state(launch_id)
        payload = _selection_payload(event)
        state = self._append_event(state, str(payload.get("event_kind")), payload)
        self._write_state(state)
        return state

    def _initial_state(
        self,
        preview: LaunchPreview,
        *,
        launch_id: str | None,
        actor: str,
    ) -> StepRunState:
        meta = preview.command_meta or command_meta_for(preview.command_kind)
        if meta.launch_kind == "batch" and preview.output_root is None:
            raise ValueError("batch launches require preview.output_root")
        if meta.launch_kind == "service" and preview.service_endpoint is None:
            raise ValueError("service launches require preview.service_endpoint")
        launch_id = launch_id or f"ui_launch_{uuid.uuid4().hex[:16]}"
        reservation_dir = self.registry_root / launch_id
        now = _utc_now()
        command_preview, redaction_applied, redaction_summary, leak_status = (
            _redacted_display_command(preview)
        )
        replay_command = tuple(preview.replay_command or preview.command_preview)
        intended = (
            str(preview.service_endpoint.get("url") or preview.service_endpoint)
            if meta.launch_kind == "service" and preview.service_endpoint is not None
            else str(Path(preview.output_root or ""))
        )
        return StepRunState(
            launch_id=launch_id,
            artifact_root=str(self.artifact_root),
            reservation_dir=str(reservation_dir),
            intended_output_root=intended,
            produced_output_root=None if meta.launch_kind == "service" else intended,
            command_kind=preview.command_kind,
            command_preview=command_preview,
            replay_command=replay_command,
            command_meta=meta.audit_payload(),
            launch_kind=preview.launch_kind,
            service_endpoint=(
                dict(preview.service_endpoint) if preview.service_endpoint is not None else None
            ),
            service_health=(
                {"status": "not_checked", "endpoint": preview.service_endpoint}
                if meta.launch_kind == "service"
                else {}
            ),
            service_stop_state="not_requested" if meta.launch_kind == "service" else "not_service",
            permission_state="approved",
            dry_run_status=preview.dry_run_status,
            expected_outputs=() if meta.launch_kind == "service" else preview.expected_outputs,
            input_artifact_ids=preview.input_artifact_ids,
            allow_blocked=preview.allow_blocked,
            redaction_applied=preview.redaction_applied or redaction_applied,
            redaction_summary={
                **dict(preview.redaction_summary),
                **redaction_summary,
            },
            leak_scan_status=(
                "failed"
                if preview.leak_scan_status == "failed" or leak_status == "failed"
                else leak_status
            ),
            approval_event={
                "event_kind": "ui_launch_approved",
                "actor": actor,
                "approved_at": now,
                "permission_state": "approved",
            },
            environment_summary=_environment_summary(self._process_env()),
            created_at=now,
            updated_at=now,
        )

    def _runner_entry_block(
        self,
        preview: LaunchPreview,
        state: StepRunState,
        *,
        context: StepContext | None,
        readiness: StepReadiness | None,
    ) -> dict[str, Any] | None:
        if preview.launch_kind == "resolver_only":
            return _blocked(
                "runner_entry",
                "unsupported_launch_kind",
                "step runner does not launch resolver-only commands",
                launch_id=state.launch_id,
                launch_kind=preview.launch_kind,
            )
        if preview.launch_kind != state.launch_kind:
            return _blocked(
                "runner_entry",
                "launch_kind_mismatch",
                "preview launch_kind does not match reservation state",
                launch_id=state.launch_id,
                expected=state.launch_kind,
                actual=preview.launch_kind,
            )
        if preview.dry_run_status == "failed" or any(
            issue.severity == "error" for issue in preview.issues
        ):
            return _blocked(
                "runner_entry",
                "preview_failed",
                "launch preview has blocking dry-run issues",
                launch_id=state.launch_id,
                issues=[issue.__dict__ for issue in preview.issues],
            )
        if state.leak_scan_status == "failed":
            return _blocked(
                "runner_entry",
                "display_preview_leak_scan_failed",
                "display command_preview failed hidden-seed leak scan",
                launch_id=state.launch_id,
            )
        if not state.replay_command:
            return _blocked(
                "runner_entry",
                "replay_command_missing",
                "sealed replay_command is required before subprocess spawn",
                launch_id=state.launch_id,
            )
        if state.command_kind == "discover-promote" and _replay_uses_auto_candidate(
            state.replay_command
        ):
            return _blocked(
                "runner_entry",
                "promotion_auto_forbidden",
                "UI-launched discover-promote must use a resolver-selected candidate id",
                launch_id=state.launch_id,
            )
        meta = command_meta_for(state.command_kind)
        if readiness is not None:
            if readiness.blueprint.command_kind != state.command_kind:
                return _blocked(
                    "phase1_readiness",
                    "step_readiness_command_mismatch",
                    "Phase 1 readiness does not match the requested command kind",
                    launch_id=state.launch_id,
                    expected=state.command_kind,
                    actual=readiness.blueprint.command_kind,
                )
            if not readiness.launch_ready:
                return _blocked(
                    "phase1_readiness",
                    "step_readiness_failed",
                    "Phase 1 step readiness is not launch-ready",
                    launch_id=state.launch_id,
                    findings=[_finding_payload(finding) for finding in readiness.findings],
                )
            readiness_failed_preflights = [
                check for check in readiness.preflight_checks if check.status == "failed"
            ]
            if readiness_failed_preflights:
                return _blocked(
                    "phase1_readiness",
                    "step_readiness_preflight_failed",
                    "Phase 1 readiness carries failed preflight checks",
                    launch_id=state.launch_id,
                    checks=[
                        {
                            "check_id": check.check_id,
                            "status": check.status,
                            "findings": [_finding_payload(finding) for finding in check.findings],
                        }
                        for check in readiness_failed_preflights
                    ],
                )
            if _meta_requires_preflight(meta) and not readiness.preflight_checks:
                return _blocked(
                    "phase1_readiness",
                    "step_readiness_preflights_missing",
                    "NAT/OpenCode-backed readiness must include Phase 1 preflight checks",
                    launch_id=state.launch_id,
                )
            return None
        if context is None and (
            meta.requires_nat_credentials
            or meta.requires_opencode_binary
            or meta.requires_inf_key
            or meta.requires_workflow_config
        ):
            return _blocked(
                "phase1_readiness",
                "step_context_missing",
                "NAT/OpenCode-backed launches require a Phase 1 StepContext",
                launch_id=state.launch_id,
            )
        if context is not None:
            preflight_checks = resolve_preflight_checks(
                _preflight_blueprint_for(state.command_kind),
                context,
            )
            failed = [
                check
                for check in preflight_checks
                if check.status == "failed"
                or any(finding.severity == "error" for finding in check.findings)
            ]
            if failed:
                return _blocked(
                    "phase1_readiness",
                    "preflight_failed",
                    "Phase 1 preflight checks blocked launch",
                    launch_id=state.launch_id,
                    checks=[
                        {
                            "check_id": check.check_id,
                            "status": check.status,
                            "findings": [_finding_payload(finding) for finding in check.findings],
                        }
                        for check in failed
                    ],
                )
        return None

    def _transition(
        self,
        state: StepRunState,
        reservation_status: ReservationStatus,
        *,
        execution_status: ExecutionStatus,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> StepRunState:
        allowed = _ALLOWED_STATUS_TRANSITIONS[state.reservation_status]
        if reservation_status not in allowed:
            raise ValueError(
                f"invalid reservation transition "
                f"{state.reservation_status!r} -> {reservation_status!r}"
            )
        state = replace(
            state,
            reservation_status=reservation_status,
            execution_status=execution_status,
            updated_at=_utc_now(),
        )
        state = self._append_event(state, event_type, dict(payload))
        self._write_state(state)
        return state

    def _append_event(
        self,
        state: StepRunState,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> StepRunState:
        reservation_dir = Path(state.reservation_dir)
        event = {
            "schema_version": 1,
            "event_id": f"{event_type}_{uuid.uuid4().hex[:12]}",
            "event_type": event_type,
            "timestamp": _utc_now(),
            "launch_id": state.launch_id,
            "prev_hash": state.event_hash,
            "payload": dict(payload),
        }
        event_hash = _canonical_sha256(event)
        event["event_hash"] = event_hash
        with _events_path(reservation_dir).open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        state = replace(state, event_hash=event_hash, updated_at=event["timestamp"])
        _write_json_atomic(reservation_dir / "event_head.json", {"event_hash": event_hash})
        return state

    def _write_state(self, state: StepRunState) -> None:
        _write_json_atomic(_state_path(Path(state.reservation_dir)), state.to_payload())

    def _acquire_axis1_lock(self, state: StepRunState) -> dict[str, Any] | None:
        lock_path = _axis1_lock_path(self.artifact_root, Path(state.intended_output_root))
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "launch_id": state.launch_id,
            "intended_output_root": state.intended_output_root,
            "reservation_dir": state.reservation_dir,
            "created_at": _utc_now(),
        }
        while True:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                existing = _load_lock_payload(lock_path)
                existing_launch = _str_or_none(existing.get("launch_id"))
                if existing_launch == state.launch_id:
                    return None
                if existing_launch is None or not _lock_points_to_active_state(
                    self.artifact_root,
                    existing_launch,
                ):
                    with suppress(FileNotFoundError):
                        lock_path.unlink()
                    continue
                return _blocked(
                    "axis1",
                    "ui_intended_output_locked",
                    "another UI launch reservation owns this intended output root",
                    launch_id=state.launch_id,
                    existing_launch_id=existing_launch,
                    intended_output_root=state.intended_output_root,
                    lock_path=str(lock_path),
                )
            else:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, sort_keys=True)
                    f.write("\n")
                    f.flush()
                    os.fsync(f.fileno())
                return None

    def _release_axis1_lock(self, state: StepRunState) -> None:
        lock_path = _axis1_lock_path(self.artifact_root, Path(state.intended_output_root))
        payload = _load_lock_payload(lock_path)
        if payload.get("launch_id") == state.launch_id:
            with suppress(FileNotFoundError):
                lock_path.unlink()

    def _acquire_service_lock(self, state: StepRunState) -> dict[str, Any] | None:
        endpoint = _service_endpoint_key(state)
        lock_path = _service_lock_path(self.artifact_root, endpoint)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "launch_id": state.launch_id,
            "service_endpoint": state.service_endpoint,
            "reservation_dir": state.reservation_dir,
            "created_at": _utc_now(),
        }
        while True:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                existing = _load_lock_payload(lock_path)
                existing_launch = _str_or_none(existing.get("launch_id"))
                if existing_launch == state.launch_id:
                    return None
                if existing_launch is None or not _lock_points_to_active_state(
                    self.artifact_root,
                    existing_launch,
                ):
                    with suppress(FileNotFoundError):
                        lock_path.unlink()
                    continue
                return _blocked(
                    "service",
                    "service_endpoint_locked",
                    "another UI service reservation owns this endpoint",
                    launch_id=state.launch_id,
                    existing_launch_id=existing_launch,
                    service_endpoint=state.service_endpoint,
                    lock_path=str(lock_path),
                )
            else:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, sort_keys=True)
                    f.write("\n")
                    f.flush()
                    os.fsync(f.fileno())
                return None

    def _release_service_lock(self, state: StepRunState) -> None:
        lock_path = _service_lock_path(self.artifact_root, _service_endpoint_key(state))
        payload = _load_lock_payload(lock_path)
        if payload.get("launch_id") == state.launch_id:
            with suppress(FileNotFoundError):
                lock_path.unlink()

    def _fail_before_spawn(
        self,
        state: StepRunState,
        blocked_reason: Mapping[str, Any],
    ) -> StepRunState:
        now = _utc_now()
        status: ReservationStatus = "failed"
        if status not in _ALLOWED_STATUS_TRANSITIONS[state.reservation_status]:
            status = state.reservation_status
        state = replace(
            state,
            reservation_status=status,
            execution_status="failed",
            blocked_reason=dict(blocked_reason),
            completed_at=now,
            updated_at=now,
            validator_status="blocked",
        )
        self._release_axis1_lock(state)
        self._release_service_lock(state)
        state = self._append_event(state, "launch_blocked", dict(blocked_reason))
        self._write_state(state)
        return state

    def _refresh_process_liveness(
        self,
        state: StepRunState,
        *,
        process: subprocess.Popen[bytes] | None,
    ) -> StepRunState:
        if state.reservation_status != "running":
            return state
        if process is not None:
            returncode = process.poll()
            return replace(state, returncode=returncode) if returncode is not None else state
        if not _pid_is_running(state.pid):
            return replace(
                state,
                returncode=state.returncode if state.returncode is not None else 1,
                blocked_reason={
                    "axis": "process",
                    "code": "stale_pid",
                    "message": "recorded child PID is no longer running",
                    "pid": state.pid,
                },
            )
        return state

    def _poll_service(
        self,
        state: StepRunState,
        process: subprocess.Popen[bytes] | None,
    ) -> StepRunState:
        returncode = process.poll() if process is not None else state.returncode
        if returncode is not None:
            if process is not None:
                state = self._drain_process_output(state, process)
            return self._complete_service_launch(
                state,
                returncode=returncode,
                completion_reason="service_process_exited",
            )
        if state.blocked_reason and state.blocked_reason.get("code") == "stale_pid":
            return self._complete_service_launch(
                state,
                returncode=state.returncode if state.returncode is not None else 1,
                completion_reason="service_stale_pid",
            )
        state = self._refresh_service_health(state)
        self._write_state(state)
        return state

    def _wait_for_service_health(
        self,
        state: StepRunState,
        process: subprocess.Popen[bytes],
        *,
        timeout_sec: float,
    ) -> StepRunState:
        deadline = time.monotonic() + max(0.0, timeout_sec)
        while time.monotonic() <= deadline:
            state = self._refresh_process_liveness(state, process=process)
            state = self._drain_process_output(state, process)
            if process.poll() is not None or state.returncode is not None:
                return self._complete_service_launch(
                    state,
                    returncode=process.returncode if process.returncode is not None else 1,
                    completion_reason="service_exited_before_health_check",
                )
            state = self._refresh_service_health(state)
            if state.service_health.get("status") == "healthy":
                state = self._append_event(
                    state,
                    "service_healthy",
                    {
                        "service_endpoint": state.service_endpoint,
                        "service_health": state.service_health,
                    },
                )
                self._write_state(state)
                return state
            self._write_state(state)
            time.sleep(_SERVICE_HEALTH_INTERVAL_SEC)
        self._terminate_process_group(process, state.pid, state.pgid or state.pid)
        return self._complete_service_launch(
            state,
            returncode=process.returncode if process.returncode is not None else 1,
            completion_reason="service_health_check_timeout",
        )

    def _refresh_service_health(self, state: StepRunState) -> StepRunState:
        health = _service_health_check(state.service_endpoint)
        return replace(state, service_health=health, updated_at=_utc_now())

    def _complete_service_launch(
        self,
        state: StepRunState,
        *,
        returncode: int,
        completion_reason: str,
    ) -> StepRunState:
        completed_at = _utc_now()
        state = replace(
            state,
            reservation_status="failed",
            execution_status="failed",
            returncode=returncode,
            completed_at=completed_at,
            updated_at=completed_at,
            validator_status="not_applicable",
            output_checks=(),
            blocked_reason={
                "axis": "service",
                "code": completion_reason,
                "message": "service process is no longer healthy/running",
                "service_endpoint": state.service_endpoint,
                "service_health": state.service_health,
            },
            service_stop_state=(
                "stopped"
                if completion_reason == "service_health_check_timeout"
                else "not_requested"
            ),
        )
        self._release_service_lock(state)
        state = self._append_event(
            state,
            "service_completed",
            {
                "returncode": returncode,
                "execution_status": state.execution_status,
                "completion_reason": completion_reason,
                "service_health": state.service_health,
            },
        )
        self._write_state(state)
        return state

    def _drain_process_output(
        self,
        state: StepRunState,
        process: subprocess.Popen[bytes],
    ) -> StepRunState:
        stdout, stdout_count = _read_available(process.stdout)
        stderr, stderr_count = _read_available(process.stderr)
        if not stdout and not stderr:
            return state
        stdout_text = _decode_output(stdout)
        stderr_text = _decode_output(stderr)
        if _state_requires_promotion_redaction(state):
            stdout_text = _redact_stream_text(stdout_text)
            stderr_text = _redact_stream_text(stderr_text)
        offsets = dict(state.output_offsets)
        offsets["stdout"] = offsets.get("stdout", 0) + stdout_count
        offsets["stderr"] = offsets.get("stderr", 0) + stderr_count
        return replace(
            state,
            stdout_tail=_tail_concat(state.stdout_tail, stdout_text),
            stderr_tail=_tail_concat(state.stderr_tail, stderr_text),
            output_offsets=offsets,
            updated_at=_utc_now(),
        )

    def _refresh_heartbeat(self, state: StepRunState) -> StepRunState:
        if state.launch_kind == "service":
            return state
        root = Path(state.produced_output_root or state.intended_output_root)
        before = state.artifact_snapshot
        after = _snapshot_artifacts(root)
        changes = tuple(_diff_snapshots(before, after))
        state = replace(
            state,
            artifact_snapshot=after,
            artifact_changes=changes,
            updated_at=_utc_now(),
        )
        return _tail_journal(state)

    def _complete_running_launch(
        self,
        state: StepRunState,
        *,
        returncode: int,
        forced_status: ExecutionStatus | None = None,
        completion_reason: str | None = None,
    ) -> StepRunState:
        status: ExecutionStatus
        checks: tuple[dict[str, Any], ...] = ()
        blocker_findings: tuple[dict[str, Any], ...] = ()
        validator_status = "not_run"
        if forced_status is not None:
            status = forced_status
            validator_status = completion_reason or "failed"
        else:
            check_results = validate_command_outputs(
                state.command_kind,
                _validation_context_for_state(state),
            )
            checks = tuple(_output_check_payload(check) for check in check_results)
            failed_checks = [check for check in check_results if check.status == "failed"]
            validator_status = "failed" if failed_checks else "passed"
            status = "passed" if returncode == 0 and not failed_checks else "failed"
            if state.command_kind == "discover-promote" and state.allow_blocked:
                champion = next(
                    (check for check in check_results if check.check_id == "champion_review"),
                    None,
                )
                if champion is not None and champion.metadata.get("package_status") == "blocked":
                    status = "failed"
                    blocker_findings = tuple(
                        dict(row)
                        for row in champion.metadata.get("blocker_findings", ())
                        if isinstance(row, Mapping)
                    )
        reservation_status: ReservationStatus = "passed" if status == "passed" else "failed"
        completed_at = _utc_now()
        state = replace(
            state,
            reservation_status=reservation_status,
            execution_status=status,
            returncode=returncode,
            completed_at=completed_at,
            updated_at=completed_at,
            output_checks=checks,
            validator_status=validator_status,
            blocker_findings=blocker_findings,
        )
        self._release_axis1_lock(state)
        state = self._append_event(
            state,
            "process_completed",
            {
                "returncode": returncode,
                "execution_status": status,
                "validator_status": validator_status,
                "completion_reason": completion_reason,
            },
        )
        self._write_state(state)
        return state

    def _terminate_process_group(
        self,
        process: subprocess.Popen[bytes],
        pid: int | None,
        pgid: int | None,
    ) -> None:
        target = pgid or pid
        if target is None:
            return
        with suppress(OSError):
            os.killpg(target, signal.SIGTERM)
        deadline = time.monotonic() + self.cancel_grace_sec
        while time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.05)
        if process.poll() is None:
            with suppress(OSError):
                os.killpg(target, signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=1)

    def _should_abandon_stuck_reservation(self, state: StepRunState) -> bool:
        if state.reservation_status not in {"reserved", "spawning"}:
            return False
        if state.pid is not None:
            return False
        timestamp = _parse_timestamp(state.updated_at or state.created_at)
        if timestamp is None:
            return True
        return (time.time() - timestamp) >= self.stale_reservation_after_sec

    def _process_env(self) -> dict[str, str]:
        if self.env is None:
            return dict(os.environ)
        env = dict(os.environ)
        env.update(self.env)
        return env


def build_selection_event(
    *,
    event_kind: SelectionEventKind,
    selected_ids: Sequence[str],
    source_artifact_paths: Sequence[str | Path],
    actor: str = "local_user_or_service_identity",
    rationale: str | None = None,
) -> UISelectionEvent:
    """Build a hash-addressed explicit UI selection event."""
    refs = tuple(_source_artifact_ref(path) for path in source_artifact_paths)
    return UISelectionEvent(
        event_kind=event_kind,
        selected_ids=tuple(str(value) for value in selected_ids),
        source_artifact_refs=refs,
        actor=actor,
        created_at=_utc_now(),
        rationale=rationale,
    )


def load_latest_state(path: str | Path) -> StepRunState:
    """Load a latest-state record from a reservation path or JSON file."""
    raw_path = Path(path)
    state_path = (
        raw_path if raw_path.name == "latest_state.json" else raw_path / "latest_state.json"
    )
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"latest state is not a JSON object: {state_path}")
    return StepRunState.from_payload(payload)


def probe_runner_freshness(
    artifact_root: str | Path,
    intended_output_root: str | Path,
    *,
    journal_staleness_sec: float = 30.0,
) -> dict[str, Any] | None:
    """Run the axis-2 CLI/prior-runner freshness probe before Popen."""
    artifact_root = Path(artifact_root)
    output_root = Path(intended_output_root)
    if output_root.exists():
        pid_block = _active_pid_file_block(output_root)
        if pid_block is not None:
            return pid_block
        journal_block = _recent_journal_block(output_root, journal_staleness_sec)
        if journal_block is not None:
            return journal_block
        tree_block = _in_progress_tree_block(output_root)
        if tree_block is not None:
            return tree_block
    rewind_block = _persisted_journal_rewind_block(artifact_root, output_root)
    if rewind_block is not None:
        return rewind_block
    return None


def _validation_context_for_state(state: StepRunState) -> StepContext:
    output_root = Path(state.produced_output_root or state.intended_output_root)
    candidate_node_id = _candidate_node_id_from_state(state)
    return StepContext(
        run_dir=output_root,
        artifact_root=Path(state.artifact_root),
        output_root=output_root,
        candidate_node_id=candidate_node_id,
        env={},
        executable_resolver=lambda _executable: None,
    )


def _candidate_node_id_from_state(state: StepRunState) -> str | None:
    approval_candidate = state.approval_event.get("candidate_node_id")
    if isinstance(approval_candidate, str) and approval_candidate:
        return approval_candidate
    argv = list(state.replay_command)
    if state.command_kind == "discover-promote":
        for idx, value in enumerate(argv):
            if value == "discover-promote" and idx + 2 < len(argv):
                return argv[idx + 2]
    return None


def _preflight_blueprint_for(command_kind: CommandKind) -> StepBlueprint:
    for step_id in (
        "ts1-implement-candidate",
        "ts1-one-click-runner",
        "ts1-suggest-ideas",
        "ts1-plan-candidates",
        "ts1-analyze",
        "promotion-build-package",
        "promotion-human-decision",
    ):
        blueprint = blueprint_by_id(step_id)
        if blueprint.command_kind == command_kind:
            return blueprint
    return StepBlueprint(
        step_id=f"runner-preflight-{command_kind}",
        workflow="smoke",
        title=f"Runner Preflight {command_kind}",
        command_kind=command_kind,
        description="Runner-local preflight check.",
    )


def _meta_requires_preflight(meta: Any) -> bool:
    return bool(
        meta.requires_nat_credentials
        or meta.requires_opencode_binary
        or meta.requires_inf_key
        or meta.requires_workflow_config
    )


def _output_check_payload(check: Any) -> dict[str, Any]:
    return {
        "check_id": check.check_id,
        "command_kind": check.command_kind,
        "label": check.label,
        "status": check.status,
        "findings": [_finding_payload(finding) for finding in check.findings],
        "evidence": [
            {
                "kind": evidence.kind,
                "path": evidence.path,
                "sha256": evidence.sha256,
                "metadata": dict(evidence.metadata),
            }
            for evidence in check.evidence
        ],
        "metadata": dict(check.metadata),
    }


def _finding_payload(finding: CheckFinding) -> dict[str, Any]:
    return {
        "severity": finding.severity,
        "code": finding.code,
        "message": finding.message,
        "path": finding.path,
        "artifact_kind": finding.artifact_kind,
        "expected": finding.expected,
        "actual": finding.actual,
    }


def _tail_journal(state: StepRunState) -> StepRunState:
    root = Path(state.produced_output_root or state.intended_output_root)
    journal = root / "journal.jsonl"
    if not journal.exists() or not journal.is_file():
        return state
    key = str(journal)
    previous = _mapping(state.journal_offsets.get(key))
    previous_offset = _int_or_none(previous.get("offset")) or 0
    try:
        current_size = journal.stat().st_size
    except OSError:
        return state
    if current_size < previous_offset:
        return replace(
            state,
            journal_error={
                "code": "journal_rewind_detected",
                "message": "journal.jsonl shrank below the persisted offset",
                "path": key,
                "previous_offset": previous_offset,
                "current_size": current_size,
            },
            updated_at=_utc_now(),
        )
    new_rows: list[dict[str, Any]] = []
    if current_size > previous_offset:
        try:
            with journal.open("rb") as f:
                f.seek(previous_offset)
                chunk = f.read(current_size - previous_offset)
        except OSError:
            chunk = b""
        for line in chunk.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = {"event_type": "invalid_jsonl", "raw": line}
            redacted, _changed = redact_for_ui(
                row,
                promotion_context=_state_requires_promotion_redaction(state),
            )
            if isinstance(redacted, Mapping):
                new_rows.append(dict(redacted))
    offsets = dict(state.journal_offsets)
    offsets[key] = {"offset": current_size, "mtime_ns": journal.stat().st_mtime_ns}
    return replace(
        state,
        journal_offsets=offsets,
        journal_tail=tuple((*state.journal_tail, *new_rows)[-100:]),
        updated_at=_utc_now(),
    )


def _snapshot_artifacts(root: Path) -> dict[str, dict[str, Any]]:
    if not root.exists() or not root.is_dir():
        return {}
    snapshot: dict[str, dict[str, Any]] = {}
    count = 0
    for path in sorted(root.rglob("*")):
        if count >= _MAX_SNAPSHOT_FILES:
            break
        if not path.is_file() or "ui_launches" in path.parts:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        snapshot[rel] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": _file_sha256(path),
        }
        count += 1
    return snapshot


def _diff_snapshots(
    before: Mapping[str, Mapping[str, Any]],
    after: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    before_keys = set(before)
    after_keys = set(after)
    for path in sorted(after_keys - before_keys):
        changes.append({"change": "added", "path": path, "after": dict(after[path])})
    for path in sorted(before_keys - after_keys):
        changes.append({"change": "removed", "path": path, "before": dict(before[path])})
    for path in sorted(before_keys & after_keys):
        if dict(before[path]) != dict(after[path]):
            changes.append(
                {
                    "change": "modified",
                    "path": path,
                    "before": dict(before[path]),
                    "after": dict(after[path]),
                }
            )
    return changes


def _active_pid_file_block(root: Path) -> dict[str, Any] | None:
    pid_paths = []
    for pattern in ("*.pid", "pid", "runner.pid"):
        pid_paths.extend(sorted(root.rglob(pattern)))
    for path in pid_paths[:20]:
        if not path.is_file():
            continue
        try:
            pid = int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if _pid_is_running(pid):
            return _blocked(
                "axis2",
                "active_pid_file",
                "intended output root contains an active runner PID sentinel",
                path=str(path),
                pid=pid,
                intended_output_root=str(root),
            )
    return None


def _recent_journal_block(root: Path, staleness_sec: float) -> dict[str, Any] | None:
    if staleness_sec <= 0:
        return None
    path = root / "journal.jsonl"
    if not path.exists() or not path.is_file():
        return None
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return None
    if age <= staleness_sec:
        return _blocked(
            "axis2",
            "recent_journal_tail",
            "journal.jsonl was modified inside the freshness window",
            path=str(path),
            age_sec=age,
            staleness_sec=staleness_sec,
        )
    return None


def _in_progress_tree_block(root: Path) -> dict[str, Any] | None:
    path = root / "experiment_tree.json"
    if not path.exists() or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw_nodes = payload.get("nodes") if isinstance(payload, Mapping) else None
    if not isinstance(raw_nodes, list):
        return None
    active = [
        node
        for node in raw_nodes
        if isinstance(node, Mapping)
        and str(node.get("status") or "").lower() in _IN_PROGRESS_NODE_STATUSES
    ]
    if active:
        return _blocked(
            "axis2",
            "in_progress_experiment_tree",
            "experiment_tree.json contains in-progress nodes for this run dir",
            path=str(path),
            node_ids=[str(node.get("node_id") or "unknown") for node in active],
        )
    return None


def _persisted_journal_rewind_block(
    artifact_root: Path,
    output_root: Path,
) -> dict[str, Any] | None:
    registry = artifact_root / "ui_launches"
    if not registry.exists():
        return None
    journal = output_root / "journal.jsonl"
    current_size = journal.stat().st_size if journal.exists() else 0
    for latest in sorted(registry.glob("*/latest_state.json")):
        try:
            state = load_latest_state(latest)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if Path(state.intended_output_root).resolve(strict=False) != output_root.resolve(
            strict=False
        ):
            continue
        if state.journal_error and state.journal_error.get("code") == "journal_rewind_detected":
            return _blocked(
                "axis2",
                "journal_rewind_detected",
                "prior UI launch surfaced a journal shrink/rewind for this run dir",
                source_launch_id=state.launch_id,
                journal_error=state.journal_error,
            )
        for offset in state.journal_offsets.values():
            persisted = _int_or_none(_mapping(offset).get("offset")) or 0
            if persisted > current_size:
                return _blocked(
                    "axis2",
                    "journal_rewind_detected",
                    "journal.jsonl is smaller than a persisted UI tail offset",
                    source_launch_id=state.launch_id,
                    persisted_offset=persisted,
                    current_size=current_size,
                    path=str(journal),
                )
    return None


def _redacted_display_command(
    preview: LaunchPreview,
) -> tuple[tuple[str, ...], bool, dict[str, Any], str]:
    meta = preview.command_meta or command_meta_for(preview.command_kind)
    if not _preview_requires_promotion_redaction(preview, meta):
        return tuple(preview.command_preview), False, {}, preview.leak_scan_status
    redacted, changed = redact_for_ui(list(preview.command_preview), promotion_context=True)
    rendered = tuple(str(value) for value in redacted)
    leaked = find_seed_id_leaks(list(rendered), _hidden_seed_ids_from_summary(preview))
    summary = {
        "runner_redactor": "redact_for_ui",
        "runner_changed_display_preview": changed,
        "runner_hidden_seed_leaks": leaked,
    }
    leak_status = "failed" if leaked else "passed"
    if preview.leak_scan_status == "not_available" and not leaked:
        leak_status = "not_available"
    return rendered, changed, summary, leak_status


def _preview_requires_promotion_redaction(preview: LaunchPreview, meta: Any) -> bool:
    return bool(
        meta.requires_promotion_redaction
        or preview.redaction_summary.get("promotion_context") is True
        or preview.redaction_applied
    )


def _state_requires_promotion_redaction(state: StepRunState) -> bool:
    meta = command_meta_for(state.command_kind)
    return bool(
        meta.requires_promotion_redaction
        or state.redaction_summary.get("promotion_context") is True
        or state.redaction_applied
    )


def _hidden_seed_ids_from_summary(preview: LaunchPreview) -> tuple[int, ...]:
    leaked = preview.redaction_summary.get("leaked_seed_ids")
    if isinstance(leaked, list):
        return tuple(int(value) for value in leaked if _int_or_none(value) is not None)
    return ()


def _redact_stream_text(text: str) -> str:
    redacted, _changed = redact_for_ui(text, promotion_context=True)
    return str(redacted)


def _replay_uses_auto_candidate(argv: Sequence[str]) -> bool:
    for idx, value in enumerate(argv):
        if value == "discover-promote" and idx + 2 < len(argv):
            return argv[idx + 2] == "auto"
    return False


def _selection_payload(event: UISelectionEvent | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(event, UISelectionEvent):
        return event.audit_payload()
    payload = dict(event)
    payload.setdefault("schema_version", 1)
    payload.setdefault("interactive", False)
    payload.setdefault("created_at", _utc_now())
    return payload


def _source_artifact_ref(path: str | Path) -> dict[str, Any]:
    raw = Path(path)
    return {
        "path": str(raw),
        "sha256": _file_sha256(raw),
    }


def _stable_selection_id(
    event_kind: str,
    selected_ids: Sequence[str],
    source_artifact_refs: Sequence[Mapping[str, Any]],
    created_at: str,
    actor: str,
) -> str:
    digest = sha256(
        json.dumps(
            {
                "event_kind": event_kind,
                "selected_ids": list(selected_ids),
                "source_artifact_refs": [dict(ref) for ref in source_artifact_refs],
                "created_at": created_at,
                "actor": actor,
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:12]
    return f"{event_kind}_{digest}"


def _reservation_event_payload(state: StepRunState) -> dict[str, Any]:
    payload = state.to_payload()
    payload.pop("replay_command", None)
    payload["sealed_replay_command_present"] = bool(state.replay_command)
    return payload


def _blocked(axis: str, code: str, message: str, **metadata: Any) -> dict[str, Any]:
    return {"axis": axis, "code": code, "message": message, **metadata}


def _environment_summary(env: Mapping[str, str]) -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "cwd": str(Path.cwd()),
        "path_set": bool(env.get("PATH")),
        "virtual_env": bool(env.get("VIRTUAL_ENV")),
        "inf_key_present": bool(env.get("inf_key")),
        "inventory_lab_agent": env.get("INVENTORY_LAB_AGENT"),
    }


def _read_available(pipe: Any | None) -> tuple[bytes, int]:
    if pipe is None:
        return b"", 0
    chunks: list[bytes] = []
    total = 0
    while True:
        try:
            chunk = os.read(pipe.fileno(), 65536)
        except BlockingIOError:
            break
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks), total


def _decode_output(value: bytes) -> str:
    return value.decode("utf-8", errors="replace")


def _tail_concat(existing: str, new_text: str) -> str:
    if not new_text:
        return existing
    return (existing + new_text)[-_TAIL_LIMIT_CHARS:]


def _set_nonblocking(pipe: Any | None) -> None:
    if pipe is None:
        return
    with suppress(OSError):
        os.set_blocking(pipe.fileno(), False)


def _process_group_id(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def _pid_is_running(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _axis1_lock_path(artifact_root: Path, intended_output_root: Path) -> Path:
    digest = sha256(str(intended_output_root.resolve(strict=False)).encode("utf-8")).hexdigest()
    return artifact_root / "ui_launches" / "index" / "by_intended_output" / f"{digest}.json"


def _service_endpoint_key(state: StepRunState) -> str:
    endpoint = state.service_endpoint or {}
    url = endpoint.get("url")
    if isinstance(url, str) and url.strip():
        return url.strip()
    host = endpoint.get("host")
    port = endpoint.get("port")
    if host and port:
        return f"{host}:{port}"
    return state.intended_output_root or state.launch_id


def _service_lock_path(artifact_root: Path, endpoint: str) -> Path:
    digest = sha256(endpoint.encode("utf-8")).hexdigest()
    return artifact_root / "ui_launches" / "index" / "by_service_endpoint" / f"{digest}.json"


def _service_health_check(endpoint: Mapping[str, Any] | None) -> dict[str, Any]:
    checked_at = _utc_now()
    if not isinstance(endpoint, Mapping):
        return {
            "status": "unhealthy",
            "checked_at": checked_at,
            "message": "service endpoint is missing",
        }
    url = endpoint.get("url")
    if not isinstance(url, str) or not url.strip():
        return {
            "status": "unhealthy",
            "checked_at": checked_at,
            "endpoint": dict(endpoint),
            "message": "service endpoint url is missing",
        }
    try:
        with urllib.request.urlopen(url, timeout=0.4) as response:
            http_status = int(getattr(response, "status", 0) or 0)
    except (OSError, urllib.error.URLError) as exc:
        return {
            "status": "unhealthy",
            "checked_at": checked_at,
            "endpoint": dict(endpoint),
            "message": str(exc),
        }
    return {
        "status": "healthy" if 200 <= http_status < 500 else "unhealthy",
        "checked_at": checked_at,
        "endpoint": dict(endpoint),
        "http_status": http_status,
    }


def _load_lock_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, Mapping) else {}


def _lock_points_to_active_state(artifact_root: Path, launch_id: str) -> bool:
    path = artifact_root / "ui_launches" / launch_id / "latest_state.json"
    try:
        state = load_latest_state(path)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return False
    return state.reservation_status in _ACTIVE_RESERVATION_STATUSES


def _state_path(reservation_dir: Path) -> Path:
    return reservation_dir / "latest_state.json"


def _events_path(reservation_dir: Path) -> Path:
    return reservation_dir / "events.jsonl"


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    _write_text_atomic(path, text)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    return sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str | None:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_timestamp(value: str) -> float | None:
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


__all__ = [
    "StepRunHandle",
    "StepRunState",
    "StepRunner",
    "UISelectionEvent",
    "build_selection_event",
    "load_latest_state",
    "probe_runner_freshness",
]
