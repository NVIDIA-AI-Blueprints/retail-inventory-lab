# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the project-local Arena daemon commands."""

from __future__ import annotations

import json
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from inventory_arena.cli import arena, context, main


@pytest.fixture
def arena_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    """Route Arena process state and logs into a temporary directory."""
    state_root = tmp_path / "state"
    log_root = tmp_path / "logs"
    (tmp_path / ".arena").mkdir()
    monkeypatch.setattr(arena.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(arena.config, "PROJECT_STATE_ROOT", state_root)
    monkeypatch.setattr(arena.config, "LOG_DIR", log_root)
    monkeypatch.setattr(arena, "_PID_FILE", state_root / "arena.pid")
    monkeypatch.setattr(arena, "_LOG_FILE", log_root / "arena.log")
    monkeypatch.setattr(
        context.CliContext,
        "prepare_runtime",
        lambda _self, _ctx, **_kwargs: None,
    )
    return state_root / "arena.pid", log_root / "arena.log"


def test_start_detaches_arena_and_records_launch_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arena_paths: tuple[Path, Path],
) -> None:
    """Arena start launches the foreground command and persists its identity."""
    pid_file, log_file = arena_paths
    launch: dict[str, object] = {}

    class FakeProcess:
        pid = 4321

        def __init__(self, command: list[str], **kwargs: object) -> None:
            launch["command"] = command
            launch.update(kwargs)

        def poll(self) -> None:
            return None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(arena.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(
        arena, "_build_status_report",
        lambda: SimpleNamespace(healthy=True, ready=True, dashboard_url="http://127.0.0.1:57341/"),
    )

    result = CliRunner().invoke(main, ["start"])

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert "ready: yes" in result.stderr
    assert f"Starting Arena for {tmp_path}" in result.stderr
    assert f"Log file: {log_file}" in result.stderr
    assert "Arena ready in" in result.stderr
    assert "Dashboard: http://127.0.0.1:57341/" in result.stderr
    assert launch["command"][-3:] == ["-m", "inventory_arena.cli", "run"]
    assert launch["cwd"] == tmp_path
    assert launch["start_new_session"] is True
    assert json.loads(pid_file.read_text(encoding="utf-8")) == {
        "pid": 4321,
        "working_directory": str(tmp_path),
    }
    assert launch["stdout"] is subprocess.DEVNULL
    assert launch["stderr"] is subprocess.DEVNULL
    assert not log_file.exists()


def test_run_serves_the_application(monkeypatch: pytest.MonkeyPatch) -> None:
    """Arena run serves the implicit application."""
    applications = 0

    async def serve() -> None:
        return None

    def application(_self: object, _ctx: object) -> SimpleNamespace:
        nonlocal applications
        applications += 1
        return SimpleNamespace(serve=serve)

    monkeypatch.setattr(
        context.CliContext,
        "application",
        application,
    )

    result = CliRunner().invoke(main, ["run"])

    assert result.exit_code == 0, result.output
    assert applications == 1


@pytest.mark.parametrize("command", ["start", "restart"])
@pytest.mark.parametrize("return_code", [0, 1])
def test_start_reports_initialization_exit_after_launch(monkeypatch, arena_paths, command, return_code) -> None:
    """An exit after the old launch grace period is a startup failure."""
    pid_file, _ = arena_paths
    polls = iter([None, return_code])
    monkeypatch.setattr(
        arena.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=4321, poll=lambda: next(polls))
    )
    monkeypatch.setattr(arena, "_build_status_report", lambda: SimpleNamespace(healthy=True, ready=False))
    monkeypatch.setattr(arena.time, "sleep", lambda seconds: None)

    result = CliRunner().invoke(main, [command])

    assert result.exit_code == 1
    assert f"exited during startup with code {return_code} before readiness" in result.output
    assert "inventory-arena logs" in result.output
    assert "Started Arena" not in result.output
    assert not pid_file.exists()


def test_start_waits_for_readiness(monkeypatch, arena_paths) -> None:
    """A live process is only reported as started after readiness succeeds."""
    reports = iter([
        SimpleNamespace(healthy=True, ready=False),
        SimpleNamespace(healthy=True, ready=True, dashboard_url="http://127.0.0.1:57341/"),
    ])
    monkeypatch.setattr(arena.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=4321, poll=lambda: None))
    monkeypatch.setattr(arena, "_build_status_report", lambda: next(reports))
    monkeypatch.setattr(arena.time, "sleep", lambda seconds: None)

    result = CliRunner().invoke(main, ["start"])

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert "ready: yes" in result.stderr


@pytest.mark.parametrize("command", ["start", "restart"])
def test_start_readiness_timeout_keeps_process_record(monkeypatch, arena_paths, command) -> None:
    """A slow daemon remains manageable when startup readiness times out."""
    pid_file, _ = arena_paths
    ticks = iter([0, 0, arena._START_TIMEOUT_SECONDS + 1])
    monkeypatch.setattr(arena.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(arena.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(arena.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=4321, poll=lambda: None))
    monkeypatch.setattr(arena, "_build_status_report", lambda: SimpleNamespace(healthy=False, ready=False))

    result = CliRunner().invoke(main, [command])

    assert result.exit_code == 1
    assert "did not become ready" in result.output
    assert "inventory-arena status" in result.output
    assert "inventory-arena logs -f" in result.output
    assert "inventory-arena stop" in result.output
    assert "still running and recorded" in result.output
    assert "last phase: Waiting for application startup" in result.output
    assert "Started Arena" not in result.output
    assert json.loads(pid_file.read_text())["pid"] == 4321


def test_start_streams_own_milestones_and_periodic_elapsed_time(monkeypatch, arena_paths) -> None:
    """Phase changes appear immediately; a quiet phase gets updates every five seconds."""
    _, log_file = arena_paths
    log_file.parent.mkdir(parents=True)
    log_file.write_text("inventory_arena.core: Startup [4321]: Stale startup\n")
    clock = 0.0
    checks = 0

    def status():
        nonlocal clock, checks
        checks += 1
        clock += 2.0
        if checks == 1:
            with log_file.open("a") as stream:
                stream.write("inventory_arena.core: Startup [9999]: Other project\n")
                stream.write("inventory_arena.core: Startup [4321]: Preparing agent sandboxes\n")
        return SimpleNamespace(healthy=True, ready=checks == 5, dashboard_url="http://127.0.0.1:57342/")

    monkeypatch.setattr(arena.time, "monotonic", lambda: clock)
    monkeypatch.setattr(arena.time, "sleep", lambda _: None)
    monkeypatch.setattr(arena.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=4321, poll=lambda: None))
    monkeypatch.setattr(arena, "_build_status_report", status)

    result = CliRunner().invoke(main, ["start"])

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert "Preparing agent sandboxes… (2s elapsed)" in result.stderr
    assert "Preparing agent sandboxes… (8s elapsed)" in result.stderr
    assert result.stderr.count("Preparing agent sandboxes") == 2
    assert "Stale startup" not in result.stderr
    assert "Other project" not in result.stderr
    assert "Arena ready in 10.0s" in result.stderr
    assert "http://127.0.0.1:57342/" in result.stderr


def test_start_failure_includes_phase_and_only_new_bounded_logs(monkeypatch, arena_paths) -> None:
    """Failure diagnostics retain the latest startup evidence, excluding pre-launch logs."""
    pid_file, log_file = arena_paths
    log_file.parent.mkdir(parents=True)
    log_file.write_text("old unrelated failure\n")

    def launch(*args, **kwargs):
        with log_file.open("a") as stream:
            stream.write("inventory_arena.core: Startup [4321]: Starting API\n")
            stream.write("\n".join(f"context {i}" for i in range(20)) + "\n")
            stream.write("RuntimeError: port already in use\n")
        return SimpleNamespace(pid=4321, poll=lambda: 0)

    monkeypatch.setattr(arena.subprocess, "Popen", launch)

    result = CliRunner().invoke(main, ["start"])

    assert result.exit_code == 1
    assert "code 0 before readiness during 'Starting API'" in result.stderr
    assert "RuntimeError: port already in use" in result.stderr
    assert "old unrelated failure" not in result.stderr
    assert "context 0\n" not in result.stderr
    assert not pid_file.exists()


def test_start_reports_exit_at_timeout_as_failure_not_live_process(monkeypatch, arena_paths) -> None:
    """A process that exits at the deadline must not be described as still running."""
    pid_file, _ = arena_paths
    ticks = iter([0, arena._START_TIMEOUT_SECONDS])
    monkeypatch.setattr(arena.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(arena.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=4321, poll=lambda: 0))

    result = CliRunner().invoke(main, ["start"])

    assert result.exit_code == 1
    assert "code 0 before readiness" in result.stderr
    assert "still running" not in result.stderr
    assert not pid_file.exists()


def test_startup_log_handles_partial_lines_rotation_and_missing_files(tmp_path) -> None:
    """Progress survives file creation and rotation without trusting another process's milestones."""
    path = tmp_path / "arena.log"
    log = arena._StartupLog(path)
    assert log.read(42) == []
    path.write_bytes(b"inventory_arena.core: Startup [42]: Preparing")
    assert log.read(42) == []
    with path.open("ab") as stream:
        stream.write(b" sandboxes\n")
    assert log.read(42) == ["Preparing sandboxes"]
    path.rename(tmp_path / "arena.log.1")
    path.write_text("inventory_arena.core: Startup [42]: Starting API\n")
    assert log.read(42) == ["Starting API"]
    path.write_text("truncated\n")
    assert log.read(42) == []
    path.unlink()
    assert log.read(42) == []
    assert "truncated" in log.diagnostics()


def test_startup_diagnostics_preserve_error_despite_shutdown_logs(tmp_path) -> None:
    """Cleanup chatter must not displace the exception that explains startup failure."""
    path = tmp_path / "arena.log"
    log = arena._StartupLog(path)
    path.write_text(
        "2026-12-06 12:00:00,000 ERROR inventory_arena.cli.context: CLI command failed.\n"
        "Traceback (most recent call last):\n"
        "RuntimeError: port already in use\n"
        + "2026-12-06 12:00:01,000 INFO inventory_arena.core: Stopping services.\n" * 20
    )
    log.read(42)

    assert "Recent application error:" in log.diagnostics()
    assert "RuntimeError: port already in use" in log.diagnostics()
    assert "Stopping services" not in log.diagnostics()


def test_stop_terminates_the_recorded_process(
    monkeypatch: pytest.MonkeyPatch,
    arena_paths: tuple[Path, Path],
) -> None:
    """Arena stop sends SIGTERM and removes the PID file after exit."""
    pid_file, _ = arena_paths
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text(
        json.dumps({"pid": 4321, "working_directory": "/tmp/inventory-project"}),
        encoding="utf-8",
    )
    signals: list[tuple[int, signal.Signals]] = []
    monkeypatch.setattr(arena, "_active_process", lambda: arena._ArenaProcess(4321, "/tmp"))
    monkeypatch.setattr(arena, "_wait_for_exit", lambda _pid: True)
    monkeypatch.setattr(arena.os, "kill", lambda pid, sent_signal: signals.append((pid, sent_signal)))

    result = CliRunner().invoke(main, ["stop"])

    assert result.exit_code == 0, result.output
    assert signals == [(4321, signal.SIGTERM)]
    assert not pid_file.exists()


def test_restart_stops_running_arena_before_starting_replacement(
    monkeypatch: pytest.MonkeyPatch,
    arena_paths: tuple[Path, Path],
) -> None:
    """Arena restart replaces the active daemon through existing lifecycle operations."""
    process = arena._ArenaProcess(4321, "/tmp/inventory-project")
    operations: list[tuple[str, object | None]] = []
    monkeypatch.setattr(arena, "_active_process", lambda: process)
    monkeypatch.setattr(arena, "_stop_arena", lambda active: operations.append(("stop", active)))
    monkeypatch.setattr(arena, "_start_arena", lambda: operations.append(("start", None)))

    result = CliRunner().invoke(main, ["restart"])

    assert result.exit_code == 0, result.output
    assert operations == [("stop", process), ("start", None)]


def test_restart_starts_arena_when_stopped(
    monkeypatch: pytest.MonkeyPatch,
    arena_paths: tuple[Path, Path],
) -> None:
    """Arena restart also starts a project without an active daemon."""
    operations: list[str] = []
    monkeypatch.setattr(arena, "_active_process", lambda: None)
    monkeypatch.setattr(arena, "_start_arena", lambda: operations.append("start"))

    result = CliRunner().invoke(main, ["restart"])

    assert result.exit_code == 0, result.output
    assert operations == ["start"]


def test_logs_prints_only_the_requested_tail(arena_paths: tuple[Path, Path]) -> None:
    """Arena logs reads recent output from the daemon log file."""
    _, log_file = arena_paths
    log_file.parent.mkdir(parents=True)
    log_file.write_text("one\ntwo\nthree\n", encoding="utf-8")

    result = CliRunner().invoke(main, ["logs", "--tail", "2"])

    assert result.exit_code == 0, result.output
    assert result.output == "two\nthree\n"


def test_logs_follow_uses_rotation_aware_tail(
    monkeypatch: pytest.MonkeyPatch,
    arena_paths: tuple[Path, Path],
) -> None:
    """Arena logs can follow the rotating application log."""
    _, log_file = arena_paths
    log_file.parent.mkdir(parents=True)
    log_file.touch()
    commands: list[list[str]] = []

    def fake_run(command: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is False
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(arena.subprocess, "run", fake_run)

    result = CliRunner().invoke(main, ["logs", "-f", "--tail", "25"])

    assert result.exit_code == 0, result.output
    assert commands == [["tail", "-n", "25", "-F", str(log_file)]]


def test_stale_pid_file_is_removed(
    monkeypatch: pytest.MonkeyPatch,
    arena_paths: tuple[Path, Path],
) -> None:
    """A PID that no longer exists is treated as stopped."""
    pid_file, _ = arena_paths
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text(
        json.dumps({"pid": 4321, "working_directory": "/tmp/inventory-project"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        arena.os,
        "kill",
        lambda _pid, _signal: (_ for _ in ()).throw(ProcessLookupError),
    )

    assert arena._active_process() is None
    assert not pid_file.exists()
