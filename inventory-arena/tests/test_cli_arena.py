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
    monkeypatch.setattr(arena, "_build_status_report", lambda: SimpleNamespace(healthy=True, ready=True))

    result = CliRunner().invoke(main, ["start"])

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert "ready: yes" in result.stderr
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
def test_start_reports_initialization_exit_after_launch(monkeypatch, arena_paths, command) -> None:
    """An exit after the old launch grace period is a startup failure."""
    pid_file, _ = arena_paths
    polls = iter([None, 1])
    monkeypatch.setattr(
        arena.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=4321, poll=lambda: next(polls))
    )
    monkeypatch.setattr(arena, "_build_status_report", lambda: SimpleNamespace(healthy=True, ready=False))
    monkeypatch.setattr(arena.time, "sleep", lambda seconds: None)

    result = CliRunner().invoke(main, [command])

    assert result.exit_code == 1
    assert "exited during startup with code 1" in result.output
    assert "inventory-arena logs" in result.output
    assert "Started Arena" not in result.output
    assert not pid_file.exists()


def test_start_waits_for_readiness(monkeypatch, arena_paths) -> None:
    """A live process is only reported as started after readiness succeeds."""
    reports = iter([SimpleNamespace(healthy=True, ready=False), SimpleNamespace(healthy=True, ready=True)])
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
    assert "Started Arena" not in result.output
    assert json.loads(pid_file.read_text())["pid"] == 4321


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
