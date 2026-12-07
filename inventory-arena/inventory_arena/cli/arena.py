# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run and manage the project-local Arena daemon."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import click

from .. import config
from ..logging import application_log_path
from .context import require_project_root, runtime_context
from .status import _build_status_report

_PID_FILE = config.ARENA_PID
_LOG_FILE = application_log_path()
# Shutdown stops the agents' adapters, then deletes the OpenShell sandboxes, which takes up to 5 seconds of its own.
_STOP_TIMEOUT_SECONDS = 30
# Arena is ready once its OpenShell sandboxes are, and a first sandbox may wait for an image download.
_START_TIMEOUT_SECONDS = 900
_START_PROGRESS_INTERVAL_SECONDS = 5.0
_LOG_RECORD = re.compile(r"^\d{4}-\d{2}-\d{2} \S+ (DEBUG|INFO|WARNING|ERROR|CRITICAL) ")


class _StartupLog:
    """Follow bounded new application logs, tolerating rotation and missing files."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._identity: tuple[int, int] | None = None
        self._offset = 0
        self._pending = b""
        self._tail: deque[str] = deque(maxlen=8)
        self._error_tail: deque[str] = deque(maxlen=8)
        self._in_error = False
        try:
            stat = path.stat()
        except OSError:
            return
        self._identity = (stat.st_dev, stat.st_ino)
        self._offset = stat.st_size

    def read(self, pid: int) -> list[str]:
        """Return this process's new milestones and keep a short diagnostic tail."""
        try:
            with self.path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                if identity != self._identity or stat.st_size < self._offset:
                    self._offset = 0
                    self._pending = b""
                self._identity = identity
                # Startup must not read an unbounded burst of shared application logs.
                offset = max(self._offset, stat.st_size - 65536)
                if offset != self._offset:
                    self._pending = b""
                stream.seek(offset)
                data = self._pending + stream.read(65536)
                self._offset = stream.tell()
        except OSError:
            return []
        *lines, self._pending = data.split(b"\n")
        self._pending = self._pending[-65536:]
        marker = f"inventory_arena.core: Startup [{pid}]: "
        phases = []
        for raw in lines:
            line = raw.decode("utf-8", errors="replace")
            self._tail.append(line[:500])
            record = _LOG_RECORD.match(line)
            if record is not None:
                self._in_error = record[1] in {"ERROR", "CRITICAL"}
                if self._in_error:
                    self._error_tail.clear()
            if self._in_error:
                self._error_tail.append(line[:500])
            if marker in line:
                phases.append(line.partition(marker)[2])
        return phases

    def diagnostics(self) -> str:
        """Describe where to find logs and include only new, bounded log context."""
        if self._error_tail:
            excerpt = "\nRecent application error:\n" + "\n".join(self._error_tail)
        else:
            excerpt = "\nRecent application logs:\n" + "\n".join(self._tail) if self._tail else ""
        return f"\nLog file: {self.path}{excerpt}\nRun `inventory-arena logs --tail 100` for more detail."


@dataclass(frozen=True, slots=True)
class _ArenaProcess:
    """Persisted identity of one Arena daemon."""

    pid: int
    working_directory: str


@click.command("run")
@click.pass_context
def run_command(ctx: click.Context) -> None:
    """Serve the Arena API and MCP tools in the foreground."""
    state = runtime_context(ctx)
    state.run(state.application(ctx).serve())


@click.command("start")
@click.pass_context
def start_command(ctx: click.Context) -> None:
    """Start Arena as a detached process."""
    runtime_context(ctx).prepare_runtime(ctx)
    _start_arena()


@click.command("restart")
@click.pass_context
def restart_command(ctx: click.Context) -> None:
    """Restart Arena as a detached process."""
    runtime_context(ctx).prepare_runtime(ctx)
    active = _active_process()
    if active is not None:
        _stop_arena(active)
    _start_arena()


def _start_arena() -> None:
    """Start and record one detached Arena process."""
    active = _active_process()
    if active is not None:
        raise click.ClickException(f"Arena is already running with PID {active.pid}.")

    config.PROJECT_STATE_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    config.LOG_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    working_directory = Path.cwd().resolve()
    startup_log = _StartupLog(_LOG_FILE)
    started = time.monotonic()
    click.echo(f"Starting Arena for {working_directory}…\nLog file: {_LOG_FILE}", err=True)
    process = subprocess.Popen(
        [sys.executable, "-m", "inventory_arena.cli", "run"],
        cwd=working_directory,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    _write_process(_ArenaProcess(pid=process.pid, working_directory=str(working_directory)))
    deadline = started + _START_TIMEOUT_SECONDS
    phase = "Waiting for application startup"
    next_update = started
    while True:
        now = time.monotonic()
        return_code = process.poll()
        for milestone in startup_log.read(process.pid):
            if milestone != phase:
                phase = milestone
                click.echo(f"  {phase}… ({now - started:.0f}s elapsed)", err=True)
                next_update = now + _START_PROGRESS_INTERVAL_SECONDS
        if return_code is not None:
            _PID_FILE.unlink(missing_ok=True)
            raise click.ClickException(
                f"Arena exited during startup with code {return_code} before readiness "
                f"during '{phase}' after {now - started:.0f}s."
                + startup_log.diagnostics()
            )
        if now >= deadline:
            raise click.ClickException(
                f"Arena with PID {process.pid} did not become ready within {_START_TIMEOUT_SECONDS} seconds; "
                f"last phase: {phase}. The process is still running and recorded.\n"
                f"From {working_directory}, run `inventory-arena status` to check readiness, "
                "`inventory-arena logs -f` to follow the logs, or `inventory-arena stop` to stop it."
                + startup_log.diagnostics()
            )
        if now >= next_update:
            click.echo(f"  {phase}… ({now - started:.0f}s elapsed)", err=True)
            next_update = now + _START_PROGRESS_INTERVAL_SECONDS
        report = _build_status_report()
        if report.healthy and report.ready and process.poll() is None:
            click.echo(
                f"Started Arena with PID {process.pid} in {working_directory}; ready: yes.\n"
                f"Arena ready in {time.monotonic() - started:.1f}s. Dashboard: {report.dashboard_url}",
                err=True,
            )
            return
        time.sleep(0.1)


@click.command("stop")
def stop_command() -> None:
    """Stop the detached Arena process."""
    require_project_root()
    process = _active_process()
    if process is None:
        raise click.ClickException("Arena is not running.")
    _stop_arena(process)


def _stop_arena(process: _ArenaProcess) -> None:
    """Stop one recorded Arena process and remove its state."""
    os.kill(process.pid, signal.SIGTERM)
    if not _wait_for_exit(process.pid):
        os.kill(process.pid, signal.SIGKILL)
    _PID_FILE.unlink(missing_ok=True)
    click.echo(f"Stopped Arena with PID {process.pid}.")


@click.command("logs")
@click.option("--tail", default=100, show_default=True, type=click.IntRange(min=1))
@click.option("-f", "--follow", is_flag=True, help="Continue showing new log entries.")
def logs_command(tail: int, follow: bool) -> None:
    """Show or follow Arena application logs."""
    if not _LOG_FILE.is_file():
        raise click.ClickException(f"Arena log does not exist: {_LOG_FILE}")
    if follow:
        result = subprocess.run(
            ["tail", "-n", str(tail), "-F", str(_LOG_FILE)],
            check=False,
        )
        if result.returncode:
            raise click.ClickException(f"tail failed with exit code {result.returncode}.")
        return
    lines = _LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    click.echo("\n".join(lines[-tail:]))


def _active_process() -> _ArenaProcess | None:
    """Return the live Arena process, removing stale state."""
    process = _read_process()
    if process is None:
        return None
    try:
        os.kill(process.pid, 0)
    except (ProcessLookupError, ValueError):
        _PID_FILE.unlink(missing_ok=True)
        return None
    except PermissionError:
        pass
    return process


def _wait_for_exit(pid: int) -> bool:
    """Wait briefly for a daemon to exit after graceful termination."""
    deadline = time.monotonic() + _STOP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def _read_process() -> _ArenaProcess | None:
    """Read persisted Arena process metadata."""
    if not _PID_FILE.is_file():
        return None
    try:
        data: object = json.loads(_PID_FILE.read_text(encoding="utf-8"))  # pyright: ignore[reportAny]
        if not isinstance(data, dict):
            raise TypeError("Arena PID metadata must be a JSON object")
        values = cast(dict[str, object], data)
        pid = values["pid"]
        working_directory = values["working_directory"]
        if not isinstance(pid, int) or not isinstance(working_directory, str):
            raise TypeError("Arena PID metadata has invalid field types")
        return _ArenaProcess(pid=pid, working_directory=working_directory)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise click.ClickException(f"Invalid Arena PID file: {_PID_FILE}") from exc


def _write_process(process: _ArenaProcess) -> None:
    """Persist Arena process metadata for later CLI commands."""
    _PID_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _PID_FILE.write_text(json.dumps(asdict(process)), encoding="utf-8")
    _PID_FILE.chmod(0o600)
