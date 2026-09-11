"""Run and manage the project-local Arena daemon."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import click

from .. import config
from ..logging import application_log_path
from .context import runtime_context

_PID_FILE = config.ARENA_PID
_LOG_FILE = application_log_path()
_STOP_TIMEOUT_SECONDS = 10


@dataclass(frozen=True, slots=True)
class _ArenaProcess:
    """Persisted identity of one Arena daemon."""

    pid: int
    working_directory: str


@click.group("arena")
def arena_group() -> None:
    """Run and manage Arena services without the manager agent."""


@arena_group.command("run")
@click.pass_context
def arena_run_command(ctx: click.Context) -> None:
    """Serve the Arena API and MCP tools in the foreground."""
    state = runtime_context(ctx)
    state.run(state.application(ctx).serve())


@arena_group.command("start")
@click.pass_context
def arena_start_command(ctx: click.Context) -> None:
    """Start Arena as a detached process."""
    runtime_context(ctx).prepare_runtime(ctx)
    _start_arena()


@arena_group.command("restart")
@click.pass_context
def arena_restart_command(ctx: click.Context) -> None:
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
    process = subprocess.Popen(
        [sys.executable, "-m", "inventory_agent.cli", "arena", "run"],
        cwd=working_directory,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        return_code = process.wait(timeout=0.25)
    except subprocess.TimeoutExpired:
        return_code = None
    if return_code is not None:
        raise click.ClickException(f"Arena exited during startup with code {return_code}; see {_LOG_FILE}.")

    _write_process(_ArenaProcess(pid=process.pid, working_directory=str(working_directory)))
    click.echo(f"Started Arena with PID {process.pid} in {working_directory}.")


@arena_group.command("stop")
def arena_stop_command() -> None:
    """Stop the detached Arena process."""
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


@arena_group.command("status")
def arena_status_command() -> None:
    """Show the Arena PID and working directory."""
    process = _active_process()
    if process is None:
        click.echo("Arena is not running.")
        raise click.exceptions.Exit(1)
    click.echo(f"Arena is running with PID {process.pid}.")
    click.echo(f"Working directory: {process.working_directory}")


@arena_group.command("logs")
@click.option("--tail", default=100, show_default=True, type=click.IntRange(min=1))
@click.option("-f", "--follow", is_flag=True, help="Continue showing new log entries.")
def arena_logs_command(tail: int, follow: bool) -> None:
    """Show recent Inventory Agent application logs."""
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
    _PID_FILE.write_text(json.dumps(asdict(process)), encoding="utf-8")
    _PID_FILE.chmod(0o600)


__all__ = ["arena_group"]
