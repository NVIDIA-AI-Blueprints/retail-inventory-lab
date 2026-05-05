"""Runtime guards for candidate reset/act calls.

The guards are deliberately narrow and active only while candidate-owned code
executes. They do not wrap simulator, rollout, cost, demand, or KPI code.
"""

from __future__ import annotations

import builtins
import contextlib
import os
import signal
import socket
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path
from types import FrameType
from typing import Any

from inventory_lab.discovery.models import FailureCategory


class CandidateExecutionError(RuntimeError):
    """Candidate failure with a Phase 1 hard-rejection category."""

    def __init__(self, category: FailureCategory, reason: str) -> None:
        super().__init__(reason)
        self.category = category
        self.reason = reason


@contextlib.contextmanager
def candidate_runtime_guard(artifact_dir: Path) -> Iterator[None]:
    """Block process/network calls and out-of-artifact writes in candidate code."""
    artifact_root = artifact_dir.resolve()
    original_open = builtins.open
    original_socket = socket.socket
    original_popen = subprocess.Popen
    original_path_open = Path.open
    original_write_text = Path.write_text
    original_write_bytes = Path.write_bytes
    original_os_open = os.open

    def guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        _check_write_path(file, mode, artifact_root)
        return original_open(file, mode, *args, **kwargs)

    def guarded_socket(*args: Any, **kwargs: Any) -> Any:
        raise CandidateExecutionError("forbidden_side_effect", "candidate attempted socket access")

    def guarded_popen(*args: Any, **kwargs: Any) -> Any:
        raise CandidateExecutionError(
            "forbidden_side_effect", "candidate attempted subprocess launch"
        )

    def guarded_path_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        _check_write_path(self, mode, artifact_root)
        return original_path_open(self, mode, *args, **kwargs)

    def guarded_write_text(self: Path, *args: Any, **kwargs: Any) -> int:
        _check_artifact_path(self, artifact_root)
        return original_write_text(self, *args, **kwargs)

    def guarded_write_bytes(self: Path, *args: Any, **kwargs: Any) -> int:
        _check_artifact_path(self, artifact_root)
        return original_write_bytes(self, *args, **kwargs)

    def guarded_os_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        if flags & write_flags:
            _check_artifact_path(Path(path), artifact_root)
        return original_os_open(path, flags, mode, *args, **kwargs)

    builtins.open = guarded_open
    socket.socket = guarded_socket
    subprocess.Popen = guarded_popen  # type: ignore[method-assign]
    Path.open = guarded_path_open
    Path.write_text = guarded_write_text
    Path.write_bytes = guarded_write_bytes
    os.open = guarded_os_open
    try:
        yield
    finally:
        builtins.open = original_open
        socket.socket = original_socket
        subprocess.Popen = original_popen  # type: ignore[method-assign]
        Path.open = original_path_open
        Path.write_text = original_write_text
        Path.write_bytes = original_write_bytes
        os.open = original_os_open


@contextlib.contextmanager
def time_limit(timeout_sec: int) -> Iterator[None]:
    """Raise a timeout category if candidate/evaluator work exceeds wall clock."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_timeout(_signum: int, _frame: FrameType | None) -> None:
        raise CandidateExecutionError("timeout", f"candidate exceeded {timeout_sec}s timeout")

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    signal.signal(signal.SIGALRM, _handle_timeout)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])


def _check_write_path(file: Any, mode: str, artifact_root: Path) -> None:
    if any(flag in mode for flag in ("w", "a", "x", "+")):
        _check_artifact_path(Path(file), artifact_root)


def _check_artifact_path(path: Path, artifact_root: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(artifact_root)
    except ValueError as exc:
        raise CandidateExecutionError(
            "forbidden_side_effect",
            f"candidate attempted write outside artifact directory: {resolved}",
        ) from exc


__all__ = ["CandidateExecutionError", "candidate_runtime_guard", "time_limit"]
