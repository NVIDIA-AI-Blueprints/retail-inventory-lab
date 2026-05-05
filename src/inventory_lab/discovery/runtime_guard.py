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


class CandidateRuntimeGuard:
    """Install runtime guard hooks once and activate them around candidate code."""

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_root = artifact_dir.resolve()
        self._local = threading.local()
        self._install_depth = 0
        self._original_open: Any | None = None
        self._original_socket: Any | None = None
        self._original_popen: Any | None = None
        self._original_path_open: Any | None = None
        self._original_write_text: Any | None = None
        self._original_write_bytes: Any | None = None
        self._original_os_open: Any | None = None

    def __enter__(self) -> CandidateRuntimeGuard:
        if self._install_depth == 0:
            self._install()
        self._install_depth += 1
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._install_depth -= 1
        if self._install_depth == 0:
            self._restore()

    @contextlib.contextmanager
    def candidate_call(self) -> Iterator[None]:
        """Activate side-effect restrictions for the current thread."""
        if self._install_depth == 0:
            with self, self.candidate_call():
                yield
            return

        previous = getattr(self._local, "artifact_root", None)
        self._local.artifact_root = self.artifact_root
        try:
            yield
        finally:
            if previous is None:
                with contextlib.suppress(AttributeError):
                    del self._local.artifact_root
            else:
                self._local.artifact_root = previous

    def _active_artifact_root(self) -> Path | None:
        return getattr(self._local, "artifact_root", None)

    def _install(self) -> None:
        self._original_open = builtins.open
        self._original_socket = socket.socket
        self._original_popen = subprocess.Popen
        self._original_path_open = Path.open
        self._original_write_text = Path.write_text
        self._original_write_bytes = Path.write_bytes
        self._original_os_open = os.open

        def guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            artifact_root = self._active_artifact_root()
            if artifact_root is not None:
                _check_write_path(file, mode, artifact_root)
            return self._original_open(file, mode, *args, **kwargs)

        def guarded_socket(*args: Any, **kwargs: Any) -> Any:
            if self._active_artifact_root() is not None:
                raise CandidateExecutionError(
                    "forbidden_side_effect", "candidate attempted socket access"
                )
            return self._original_socket(*args, **kwargs)

        def guarded_popen(*args: Any, **kwargs: Any) -> Any:
            if self._active_artifact_root() is not None:
                raise CandidateExecutionError(
                    "forbidden_side_effect", "candidate attempted subprocess launch"
                )
            return self._original_popen(*args, **kwargs)

        def guarded_path_open(path_self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            artifact_root = self._active_artifact_root()
            if artifact_root is not None:
                _check_write_path(path_self, mode, artifact_root)
            return self._original_path_open(path_self, mode, *args, **kwargs)

        def guarded_write_text(path_self: Path, *args: Any, **kwargs: Any) -> int:
            artifact_root = self._active_artifact_root()
            if artifact_root is not None:
                _check_artifact_path(path_self, artifact_root)
            return self._original_write_text(path_self, *args, **kwargs)

        def guarded_write_bytes(path_self: Path, *args: Any, **kwargs: Any) -> int:
            artifact_root = self._active_artifact_root()
            if artifact_root is not None:
                _check_artifact_path(path_self, artifact_root)
            return self._original_write_bytes(path_self, *args, **kwargs)

        def guarded_os_open(
            path: Any,
            flags: int,
            mode: int = 0o777,
            *args: Any,
            **kwargs: Any,
        ) -> int:
            artifact_root = self._active_artifact_root()
            write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            if artifact_root is not None and flags & write_flags:
                _check_artifact_path(Path(path), artifact_root)
            return self._original_os_open(path, flags, mode, *args, **kwargs)

        builtins.open = guarded_open
        socket.socket = guarded_socket
        subprocess.Popen = guarded_popen  # type: ignore[method-assign]
        Path.open = guarded_path_open
        Path.write_text = guarded_write_text
        Path.write_bytes = guarded_write_bytes
        os.open = guarded_os_open

    def _restore(self) -> None:
        builtins.open = self._original_open
        socket.socket = self._original_socket
        subprocess.Popen = self._original_popen  # type: ignore[method-assign]
        Path.open = self._original_path_open
        Path.write_text = self._original_write_text
        Path.write_bytes = self._original_write_bytes
        os.open = self._original_os_open


@contextlib.contextmanager
def candidate_runtime_guard(artifact_dir: Path) -> Iterator[None]:
    """Block process/network calls and out-of-artifact writes in candidate code."""
    guard = CandidateRuntimeGuard(artifact_dir)
    with guard.candidate_call():
        yield


@contextlib.contextmanager
def time_limit(timeout_sec: int) -> Iterator[None]:
    """Raise a timeout category if candidate/evaluator work exceeds wall clock."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_timeout(_signum: int, _frame: FrameType | None) -> None:
        raise CandidateExecutionError("timeout", f"candidate exceeded {timeout_sec}s timeout")

    previous_handler = signal.signal(signal.SIGALRM, _handle_timeout)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, timeout_sec)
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


__all__ = [
    "CandidateExecutionError",
    "CandidateRuntimeGuard",
    "candidate_runtime_guard",
    "time_limit",
]
