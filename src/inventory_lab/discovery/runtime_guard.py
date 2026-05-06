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

    _install_lock = threading.RLock()
    _install_count = 0
    _thread_local = threading.local()
    _original_open: Any | None = None
    _original_socket: Any | None = None
    _original_popen: Any | None = None
    _original_path_open: Any | None = None
    _original_write_text: Any | None = None
    _original_write_bytes: Any | None = None
    _original_mkdir: Any | None = None
    _original_unlink: Any | None = None
    _original_rename: Any | None = None
    _original_replace: Any | None = None
    _original_rmdir: Any | None = None
    _original_os_open: Any | None = None

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_root = artifact_dir.resolve()
        self._install_depth = 0

    def __enter__(self) -> CandidateRuntimeGuard:
        with self._install_lock:
            if type(self)._install_count == 0:
                type(self)._install()
            type(self)._install_count += 1
            self._install_depth += 1
        return self

    def __exit__(self, *exc_info: Any) -> None:
        with self._install_lock:
            if self._install_depth <= 0:
                raise RuntimeError("candidate runtime guard exited before it was entered")
            self._install_depth -= 1
            type(self)._install_count -= 1
            if type(self)._install_count == 0:
                type(self)._restore()

    @contextlib.contextmanager
    def candidate_call(self) -> Iterator[None]:
        """Activate side-effect restrictions for the current thread."""
        if self._install_depth == 0:
            with self, self.candidate_call():
                yield
            return

        previous = getattr(type(self)._thread_local, "artifact_root", None)
        type(self)._thread_local.artifact_root = self.artifact_root
        try:
            yield
        finally:
            if previous is None:
                with contextlib.suppress(AttributeError):
                    del type(self)._thread_local.artifact_root
            else:
                type(self)._thread_local.artifact_root = previous

    @classmethod
    def _active_artifact_root(cls) -> Path | None:
        return getattr(cls._thread_local, "artifact_root", None)

    @classmethod
    def _install(cls) -> None:
        cls._original_open = builtins.open
        cls._original_socket = socket.socket
        cls._original_popen = subprocess.Popen
        cls._original_path_open = Path.open
        cls._original_write_text = Path.write_text
        cls._original_write_bytes = Path.write_bytes
        cls._original_mkdir = Path.mkdir
        cls._original_unlink = Path.unlink
        cls._original_rename = Path.rename
        cls._original_replace = Path.replace
        cls._original_rmdir = Path.rmdir
        cls._original_os_open = os.open

        def guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            artifact_root = cls._active_artifact_root()
            if artifact_root is not None:
                _check_write_path(file, mode, artifact_root)
            assert cls._original_open is not None
            return cls._original_open(file, mode, *args, **kwargs)

        def guarded_socket(*args: Any, **kwargs: Any) -> Any:
            if cls._active_artifact_root() is not None:
                raise CandidateExecutionError(
                    "forbidden_side_effect", "candidate attempted socket access"
                )
            assert cls._original_socket is not None
            return cls._original_socket(*args, **kwargs)

        def guarded_popen(*args: Any, **kwargs: Any) -> Any:
            if cls._active_artifact_root() is not None:
                raise CandidateExecutionError(
                    "forbidden_side_effect", "candidate attempted subprocess launch"
                )
            assert cls._original_popen is not None
            return cls._original_popen(*args, **kwargs)

        def guarded_path_open(path_self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            artifact_root = cls._active_artifact_root()
            if artifact_root is not None:
                _check_write_path(path_self, mode, artifact_root)
            assert cls._original_path_open is not None
            return cls._original_path_open(path_self, mode, *args, **kwargs)

        def guarded_write_text(path_self: Path, *args: Any, **kwargs: Any) -> int:
            artifact_root = cls._active_artifact_root()
            if artifact_root is not None:
                _check_artifact_path(path_self, artifact_root)
            assert cls._original_write_text is not None
            return cls._original_write_text(path_self, *args, **kwargs)

        def guarded_write_bytes(path_self: Path, *args: Any, **kwargs: Any) -> int:
            artifact_root = cls._active_artifact_root()
            if artifact_root is not None:
                _check_artifact_path(path_self, artifact_root)
            assert cls._original_write_bytes is not None
            return cls._original_write_bytes(path_self, *args, **kwargs)

        def guarded_mkdir(path_self: Path, *args: Any, **kwargs: Any) -> None:
            artifact_root = cls._active_artifact_root()
            if artifact_root is not None:
                _check_artifact_path(path_self, artifact_root)
            assert cls._original_mkdir is not None
            return cls._original_mkdir(path_self, *args, **kwargs)

        def guarded_unlink(path_self: Path, *args: Any, **kwargs: Any) -> None:
            artifact_root = cls._active_artifact_root()
            if artifact_root is not None:
                _check_artifact_path(path_self, artifact_root)
            assert cls._original_unlink is not None
            return cls._original_unlink(path_self, *args, **kwargs)

        def guarded_rename(path_self: Path, target: Any, *args: Any, **kwargs: Any) -> Path:
            artifact_root = cls._active_artifact_root()
            if artifact_root is not None:
                _check_artifact_path(path_self, artifact_root)
                _check_artifact_path(Path(target), artifact_root)
            assert cls._original_rename is not None
            return cls._original_rename(path_self, target, *args, **kwargs)

        def guarded_replace(path_self: Path, target: Any, *args: Any, **kwargs: Any) -> Path:
            artifact_root = cls._active_artifact_root()
            if artifact_root is not None:
                _check_artifact_path(path_self, artifact_root)
                _check_artifact_path(Path(target), artifact_root)
            assert cls._original_replace is not None
            return cls._original_replace(path_self, target, *args, **kwargs)

        def guarded_rmdir(path_self: Path, *args: Any, **kwargs: Any) -> None:
            artifact_root = cls._active_artifact_root()
            if artifact_root is not None:
                _check_artifact_path(path_self, artifact_root)
            assert cls._original_rmdir is not None
            return cls._original_rmdir(path_self, *args, **kwargs)

        def guarded_os_open(
            path: Any,
            flags: int,
            mode: int = 0o777,
            *args: Any,
            **kwargs: Any,
        ) -> int:
            artifact_root = cls._active_artifact_root()
            write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            if artifact_root is not None and flags & write_flags:
                _check_artifact_path(Path(path), artifact_root)
            assert cls._original_os_open is not None
            return cls._original_os_open(path, flags, mode, *args, **kwargs)

        builtins.open = guarded_open
        socket.socket = guarded_socket
        subprocess.Popen = guarded_popen  # type: ignore[method-assign]
        Path.open = guarded_path_open
        Path.write_text = guarded_write_text
        Path.write_bytes = guarded_write_bytes
        Path.mkdir = guarded_mkdir
        Path.unlink = guarded_unlink
        Path.rename = guarded_rename
        Path.replace = guarded_replace
        Path.rmdir = guarded_rmdir
        os.open = guarded_os_open

    @classmethod
    def _restore(cls) -> None:
        builtins.open = cls._original_open
        socket.socket = cls._original_socket
        subprocess.Popen = cls._original_popen  # type: ignore[method-assign]
        Path.open = cls._original_path_open
        Path.write_text = cls._original_write_text
        Path.write_bytes = cls._original_write_bytes
        Path.mkdir = cls._original_mkdir
        Path.unlink = cls._original_unlink
        Path.rename = cls._original_rename
        Path.replace = cls._original_replace
        Path.rmdir = cls._original_rmdir
        os.open = cls._original_os_open
        cls._original_open = None
        cls._original_socket = None
        cls._original_popen = None
        cls._original_path_open = None
        cls._original_write_text = None
        cls._original_write_bytes = None
        cls._original_mkdir = None
        cls._original_unlink = None
        cls._original_rename = None
        cls._original_replace = None
        cls._original_rmdir = None
        cls._original_os_open = None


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
