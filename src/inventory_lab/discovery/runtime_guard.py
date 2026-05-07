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
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

from inventory_lab.discovery.models import FailureCategory

_MISSING = object()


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
    _original_iterdir: Any | None = None
    _original_glob: Any | None = None
    _original_rglob: Any | None = None
    _original_exists: Any | None = None
    _original_stat: Any | None = None
    _original_lstat: Any | None = None
    _original_write_text: Any | None = None
    _original_write_bytes: Any | None = None
    _original_mkdir: Any | None = None
    _original_unlink: Any | None = None
    _original_rename: Any | None = None
    _original_replace: Any | None = None
    _original_rmdir: Any | None = None
    _original_os_open: Any | None = None

    def __init__(
        self,
        artifact_dir: Path,
        *,
        allowed_read_paths: Iterable[Path] = (),
        allowed_read_roots: Iterable[Path] = (),
    ) -> None:
        self.artifact_root = artifact_dir.resolve()
        self.allowed_read_roots = _resolve_unique_paths((self.artifact_root, *allowed_read_roots))
        self.allowed_read_paths = _resolve_unique_paths(allowed_read_paths)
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

        previous_root = getattr(type(self)._thread_local, "artifact_root", _MISSING)
        previous_read_roots = getattr(type(self)._thread_local, "read_roots", _MISSING)
        previous_read_paths = getattr(type(self)._thread_local, "read_paths", _MISSING)
        type(self)._thread_local.artifact_root = self.artifact_root
        type(self)._thread_local.read_roots = self.allowed_read_roots
        type(self)._thread_local.read_paths = self.allowed_read_paths
        try:
            yield
        finally:
            _restore_thread_local_attr(type(self)._thread_local, "artifact_root", previous_root)
            _restore_thread_local_attr(type(self)._thread_local, "read_roots", previous_read_roots)
            _restore_thread_local_attr(type(self)._thread_local, "read_paths", previous_read_paths)

    @classmethod
    def _active_artifact_root(cls) -> Path | None:
        return getattr(cls._thread_local, "artifact_root", None)

    @classmethod
    def _active_path_limits(cls) -> tuple[Path, tuple[Path, ...], tuple[Path, ...]] | None:
        artifact_root = cls._active_artifact_root()
        if artifact_root is None:
            return None
        read_roots = getattr(cls._thread_local, "read_roots", (artifact_root,))
        read_paths = getattr(cls._thread_local, "read_paths", ())
        return artifact_root, read_roots, read_paths

    @classmethod
    def _install(cls) -> None:
        cls._original_open = builtins.open
        cls._original_socket = socket.socket
        cls._original_popen = subprocess.Popen
        cls._original_path_open = Path.open
        cls._original_iterdir = Path.iterdir
        cls._original_glob = Path.glob
        cls._original_rglob = Path.rglob
        cls._original_exists = Path.exists
        cls._original_stat = Path.stat
        cls._original_lstat = Path.lstat
        cls._original_write_text = Path.write_text
        cls._original_write_bytes = Path.write_bytes
        cls._original_mkdir = Path.mkdir
        cls._original_unlink = Path.unlink
        cls._original_rename = Path.rename
        cls._original_replace = Path.replace
        cls._original_rmdir = Path.rmdir
        cls._original_os_open = os.open

        def guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            path_limits = cls._active_path_limits()
            if path_limits is not None:
                _check_candidate_path(file, mode, *path_limits)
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
            path_limits = cls._active_path_limits()
            if path_limits is not None:
                _check_candidate_path(path_self, mode, *path_limits)
            assert cls._original_path_open is not None
            return cls._original_path_open(path_self, mode, *args, **kwargs)

        def check_read_metadata(path_self: Path) -> None:
            path_limits = cls._active_path_limits()
            if path_limits is not None:
                _, read_roots, read_paths = path_limits
                _check_allowed_read_path(path_self, read_roots, read_paths)

        def guarded_iterdir(path_self: Path, *args: Any, **kwargs: Any) -> Any:
            check_read_metadata(path_self)
            assert cls._original_iterdir is not None
            return cls._original_iterdir(path_self, *args, **kwargs)

        def guarded_glob(path_self: Path, pattern: str, *args: Any, **kwargs: Any) -> Any:
            check_read_metadata(path_self)
            if cls._active_path_limits() is not None:
                _check_path_metadata_pattern(path_self, pattern)
            assert cls._original_glob is not None
            return cls._original_glob(path_self, pattern, *args, **kwargs)

        def guarded_rglob(path_self: Path, pattern: str, *args: Any, **kwargs: Any) -> Any:
            check_read_metadata(path_self)
            if cls._active_path_limits() is not None:
                _check_path_metadata_pattern(path_self, pattern)
            assert cls._original_rglob is not None
            return cls._original_rglob(path_self, pattern, *args, **kwargs)

        def guarded_exists(path_self: Path, *args: Any, **kwargs: Any) -> bool:
            check_read_metadata(path_self)
            assert cls._original_exists is not None
            return cls._original_exists(path_self, *args, **kwargs)

        def guarded_stat(path_self: Path, *args: Any, **kwargs: Any) -> Any:
            check_read_metadata(path_self)
            assert cls._original_stat is not None
            return cls._original_stat(path_self, *args, **kwargs)

        def guarded_lstat(path_self: Path, *args: Any, **kwargs: Any) -> Any:
            check_read_metadata(path_self)
            assert cls._original_lstat is not None
            return cls._original_lstat(path_self, *args, **kwargs)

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
            path_limits = cls._active_path_limits()
            write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            if path_limits is not None:
                artifact_root, read_roots, read_paths = path_limits
                candidate_path = _candidate_path_from_file(path, "filesystem access")
                if flags & write_flags:
                    _check_artifact_path(candidate_path, artifact_root)
                else:
                    _check_allowed_read_path(candidate_path, read_roots, read_paths)
            assert cls._original_os_open is not None
            return cls._original_os_open(path, flags, mode, *args, **kwargs)

        builtins.open = guarded_open
        socket.socket = guarded_socket
        subprocess.Popen = guarded_popen  # type: ignore[method-assign]
        Path.open = guarded_path_open
        Path.iterdir = guarded_iterdir
        Path.glob = guarded_glob
        Path.rglob = guarded_rglob
        Path.exists = guarded_exists
        Path.stat = guarded_stat
        Path.lstat = guarded_lstat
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
        Path.iterdir = cls._original_iterdir
        Path.glob = cls._original_glob
        Path.rglob = cls._original_rglob
        Path.exists = cls._original_exists
        Path.stat = cls._original_stat
        Path.lstat = cls._original_lstat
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
        cls._original_iterdir = None
        cls._original_glob = None
        cls._original_rglob = None
        cls._original_exists = None
        cls._original_stat = None
        cls._original_lstat = None
        cls._original_write_text = None
        cls._original_write_bytes = None
        cls._original_mkdir = None
        cls._original_unlink = None
        cls._original_rename = None
        cls._original_replace = None
        cls._original_rmdir = None
        cls._original_os_open = None


@contextlib.contextmanager
def candidate_runtime_guard(
    artifact_dir: Path,
    *,
    allowed_read_paths: Iterable[Path] = (),
    allowed_read_roots: Iterable[Path] = (),
) -> Iterator[None]:
    """Block process/network calls and out-of-bound filesystem access."""
    guard = CandidateRuntimeGuard(
        artifact_dir,
        allowed_read_paths=allowed_read_paths,
        allowed_read_roots=allowed_read_roots,
    )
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


def _restore_thread_local_attr(
    thread_local: threading.local,
    name: str,
    previous: object,
) -> None:
    if previous is _MISSING:
        with contextlib.suppress(AttributeError):
            delattr(thread_local, name)
    else:
        setattr(thread_local, name, previous)


def _resolve_unique_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved_path = _guard_resolve_path(Path(path))
        if resolved_path not in seen:
            resolved.append(resolved_path)
            seen.add(resolved_path)
    return tuple(resolved)


def _check_candidate_path(
    file: Any,
    mode: str,
    artifact_root: Path,
    read_roots: tuple[Path, ...],
    read_paths: tuple[Path, ...],
) -> None:
    path = _candidate_path_from_file(file, "filesystem access")
    if _mode_allows_write(mode):
        _check_artifact_path(path, artifact_root)
        return
    _check_allowed_read_path(path, read_roots, read_paths)


def _mode_allows_write(mode: str) -> bool:
    return any(flag in mode for flag in ("w", "a", "x", "+"))


def _candidate_path_from_file(file: Any, action: str) -> Path:
    if isinstance(file, int):
        raise CandidateExecutionError(
            "forbidden_side_effect",
            f"candidate attempted {action} through a raw file descriptor",
        )
    try:
        return Path(file)
    except TypeError as exc:
        raise CandidateExecutionError(
            "forbidden_side_effect",
            f"candidate attempted unsupported {action} target: {type(file).__name__}",
        ) from exc


def _check_artifact_path(path: Path, artifact_root: Path) -> None:
    resolved = _guard_resolve_path(path)
    try:
        resolved.relative_to(artifact_root)
    except ValueError as exc:
        raise CandidateExecutionError(
            "forbidden_side_effect",
            f"candidate attempted write outside artifact directory: {resolved}",
        ) from exc


def _check_allowed_read_path(
    path: Path,
    allowed_roots: tuple[Path, ...],
    allowed_paths: tuple[Path, ...],
) -> None:
    resolved = _guard_resolve_path(path)
    if resolved in allowed_paths:
        return
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            return
        except ValueError:
            continue
    raise CandidateExecutionError(
        "hidden_seed_access",
        f"candidate attempted read outside candidate-visible paths: {resolved}",
    )


def _guard_resolve_path(path: Path) -> Path:
    return Path(os.path.realpath(os.fspath(path)))


def _check_path_metadata_pattern(base_path: Path, pattern: str) -> None:
    pattern_path = Path(pattern)
    if pattern_path.is_absolute() or ".." in pattern_path.parts:
        raise CandidateExecutionError(
            "hidden_seed_access",
            f"candidate attempted read outside candidate-visible paths: {base_path / pattern}",
        )


__all__ = [
    "CandidateExecutionError",
    "CandidateRuntimeGuard",
    "candidate_runtime_guard",
    "time_limit",
]
