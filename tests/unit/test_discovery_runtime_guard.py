"""Runtime guard concurrency tests."""

from __future__ import annotations

import builtins
import os
import socket
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from inventory_lab.discovery.runtime_guard import CandidateExecutionError, CandidateRuntimeGuard


def test_concurrent_guard_instances_restore_originals_and_restrict_threads(
    tmp_path: Path,
) -> None:
    originals = {
        "open": builtins.open,
        "socket": socket.socket,
        "popen": subprocess.Popen,
        "path_open": Path.open,
        "write_text": Path.write_text,
        "write_bytes": Path.write_bytes,
        "os_open": os.open,
    }
    barrier = threading.Barrier(2)

    def run_guarded_candidate(name: str) -> None:
        artifact_dir = tmp_path / name / "artifact"
        artifact_dir.mkdir(parents=True)
        guard = CandidateRuntimeGuard(artifact_dir)
        with guard:
            barrier.wait(timeout=5)
            with guard.candidate_call():
                (artifact_dir / "allowed.txt").write_text("ok", encoding="utf-8")
                with pytest.raises(CandidateExecutionError) as write_error:
                    (tmp_path / f"outside_{name}.txt").write_text("blocked", encoding="utf-8")
                assert write_error.value.category == "forbidden_side_effect"
                with pytest.raises(CandidateExecutionError) as socket_error:
                    socket.socket()
                assert socket_error.value.category == "forbidden_side_effect"
            barrier.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_guarded_candidate, name) for name in ("a", "b")]
        for future in futures:
            future.result(timeout=10)

    assert builtins.open is originals["open"]
    assert socket.socket is originals["socket"]
    assert subprocess.Popen is originals["popen"]
    assert Path.open is originals["path_open"]
    assert Path.write_text is originals["write_text"]
    assert Path.write_bytes is originals["write_bytes"]
    assert os.open is originals["os_open"]
