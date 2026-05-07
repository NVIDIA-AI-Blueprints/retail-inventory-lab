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
        "mkdir": Path.mkdir,
        "unlink": Path.unlink,
        "rename": Path.rename,
        "replace": Path.replace,
        "rmdir": Path.rmdir,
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
    assert Path.mkdir is originals["mkdir"]
    assert Path.unlink is originals["unlink"]
    assert Path.rename is originals["rename"]
    assert Path.replace is originals["replace"]
    assert Path.rmdir is originals["rmdir"]
    assert os.open is originals["os_open"]


def test_runtime_guard_nested_install_restores_originals(tmp_path: Path) -> None:
    originals = {
        "open": builtins.open,
        "socket": socket.socket,
        "path_open": Path.open,
    }
    outer_dir = tmp_path / "outer"
    inner_dir = tmp_path / "inner"
    outer_dir.mkdir()
    inner_dir.mkdir()
    outer = CandidateRuntimeGuard(outer_dir)
    inner = CandidateRuntimeGuard(inner_dir)

    with outer:
        assert builtins.open is not originals["open"]
        assert socket.socket is not originals["socket"]
        with outer.candidate_call(), pytest.raises(CandidateExecutionError):
            socket.socket()
        with inner:
            assert builtins.open is not originals["open"]
            assert socket.socket is not originals["socket"]
            with inner.candidate_call(), pytest.raises(CandidateExecutionError):
                socket.socket()
        assert builtins.open is not originals["open"]
        assert socket.socket is not originals["socket"]
        with outer.candidate_call(), pytest.raises(CandidateExecutionError):
            socket.socket()

    assert builtins.open is originals["open"]
    assert socket.socket is originals["socket"]
    assert Path.open is originals["path_open"]


def test_candidate_artifact_guard_rejects_evaluator_owned_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "eval"
    artifact_dir = run_dir / "candidate_abc" / "candidate_artifacts"
    artifact_dir.mkdir(parents=True)
    evaluator_owned_file = run_dir / "owned.txt"
    evaluator_owned_file.write_text("owned", encoding="utf-8")
    evaluator_source_file = run_dir / "source.txt"
    evaluator_source_file.write_text("source", encoding="utf-8")
    guard = CandidateRuntimeGuard(artifact_dir)

    with guard, guard.candidate_call():
        (artifact_dir / "allowed.txt").write_text("ok", encoding="utf-8")
        nested = artifact_dir / "nested"
        nested.mkdir()
        movable = artifact_dir / "movable.txt"
        movable.write_text("move", encoding="utf-8")
        moved = movable.rename(artifact_dir / "moved.txt")
        replacement = artifact_dir / "replacement.txt"
        replacement.write_text("replace", encoding="utf-8")
        replacement.replace(moved)
        moved.unlink()
        nested.rmdir()
        for name in (
            "score.json",
            "candidate_record.json",
            "resolved_discovery_config.json",
            "resolved_experiment_config.json",
        ):
            with pytest.raises(CandidateExecutionError) as exc_info:
                (run_dir / name).write_text("spoofed", encoding="utf-8")
            assert exc_info.value.category == "forbidden_side_effect"
        for blocked_call in (
            lambda: (run_dir / "spoof_dir").mkdir(),
            evaluator_owned_file.unlink,
            lambda: (artifact_dir / "allowed.txt").rename(run_dir / "stolen.txt"),
            lambda: evaluator_source_file.replace(artifact_dir / "source.txt"),
            run_dir.rmdir,
        ):
            with pytest.raises(CandidateExecutionError) as exc_info:
                blocked_call()
            assert exc_info.value.category == "forbidden_side_effect"

    assert (artifact_dir / "allowed.txt").read_text(encoding="utf-8") == "ok"
