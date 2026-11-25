# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test process request preparation without tool-specific input assumptions."""

from pathlib import Path

import pytest

from inventory_arena.config import EvaluationConfig
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest


@pytest.mark.parametrize("absolute", [False, True])
def test_prepare_request_needs_only_execution_paths(tmp_path: Path, absolute: bool) -> None:
    """Missing policy folders and evaluation inputs belong to the configured script."""
    backend = EvaluationProcessBackend()
    backend.set_workspace_root(tmp_path)
    run = tmp_path / "runs/candidate" if absolute else Path("runs/candidate")
    src = tmp_path / "src/candidate" if absolute else Path("src/candidate")

    request = backend.prepare_request(run, src)

    assert request.run_dir_path == Path("runs/candidate")
    assert request.src_dir_path == Path("src/candidate")
    assert request.runner == ["bash", "evaluation/run.sh"]
    assert request.log_path.parent == request.run_dir_path
    assert list(tmp_path.iterdir()) == []


def test_prepare_request_snapshots_runner_config(tmp_path: Path) -> None:
    """Caller mutations cannot change the command captured by the backend."""
    config = EvaluationConfig(runner=["bash", "custom.sh"])
    backend = EvaluationProcessBackend(config=config)
    backend.set_workspace_root(tmp_path)
    config.runner[:] = ["changed.sh"]
    first = backend.prepare_request(Path("runs/model"), Path("src/model"))
    first.runner[:] = ["other.sh"]
    second = backend.prepare_request(Path("runs/model"), Path("src/model"))

    assert second.runner == ["bash", "custom.sh"]
    assert first.request_id != second.request_id
    assert first.log_path != second.log_path


def test_prepare_request_leaves_alias_policy_to_script(tmp_path: Path) -> None:
    """Keep logical directory names so a runner can reject or interpret links itself."""
    (tmp_path / "actual-run").mkdir()
    (tmp_path / "run-alias").symlink_to("actual-run", target_is_directory=True)
    backend = EvaluationProcessBackend()
    backend.set_workspace_root(tmp_path)

    request = backend.prepare_request(Path("run-alias"), Path("src/model"))

    assert request.run_dir_path == Path("run-alias")


def test_prepare_prompt_saves_a_request_for_the_job_directories(tmp_path: Path) -> None:
    """The saved prompt is a new request for the dispatched directories; the task is unused."""
    backend = EvaluationProcessBackend()
    backend.set_workspace_root(tmp_path)
    metadata: dict[str, object] = {"run_dir": f"{tmp_path}/runs/model", "src_dir": "src/model"}

    prompt = backend.prepare_prompt("Ignored history and task.", metadata)

    request = EvaluationRequest.model_validate_json(prompt)
    assert (request.run_dir_path, request.src_dir_path) == (Path("runs/model"), Path("src/model"))
    assert metadata["evaluation_request_id"] == request.request_id
    assert metadata["evaluation_log_path"] == request.log_path.as_posix()


@pytest.mark.parametrize("metadata", [{}, {"run_dir": "runs/model"}, {"src_dir": "src/model"}])
def test_prepare_prompt_requires_run_and_source_directories(tmp_path: Path, metadata: dict[str, object]) -> None:
    """Evaluation cannot be dispatched without the directories its runner receives."""
    backend = EvaluationProcessBackend()
    backend.set_workspace_root(tmp_path)

    with pytest.raises(ValueError, match="requires experiment run and source directories"):
        backend.prepare_prompt("", metadata)
