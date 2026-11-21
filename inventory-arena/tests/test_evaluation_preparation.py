# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test evaluator request preparation without launching external work."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

import pytest

import inventory_arena.services.subagents.backends.evaluation.backend as evaluation_module
from inventory_arena.config import EvaluationConfig
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest, evaluation_input_hashes


def _backend(root: Path, *, config: EvaluationConfig | None = None) -> EvaluationProcessBackend:
    """Create a toy project with a real candidate and evaluation script."""
    evaluation = root / "evaluation"
    evaluation.mkdir()
    (evaluation / "run.sh").write_text("exit 0\n", encoding="utf-8")
    bundle = root / "runs/candidate/policy-bundle"
    bundle.mkdir(parents=True)
    (bundle / "policy.py").write_text("VALUE = 1\n", encoding="utf-8")
    backend = EvaluationProcessBackend(config=config or EvaluationConfig())
    backend.set_workspace_root(root)
    return backend


@pytest.mark.parametrize("absolute_run_path", [False, True])
def test_prepare_request_binds_exact_attempt_without_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absolute_run_path: bool,
) -> None:
    """Typed requests bind inputs and output paths without creating any work."""
    backend = _backend(tmp_path)
    request_id = "12345678-1234-5678-1234-567812345678"
    monkeypatch.setattr(evaluation_module, "uuid4", lambda: UUID(request_id))
    original_files = sorted(tmp_path.rglob("*"))
    run_path = Path("runs/candidate")

    request = backend.prepare_request(tmp_path / run_path if absolute_run_path else run_path)

    expected = EvaluationRequest(
        request_id=request_id,
        run_dir_path=run_path,
        evaluation_path=Path("evaluation"),
        inputs={"policy_bundle": Path("runs/candidate/policy-bundle")},
        input_hashes=evaluation_input_hashes(
            tmp_path,
            Path("evaluation"),
            {"policy_bundle": Path("runs/candidate/policy-bundle")},
            run_dir_path=run_path,
        ),
        runner=["bash", "evaluation/run.sh"],
        result_path=Path(f"runs/candidate/policy-bundle/eval/{request_id}/evaluation.json"),
        log_path=Path(f"runs/candidate/evaluation-{request_id}.log"),
    )
    assert isinstance(request, EvaluationRequest)
    assert request == expected
    assert sorted(tmp_path.rglob("*")) == original_files
    assert backend.status().state == "idle"


def test_prepare_request_snapshots_runner_config(tmp_path: Path) -> None:
    """Caller mutations cannot change the runner captured by this backend."""
    config = EvaluationConfig(runner=["bash", "evaluation/custom.sh"])
    backend = _backend(tmp_path, config=config)
    config.runner[:] = ["bash", "evaluation/changed.sh"]

    first = backend.prepare_request(Path("runs/candidate"))
    first.runner[:] = ["an-unrelated-command"]
    second = backend.prepare_request(Path("runs/candidate"))

    assert second.runner == ["bash", "evaluation/custom.sh"]
    assert first.request_id != second.request_id
    assert first.result_path != second.result_path


@pytest.mark.parametrize("linked_path", ["runs", "runs/candidate", "runs/candidate/policy-bundle"])
def test_prepare_request_rejects_raw_symlink_ancestors(tmp_path: Path, linked_path: str) -> None:
    """Reject contained links before run-directory normalization can hide them."""
    backend = _backend(tmp_path)
    original = tmp_path / linked_path
    target = original.with_name(f"{original.name}-real")
    original.rename(target)
    original.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="must not contain symlinks"):
        backend.prepare_request(Path("runs/candidate"))


def test_prepare_request_rejects_symlink_inside_candidate(tmp_path: Path) -> None:
    """Regular-file handoffs cannot hide links in excluded old output either."""
    backend = _backend(tmp_path)
    bundle = tmp_path / "runs/candidate/policy-bundle"
    previous_output = bundle / "eval/previous"
    previous_output.mkdir(parents=True)
    (previous_output / "linked-policy.py").symlink_to(bundle / "policy.py")

    with pytest.raises(ValueError, match="must not contain symlinks"):
        backend.prepare_request(Path("runs/candidate"))


def test_prepare_request_reports_missing_project_setup(tmp_path: Path) -> None:
    """The setup error identifies the project directory the user must create."""
    backend = EvaluationProcessBackend()
    backend.set_workspace_root(tmp_path)

    with pytest.raises(ValueError, match="Project evaluation directory is missing; initialize evaluation/"):
        backend.prepare_request(Path("runs/candidate"))


def test_prepare_request_reports_missing_candidate(tmp_path: Path) -> None:
    """A missing final export is rejected before an attempt can be persisted."""
    backend = _backend(tmp_path)
    bundle = tmp_path / "runs/candidate/policy-bundle"
    (bundle / "policy.py").unlink()
    bundle.rmdir()

    with pytest.raises(ValueError, match=r"Final policy bundle is missing.*Complete development"):
        backend.prepare_request(Path("runs/candidate"))
