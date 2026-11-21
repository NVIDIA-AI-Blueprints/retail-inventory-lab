# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test backend-owned experiment preparation without launching external work."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import pytest

import inventory_arena.services.subagents.backends.evaluation.backend as evaluation_module
from inventory_arena.config import ACPSubagentConfig, EvaluationConfig
from inventory_arena.services.subagents.backends.acp import ACPSubagentBackend
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest, evaluation_input_hashes
from inventory_arena.services.subagents.backends.preparation import ExperimentTaskContext, PreparedExperimentTask


def _context() -> ExperimentTaskContext:
    """Describe one stored experiment without normalizing its artifact paths."""
    return ExperimentTaskContext(
        experiment_id="experiment-1",
        run_dir_path=Path("runs/candidate"),
        report_md_path=Path("reports/candidate.md"),
    )


def _evaluation_backend(root: Path, *, config: EvaluationConfig | None = None) -> EvaluationProcessBackend:
    """Create a toy project with a real final candidate and evaluation script."""
    evaluation = root / "evaluation"
    evaluation.mkdir()
    (evaluation / "run.sh").write_text("exit 0\n", encoding="utf-8")
    bundle = root / "runs/candidate/policy-bundle"
    bundle.mkdir(parents=True)
    (bundle / "policy.py").write_text("VALUE = 1\n", encoding="utf-8")
    backend = EvaluationProcessBackend(config=config or EvaluationConfig())
    backend.set_workspace_root(root)
    return backend


@pytest.mark.parametrize("thread_id", [None, "session-1"])
def test_acp_preparation_preserves_step_prompt(thread_id: str | None) -> None:
    """Any ACP role receives its complete step prompt without rewritten text."""
    backend = ACPSubagentBackend(
        name="reviewer",
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Review experiment results",
    )
    prompt = "  Review the result and explain the decision.\n"

    prepared = backend.prepare_experiment_task(_context(), prompt=prompt, thread_id=thread_id)

    assert prepared == PreparedExperimentTask(task=prompt)
    assert backend.status().state == "idle"


@pytest.mark.parametrize("prompt", [None, "", " \n "])
def test_acp_preparation_requires_instructions(prompt: str | None) -> None:
    """Empty prompts are rejected before a backend session can be allocated."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Develop a policy",
    )

    with pytest.raises(ValueError, match="requires a nonblank prompt"):
        backend.prepare_experiment_task(_context(), prompt=prompt)


def test_acp_preparation_rejects_unsupported_continuation() -> None:
    """A nonresumable ACP backend cannot silently discard a supplied thread."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent", resumable=False),
        description="Develop a policy",
    )

    with pytest.raises(ValueError, match="does not support resuming"):
        backend.prepare_experiment_task(_context(), prompt="Train a policy", thread_id="session-1")


@pytest.mark.parametrize(
    ("prompt", "thread_id"),
    [("Evaluate", None), ("", None), (None, "session-1"), ("Evaluate", "session-1")],
)
def test_evaluation_preparation_rejects_agent_arguments(
    tmp_path: Path, prompt: str | None, thread_id: str | None,
) -> None:
    """Process evaluations accept neither instructions nor conversation IDs."""
    backend = _evaluation_backend(tmp_path)

    with pytest.raises(ValueError, match="does not accept a prompt or thread_id"):
        backend.prepare_experiment_task(_context(), prompt=prompt, thread_id=thread_id)


def test_evaluation_preparation_binds_exact_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Task JSON, persisted evidence, and job metadata identify the same attempt."""
    backend = _evaluation_backend(tmp_path)
    request_id = "12345678-1234-5678-1234-567812345678"
    monkeypatch.setattr(evaluation_module, "uuid4", lambda: UUID(request_id))
    original_files = sorted(tmp_path.rglob("*"))

    prepared = backend.prepare_experiment_task(_context())

    expected = EvaluationRequest(
        request_id=request_id,
        run_dir_path=Path("runs/candidate"),
        evaluation_path=Path("evaluation"),
        inputs={"policy_bundle": Path("runs/candidate/policy-bundle")},
        input_hashes=evaluation_input_hashes(
            tmp_path,
            Path("evaluation"),
            {"policy_bundle": Path("runs/candidate/policy-bundle")},
            run_dir_path=Path("runs/candidate"),
        ),
        runner=["bash", "evaluation/run.sh"],
        result_path=Path(f"runs/candidate/policy-bundle/eval/{request_id}/evaluation.json"),
        log_path=Path(f"runs/candidate/evaluation-{request_id}.log"),
    )
    assert prepared.task == expected.model_dump_json()
    assert json.loads(prepared.task) == prepared.record_updates["evaluation"]
    assert prepared.record_updates == {"evaluation": expected.model_dump(mode="json"), "metrics": {}}
    assert prepared.launch_metadata == {
        "evaluation_request_id": request_id,
        "evaluation_result_path": expected.result_path.as_posix(),
        "evaluation_log_path": expected.log_path.as_posix(),
    }
    assert sorted(tmp_path.rglob("*")) == original_files
    assert backend.status().state == "idle"


def test_evaluation_preparation_snapshots_runner_config(tmp_path: Path) -> None:
    """Mutating the caller's config cannot change this backend's later requests."""
    config = EvaluationConfig(runner=["bash", "evaluation/custom.sh"])
    backend = _evaluation_backend(tmp_path, config=config)
    config.runner[:] = ["bash", "evaluation/changed.sh"]

    first = EvaluationRequest.model_validate_json(backend.prepare_experiment_task(_context()).task)
    second = EvaluationRequest.model_validate_json(backend.prepare_experiment_task(_context()).task)

    assert first.runner == second.runner == ["bash", "evaluation/custom.sh"]
    assert first.request_id != second.request_id
    assert first.result_path != second.result_path


@pytest.mark.parametrize("linked_path", ["runs", "runs/candidate", "runs/candidate/policy-bundle"])
def test_evaluation_preparation_rejects_raw_symlink_ancestors(tmp_path: Path, linked_path: str) -> None:
    """Contained symlinks stay visible until the backend validates stored paths."""
    backend = _evaluation_backend(tmp_path)
    original = tmp_path / linked_path
    target = original.with_name(f"{original.name}-real")
    original.rename(target)
    original.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="must not contain symlinks"):
        backend.prepare_experiment_task(_context())


@pytest.mark.parametrize("missing_path", ["run_dir_path", "report_md_path"])
def test_evaluation_preparation_requires_artifact_paths(tmp_path: Path, missing_path: str) -> None:
    """An evaluation needs both experiment artifact locations before dispatch."""
    backend = _evaluation_backend(tmp_path)
    context = _context()
    incomplete = ExperimentTaskContext(
        experiment_id=context.experiment_id,
        run_dir_path=None if missing_path == "run_dir_path" else context.run_dir_path,
        report_md_path=None if missing_path == "report_md_path" else context.report_md_path,
    )

    with pytest.raises(ValueError, match="must have run and report paths"):
        backend.prepare_experiment_task(incomplete)


def test_evaluation_preparation_reports_missing_project_setup(tmp_path: Path) -> None:
    """The setup error identifies the project directory the user must create."""
    backend = EvaluationProcessBackend()
    backend.set_workspace_root(tmp_path)

    with pytest.raises(ValueError, match="Project evaluation directory is missing; initialize evaluation/"):
        backend.prepare_experiment_task(_context())


def test_evaluation_preparation_reports_missing_candidate(tmp_path: Path) -> None:
    """A missing final export is rejected before an attempt can be persisted."""
    backend = _evaluation_backend(tmp_path)
    bundle = tmp_path / "runs/candidate/policy-bundle"
    (bundle / "policy.py").unlink()
    bundle.rmdir()

    with pytest.raises(ValueError, match=r"Final policy bundle is missing.*Complete development"):
        backend.prepare_experiment_task(_context())
