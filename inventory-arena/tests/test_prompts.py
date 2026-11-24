# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for judge and worker prompts."""

from __future__ import annotations

from pathlib import Path

from inventory_arena.services.experiments.conversation import CONVERSATION_READ_HINT, ConversationMessage
from inventory_arena.services.subagents.models import SubagentJob
from inventory_arena.services.subagents.prompts import build_judge_assignment, build_subagent_prompt

_METRICS = {"mean_total_cost": 24621101.086, "mean_fill_rate_percentage": 85.0}


def _assignment(tmp_path: Path, *, remaining_send_backs: int = 3, result_path: Path | None = None) -> str:
    """Build a judge assignment for a project rooted in a temporary directory."""
    return build_judge_assignment(
        workspace_root=tmp_path,
        experiment_id="experiment-1",
        plan_path=Path("plans/policy.md"),
        report_path=Path("src/policy/README.md"),
        src_dir=Path("src/policy"),
        run_dir=Path("runs/policy"),
        evaluation_run_id="subagent-run-evaluation",
        evaluation_request_id="request-1",
        evaluation_result_path=result_path,
        evaluation_log_path=Path("runs/policy/evaluation-request-1.log"),
        provisional_metrics=_METRICS,
        remaining_send_backs=remaining_send_backs,
    )


def test_judge_assignment_uses_absolute_evidence_paths(tmp_path: Path) -> None:
    """The judge runs outside the project, so every evidence path is absolute."""
    root = tmp_path.resolve()
    result = Path("runs/policy/policy-bundle/eval/request-1/evaluation.json")

    assignment = _assignment(tmp_path, result_path=result)

    assert assignment.startswith("# Integrity review for experiment experiment-1")
    for label, path in (
        ("Plan", "plans/policy.md"),
        ("Report", "src/policy/README.md"),
        ("Source directory", "src/policy"),
        ("Run directory", "runs/policy"),
        ("Policy bundle (evaluated candidate)", "runs/policy/policy-bundle"),
        ("Evaluation result", result.as_posix()),
        ("Evaluation log", "runs/policy/evaluation-request-1.log"),
        ("Project evaluation sources and protocol", "evaluation"),
    ):
        assert f"- {label}: {root / path}\n" in assignment
    assert "- Evaluation job: subagent-run-evaluation (request ID request-1)" in assignment
    assert "- mean_total_cost: 24621101.086" in assignment
    assert "experiment ID `experiment-1`" in assignment
    assert assignment.endswith(CONVERSATION_READ_HINT)


def test_judge_assignment_defines_integrity_review_and_one_lifecycle_call(tmp_path: Path) -> None:
    """The judge checks integrity and evidence, not quality, and calls exactly one tool."""
    assignment = " ".join(_assignment(tmp_path).split())

    for phrase in (
        "hidden evaluation seeds, test scenario identities, or simulator state",
        "must not use the reserved official protocol's seeds",
        "must not alter the evaluation, scenario, cost, or termination logic",
        "must not exploit simulator or evaluator bugs or take invalid actions",
        "request ID, input hashes, and settings must match the evaluated files",
        "must not fabricate or alter results",
        "the evaluated policy must be the one the report describes",
        "the evidence the plan requests",
        "Do not assess the quality of the code",
        "Do not reject completed work because you would have done it differently",
        "Call exactly one of these tools, once",
        "`finish_experiment`",
        "Arena promotes the provisional metrics; do not supply metrics",
        '`dispatch_experiment` with `subagent="developer"` and a `message`',
        "`cancel_experiment` with a `reason`",
        "developer's report is kept",
        "`block_experiment` with a `message`",
        "You cannot dispatch the evaluator",
        "make no further tool calls",
        "Arena reruns the review once and then blocks",
        "Do not edit, create, move, or delete files",
        "3 send-backs to development remain",
    ):
        assert phrase in assignment, phrase
    assert 'subagent="evaluator"' not in assignment
    assert "Supply exactly the configured metrics" not in assignment
    assert "- Evaluation result: the evaluation job's JSON final response" in assignment


def test_judge_assignment_states_remaining_send_backs(tmp_path: Path) -> None:
    """The assignment tells the judge when a send-back will fail the experiment."""
    assert "1 send-back to development remains" in " ".join(_assignment(tmp_path, remaining_send_backs=1).split())
    exhausted = " ".join(_assignment(tmp_path, remaining_send_backs=0).split())
    assert "No send-backs remain: dispatching the developer now finishes the experiment as failed" in exhausted


def test_judge_prompt_uses_saved_assignment_without_relative_paths(tmp_path: Path) -> None:
    """A judge job receives history and its saved assignment, not developer handoff instructions."""
    assignment = _assignment(tmp_path)
    job = SubagentJob(
        subagent="judge",
        prompt=assignment,
        messages=[ConversationMessage(author="user", content="Find a cheaper policy.")],
        launch_metadata={
            "experiment_id": "experiment-1",
            "experiment_job_role": "judge",
            "run_dir": "runs/policy",
            "report_path": "src/policy/README.md",
        },
    )

    prompt = build_subagent_prompt(job)

    assert prompt.startswith(
        f"You are a judge agent working for Inventory Agent.\nYour persisted Arena job ID is {job.run_id}."
    )
    assert "Experiment conversation, oldest first:\n\nuser:\nFind a cheaper policy." in prompt
    assert prompt.endswith(assignment)
    assert "Run directory: runs/policy" not in prompt
    assert "Publish the final model" not in prompt
    assert prompt.count(CONVERSATION_READ_HINT) == 1


def test_developer_prompt_keeps_relative_context_and_handoff(tmp_path: Path) -> None:
    """Developer prompts are unchanged by the judge role."""
    job = SubagentJob(
        subagent="developer",
        messages=[ConversationMessage(author="user", content="Train it.")],
        launch_metadata={
            "experiment_id": "experiment-1",
            "experiment_job_role": "developer",
            "run_dir": "runs/policy",
            "report_path": "src/policy/README.md",
        },
    )

    prompt = build_subagent_prompt(job)

    assert "Run directory: runs/policy" in prompt
    assert CONVERSATION_READ_HINT in prompt
    assert "Write the full experiment report to src/policy/README.md." in prompt
    assert "runs/policy/policy-bundle" in prompt
