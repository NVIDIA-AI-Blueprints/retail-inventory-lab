# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declare how experiment steps map to columns and shared lifecycle rules."""

from __future__ import annotations

from dataclasses import dataclass

from .models import ExperimentStatus


@dataclass(frozen=True, slots=True)
class ExperimentStep:
    """Describe a step without implementing its worker's execution protocol.

    Exclusive steps require an idle experiment and block other dispatches.
    Prompt templates can add artifact instructions to agent-backed work.
    Backends prepare the actual task and any evidence to persist before launch.
    """

    status: ExperimentStatus
    allowed_statuses: frozenset[ExperimentStatus]
    exclusive: bool = False
    prompt_template: str | None = None
    clears_results: bool = False

    def __post_init__(self) -> None:
        """Keep terminal outcomes behind the experiment finalization checks."""
        if self.status in {ExperimentStatus.SUCCESS, ExperimentStatus.FAIL}:
            raise ValueError("Runnable experiment steps must target a nonterminal status.")


EXPERIMENT_STEPS: dict[str, ExperimentStep] = {
    "developer": ExperimentStep(
        status=ExperimentStatus.DEVELOP,
        allowed_statuses=frozenset(ExperimentStatus),
        clears_results=True,
        prompt_template=(
            "Write the full experiment report to {report_path}. "
            "Publish the final model and all files required to load it at "
            "{policy_bundle_path}. This fixed policy-bundle directory is the "
            "only handoff to official evaluation; update it to the final "
            "candidate before completing development. Use a real policy-bundle "
            "directory containing regular files and directories only; do not "
            "use symlinks for the handoff, its ancestor directories, or any "
            "bundled files."
        ),
    ),
    "evaluator": ExperimentStep(
        status=ExperimentStatus.EVALUATE,
        allowed_statuses=frozenset(ExperimentStatus) - {ExperimentStatus.DRAFT},
        exclusive=True,
    ),
}
