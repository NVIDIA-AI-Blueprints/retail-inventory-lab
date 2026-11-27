# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the per-run OpenShell execution decision."""

from __future__ import annotations

import pytest

from inventory_arena.services.subagents.sandbox import ExecutionDecision, ExecutionMode, decide_execution


@pytest.mark.parametrize(
    ("setting", "cli_available", "sandbox_complete", "expected"),
    [
        # false is always the host, whatever the environment.
        (False, True, True, ExecutionDecision(ExecutionMode.HOST, "disabled")),
        (False, True, False, ExecutionDecision(ExecutionMode.HOST, "disabled")),
        (False, False, True, ExecutionDecision(ExecutionMode.HOST, "disabled")),
        (False, False, False, ExecutionDecision(ExecutionMode.HOST, "disabled")),
        # auto without the CLI runs on the host quietly.
        ("auto", False, True, ExecutionDecision(ExecutionMode.HOST, "cli-missing")),
        ("auto", False, False, ExecutionDecision(ExecutionMode.HOST, "cli-missing")),
        # auto with the CLI but an incomplete sandbox falls back loudly.
        ("auto", True, False, ExecutionDecision(ExecutionMode.HOST, "sandbox-incomplete", fallback=True)),
        # auto with the CLI and a complete sandbox runs in the sandbox.
        ("auto", True, True, ExecutionDecision(ExecutionMode.SANDBOX, "sandbox-enabled")),
        # true without the CLI or with an incomplete sandbox refuses the run.
        (True, False, True, ExecutionDecision(ExecutionMode.REFUSED, "cli-missing")),
        (True, False, False, ExecutionDecision(ExecutionMode.REFUSED, "cli-missing")),
        (True, True, False, ExecutionDecision(ExecutionMode.REFUSED, "sandbox-incomplete")),
        # true with the CLI and a complete sandbox runs in the sandbox.
        (True, True, True, ExecutionDecision(ExecutionMode.SANDBOX, "sandbox-enabled")),
    ],
)
def test_decision_table(
    setting: bool | str,
    cli_available: bool,
    sandbox_complete: bool,
    expected: ExecutionDecision,
) -> None:
    """Every row of the per-run decision table yields its mode, reason, and fallback flag."""
    decision = decide_execution(setting, cli_available=cli_available, sandbox_complete=sandbox_complete)

    assert decision == expected


@pytest.mark.parametrize("cli_available", [True, False])
@pytest.mark.parametrize("sandbox_complete", [True, False])
def test_omitted_setting_behaves_as_auto(cli_available: bool, sandbox_complete: bool) -> None:
    """A missing openshell setting decides exactly as auto does."""
    assert decide_execution(None, cli_available=cli_available, sandbox_complete=sandbox_complete) == (
        decide_execution("auto", cli_available=cli_available, sandbox_complete=sandbox_complete)
    )


def test_only_incomplete_sandbox_under_auto_is_a_fallback() -> None:
    """The fallback flag marks only auto moving a run from a sandbox to the host."""
    fallbacks = [
        decide_execution(setting, cli_available=cli, sandbox_complete=complete).fallback
        for setting in (None, "auto", True, False)
        for cli in (True, False)
        for complete in (True, False)
    ]

    assert sum(fallbacks) == 2


@pytest.mark.parametrize("setting", ["true", "false", "AUTO", 1, 0])
def test_unknown_setting_is_rejected(setting: object) -> None:
    """Values outside the openshell switch cannot select an execution mode."""
    with pytest.raises(ValueError, match="unsupported openshell setting"):
        decide_execution(setting, cli_available=True, sandbox_complete=True)  # pyright: ignore[reportArgumentType]


def test_environment_flags_are_keyword_only() -> None:
    """The CLI and sandbox facts must be named at the call site."""
    with pytest.raises(TypeError):
        decide_execution("auto", True, True)  # pyright: ignore[reportCallIssue]
