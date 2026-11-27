# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the per-run OpenShell execution decision."""

from __future__ import annotations

import pytest

from inventory_arena.services.subagents.sandbox import ExecutionDecision, ExecutionMode, decide_execution

# Sandbox states as (configured, complete): no image; an image with missing providers or container path; both set.
UNCONFIGURED = (False, False)
INCOMPLETE = (True, False)
COMPLETE = (True, True)


@pytest.mark.parametrize(
    ("setting", "cli_available", "configured", "complete", "expected"),
    [
        # false is always the host, whatever the environment.
        (False, True, True, True, ExecutionDecision(ExecutionMode.HOST, "disabled")),
        (False, True, True, False, ExecutionDecision(ExecutionMode.HOST, "disabled")),
        (False, True, False, False, ExecutionDecision(ExecutionMode.HOST, "disabled")),
        (False, False, True, True, ExecutionDecision(ExecutionMode.HOST, "disabled")),
        (False, False, False, False, ExecutionDecision(ExecutionMode.HOST, "disabled")),
        # auto without the CLI runs on the host quietly, whatever the sandbox configuration.
        ("auto", False, False, False, ExecutionDecision(ExecutionMode.HOST, "cli-missing")),
        ("auto", False, True, False, ExecutionDecision(ExecutionMode.HOST, "cli-missing")),
        ("auto", False, True, True, ExecutionDecision(ExecutionMode.HOST, "cli-missing")),
        # auto with the CLI and no sandbox image runs on the host quietly.
        ("auto", True, False, False, ExecutionDecision(ExecutionMode.HOST, "not-configured")),
        # auto with the CLI and an image, but an incomplete sandbox, falls back loudly.
        ("auto", True, True, False, ExecutionDecision(ExecutionMode.HOST, "sandbox-incomplete", fallback=True)),
        # auto with the CLI and a complete sandbox runs in the sandbox.
        ("auto", True, True, True, ExecutionDecision(ExecutionMode.SANDBOX, "sandbox-enabled")),
        # true without the CLI refuses the run, whatever the sandbox configuration.
        (True, False, False, False, ExecutionDecision(ExecutionMode.REFUSED, "cli-missing")),
        (True, False, True, False, ExecutionDecision(ExecutionMode.REFUSED, "cli-missing")),
        (True, False, True, True, ExecutionDecision(ExecutionMode.REFUSED, "cli-missing")),
        # true with the CLI refuses an unconfigured or incomplete sandbox, as before.
        (True, True, False, False, ExecutionDecision(ExecutionMode.REFUSED, "sandbox-incomplete")),
        (True, True, True, False, ExecutionDecision(ExecutionMode.REFUSED, "sandbox-incomplete")),
        # true with the CLI and a complete sandbox runs in the sandbox.
        (True, True, True, True, ExecutionDecision(ExecutionMode.SANDBOX, "sandbox-enabled")),
    ],
)
def test_decision_table(
    setting: bool | str,
    cli_available: bool,
    configured: bool,
    complete: bool,
    expected: ExecutionDecision,
) -> None:
    """Every row of the per-run decision table yields its mode, reason, and fallback flag."""
    decision = decide_execution(
        setting, cli_available=cli_available, sandbox_configured=configured, sandbox_complete=complete,
    )

    assert decision == expected


@pytest.mark.parametrize("cli_available", [True, False])
@pytest.mark.parametrize(("configured", "complete"), [UNCONFIGURED, INCOMPLETE, COMPLETE])
def test_omitted_setting_behaves_as_auto(cli_available: bool, configured: bool, complete: bool) -> None:
    """A missing openshell setting decides exactly as auto does."""
    assert decide_execution(
        None, cli_available=cli_available, sandbox_configured=configured, sandbox_complete=complete,
    ) == decide_execution(
        "auto", cli_available=cli_available, sandbox_configured=configured, sandbox_complete=complete,
    )


def test_only_incomplete_configured_sandbox_under_auto_is_a_fallback() -> None:
    """The fallback flag marks only auto moving a configured but incomplete sandbox to the host."""
    fallbacks = [
        decide_execution(
            setting, cli_available=cli, sandbox_configured=configured, sandbox_complete=complete,
        ).fallback
        for setting in (None, "auto", True, False)
        for cli in (True, False)
        for configured, complete in (UNCONFIGURED, INCOMPLETE, COMPLETE)
    ]

    assert sum(fallbacks) == 2


def test_an_unconfigured_sandbox_under_auto_is_never_a_fallback() -> None:
    """Without an image the run is a host run by design, so it carries no fallback."""
    decision = decide_execution("auto", cli_available=True, sandbox_configured=False, sandbox_complete=False)

    assert decision.reason == "not-configured"
    assert decision.fallback is False


def test_a_complete_sandbox_must_have_an_image() -> None:
    """Completeness is only meaningful for a configured sandbox."""
    with pytest.raises(ValueError, match="without an image"):
        decide_execution("auto", cli_available=True, sandbox_configured=False, sandbox_complete=True)


@pytest.mark.parametrize("setting", ["true", "false", "AUTO", 1, 0])
def test_unknown_setting_is_rejected(setting: object) -> None:
    """Values outside the openshell switch cannot select an execution mode."""
    with pytest.raises(ValueError, match="unsupported openshell setting"):
        decide_execution(  # pyright: ignore[reportArgumentType]
            setting, cli_available=True, sandbox_configured=True, sandbox_complete=True,
        )


def test_environment_flags_are_keyword_only() -> None:
    """The CLI and sandbox facts must be named at the call site."""
    with pytest.raises(TypeError):
        decide_execution("auto", True, True, True)  # pyright: ignore[reportCallIssue]
