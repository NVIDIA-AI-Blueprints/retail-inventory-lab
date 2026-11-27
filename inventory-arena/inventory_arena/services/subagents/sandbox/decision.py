# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choose where one agent run executes: on the host, in a sandbox, or not at all."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

OpenShellSetting = bool | Literal["auto"] | None

ReasonCode = Literal["disabled", "cli-missing", "sandbox-incomplete", "sandbox-enabled"]
REASON_DISABLED: Final = "disabled"
REASON_CLI_MISSING: Final = "cli-missing"
REASON_SANDBOX_INCOMPLETE: Final = "sandbox-incomplete"
REASON_SANDBOX_ENABLED: Final = "sandbox-enabled"


class ExecutionMode(StrEnum):
    """Where a run executes."""

    HOST = "host"
    SANDBOX = "sandbox"
    REFUSED = "refused"


@dataclass(frozen=True, slots=True)
class ExecutionDecision:
    """The mode for one run, with the reason code and whether it fell back from a sandbox.

    ``fallback`` is true only when ``auto`` moved a run from a sandbox to the host
    because the sandbox configuration was incomplete. Callers warn about those runs;
    a missing CLI or ``false`` falls back quietly.
    """

    mode: ExecutionMode
    reason: ReasonCode
    fallback: bool = False


def decide_execution(
    setting: OpenShellSetting,
    *,
    cli_available: bool,
    sandbox_complete: bool,
) -> ExecutionDecision:
    """Return the execution mode for one run from the ``openshell`` setting and the environment.

    ``None`` means ``auto``. ``false`` always runs on the host. ``auto`` falls back to
    the host when the CLI is missing or the sandbox configuration is incomplete.
    ``true`` refuses the run instead of falling back.
    """
    if setting is False:
        return ExecutionDecision(ExecutionMode.HOST, REASON_DISABLED)
    if setting is not True and setting is not None and setting != "auto":
        raise ValueError(f"unsupported openshell setting: {setting!r}")

    strict = setting is True
    if not cli_available:
        mode = ExecutionMode.REFUSED if strict else ExecutionMode.HOST
        return ExecutionDecision(mode, REASON_CLI_MISSING)
    if not sandbox_complete:
        mode = ExecutionMode.REFUSED if strict else ExecutionMode.HOST
        return ExecutionDecision(mode, REASON_SANDBOX_INCOMPLETE, fallback=not strict)
    return ExecutionDecision(ExecutionMode.SANDBOX, REASON_SANDBOX_ENABLED)
