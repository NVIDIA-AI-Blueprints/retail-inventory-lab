# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choose where one agent run executes: on the host, in a sandbox, or not at all."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

OpenShellSetting = bool | Literal["auto"] | None

ReasonCode = Literal[
    "disabled",
    "not-sandboxable",
    "cli-missing",
    "not-configured",
    "sandbox-incomplete",
    "sandbox-enabled",
    "run-paths-invalid",
    "sandbox-setup-failed",
    "sandbox-start-failed",
]
REASON_DISABLED: Final = "disabled"
REASON_NOT_SANDBOXABLE: Final = "not-sandboxable"
REASON_CLI_MISSING: Final = "cli-missing"
REASON_NOT_CONFIGURED: Final = "not-configured"
REASON_SANDBOX_INCOMPLETE: Final = "sandbox-incomplete"
REASON_SANDBOX_ENABLED: Final = "sandbox-enabled"
REASON_RUN_PATHS_INVALID: Final = "run-paths-invalid"
REASON_SETUP_FAILED: Final = "sandbox-setup-failed"
REASON_START_FAILED: Final = "sandbox-start-failed"


class ExecutionMode(StrEnum):
    """Where a run executes."""

    HOST = "host"
    SANDBOX = "sandbox"
    REFUSED = "refused"


@dataclass(frozen=True, slots=True)
class ExecutionDecision:
    """The mode for one run, with the reason code and whether it fell back from a sandbox.

    ``fallback`` is true only when ``auto`` moved a run from a sandbox to the host
    because the sandbox configuration was incomplete. Callers warn about those runs.
    A missing CLI, an unset sandbox image, or ``false`` runs on the host quietly.
    """

    mode: ExecutionMode
    reason: ReasonCode
    fallback: bool = False


def decide_execution(
    setting: OpenShellSetting,
    *,
    cli_available: bool,
    sandbox_configured: bool,
    sandbox_complete: bool,
    sandboxable: bool = True,
) -> ExecutionDecision:
    """Return the execution mode for one run from the ``openshell`` setting and the environment.

    ``None`` means ``auto``. ``false`` always runs on the host. ``sandbox_configured``
    is whether a sandbox image is set; ``sandbox_complete`` whether the subagent has
    everything else a sandboxed run needs (providers and a container path).

    ``auto`` runs on the host quietly when the CLI is missing or no image is set, and
    falls back with a warning when the sandbox is configured but incomplete. ``true``
    refuses the run in each of those cases instead of falling back. A run whose
    subagent cannot run in a sandbox, such as evaluation, stays on the host without
    a fallback notice.
    """
    if sandbox_complete and not sandbox_configured:
        raise ValueError("a sandbox cannot be complete without an image")
    if setting is False:
        return ExecutionDecision(ExecutionMode.HOST, REASON_DISABLED)
    if setting is not True and setting is not None and setting != "auto":
        raise ValueError(f"unsupported openshell setting: {setting!r}")
    if not sandboxable:
        return ExecutionDecision(ExecutionMode.HOST, REASON_NOT_SANDBOXABLE)

    strict = setting is True
    if not cli_available:
        mode = ExecutionMode.REFUSED if strict else ExecutionMode.HOST
        return ExecutionDecision(mode, REASON_CLI_MISSING)
    if not sandbox_configured and not strict:
        return ExecutionDecision(ExecutionMode.HOST, REASON_NOT_CONFIGURED)
    if not sandbox_complete:
        mode = ExecutionMode.REFUSED if strict else ExecutionMode.HOST
        return ExecutionDecision(mode, REASON_SANDBOX_INCOMPLETE, fallback=not strict)
    return ExecutionDecision(ExecutionMode.SANDBOX, REASON_SANDBOX_ENABLED)


def decide_environment_failure(setting: OpenShellSetting, reason: ReasonCode) -> ExecutionDecision:
    """Return the decision for a sandbox that failed for an environment reason after it was chosen.

    ``auto`` falls back to the host, with a notice; ``true`` refuses the run. The
    caller must have removed the sandbox before asking, so the fallback never
    runs beside a live sandbox.
    """
    if setting is False:
        raise ValueError("a run cannot fail in a sandbox that the setting disabled")
    strict = setting is True
    return ExecutionDecision(ExecutionMode.REFUSED if strict else ExecutionMode.HOST, reason, fallback=not strict)
