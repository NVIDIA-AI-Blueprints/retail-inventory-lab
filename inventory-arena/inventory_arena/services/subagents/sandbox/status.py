# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The execution summary that Arena serves to the Dashboard and the status command.

The summary is built from the startup decision and from what each run did since:
a fallback or a refusal records its reason, and the next sandboxed run clears it.
The shape is the one ``sandbox.js`` documents, so the Dashboard needs no other input.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

from .decision import OpenShellSetting
from .gpus import GpuRequest

EVALUATOR_NAME: Final = "evaluator"
_AGENT_NAMES: Final = ("developer", "judge", EVALUATOR_NAME)
_REASON_CODE: Final = "sandbox-unavailable"
_REFUSED_CODE: Final = "sandbox-refused"
_MAX_REASON_LENGTH: Final = 300


def _one_line(text: str) -> str:
    """Return the reason as one short line, so the Dashboard never shows a multi-line value."""
    flat = " ".join(text.split())
    return flat[:_MAX_REASON_LENGTH]


@dataclass(slots=True)
class ExecutionStatus:
    """Where developer and judge runs execute, as far as startup and the latest run know.

    ``ready`` is true when a sandbox is configured, the CLI is installed, and the judge
    listener is running, so a sandboxed run can start. ``fallback_reason`` is set when
    ``auto`` found a broken sandbox and runs go to the host; ``refused_reason`` when
    ``true`` refuses them. ``on_change`` runs after each change so the service can publish
    the event. A status with ``openshell`` false never shows a sandbox.
    """

    openshell: OpenShellSetting
    ready: bool
    image: str | None = None
    gateway: str | None = None
    gpus: GpuRequest = "all"
    openshell_version: str | None = None
    checked_at: str | None = None
    fallback_reason: str | None = None
    refused_reason: str | None = None
    on_change: Callable[[], None] | None = field(default=None, repr=False)

    def summary(self) -> dict[str, object]:
        """Return the JSON body that ``GET /api/subagent-execution`` serves."""
        agents = [self._agent(name) for name in _AGENT_NAMES]
        hosted = [agent for agent in agents if agent["type"] == "acp"]
        sandboxed = sum(1 for agent in hosted if agent["state"] == "sandboxed")
        if any(agent["state"] == "unavailable" for agent in hosted):
            state = "unavailable"
        elif any(agent["state"] == "fallback" for agent in hosted):
            state = "fallback"
        elif sandboxed == len(hosted):
            state = "sandboxed"
        elif sandboxed:
            state = "partial"
        else:
            state = "host"
        return {
            "state": state,
            "openshell_version": self.openshell_version,
            "checked_at": self.checked_at,
            "agents": agents,
        }

    def note_fallback(self, reason: str) -> None:
        """Record that a run ran on the host because its sandbox was unavailable."""
        self._set(fallback_reason=_one_line(reason), refused_reason=None)

    def note_refused(self, reason: str) -> None:
        """Record that a run was refused because its sandbox could not be provided."""
        self._set(refused_reason=_one_line(reason), fallback_reason=None)

    def note_sandboxed(self) -> None:
        """Clear any earlier fallback or refusal once a run has started in its sandbox."""
        self._set(fallback_reason=None, refused_reason=None)

    def _set(self, *, fallback_reason: str | None, refused_reason: str | None) -> None:
        """Store the new reasons and notify the listener only when they change."""
        if fallback_reason == self.fallback_reason and refused_reason == self.refused_reason:
            return
        self.fallback_reason = fallback_reason
        self.refused_reason = refused_reason
        if self.on_change is not None:
            self.on_change()

    def _agent(self, name: str) -> dict[str, object]:
        """Return one agent's row. Evaluation is always a host process."""
        if name == EVALUATOR_NAME:
            return _row(name, "process", requested=None, state="host")
        requested = _requested(self.openshell)
        if self.openshell is False:
            return _row(name, "acp", requested=requested, state="host")
        if self.refused_reason is not None:
            return _row(
                name, "acp", requested=requested, state="unavailable",
                reason_code=_REFUSED_CODE, reason=self.refused_reason,
            )
        if self.fallback_reason is not None:
            return _row(
                name, "acp", requested=requested, state="fallback",
                reason_code=_REASON_CODE, reason=self.fallback_reason,
            )
        if self.ready:
            return _row(
                name, "acp", requested=requested, state="sandboxed",
                gpus=self.gpus, image=self.image, gateway=self.gateway,
            )
        return _row(name, "acp", requested=requested, state="host")


def _requested(setting: OpenShellSetting) -> str:
    """Return the setting as the summary names it: host, auto, or openshell."""
    if setting is False:
        return "host"
    if setting is None or setting == "auto":
        return "auto"
    return "openshell"


def _row(
    name: str,
    kind: str,
    *,
    requested: str | None,
    state: str,
    gpus: GpuRequest | None = None,
    image: str | None = None,
    gateway: str | None = None,
    reason_code: str | None = None,
    reason: str | None = None,
) -> dict[str, object]:
    """Build one agent row with every field the Dashboard reads."""
    # Only a sandboxed row names its sandbox; the others carry no image, gateway, or GPU count.
    sandboxed = state == "sandboxed"
    return {
        "name": name,
        "type": kind,
        "requested": requested,
        "state": state,
        "gpus": gpus if sandboxed else None,
        "image": image if sandboxed else None,
        "gateway": gateway if sandboxed else None,
        "reason_code": reason_code,
        "reason": reason,
    }
