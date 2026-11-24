# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent service events."""

from typing import ClassVar

from ..eventbus import AssistantEvent

_EVENT_DOMAIN = "subagents"


class JobScheduled(AssistantEvent):
    """A subagent job was scheduled."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.job-scheduled"


class JobEnd(AssistantEvent):
    """A subagent job finished without cancellation."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.job-end"


class JobCancelled(AssistantEvent):
    """A subagent job was cancelled."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.job-cancelled"


class JobStart(AssistantEvent):
    """A subagent job started running."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.job-start"


class JobActivity(AssistantEvent):
    """A subagent emitted live activity for an active job."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.activity"


class JobStop(AssistantEvent):
    """A subagent job was asked to stop."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.job-stop"


class JobSteering(AssistantEvent):
    """A live steering delivery for a running job was recorded or changed outcome."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.job-steering"


class Stop(AssistantEvent):
    """The subagent service has stopped."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.stop"
