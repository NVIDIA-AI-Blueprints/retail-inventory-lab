# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment service events."""

from __future__ import annotations

from typing import ClassVar

from ..eventbus import AssistantEvent

_EVENT_DOMAIN = "experiments"


class ExperimentCreated(AssistantEvent):
    """An experiment record was created."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.created"


class ExperimentUpdated(AssistantEvent):
    """An experiment's editable metadata changed."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.updated"


class ExperimentDeleted(AssistantEvent):
    """An experiment record was removed without deleting its artifacts."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.deleted"


class ExperimentStatusChanged(AssistantEvent):
    """An experiment lifecycle status changed."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.status-changed"


class ExperimentResultsChanged(AssistantEvent):
    """An experiment's evaluation results changed."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.results-changed"


class ExperimentBlocked(AssistantEvent):
    """An experiment stage was blocked and now waits for a retry or another manual action."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.blocked"


class Stop(AssistantEvent):
    """The experiment service has stopped."""

    topic: ClassVar[str] = f"{_EVENT_DOMAIN}.stop"
