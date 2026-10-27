# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Events emitted when judge evaluation blocks or resumes."""

from __future__ import annotations

from typing import ClassVar

from ..eventbus import AssistantEvent


class JudgeApplyBlocked(AssistantEvent):
    """Report that a judge evaluation requires manual recovery."""

    topic: ClassVar[str] = "experiments.judge-blocked"


class JudgeApplyResumed(AssistantEvent):
    """Report that a blocked judge evaluation was manually resumed."""

    topic: ClassVar[str] = "experiments.judge-resumed"
