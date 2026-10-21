# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API service events."""

from typing import ClassVar

from ..eventbus import AssistantEvent


class Stop(AssistantEvent):
    """The API service has stopped."""

    topic: ClassVar[str] = "api.stop"
