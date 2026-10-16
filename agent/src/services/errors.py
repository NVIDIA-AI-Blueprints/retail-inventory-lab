# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport-neutral operation failures with corrective details."""

from __future__ import annotations


class OperationError(Exception):
    """An operation was rejected with details suitable for its caller."""

    def __init__(self, details: dict[str, object]) -> None:
        self.details = details
        super().__init__(str(details["error"]))
