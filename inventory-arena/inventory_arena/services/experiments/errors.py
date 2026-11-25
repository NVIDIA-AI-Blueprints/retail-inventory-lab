# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exceptions raised by experiment lookups and lifecycle actions."""


class ExperimentActionRejectedError(ValueError):
    """Raised when experiment state rejects a requested lifecycle action."""


class ExperimentServiceUnavailableError(RuntimeError):
    """Raised when Arena is starting or shutting down and accepts no moves."""


class ExperimentNotFoundError(KeyError):
    """Raised when an experiment ID is not present in the registry."""

    def __init__(self, experiment_id: str) -> None:
        self.experiment_id: str = experiment_id
        super().__init__(experiment_id)


class ExperimentParentRequiredError(ValueError):
    """Raised when a noninitial experiment omits its parent."""

    def __init__(self, available_parent_ids: list[str]) -> None:
        self.available_parent_ids: tuple[str, ...] = tuple(available_parent_ids)
        super().__init__("A parent experiment is required after the first experiment.")
