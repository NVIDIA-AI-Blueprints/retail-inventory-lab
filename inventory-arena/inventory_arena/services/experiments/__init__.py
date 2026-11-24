# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment service package for Inventory Agent."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .conversation import ConversationMessage
    from .errors import (
        ExperimentActionRejectedError,
        ExperimentNotFoundError,
        ExperimentParentRequiredError,
        InvalidExperimentTransitionError,
    )
    from .models import (
        Experiment,
        ExperimentBlock,
        ExperimentStatus,
        ExperimentStatusDetail,
        ExperimentSubagent,
        JudgeAction,
    )
    from .service import ExperimentService

_EXPORT_MODULES = {
    "ConversationMessage": ".conversation",
    "Experiment": ".models",
    "ExperimentActionRejectedError": ".errors",
    "ExperimentBlock": ".models",
    "ExperimentNotFoundError": ".errors",
    "ExperimentParentRequiredError": ".errors",
    "ExperimentService": ".service",
    "ExperimentStatus": ".models",
    "ExperimentStatusDetail": ".models",
    "ExperimentSubagent": ".models",
    "InvalidExperimentTransitionError": ".errors",
    "JudgeAction": ".models",
}

__all__ = [
    "ConversationMessage",
    "Experiment",
    "ExperimentActionRejectedError",
    "ExperimentBlock",
    "ExperimentNotFoundError",
    "ExperimentParentRequiredError",
    "ExperimentService",
    "ExperimentStatus",
    "ExperimentStatusDetail",
    "ExperimentSubagent",
    "InvalidExperimentTransitionError",
    "JudgeAction",
]


def __getattr__(name: str) -> object:
    """Load public exports without starting service imports for a message model."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Worker models use the conversation type. Eager service imports here would
    # load the worker package again before those models have finished importing.
    value: object = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
