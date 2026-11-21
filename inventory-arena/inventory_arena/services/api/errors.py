# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Format service failures for HTTP and MCP callers."""

from __future__ import annotations

from collections.abc import Mapping

from ..experiments.service import (
    ExperimentNotFoundError,
    ExperimentParentRequiredError,
    InvalidExperimentTransitionError,
)
from ..subagents import SubagentNotConnectedError, SubagentPermissionError, SubagentThreadBusyError

SERVICE_ERRORS = (
    KeyError,
    ValueError,
    FileExistsError,
    SubagentNotConnectedError,
    SubagentPermissionError,
    SubagentThreadBusyError,
)


def error_details(error: Exception, action: str, arguments: Mapping[str, object]) -> dict[str, object]:
    """Describe a rejected call without wrapping or replacing its service exception."""
    details: dict[str, object] = {"error": str(error)}
    for name in ("experiment_id", "run_id", "permission_id", "event_id"):
        if name in arguments:
            details[name] = arguments[name]

    if isinstance(error, ExperimentNotFoundError):
        return {
            "found": False,
            "error": f"Experiment {error.experiment_id} was not found.",
            "experiment_id": error.experiment_id,
            "suggested_action": "List experiments and retry with a current experiment ID.",
        }
    if isinstance(error, SubagentThreadBusyError):
        details.update(
            scheduled=False,
            subagent=error.subagent_name,
            thread_id=error.thread_id,
            active_run_ids=list(error.active_run_ids),
            suggested_action="Use stop_subagent to cancel the current work, then retry.",
        )
        return details
    if action in {"dispatch_experiment", "continue_experiment_job"}:
        stage = "evaluation" if arguments.get("subagent") == "evaluator" else "development"
        if action == "continue_experiment_job":
            stage = "continuation"
        details.update(scheduled=False, stage=stage)
        if isinstance(error, SubagentNotConnectedError):
            details["suggested_action"] = (
                "Check `inventory-arena logs`, correct the configured subagent command or environment, "
                "restart Arena, and retry."
            )
        elif isinstance(error, InvalidExperimentTransitionError):
            details.update(
                current_status=error.current,
                requested_status=error.requested,
                suggested_action="Prepare a developed, frozen candidate before requesting evaluation.",
            )
        else:
            details["suggested_action"] = "Inspect the experiment state and retry the dispatch."
    elif action == "create_experiment":
        details.update(
            created=False,
            slug=arguments.get("slug"),
            parent_id=arguments.get("parent_id"),
            suggested_action="Correct the slug or choose unused artifact paths, then retry.",
        )
        if isinstance(error, ExperimentParentRequiredError):
            details.update(
                available_parent_ids=list(error.available_parent_ids),
                suggested_action="Choose an existing experiment as parent_id and retry.",
            )
    elif action == "finish_experiment":
        details.update(
            finalized=False,
            suggested_action="Correct the final report, status, or evaluation metrics and retry finalization.",
        )
    elif action == "update_experiment":
        details.update(
            updated=False,
            suggested_action="Provide a valid name or an existing parent that does not create a lineage cycle.",
        )
    elif action in {"pause_experiment", "restart_experiment", "delete_experiment", "cancel_experiment"}:
        verb = action.removesuffix("_experiment")
        details.update(
            updated=False,
            action=verb,
            suggested_action=f"Inspect the experiment and retry the {verb} operation.",
        )
    elif action == "block_experiment":
        details["blocked"] = False
    elif action == "resolve_subagent_permission":
        details["resolved"] = False

    if isinstance(error, KeyError) and action in {
        "get_subagent_job",
        "list_pending_subagent_permissions",
        "resolve_subagent_permission",
    }:
        details["error"] = "Subagent job not found."
    return details
