"""Disabled/fallback runner for optional NAT discovery workflows.

Phase 4 intentionally keeps live NeMo Agent Toolkit execution behind a thin
boundary. The default path records auditable intent and falls back to local
discovery code without importing NAT or making network calls.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .artifacts import DiscoveryArtifactStore
from .models import NatTraceRecord
from .nat_tools import (
    NatMode,
    create_nat_trace_record,
    load_nat_workflow_config,
    write_nat_trace_record,
)

NatRuntimeStatus = Literal["disabled", "fallback", "planned", "failed"]


@dataclass(frozen=True)
class OptionalNatWorkflowResult:
    """Result of preparing or falling back from one optional NAT workflow."""

    workflow_config_path: Path
    run_dir: Path
    status: NatRuntimeStatus
    fallback_used: bool
    live_execution_attempted: bool
    trace: NatTraceRecord
    trace_path: Path


def prepare_optional_nat_workflow(
    workflow_config_path: Path,
    *,
    run_dir: Path,
    input_artifact_ids: list[str],
    proposed_command_or_task: str,
    output_artifact_ids: list[str] | None = None,
    hidden_seed_ids: list[int] | None = None,
    requested_mode: NatMode | None = None,
    allow_live_execution: bool = False,
    timestamp: str | None = None,
) -> OptionalNatWorkflowResult:
    """Prepare a NAT workflow and write a trace without requiring NAT.

    ``auto`` mode falls back locally unless ``allow_live_execution`` is true and
    a NAT package is visible. ``enabled`` mode records a failed trace when live
    execution is unavailable instead of silently running local code.
    """
    config = load_nat_workflow_config(workflow_config_path)
    mode = requested_mode or config.mode
    output_ids = output_artifact_ids or ["nat_trace"]
    fallback_reason: str | None = None
    status: NatRuntimeStatus
    fallback_used = False
    live_attempted = False

    if mode == "disabled":
        status = "disabled"
        fallback_used = True
        fallback_reason = "NAT workflow disabled; local discovery path remains authoritative."
    elif mode == "auto":
        if allow_live_execution and nat_package_available():
            status = "planned"
        else:
            status = "fallback"
            fallback_used = True
            fallback_reason = (
                "NAT auto mode used local fallback; live NAT execution was not requested "
                "or the package is unavailable."
            )
    else:
        live_attempted = allow_live_execution
        if allow_live_execution and nat_package_available():
            status = "planned"
        else:
            status = "failed"
            fallback_reason = (
                "NAT enabled mode requires live NAT execution and a visible NAT package."
            )

    trace = create_nat_trace_record(
        config,
        workflow_config_path=workflow_config_path,
        agent_role=config.purpose,
        input_artifact_ids=input_artifact_ids,
        output_artifact_ids=output_ids,
        proposed_command_or_task=proposed_command_or_task,
        status=status,
        timestamp=timestamp,
        fallback_reason=fallback_reason if status == "fallback" else None,
        telemetry={
            "mode": mode,
            "fallback_used": fallback_used,
            "live_execution_attempted": live_attempted,
            "nat_package_visible": nat_package_available(),
        },
    )
    store = DiscoveryArtifactStore(run_dir)
    trace_path = write_nat_trace_record(
        store,
        config,
        trace,
        hidden_seed_ids=hidden_seed_ids or [],
    )
    return OptionalNatWorkflowResult(
        workflow_config_path=workflow_config_path,
        run_dir=run_dir,
        status=status,
        fallback_used=fallback_used,
        live_execution_attempted=live_attempted,
        trace=trace,
        trace_path=trace_path,
    )


def nat_package_available() -> bool:
    """Return whether a known NAT import target is visible without importing it."""
    return any(
        importlib.util.find_spec(module_name) is not None
        for module_name in ("nat", "nemo_agent_toolkit")
    )


__all__ = [
    "NatRuntimeStatus",
    "OptionalNatWorkflowResult",
    "nat_package_available",
    "prepare_optional_nat_workflow",
]
