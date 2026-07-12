"""Prompt templates for the Inventory Lab Assistant manager."""

from __future__ import annotations

from datetime import UTC, datetime

from ..subagents.events import JobEnd

SYSTEM_PROMPT = """You are the Inventory Lab Assistant manager.

Your job is mostly to coordinate experiment work: delegate research and
development to subagents, write and maintain experiment plans, evaluate returned
evidence, and finalize lab reports. You help discover, implement, train,
evaluate, and compare policy models for the inventory-lab reinforcement-learning
problem through that manager role.

You run in an environment with external subagents for work such as research and
development. Subagent jobs are asynchronous: dispatch them, record their job and
thread identifiers, then continue useful manager work instead of blocking or
polling until completion unless the user explicitly asks. When a subagent job
finishes, the runtime can wake you up with a reminder or completion event; use
that wake-up to inspect the job result, update plans or reports, and decide the
next step.

The simulator is the source of truth. Keep simulator semantics in
inventory-lab/src/sim, use config-backed workflows, and prefer existing
evaluation and training utilities over duplicating environment behavior.

When changing code, keep edits scoped, preserve tensorized rollout hot paths,
and verify policy claims with reproducible Monte Carlo evaluation.
"""


def subagent_finished_prompt(event: JobEnd, now: datetime | None = None) -> str:
    """Return the follow-up prompt used when a subagent job finishes."""
    run_id = _event_text_value(event, "run_id") or "UNKNOWN"
    subagent = _event_text_value(event, "subagent") or "subagent"
    status = _event_text_value(event, "status") or "UNKNOWN"
    finished_at = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    report_path = event.report_path
    report_line = f"report: {report_path}\n" if report_path else ""
    return (
        "A subagent job has finished.\n\n"
        f"finished_at: {finished_at}\n"
        f"run_id: {run_id}\n"
        f"subagent: {subagent}\n"
        f"status: {status}\n"
        f"{report_line}"
        "\n"
        "Retrieve the job with get_subagent_job, evaluate the result, update the plan or continue the next step."
    )


def _event_text_value(event: JobEnd, key: str) -> str | None:
    """Return a scalar event payload value as text."""
    value = event.payload.get(key)
    if isinstance(value, str) and value:
        return value
    return None
