"""Events emitted when judge action application blocks or resumes."""

from __future__ import annotations

from ..eventbus import AssistantEvent


class JudgeApplyBlocked(AssistantEvent):
    """Report that a judge action requires manual recovery."""

    topic = "experiments.judge-blocked"


class JudgeApplyResumed(AssistantEvent):
    """Report that a blocked judge action was manually resumed."""

    topic = "experiments.judge-resumed"
