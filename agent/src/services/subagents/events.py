"""Subagent service events."""

from ..eventbus import AssistantEvent

_EVENT_DOMAIN = "subagents"


class SubagentEvent(AssistantEvent):
    """Base class for subagent service events."""

    @property
    def response_path(self) -> str | None:
        """Return the persisted response path when this event has one."""
        response_path = self.payload.get("response_path")
        if not isinstance(response_path, str) or not response_path:
            return None
        return response_path


class JobScheduled(SubagentEvent):
    """A subagent job was scheduled."""

    topic = f"{_EVENT_DOMAIN}.job-scheduled"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        return f"{self.text_value('subagent', 'subagent')} subagent job scheduled{_job_fragment(self)}."


class JobEnd(SubagentEvent):
    """A subagent job reached a terminal state."""

    topic = f"{_EVENT_DOMAIN}.job-end"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        status = self.text_value("status")
        status_fragment = f" with status {status}" if status else ""
        response_path = self.response_path
        response_fragment = f" Response: {response_path}." if response_path else ""
        return (
            f"{self.text_value('subagent', 'subagent')} subagent job finished"
            f"{_job_fragment(self)}{status_fragment}.{response_fragment}"
        )


class JobStart(SubagentEvent):
    """A subagent job started running."""

    topic = f"{_EVENT_DOMAIN}.job-start"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        return f"{self.text_value('subagent', 'subagent')} subagent job started{_job_fragment(self)}."


class JobActivity(SubagentEvent):
    """A subagent emitted live activity for an active job."""

    topic = f"{_EVENT_DOMAIN}.activity"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        return f"Subagent activity received{_job_fragment(self)}."


class JobStop(SubagentEvent):
    """A subagent job was asked to stop."""

    topic = f"{_EVENT_DOMAIN}.job-stop"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        thread_id = self.text_value("thread_id")
        thread_fragment = f" for thread {thread_id}" if thread_id else ""
        return f"{self.text_value('subagent', 'subagent')} subagent job stopped{thread_fragment}."


class Stop(SubagentEvent):
    """The subagent service has stopped."""

    topic = f"{_EVENT_DOMAIN}.stop"


def _job_fragment(event: AssistantEvent) -> str:
    """Return a parenthetical job id fragment."""
    run_id = event.text_value("run_id")
    return f" ({run_id})" if run_id else ""
