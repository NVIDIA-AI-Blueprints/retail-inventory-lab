"""Subagent service events."""

from ...helpers import nested_get
from ..eventbus import AssistantEvent

_EVENT_DOMAIN = "subagents"
ASSISTANT_THREAD_ID_METADATA_KEY = "assistant_thread_id"
ASSISTANT_WORKSPACE_ROOT_METADATA_KEY = "assistant_workspace_root"


class SubagentEvent(AssistantEvent):
    """Base class for subagent service events."""

    @property
    def assistant_thread_id(self) -> str | None:
        """Return the manager assistant thread id when this event is routable."""
        assistant_thread_id = nested_get(self.payload, ("launch_metadata", ASSISTANT_THREAD_ID_METADATA_KEY))
        if not isinstance(assistant_thread_id, str) or not assistant_thread_id:
            return None
        return assistant_thread_id

    @property
    def assistant_workspace_root(self) -> str | None:
        """Return the manager workspace root when this event is routable."""
        workspace_root = nested_get(
            self.payload,
            ("launch_metadata", ASSISTANT_WORKSPACE_ROOT_METADATA_KEY),
        )
        if not isinstance(workspace_root, str) or not workspace_root:
            return None
        return workspace_root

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
