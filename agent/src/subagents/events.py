"""Subagent service events."""

from ..utilities import nested_get
from ..utilities.eventbus import AssistantEvent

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
    def report_path(self) -> str | None:
        """Return the persisted report path when this event has one."""
        report_path = self.payload.get("report_path")
        if not isinstance(report_path, str) or not report_path:
            return None
        return report_path


class JobQueue(SubagentEvent):
    """A subagent job was queued."""

    topic = f"{_EVENT_DOMAIN}.job-queue"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        return f"{_event_text_value(self, 'subagent', 'subagent')} subagent job queued{_job_fragment(self)}."


class JobEnd(SubagentEvent):
    """A subagent job reached a terminal state."""

    topic = f"{_EVENT_DOMAIN}.job-end"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        status = _event_text_value(self, "status", None)
        status_fragment = f" with status {status}" if status else ""
        report_path = self.report_path
        report_fragment = f" Report: {report_path}." if report_path else ""
        return (
            f"{_event_text_value(self, 'subagent', 'subagent')} subagent job finished"
            f"{_job_fragment(self)}{status_fragment}.{report_fragment}"
        )


class JobStart(SubagentEvent):
    """A subagent job started running."""

    topic = f"{_EVENT_DOMAIN}.job-start"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        return f"{_event_text_value(self, 'subagent', 'subagent')} subagent job started{_job_fragment(self)}."


class JobStop(SubagentEvent):
    """A subagent job was asked to stop."""

    topic = f"{_EVENT_DOMAIN}.job-stop"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        thread_id = _event_text_value(self, "thread_id", None)
        thread_fragment = f" for thread {thread_id}" if thread_id else ""
        return f"{_event_text_value(self, 'subagent', 'subagent')} subagent job stopped{thread_fragment}."


class Stop(SubagentEvent):
    """The Subagents Service has stopped."""

    topic = f"{_EVENT_DOMAIN}.stop"


def _event_text_value(event: AssistantEvent, key: str, default: str | None) -> str | None:
    """Return a scalar event payload value as text."""
    value = event.payload.get(key)
    if isinstance(value, str) and value:
        return value
    return default


def _job_fragment(event: AssistantEvent) -> str:
    """Return a parenthetical job id fragment."""
    run_id = _event_text_value(event, "run_id", None)
    return f" ({run_id})" if run_id else ""
