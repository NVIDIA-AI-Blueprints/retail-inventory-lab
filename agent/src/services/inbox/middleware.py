"""Manager tools for inspecting and resuming blocked judge work."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.tools import BaseTool, tool

from ...helpers import append_system_text, tool_response_json
from .service import JudgeInboxService

_JUDGE_INBOX_SYSTEM_PROMPT = (
    "## Judge Inbox Recovery\n\n"
    "A subagent task may be blocked because the judge requests user attention or because "
    "judge processing encounters an unexpected error. A block may stop experiment progress, "
    "but it does not necessarily mean the entire experiment is blocked or failed.\n\n"
    "Blocked work usually requires user intervention. Help identify the needed intervention, "
    "but do not perform remediation unless the user asks. The manager is responsible for "
    "coordinating recovery and unblocking the work.\n\n"
    "The user may describe this as unblocking the experiment, task, subagent, or judging. "
    "Treat all of those terms as this judge-inbox recovery mechanism without correcting the user.\n\n"
    "- Use `list_blocked_judge_items` to inspect judge-requested blocks and processing errors.\n"
    "- After the reported cause is resolved, use `resume_judge_item`.\n"
    "- Error blocks retain durable progress and retry the interrupted boundary. "
    "Judge-requested blocks return the completion to the judge for a fresh decision."
)


class JudgeInboxToolsMiddleware(AgentMiddleware):
    """Expose narrow blocked-work controls to the manager agent."""

    def __init__(self, service: JudgeInboxService) -> None:
        self.tools = _build_judge_inbox_tools(service)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Tell the manager how to recover blocked judge work."""
        return await handler(
            request.override(
                system_message=append_system_text(request.system_message, _JUDGE_INBOX_SYSTEM_PROMPT),
            )
        )


def _build_judge_inbox_tools(service: JudgeInboxService) -> list[BaseTool]:
    """Build manager tools backed by the judge inbox owner."""

    @tool("list_blocked_judge_items")
    async def list_blocked_judge_items(experiment_id: str | None = None) -> str:
        """List blocked judge actions, optionally for one experiment."""
        return tool_response_json([item.model_dump(mode="json") for item in service.list_blocked(experiment_id)])

    @tool("resume_judge_item")
    async def resume_judge_item(event_id: str) -> str:
        """Retry a blocked judge item after its reported cause has been fixed."""
        try:
            item = service.resume(event_id)
        except (KeyError, ValueError) as error:
            return tool_response_json({"error": str(error), "event_id": event_id})
        return tool_response_json(item.model_dump(mode="json"))

    return [list_blocked_judge_items, resume_judge_item]
