"""ACP-backed subagent runtime abstractions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ...config import ACPSubagentConfig
from ..models import SubagentJobStatus
from .protocol import SubagentNotConnectedError, SubagentStatus, SubagentTurnResult

STEER_PROMPT_PREFIX = "Steering instruction:"


@dataclass(frozen=True, slots=True)
class ACPSubagentBackend:
    """Backend for a command-launched ACP subagent."""

    name: str
    config: ACPSubagentConfig
    description: str

    @property
    def type(self) -> Literal["acp"]:
        """Return the configured backend type."""
        return self.config.type

    @property
    def command(self) -> str:
        """Return the ACP launch command."""
        return self.config.command

    @property
    def args(self) -> tuple[str, ...]:
        """Return ACP launch arguments."""
        return tuple(self.config.args)

    @property
    def env(self) -> tuple[str, ...]:
        """Return environment variable names to pass through."""
        return tuple(self.config.env)

    async def new(self) -> str:
        """Start a new ACP session and return its thread ID."""
        raise SubagentNotConnectedError(f"ACP backend '{self.name}' has no running process")

    async def resume(self, thread_id: str) -> str:
        """Resume an ACP session and return its thread ID."""
        raise SubagentNotConnectedError(f"ACP backend '{self.name}' has no running process")

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Send an ACP prompt and return when a response is received."""
        raise SubagentNotConnectedError(f"ACP backend '{self.name}' has no running process")

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Return the current ACP job status for a thread."""
        raise SubagentNotConnectedError(f"ACP backend '{self.name}' has no running process")

    def active_remote_job_id(self, thread_id: str) -> str | None:
        """Return the active ACP remote job ID for a thread when connected."""
        raise SubagentNotConnectedError(f"ACP backend '{self.name}' has no running process")

    async def remote_job_status(self, remote_job_id: str) -> SubagentJobStatus:
        """Return the status of a durable ACP job."""
        raise SubagentNotConnectedError(f"ACP backend '{self.name}' has no running process")

    async def remote_job_result(self, thread_id: str, remote_job_id: str) -> SubagentTurnResult:
        """Return the final result for a durable ACP job."""
        raise SubagentNotConnectedError(f"ACP backend '{self.name}' has no running process")

    async def cancel_remote_job(self, remote_job_id: str) -> None:
        """Cancel a durable ACP job."""
        raise SubagentNotConnectedError(f"ACP backend '{self.name}' has no running process")

    async def stop(self, thread_id: str) -> None:
        """Interrupt a running ACP turn."""
        raise SubagentNotConnectedError(f"ACP backend '{self.name}' has no running process")

    async def close(self) -> None:
        """Close the ACP subprocess when one is running."""

    def status(self) -> SubagentStatus:
        """Return the current ACP backend status."""
        return SubagentStatus(
            name=self.name,
            type=self.type,
            state="idle",
            detail="ACP process is not connected",
        )

    async def steer(self, thread_id: str, message: str) -> None:
        """Interrupt the current turn and send steering guidance without waiting."""
        await self.stop(thread_id)
        # Once ACP process handling is wired, this should submit the steering
        # prompt and replace the watched turn for any pending prompt waiter.
        _steer_prompt = f"{STEER_PROMPT_PREFIX}\n{message}"
