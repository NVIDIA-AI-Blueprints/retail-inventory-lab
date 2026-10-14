"""Run isolated ACP reviews through Arena's managed subagent service."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .. import config
from ..services.experiments.models import MetricValue
from ..services.subagents import SubagentService
from ..services.subagents.models import SubagentJobStatus
from .prompts import build_judge_system_prompt


class JudgeDecision(BaseModel):
    """One validated lifecycle decision, applied by Arena rather than the agent."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    action: Literal["dispatch", "finish", "cancel", "block"]
    prompt: str | None = Field(default=None, min_length=1)
    thread_id: str | None = Field(default=None, min_length=1)
    metrics: dict[str, MetricValue] | None = None
    message: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_action(self) -> Self:
        allowed = {
            "dispatch": {"prompt", "thread_id"},
            "finish": {"metrics"},
            "cancel": set(),
            "block": {"message"},
        }[self.action]
        values = self.model_dump(exclude_none=True)
        if values.keys() - allowed - {"action"}:
            raise ValueError(f"Unexpected arguments for judge action {self.action}")
        required = {"dispatch": "prompt", "finish": "metrics", "block": "message"}.get(self.action)
        if required is not None:
            value = getattr(self, required)
            if value is None or (isinstance(value, str) and not value.strip()):
                raise ValueError(f"Judge action {self.action} requires {required}")
        return self


def parse_judge_decision(output: str) -> JudgeDecision:
    """Accept exactly one JSON decision, optionally wrapped in a JSON code fence."""
    text = output.strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[len("```json\n") : -len("\n```")]
    return JudgeDecision.model_validate_json(text)


class ACPJudge:
    """Obtain a decision in a fresh managed session for each completion/revision."""

    def __init__(self, subagents: SubagentService, *, project_root: Path = config.REPO_ROOT) -> None:
        self._subagents = subagents
        self._project_root = project_root.resolve()

    async def review(
        self,
        prompt: str,
        *,
        event_id: str,
        experiment_id: str,
        revision: int,
    ) -> JudgeDecision:
        """Reuse a persisted review result after restart; never inherit manager history."""
        # Deliberately omit experiment_id: reviewer completions must not enqueue more reviews.
        metadata: dict[str, object] = {
            "judge_event_id": event_id,
            "judge_experiment_id": experiment_id,
            "judge_revision": revision,
        }
        existing = [job for job in self._subagents.list_jobs(launch_metadata=metadata) if job.subagent == "judge"]
        if existing:
            job = existing[0]
        else:
            instructions = build_judge_system_prompt(self._project_root, config.get_config().subagents)
            job = await self._subagents.dispatch("judge", f"{instructions}\n\n{prompt}", launch_metadata=metadata)
        job = await self._subagents.wait_for_job(job.run_id)
        if job.status is not SubagentJobStatus.DONE:
            raise RuntimeError(f"ACP judge job {job.run_id} ended with {job.status.value}: {job.response or ''}")
        output = job.response or ""
        if job.response_path is not None:
            output = (self._project_root / job.response_path).read_text(encoding="utf-8")
        return parse_judge_decision(output)
