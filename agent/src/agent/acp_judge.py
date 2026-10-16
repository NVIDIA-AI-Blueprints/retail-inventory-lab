# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the existing judge workflow through managed ACP sessions."""

from __future__ import annotations

from pathlib import Path

from .. import config
from ..services.subagents import SubagentService
from ..services.subagents.models import SubagentJobStatus
from .judge import JUDGE_LIFECYCLE_TOOL_NAMES
from .prompts import build_judge_system_prompt


class ACPJudge:
    """Run each completion/revision in a fresh judge session using Arena MCP."""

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
    ) -> str:
        """Reuse a completed review after restart without inheriting manager history."""
        # Omit ordinary experiment routing: reviewer completions must not enqueue more reviews.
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
            tools = ", ".join(sorted(JUDGE_LIFECYCLE_TOOL_NAMES | {"list_experiment_metrics"}))
            restriction = (
                "You are the judge worker. Use only the arena_judge MCP connection and only these MCP tools: "
                f"{tools}. Do not use other MCP tools. "
                "If read_file is unavailable, read the plan and report with native read-only file tools. "
                "Do not edit project files."
            )
            job = await self._subagents.dispatch(
                "judge", f"{instructions}\n\n{restriction}\n\n{prompt}", launch_metadata=metadata
            )
        job = await self._subagents.wait_for_job(job.run_id)
        if job.status is not SubagentJobStatus.DONE:
            raise RuntimeError(f"ACP judge job {job.run_id} ended with {job.status.value}: {job.response or ''}")
        if job.response_path is not None:
            return (self._project_root / job.response_path).read_text(encoding="utf-8")
        return job.response or ""
