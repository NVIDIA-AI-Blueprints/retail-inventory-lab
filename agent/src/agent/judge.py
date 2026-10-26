# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the isolated judges for experiment progression decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias, cast

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends.filesystem import FilesystemBackend
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.types import AgentState, InputAgentState, OutputAgentState
from langchain.mcp import MCPAdapter
from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph  # pyright: ignore[reportMissingTypeStubs]
from openai import DefaultAsyncHttpxClient, DefaultHttpxClient

from .. import config
from ..services.subagents import SubagentJobStatus, SubagentService
from .middleware import DateTimeMiddleware, MutationLimitsMiddleware, ToolFilterMiddleware
from .prompts import build_judge_system_prompt

JudgeGraph: TypeAlias = CompiledStateGraph[AgentState[None], None, InputAgentState, OutputAgentState[None]]
JUDGE_LIFECYCLE_TOOL_NAMES = frozenset(
    {
        "dispatch_experiment_development",
        "finish_experiment",
        "cancel_experiment",
        "block_experiment",
    }
)
JUDGE_READ_ONLY_TOOL_NAMES = frozenset({"list_experiment_metrics", "ls", "read_file", "glob", "grep"})


def _normalize_error_response(response: Any) -> None:
    """Let the SDK handle provider errors embedded in an HTTP 200 JSON body."""
    content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
    if response.status_code != 200 or content_type != "application/json":
        return
    response.read()
    try:
        body = response.json()
    except ValueError:
        return
    error = body.get("error") if isinstance(body, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    if isinstance(code, int) and 400 <= code < 600:
        response.status_code = code


async def _normalize_error_response_async(response: Any) -> None:
    """Read asynchronous JSON responses before applying the same normalization."""
    content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
    if response.status_code != 200 or content_type != "application/json":
        return
    await response.aread()
    _normalize_error_response(response)


async def build_judge_graph(
    mcp_server_url: str,
    cwd: str | Path | None = None,
) -> JudgeGraph:
    """Build the isolated experiment judge graph."""
    register_harness_profile(
        "openai",
        HarnessProfile(
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )

    # load configuration
    runtime_config = config.get_config()

    # Discover all Arena tools and constrain model visibility separately.
    tools = await MCPAdapter(mcp_server_url).list_tools()

    # Load the model.
    model_config = cast(config.ModelConfig, runtime_config.judge.model)
    model = ChatOpenAI(
        model=model_config.name,
        api_key=model_config.api_key_never_null,
        base_url=model_config.url,
        temperature=model_config.temperature,
        max_retries=model_config.max_retries,
        timeout=model_config.timeout,
        http_client=DefaultHttpxClient(event_hooks={"response": [_normalize_error_response]}),
        http_async_client=DefaultAsyncHttpxClient(event_hooks={"response": [_normalize_error_response_async]}),
    )

    # Load the filesystem backend.
    project_root = config.REPO_ROOT.resolve()
    backend = FilesystemBackend(root_dir=project_root, virtual_mode=False)

    # Add runtime context while limiting DeepAgents' built-ins to read access.
    middleware = (
        DateTimeMiddleware(),
        ToolCallLimitMiddleware(run_limit=runtime_config.judge.tool_call_limit),
        MutationLimitsMiddleware(tools, min_calls=1, max_calls=1),
        ToolFilterMiddleware(JUDGE_LIFECYCLE_TOOL_NAMES | JUDGE_READ_ONLY_TOOL_NAMES),
    )

    # DeepAgents cannot infer one state type for heterogeneous middleware schemas.
    return create_deep_agent(  # type: ignore[misc]
        model=model,
        tools=tools,
        middleware=middleware,  # pyright: ignore[reportArgumentType]
        backend=backend,
        system_prompt=build_judge_system_prompt(
            project_root,
            runtime_config.subagents,
            cwd,
        ),
        subagents=[],
        name="inventory_judge",
    )


class ACPJudge:
    """Review each judge item in a fresh session of the ACP judge backend."""

    def __init__(self, subagents: SubagentService) -> None:
        self._subagents: SubagentService = subagents

    async def review(self, prompt: str) -> str:
        """Run one review and return the judge's final response."""
        instructions = build_judge_system_prompt(config.REPO_ROOT, config.get_config().subagents)
        # Without experiment routing metadata, review completions do not enqueue more reviews.
        job = await self._subagents.dispatch("judge", f"{instructions}\n\n{prompt}")
        job = await self._subagents.wait_for_job(job.run_id)
        if job.status is not SubagentJobStatus.DONE:
            raise RuntimeError(f"ACP judge job {job.run_id} ended with {job.status.value}: {job.response or ''}")
        return job.response or ""
