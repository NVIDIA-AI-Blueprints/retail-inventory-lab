"""Build the Inventory Agent DeepAgents manager."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRetryMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.middleware.types import AgentState, InputAgentState, OutputAgentState
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from .. import config
from ..api import APIMiddleware
from ..config import (
    AGENT_ROOT,
    AGENT_ROOT_ENV_VAR,
    AGENTS_MD,
    BUNDLED_SKILLS,
    REPO_ROOT,
    SKILLS,
    APIConfig,
    ModelConfig,
)
from ..experiments import ExperimentMiddleware, ExperimentService
from ..subagents import SubagentMiddleware, SubagentService
from .middleware import DateTimeMiddleware, EmptyModelResponseRetryMiddleware
from .prompts import SYSTEM_PROMPT

AgentGraph = CompiledStateGraph[AgentState[object], None, InputAgentState, OutputAgentState[object]]


def _build_chat_model(model_config: ModelConfig) -> ChatOpenAI:
    """Create an OpenAI-compatible chat model from config."""
    return ChatOpenAI(
        model=model_config.name,
        api_key=model_config.api_key_never_null,
        base_url=model_config.url,
        temperature=0,
        max_retries=model_config.max_retries,
        timeout=model_config.timeout,
    )


def _build_model() -> ChatOpenAI:
    """Create the OpenAI-compatible chat model from agent config."""
    return _build_chat_model(config.get_config().model)


def _build_summarization_model(default_model: ChatOpenAI) -> ChatOpenAI:
    """Create the summarization model, reusing the main model by default."""
    summarization_model_config = config.get_config().agent.summarization.model
    if summarization_model_config is None:
        return default_model
    return _build_chat_model(summarization_model_config)


def _build_backend(root_dir: Path) -> LocalShellBackend:
    """Create the DeepAgents backend for local skills and shell tools."""
    return LocalShellBackend(
        root_dir=root_dir,
        virtual_mode=False,
        inherit_env=True,
        env={AGENT_ROOT_ENV_VAR: str(AGENT_ROOT)},
    )


def _memory_sources() -> list[str]:
    """Return existing memory files for the manager agent."""
    sources: list[str] = []
    for path in (AGENTS_MD, REPO_ROOT / "AGENTS.md"):
        resolved = path.expanduser().resolve()
        if resolved.exists() and str(resolved) not in sources:
            sources.append(str(resolved))
    return sources


def _system_prompt(requested_cwd: str | Path | None) -> str:
    """Add differing client working-directory context to the system prompt."""
    if requested_cwd is None:
        return SYSTEM_PROMPT
    requested = Path(requested_cwd).expanduser().resolve()
    if requested == REPO_ROOT:
        return SYSTEM_PROMPT
    return f"""{SYSTEM_PROMPT.rstrip()}

The client requested working directory {str(requested)!r}. This assistant
process remains rooted at {str(REPO_ROOT)!r}."""


def build_agent_graph(
    checkpointer: AsyncSqliteSaver,
    cwd: str | Path | None = None,
    subagent_service: SubagentService | None = None,
    experiment_service: ExperimentService | None = None,
    api_config: APIConfig | None = None,
) -> AgentGraph:
    """Build the manager graph for the configured repository root."""
    workspace_skills = REPO_ROOT / ".agents" / "skills"
    runtime_config = config.get_config()

    model = _build_model()
    backend = _build_backend(REPO_ROOT)
    skill_sources = [str(BUNDLED_SKILLS), str(SKILLS)]
    if workspace_skills.is_dir():
        skill_sources.append(str(workspace_skills))

    middleware: list[AgentMiddleware[Any, Any, Any]] = [
        DateTimeMiddleware(),
        EmptyModelResponseRetryMiddleware(max_retries=runtime_config.model.empty_response_retries),
        ModelRetryMiddleware(
            max_retries=runtime_config.agent.model_retry.max_retries,
            on_failure=runtime_config.agent.model_retry.on_failure,
            backoff_factor=runtime_config.agent.model_retry.backoff_factor,
            initial_delay=runtime_config.agent.model_retry.initial_delay,
            max_delay=runtime_config.agent.model_retry.max_delay,
            jitter=runtime_config.agent.model_retry.jitter,
        ),
        ToolCallLimitMiddleware(
            thread_limit=runtime_config.agent.tool_call_limit.thread,
            run_limit=runtime_config.agent.tool_call_limit.run,
        ),
    ]
    if experiment_service is not None:
        middleware.append(ExperimentMiddleware(experiment_service))
    if subagent_service is not None:
        middleware.append(SubagentMiddleware(subagent_service))
    if api_config is not None:
        middleware.append(APIMiddleware(api_config))

    return create_deep_agent(
        model=model,
        tools=[],
        middleware=middleware,
        skills=skill_sources,
        memory=_memory_sources(),
        backend=backend,
        system_prompt=_system_prompt(cwd),
        subagents=[],
        checkpointer=checkpointer,
        name="inventory_agent",
    )
