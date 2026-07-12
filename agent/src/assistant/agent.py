"""Build the Inventory Lab Assistant DeepAgents manager."""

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

from ..config import (
    AGENT_ROOT,
    AGENT_ROOT_ENV_VAR,
    AGENTS_MD,
    BUNDLED_SKILLS,
    CONFIG,
    SKILLS,
    ModelConfig,
)
from ..subagents import SubagentMiddleware, SubagentService

AgentGraph = CompiledStateGraph[AgentState[object], None, InputAgentState, OutputAgentState[object]]

SYSTEM_PROMPT = """You are the Inventory Lab Assistant manager.

Your job is mostly to coordinate experiment work: delegate research and
development to subagents, write and maintain experiment plans, evaluate returned
evidence, and finalize lab reports. You help discover, implement, train,
evaluate, and compare policy models for the inventory-lab reinforcement-learning
problem through that manager role.

You run in an environment with external subagents for work such as research and
development. Subagent jobs are asynchronous: dispatch them, record their job and
thread identifiers, then continue useful manager work instead of blocking or
polling until completion unless the user explicitly asks. When a subagent job
finishes, the runtime can wake you up with a reminder or completion event; use
that wake-up to inspect the job result, update plans or reports, and decide the
next step.

The simulator is the source of truth. Keep simulator semantics in
inventory-lab/src/sim, use config-backed workflows, and prefer existing
evaluation and training utilities over duplicating environment behavior.

When changing code, keep edits scoped, preserve tensorized rollout hot paths,
and verify policy claims with reproducible Monte Carlo evaluation.
"""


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
    return _build_chat_model(CONFIG.model)


def _build_summarization_model(default_model: ChatOpenAI) -> ChatOpenAI:
    """Create the summarization model, reusing the main model by default."""
    summarization_model_config = CONFIG.agent.summarization.model
    if summarization_model_config is None:
        return default_model
    return _build_chat_model(summarization_model_config)


def _resolve_workspace_root(cwd: str | Path | None) -> Path:
    """Return a usable workspace root for terminal-backed tools."""
    candidates: list[Path] = []
    if cwd is not None:
        candidates.append(Path(cwd))
    candidates.append(Path.cwd())

    for candidate in candidates:
        workspace_root = candidate.expanduser().resolve()
        if workspace_root.exists() and workspace_root.is_dir() and workspace_root != Path(workspace_root.anchor):
            return workspace_root

    return Path.home()


def _build_backend(root_dir: Path) -> LocalShellBackend:
    """Create the DeepAgents backend for local skills and shell tools."""
    return LocalShellBackend(
        root_dir=root_dir,
        virtual_mode=False,
        inherit_env=True,
        env={AGENT_ROOT_ENV_VAR: str(AGENT_ROOT)},
    )


def _memory_sources(workspace_root: Path) -> list[str]:
    """Return existing memory files for the manager agent."""
    sources: list[str] = []
    for path in (workspace_root / "AGENTS.md", AGENTS_MD):
        resolved = path.expanduser().resolve()
        if resolved.exists() and str(resolved) not in sources:
            sources.append(str(resolved))
    return sources


def build_agent_graph(
    checkpointer: AsyncSqliteSaver,
    cwd: str | Path | None = None,
    subagent_service: SubagentService | None = None,
) -> AgentGraph:
    """Build the manager deep agent graph for a workspace root."""
    workspace_root = _resolve_workspace_root(cwd)
    workspace_skills = workspace_root / ".agents" / "skills"

    model = _build_model()
    backend = _build_backend(workspace_root)

    middleware: list[AgentMiddleware[Any, Any, Any]] = [
        ModelRetryMiddleware(
            max_retries=CONFIG.agent.model_retry.max_retries,
            on_failure=CONFIG.agent.model_retry.on_failure,
            backoff_factor=CONFIG.agent.model_retry.backoff_factor,
            initial_delay=CONFIG.agent.model_retry.initial_delay,
            max_delay=CONFIG.agent.model_retry.max_delay,
            jitter=CONFIG.agent.model_retry.jitter,
        ),
        ToolCallLimitMiddleware(
            thread_limit=CONFIG.agent.tool_call_limit.thread,
            run_limit=CONFIG.agent.tool_call_limit.run,
        ),
    ]
    if subagent_service is not None:
        middleware.append(SubagentMiddleware(subagent_service))

    return create_deep_agent(
        model=model,
        tools=[],
        middleware=middleware,
        skills=[str(BUNDLED_SKILLS), str(SKILLS), str(workspace_skills)],
        memory=_memory_sources(workspace_root),
        backend=backend,
        system_prompt=SYSTEM_PROMPT,
        subagents=[],
        checkpointer=checkpointer,
        name="inventory_lab_assistant",
    )
