"""Build the inventory-lab policy discovery DeepAgents manager."""

from __future__ import annotations

import asyncio
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from langchain.agents.middleware.types import AgentState, InputAgentState, OutputAgentState
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from .checkpointer import build_checkpointer
from .config import AGENT_ROOT, AGENT_ROOT_ENV_VAR, BUNDLED_SKILLS, CONFIG, SKILLS
from .middleware import ToolRateLimitMiddleware

AgentGraph = CompiledStateGraph[AgentState[object], None, InputAgentState, OutputAgentState[object]]

SYSTEM_PROMPT = """You are the inventory-lab policy discovery manager.

Your job is to help discover, implement, train, evaluate, and compare policy
models for the inventory-lab reinforcement-learning problem.

The simulator is the source of truth. Keep simulator semantics in
inventory-lab/src/sim, use config-backed workflows, and prefer existing
evaluation and training utilities over duplicating environment behavior.

When changing code, keep edits scoped, preserve tensorized rollout hot paths,
and verify policy claims with reproducible Monte Carlo evaluation.
"""


def _build_model() -> ChatOpenAI:
    """Create the OpenAI-compatible chat model from agent config."""
    return ChatOpenAI(
        model=CONFIG.model.name,
        api_key=CONFIG.model.api_key_never_null,
        base_url=CONFIG.model.url,
        temperature=0,
        max_retries=CONFIG.model.max_retries,
        timeout=CONFIG.model.timeout,
    )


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


def build_agent_graph(checkpointer: AsyncSqliteSaver, cwd: str | Path | None = None) -> AgentGraph:
    """Build the manager deep agent graph for a workspace root."""
    workspace_root = _resolve_workspace_root(cwd)
    workspace_skills = workspace_root / ".agents" / "skills"
    model = _build_model()
    backend = _build_backend(workspace_root)
    return create_deep_agent(
        model=model,
        tools=[],
        middleware=[ToolRateLimitMiddleware()],
        skills=[str(BUNDLED_SKILLS), str(SKILLS), str(workspace_skills)],
        backend=backend,
        system_prompt=SYSTEM_PROMPT,
        subagents=[],
        checkpointer=checkpointer,
        name="lab_manager",
    )


async def build_agent_async(cwd: str | Path | None = None) -> AgentGraph:
    """Build the manager deep agent asynchronously."""
    checkpointer = await build_checkpointer()
    return build_agent_graph(checkpointer, cwd=cwd)


def build_agent() -> AgentGraph:
    """Build the manager deep agent synchronously."""
    return asyncio.run(build_agent_async())
