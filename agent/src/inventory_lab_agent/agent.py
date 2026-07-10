"""Build the inventory-lab policy discovery DeepAgents manager."""

from __future__ import annotations

import asyncio

from deepagents import create_deep_agent
from langchain.agents.middleware.types import AgentState, InputAgentState, OutputAgentState
from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph

from .checkpointer import build_checkpointer
from .config import CONFIG

AgentGraph = CompiledStateGraph[AgentState[object], None, InputAgentState, OutputAgentState[object]]

SYSTEM_PROMPT = """You are the inventory-lab policy discovery manager.

Your job is to help discover, implement, train, evaluate, and compare policy
models for the inventory-lab reinforcement-learning problem.

The simulator is the source of truth. Keep simulator semantics in
inventory-lab/src/inventory_lab/sim, use config-backed workflows, and prefer existing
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


async def build_agent_async() -> AgentGraph:
    """Build the manager deep agent asynchronously."""
    checkpointer = await build_checkpointer()
    return create_deep_agent(
        model=_build_model(),
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        subagents=[],
        checkpointer=checkpointer,
        name="lab_manager",
    )


def build_agent() -> AgentGraph:
    """Build the manager deep agent synchronously."""
    return asyncio.run(build_agent_async())
