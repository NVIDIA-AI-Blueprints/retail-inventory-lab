"""Build the Inventory Agent DeepAgents manager."""

from __future__ import annotations

import os
from pathlib import Path

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend
from langchain.agents.middleware.types import AgentState, InputAgentState, OutputAgentState
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from .. import config
from ..config import (
    AGENT_ROOT,
    AGENT_ROOT_ENV_VAR,
    AGENTS_MD,
    BUNDLED_SKILLS,
    REPO_ROOT,
    SKILLS,
    APIConfig,
    SandboxConfig,
)
from ..services.api import APIMiddleware
from ..services.experiments import ExperimentService
from ..services.experiments.middleware import create_experiment_middleware
from ..services.inbox import JudgeInboxService
from ..services.inbox.middleware import JudgeInboxToolsMiddleware
from ..services.subagents import SubagentService
from .backends import build_agent_backend
from .disk_access_rules import create_disk_access_rules
from .middleware import create_core_middleware
from .model import build_chat_model
from .prompts import SYSTEM_PROMPT

AgentGraph = CompiledStateGraph[AgentState[object], None, InputAgentState, OutputAgentState[object]]


def _build_model() -> ChatOpenAI:
    """Create the OpenAI-compatible chat model from agent config."""
    return build_chat_model(config.get_config().model)


def build_manager_backend(root_dir: Path, sandbox_config: SandboxConfig) -> CompositeBackend:
    """Supply manager-owned paths and environment to the backend factory."""
    sandbox_state = config.PROJECT_STATE_ROOT / "sandbox"
    sandbox_tmp = sandbox_state / "tmp"
    sandbox_uv_cache = sandbox_state / "uv-cache"
    access = create_disk_access_rules(
        workspace=root_dir,
        agent_root=AGENT_ROOT,
        installed_skills=BUNDLED_SKILLS,
        sandbox_state=sandbox_state,
        sandbox_config=sandbox_config,
    )
    shell_env = {
        **os.environ,
        AGENT_ROOT_ENV_VAR: str(AGENT_ROOT),
    }
    if access.git_config is not None:
        shell_env["GIT_CONFIG_GLOBAL"] = str(access.git_config)
    if access.user_config is not None:
        shell_env["XDG_CONFIG_HOME"] = str(access.user_config)

    return build_agent_backend(
        workspace=root_dir,
        sandbox_state=sandbox_state,
        tmp_dir=sandbox_tmp,
        uv_cache_dir=sandbox_uv_cache,
        readable_roots=access.read_only,
        writable_roots=access.read_write,
        shell_env=shell_env,
    )


def _memory_sources() -> list[str]:
    """Return existing memory files for the manager agent."""
    sources: list[str] = []
    for path in (AGENTS_MD, REPO_ROOT / "AGENTS.md"):
        resolved = path.expanduser().resolve()
        if resolved.exists() and str(resolved) not in sources:
            sources.append(str(resolved))
    return sources


def build_agent_graph(
    checkpointer: AsyncSqliteSaver,
    cwd: str | Path | None = None,
    subagent_service: SubagentService | None = None,
    experiment_service: ExperimentService | None = None,
    judge_inbox_service: JudgeInboxService | None = None,
    api_config: APIConfig | None = None,
) -> AgentGraph:
    """Build the manager graph for the configured repository root."""
    # Keep the manager on Inventory Agent's durable workflow instead of
    # DeepAgents' ephemeral subagent and todo-list orchestration.
    register_harness_profile(
        "openai",
        HarnessProfile(
            excluded_middleware=frozenset({"TodoListMiddleware"}),
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )

    # load configuration
    runtime_config = config.get_config()

    # load model and agent's backend (shell + file system)
    model = _build_model()
    backend = build_manager_backend(REPO_ROOT, runtime_config.agent.sandbox)

    # include necessary skills
    skill_sources = [str(BUNDLED_SKILLS), str(SKILLS)]
    workspace_skills = REPO_ROOT / ".agents" / "skills"
    if workspace_skills.is_dir():
        skill_sources.append(str(workspace_skills))

    # mutate the agent with middleware
    middleware = create_core_middleware(REPO_ROOT, runtime_config.model, runtime_config.agent)
    if experiment_service is not None and subagent_service is not None:
        middleware.extend(
            create_experiment_middleware(
                experiment_service,
                subagent_service,
                read_only=False,
            )
        )
    if judge_inbox_service is not None:
        middleware.append(JudgeInboxToolsMiddleware(judge_inbox_service))
    if api_config is not None:
        middleware.append(APIMiddleware(api_config))

    # create the agent
    return create_deep_agent(
        model=model,
        tools=[],
        middleware=middleware,
        skills=skill_sources,
        memory=_memory_sources(),
        backend=backend,
        system_prompt=SYSTEM_PROMPT,
        subagents=[],
        checkpointer=checkpointer,
        name="inventory_agent",
    )
