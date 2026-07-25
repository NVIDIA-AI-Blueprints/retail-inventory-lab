"""Build the Inventory Agent DeepAgents manager."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend
from langchain.agents.middleware.types import AgentState, InputAgentState, OutputAgentState
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StreamableHttpConnection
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
from .backends import build_agent_backend
from .disk_access_rules import create_disk_access_rules
from .middleware import create_core_middleware
from .model import build_chat_model
from .prompts import build_manager_system_prompt

AgentGraph = CompiledStateGraph[AgentState[object], None, InputAgentState, OutputAgentState[object]]
ManagerGraphFactory = Callable[[str | Path], AgentGraph]


async def build_manager_factory(
    checkpointer: AsyncSqliteSaver,
    api_config: APIConfig,
) -> ManagerGraphFactory:
    """Connect to Arena and return a workspace-aware manager graph factory.

    MCP tool discovery is asynchronous, while ACP creates a graph synchronously
    for each session's workspace. The factory bridges those two lifecycle needs.
    """
    client_host = "127.0.0.1" if api_config.host in {"0.0.0.0", "::", "[::]"} else api_config.host
    if ":" in client_host and not client_host.startswith("["):
        client_host = f"[{client_host}]"
    connection = StreamableHttpConnection(
        transport="streamable_http",
        url=f"http://{client_host}:{api_config.port}/mcp",
    )
    client = MultiServerMCPClient({"arena": connection})
    try:
        tools = await client.get_tools(server_name="arena")
    except Exception as error:
        raise RuntimeError(
            f"Unable to connect to the Arena MCP server at {connection['url']}. "
            "Start it from the project directory with `inventory-agent arena start`."
        ) from error

    def build(cwd: str | Path) -> AgentGraph:
        return build_agent_graph(
            checkpointer,
            cwd=cwd,
            tools=tools,
            api_config=api_config,
        )

    return build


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
    tools: Sequence[BaseTool] = (),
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

    # create the agent
    return create_deep_agent(
        model=model,
        tools=list(tools),
        middleware=middleware,
        skills=skill_sources,
        memory=_memory_sources(),
        backend=backend,
        system_prompt=build_manager_system_prompt(
            runtime_config.subagents,
            api_config,
        ),
        subagents=[],
        checkpointer=checkpointer,
        name="inventory_agent",
    )
