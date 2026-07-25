"""Tests for DeepAgents manager construction."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.language_models.fake_chat_models import FakeChatModel
from langchain_core.tools import BaseTool

from inventory_agent.agent import manager
from inventory_agent.agent.disk_access_rules import DiskAccessRules
from inventory_agent.agent.middleware import DateTimeMiddleware, EmptyModelResponseRetryMiddleware
from inventory_agent.config import APIConfig, ModelConfig, SandboxConfig


def test_build_chat_model_uses_configured_options() -> None:
    """The chat model receives its configured sampling and retry options."""
    model = manager.build_chat_model(
        ModelConfig(
            url="http://localhost:11434/v1",
            name="test-model",
            temperature=0.6,
            max_retries=7,
        )
    )

    assert model.temperature == 0.6
    assert model.max_retries == 7


def test_build_agent_graph_wires_deep_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_agent_graph passes the configured model and checkpointer to DeepAgents."""
    model = FakeChatModel()
    backend = object()
    checkpointer = object()
    graph = object()
    captured: dict[str, object] = {}
    captured_backend: dict[str, object] = {}
    registered_profiles: list[tuple[str, object]] = []

    def fake_create_deep_agent(**kwargs: object) -> object:
        captured.update(kwargs)
        return graph

    def fake_build_backend(root_dir: object, sandbox_config: object) -> object:
        captured_backend["root_dir"] = root_dir
        captured_backend["sandbox_config"] = sandbox_config
        return backend

    monkeypatch.setattr(manager, "_build_model", lambda: model)
    monkeypatch.setattr(manager, "build_manager_backend", fake_build_backend)
    monkeypatch.setattr(manager, "create_deep_agent", fake_create_deep_agent)
    monkeypatch.setattr(
        manager,
        "register_harness_profile",
        lambda key, profile: registered_profiles.append((key, profile)),
    )

    result = manager.build_agent_graph(checkpointer, cwd="/")

    assert result is graph
    assert registered_profiles[0][0] == "openai"
    profile = registered_profiles[0][1]
    assert isinstance(profile, manager.HarnessProfile)
    assert profile.excluded_middleware == frozenset({"TodoListMiddleware"})
    assert profile.general_purpose_subagent == manager.GeneralPurposeSubagentProfile(enabled=False)
    assert captured["model"] is model
    assert captured["backend"] is backend
    assert captured["checkpointer"] is checkpointer
    assert captured["tools"] == []
    assert len(captured["middleware"]) == 3
    assert isinstance(captured["middleware"][0], DateTimeMiddleware)
    empty_response_middleware = captured["middleware"][1]
    assert isinstance(empty_response_middleware, EmptyModelResponseRetryMiddleware)
    runtime_config = manager.config.get_config()
    assert empty_response_middleware.max_retries == runtime_config.model.empty_response_retries
    tool_limit_middleware = captured["middleware"][2]
    assert isinstance(tool_limit_middleware, ToolCallLimitMiddleware)
    assert tool_limit_middleware.thread_limit is None
    assert tool_limit_middleware.run_limit == runtime_config.agent.tool_call_limit
    assert captured["subagents"] == []
    assert captured["name"] == "inventory_agent"
    assert captured["system_prompt"].startswith("# Inventory Agent Manager")
    normalized_system_prompt = " ".join(str(captured["system_prompt"]).split())
    assert "primary purpose is to help the user design and run experiments" in normalized_system_prompt
    assert "inside the Inventory Lab inventory simulator" in normalized_system_prompt
    assert "https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab" in captured["system_prompt"]
    for resource_path in (
        "inventory-lab/configs",
        "docs/lab",
        "inventory-lab/examples",
    ):
        assert (
            f"https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab/tree/main/{resource_path}"
            in captured["system_prompt"]
        )
    assert "torch-native, Gymnasium-compatible simulator" in normalized_system_prompt
    assert "train learned models, use NVIDIA cuOpt" in normalized_system_prompt
    assert "build heuristic controllers" in normalized_system_prompt
    assert "produces a requested shipment quantity for every eligible edge/SKU action" in normalized_system_prompt
    assert "Prefer PyTorch, TorchRL, and Gymnasium" in normalized_system_prompt
    assert "Warren B. Powell's Sequential Decision Analytics framework" in normalized_system_prompt
    assert "policy function approximations (PFA)" in normalized_system_prompt
    assert "cost function approximations (CFA)" in normalized_system_prompt
    assert "value function approximations (VFA)" in normalized_system_prompt
    assert "direct lookahead policies (LA)" in normalized_system_prompt
    assert "reinforcement learning is one possible method, not the default" in normalized_system_prompt
    assert "Python environment managed by `uv`" in normalized_system_prompt
    assert "`inventory-lab` preinstalled" in normalized_system_prompt
    assert "do not create or activate another environment" in normalized_system_prompt
    assert "## Sandboxed Environment" in captured["system_prompt"]
    assert "platform sandbox with network access" in normalized_system_prompt
    assert "current project workspace, including its `.venv`, is read/write" in normalized_system_prompt
    assert "user's `~/.config` is read/write" in normalized_system_prompt
    assert "`~/.gitconfig`" in captured["system_prompt"]
    assert "private `HOME`, temporary files, uv cache, and large tool results" in normalized_system_prompt
    assert "Other host paths and sibling projects are inaccessible" in normalized_system_prompt
    assert "identical absolute paths inside and outside the sandbox" in normalized_system_prompt
    assert "cd <PROJECT_DIR>; inventory-agent sandbox" in captured["system_prompt"]
    assert "especially to authenticate the agent to a service" in normalized_system_prompt
    assert "never ask them to send secret values through chat" in normalized_system_prompt
    for responsibility in ("Plan", "Start", "Observe", "Recover"):
        assert f"**{responsibility}:**" in captured["system_prompt"]
    assert "The workflow and ownership rules below are authoritative" in normalized_system_prompt
    assert "Dispatch exactly one initial job" in normalized_system_prompt
    assert "Return control to the user immediately without waiting or polling" in normalized_system_prompt
    assert "After each worker job completes, the judge evaluates its persisted result" in normalized_system_prompt
    assert "Owning services apply that action" in normalized_system_prompt
    assert "dispatching research or development, completing the experiment, or blocking work" in (
        normalized_system_prompt
    )
    assert "repeat this cycle without manager involvement" in normalized_system_prompt
    assert "Resume blocked work only after its cause is resolved" in normalized_system_prompt
    assert "```mermaid" in captured["system_prompt"]
    assert "judge -- Select next action --> pipeline" in captured["system_prompt"]
    assert "pipeline -- More research --> researcher" in captured["system_prompt"]
    assert "pipeline -- More development --> developer" in captured["system_prompt"]
    assert "pipeline -- Intervention needed --> blocked" in captured["system_prompt"]
    assert "full repository, filesystem, shell, and diagnostic capabilities" in normalized_system_prompt
    assert "when the user asks for direct assistance" in normalized_system_prompt
    assert "silently take over work owned by an experiment worker or the judge" in normalized_system_prompt
    assert "failed or non-substantive output" in normalized_system_prompt
    assert "Never call a configured research assistant directly" in normalized_system_prompt
    assert "bypass the experiment service" in normalized_system_prompt
    assert "Treat every research assistant as isolated" in normalized_system_prompt
    assert "AI-Q" not in captured["system_prompt"]
    assert "AIQ" not in captured["system_prompt"]
    assert "every research prompt must be self-contained" in normalized_system_prompt
    assert "never refer to file paths" in normalized_system_prompt
    assert "Research depth: <shallow or deep>" in normalized_system_prompt
    assert "Research these topics:" in normalized_system_prompt
    assert "Write a report covering:" in normalized_system_prompt
    assert "Include these sections:" in normalized_system_prompt
    assert "Do not add a preamble" in normalized_system_prompt
    assert "access or tool instructions" in normalized_system_prompt
    assert "Never edit experiment or subagent SQLite state directly" in captured["system_prompt"]
    assert "## Workspace Structure" in captured["system_prompt"]
    assert "`configs/`: project-owned experiment and policy configuration" in normalized_system_prompt
    assert "`src/`: experiment implementations" in normalized_system_prompt
    assert "`reports/`: shared research reports" in normalized_system_prompt
    assert "`plans/`: experiment plans" in normalized_system_prompt
    assert "`runs/`: generated experiment results" in normalized_system_prompt
    assert "`AGENTS.md`: durable project instructions" in normalized_system_prompt
    assert "`.agents/skills/`: reusable project-specific skills" in normalized_system_prompt
    assert "## Judge Inbox Recovery" in captured["system_prompt"]
    assert "list_blocked_judge_items" in captured["system_prompt"]
    assert "resume_judge_item" in captured["system_prompt"]
    assert captured_backend["root_dir"] == manager.REPO_ROOT
    assert captured["skills"] == [
        str(manager.BUNDLED_SKILLS),
        str(manager.SKILLS),
    ]
    assert captured["system_prompt"] == manager.build_manager_system_prompt(runtime_config.subagents)


def test_build_agent_graph_uses_configured_repo_without_adding_requested_cwd_to_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The backend stays repo-rooted without adding the client cwd to the prompt."""
    model = FakeChatModel()
    backend = object()
    checkpointer = object()
    graph = object()
    repo_root = tmp_path / "repo"
    requested_cwd = tmp_path / "requested"
    captured_backend: dict[str, object] = {}
    captured: dict[str, object] = {}

    def fake_build_backend(root_dir: object, sandbox_config: object) -> object:
        captured_backend["root_dir"] = root_dir
        captured_backend["sandbox_config"] = sandbox_config
        return backend

    monkeypatch.setattr(manager, "_build_model", lambda: model)
    monkeypatch.setattr(manager, "build_manager_backend", fake_build_backend)
    monkeypatch.setattr(manager, "REPO_ROOT", repo_root)
    monkeypatch.setattr(manager, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or graph)

    assert manager.build_agent_graph(checkpointer, cwd=requested_cwd) is graph
    assert captured_backend["root_dir"] == repo_root
    assert captured["system_prompt"] == manager.build_manager_system_prompt(manager.config.get_config().subagents)
    assert captured["skills"] == [str(manager.BUNDLED_SKILLS), str(manager.SKILLS)]


def test_build_agent_graph_includes_existing_workspace_skills(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Existing project skills are included in the manager's skill sources."""
    workspace_skills = tmp_path / ".agents" / "skills"
    workspace_skills.mkdir(parents=True)
    captured: dict[str, object] = {}

    monkeypatch.setattr(manager, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(manager, "_build_model", FakeChatModel)
    monkeypatch.setattr(manager, "build_manager_backend", lambda *_: object())
    monkeypatch.setattr(manager, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    manager.build_agent_graph(object(), cwd=tmp_path)

    assert captured["skills"] == [str(manager.BUNDLED_SKILLS), str(manager.SKILLS), str(workspace_skills)]


def test_build_agent_graph_uses_existing_memory_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """build_agent_graph loads configured assistant and workspace memory files when present."""
    model = FakeChatModel()
    backend = object()
    checkpointer = object()
    graph = object()
    captured: dict[str, object] = {}
    assistant_agents_md = tmp_path / "assistant-root" / "AGENTS.md"
    workspace = tmp_path / "workspace"
    assistant_agents_md.parent.mkdir()
    workspace.mkdir()
    assistant_agents_md.write_text("assistant memory", encoding="utf-8")
    workspace_agents_md = workspace / "AGENTS.md"
    workspace_agents_md.write_text("workspace memory", encoding="utf-8")

    def fake_create_deep_agent(**kwargs: object) -> object:
        captured.update(kwargs)
        return graph

    monkeypatch.setattr(manager, "AGENTS_MD", assistant_agents_md)
    monkeypatch.setattr(manager, "REPO_ROOT", workspace)
    monkeypatch.setattr(manager, "_build_model", lambda: model)
    monkeypatch.setattr(manager, "build_manager_backend", lambda *_: backend)
    monkeypatch.setattr(manager, "create_deep_agent", fake_create_deep_agent)

    assert manager.build_agent_graph(checkpointer, cwd=workspace) is graph
    assert captured["memory"] == [str(assistant_agents_md.resolve()), str(workspace_agents_md.resolve())]


def test_build_agent_graph_registers_arena_mcp_tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Manager exposes tools loaded from the Arena MCP server."""
    model = FakeChatModel()
    backend = object()
    checkpointer = object()
    graph = object()
    arena_tool = cast(BaseTool, object())
    captured: dict[str, object] = {}

    def fake_create_deep_agent(**kwargs: object) -> object:
        captured.update(kwargs)
        return graph

    monkeypatch.setattr(manager, "_build_model", lambda: model)
    monkeypatch.setattr(manager, "build_manager_backend", lambda *_: backend)
    monkeypatch.setattr(manager, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(manager, "create_deep_agent", fake_create_deep_agent)

    assert manager.build_agent_graph(checkpointer, cwd=tmp_path, tools=[arena_tool]) is graph
    assert captured["tools"] == [arena_tool]
    assert len(captured["middleware"]) == 3
    assert isinstance(captured["middleware"][0], DateTimeMiddleware)
    assert isinstance(captured["middleware"][1], EmptyModelResponseRetryMiddleware)
    assert isinstance(captured["middleware"][2], ToolCallLimitMiddleware)
    assert captured["system_prompt"] == manager.build_manager_system_prompt(manager.config.get_config().subagents)


def test_build_agent_graph_includes_judge_recovery_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Manager prompt explains recovery through the Arena MCP tools."""
    captured: dict[str, object] = {}
    monkeypatch.setattr(manager, "_build_model", FakeChatModel)
    monkeypatch.setattr(manager, "build_manager_backend", lambda *_: object())
    monkeypatch.setattr(manager, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    manager.build_agent_graph(object())  # type: ignore[arg-type]

    prompt = str(captured["system_prompt"])
    assert "## Judge Inbox Recovery" in prompt
    assert "list_blocked_judge_items" in prompt
    assert "resume_judge_item" in prompt


def test_build_manager_factory_uses_configured_arena_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Manager factory discovers Arena tools once and reuses them for workspace graphs."""
    arena_tools = [cast(BaseTool, object())]
    graph = object()
    captured: dict[str, object] = {}

    class FakeMCPClient:
        def __init__(self, connections: object) -> None:
            captured["connections"] = connections

        async def get_tools(self, *, server_name: str | None = None) -> list[BaseTool]:
            captured["server_name"] = server_name
            return arena_tools

    monkeypatch.setattr(manager, "MultiServerMCPClient", FakeMCPClient)
    monkeypatch.setattr(
        manager,
        "build_agent_graph",
        lambda *args, **kwargs: captured.update(graph_args=args, graph_kwargs=kwargs) or graph,
    )

    factory = asyncio.run(
        manager.build_manager_factory(
            cast(manager.AsyncSqliteSaver, object()),
            APIConfig(host="0.0.0.0", port=9123),
        )
    )
    result = factory("/workspace")

    assert result is graph
    connections = captured["connections"]
    assert isinstance(connections, dict)
    assert connections["arena"] == {
        "transport": "streamable_http",
        "url": "http://127.0.0.1:9123/mcp",
    }
    assert captured["server_name"] == "arena"
    graph_kwargs = captured["graph_kwargs"]
    assert isinstance(graph_kwargs, dict)
    assert graph_kwargs["cwd"] == "/workspace"
    assert graph_kwargs["tools"] == arena_tools


def test_build_manager_factory_explains_unavailable_arena(monkeypatch: pytest.MonkeyPatch) -> None:
    """Manager startup identifies the required Arena endpoint and recovery command."""

    class FailingMCPClient:
        def __init__(self, connections: object) -> None:
            del connections

        async def get_tools(self, *, server_name: str | None = None) -> list[BaseTool]:
            del server_name
            raise ConnectionError("connection refused")

    monkeypatch.setattr(manager, "MultiServerMCPClient", FailingMCPClient)

    with pytest.raises(RuntimeError) as error:
        asyncio.run(
            manager.build_manager_factory(
                cast(manager.AsyncSqliteSaver, object()),
                APIConfig(host="0.0.0.0", port=9123),
            )
        )

    assert "Unable to connect to the Arena MCP server at http://127.0.0.1:9123/mcp" in str(error.value)
    assert "inventory-agent arena start" in str(error.value)


@pytest.mark.parametrize(
    ("host", "base_url"),
    [
        ("192.0.2.10", "http://192.0.2.10:9123"),
        ("0.0.0.0", "http://127.0.0.1:9123"),
        ("::", "http://127.0.0.1:9123"),
        ("::1", "http://[::1]:9123"),
    ],
)
def test_build_agent_graph_renders_dashboard_guidance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    host: str,
    base_url: str,
) -> None:
    """build_agent_graph renders browser-safe Dashboard URLs in its prompt."""
    captured: dict[str, object] = {}

    monkeypatch.setattr(manager, "_build_model", FakeChatModel)
    monkeypatch.setattr(manager, "build_manager_backend", lambda *_: object())
    monkeypatch.setattr(manager, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    manager.build_agent_graph(  # type: ignore[arg-type]
        object(),
        cwd=tmp_path,
        api_config=APIConfig(host=host, port=9123),
    )

    prompt = str(captured["system_prompt"])
    assert f"Dashboard: {base_url}/" in prompt
    assert f"Interactive API docs: {base_url}/docs" in prompt
    assert len(captured["middleware"]) == 3


def test_build_manager_backend_supplies_manager_policy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """build_manager_backend supplies manager-owned paths and environment."""
    captured: dict[str, object] = {}
    backend = object()

    def fake_build_agent_backend(*args: object, **kwargs: object) -> object:
        captured["args"] = args
        captured.update(kwargs)
        return backend

    monkeypatch.setattr(manager, "build_agent_backend", fake_build_agent_backend)

    read_only = tmp_path / "read-only"
    read_write = tmp_path / "read-write"
    read_only.mkdir()
    read_write.mkdir()
    user_config = tmp_path / ".config"
    user_config.mkdir()
    sandbox_config = SandboxConfig(
        read_only_mounts=[read_only],
        read_write_mounts=[read_write],
    )
    git_config = tmp_path / ".gitconfig"
    access = DiskAccessRules(
        read_only=(read_only, git_config),
        read_write=(tmp_path, read_write, user_config),
        git_config=git_config,
        user_config=user_config,
    )
    monkeypatch.setattr(manager, "create_disk_access_rules", lambda **kwargs: access)

    assert manager.build_manager_backend(tmp_path, sandbox_config) is backend
    assert captured["workspace"] == tmp_path
    assert captured["sandbox_state"] == manager.config.PROJECT_STATE_ROOT / "sandbox"
    assert captured["tmp_dir"] == manager.config.PROJECT_STATE_ROOT / "sandbox" / "tmp"
    assert captured["uv_cache_dir"] == manager.config.PROJECT_STATE_ROOT / "sandbox" / "uv-cache"
    assert captured["readable_roots"] == access.read_only
    assert captured["writable_roots"] == access.read_write
    assert captured["shell_env"][manager.AGENT_ROOT_ENV_VAR] == str(manager.AGENT_ROOT)
    assert captured["shell_env"]["GIT_CONFIG_GLOBAL"] == str(git_config)
    assert captured["shell_env"]["XDG_CONFIG_HOME"] == str(user_config)
