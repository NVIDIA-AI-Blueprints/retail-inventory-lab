"""Tests for DeepAgents manager construction."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest
from langchain.agents.middleware import (
    ModelRequest,
    ModelResponse,
    ModelRetryMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.language_models.fake_chat_models import FakeChatModel
from langchain_core.messages import AIMessage, SystemMessage

from inventory_agent.agent import manager
from inventory_agent.agent.disk_access_rules import DiskAccessRules
from inventory_agent.agent.middleware import DateTimeMiddleware, EmptyModelResponseRetryMiddleware
from inventory_agent.config import APIConfig, ModelConfig, SandboxConfig
from inventory_agent.services.api import APIMiddleware
from inventory_agent.services.experiments.middleware import ExperimentToolsMiddleware
from inventory_agent.services.inbox import JudgeInboxService
from inventory_agent.services.inbox.middleware import JudgeInboxToolsMiddleware
from inventory_agent.services.subagents.middleware import SubagentToolsMiddleware


def test_build_chat_model_uses_configured_temperature() -> None:
    """The chat model receives its configured sampling temperature."""
    model = manager.build_chat_model(
        ModelConfig(
            url="http://localhost:11434/v1",
            name="test-model",
            temperature=0.6,
        )
    )

    assert model.temperature == 0.6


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
    assert len(captured["middleware"]) == 4
    assert isinstance(captured["middleware"][0], DateTimeMiddleware)
    empty_response_middleware = captured["middleware"][1]
    assert isinstance(empty_response_middleware, EmptyModelResponseRetryMiddleware)
    runtime_config = manager.config.get_config()
    assert empty_response_middleware.max_retries == runtime_config.model.empty_response_retries
    model_retry_middleware = captured["middleware"][2]
    assert isinstance(model_retry_middleware, ModelRetryMiddleware)
    assert model_retry_middleware.max_retries == runtime_config.agent.model_retry.max_retries
    assert model_retry_middleware.on_failure == runtime_config.agent.model_retry.on_failure
    assert model_retry_middleware.backoff_factor == runtime_config.agent.model_retry.backoff_factor
    assert model_retry_middleware.initial_delay == runtime_config.agent.model_retry.initial_delay
    assert model_retry_middleware.max_delay == runtime_config.agent.model_retry.max_delay
    assert model_retry_middleware.jitter == runtime_config.agent.model_retry.jitter
    tool_limit_middleware = captured["middleware"][3]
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
    assert "`src/`: experiment implementations" in normalized_system_prompt
    assert "`reports/`: shared research reports" in normalized_system_prompt
    assert "`plans/`: experiment plans" in normalized_system_prompt
    assert "`runs/`: generated experiment results" in normalized_system_prompt
    assert "`AGENTS.md`: durable project instructions" in normalized_system_prompt
    assert "`.agents/skills/`: reusable project-specific skills" in normalized_system_prompt
    assert captured["system_prompt"].rstrip().endswith(
        "- `.agents/skills/`: reusable project-specific skills and workflows."
    )
    assert captured_backend["root_dir"] == manager.REPO_ROOT
    assert captured["skills"] == [
        str(manager.BUNDLED_SKILLS),
        str(manager.SKILLS),
    ]
    assert captured["system_prompt"] == manager.SYSTEM_PROMPT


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
    assert captured["system_prompt"] == manager.SYSTEM_PROMPT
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


def test_build_agent_graph_requires_complete_workflow_services(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A partial service set cannot expose an incomplete workflow surface."""
    model = FakeChatModel()
    backend = object()
    checkpointer = object()
    graph = object()
    subagent_service = object()
    captured: dict[str, object] = {}

    def fake_create_deep_agent(**kwargs: object) -> object:
        captured.update(kwargs)
        return graph

    monkeypatch.setattr(manager, "_build_model", lambda: model)
    monkeypatch.setattr(manager, "build_manager_backend", lambda *_: backend)
    monkeypatch.setattr(manager, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(manager, "create_deep_agent", fake_create_deep_agent)

    assert manager.build_agent_graph(checkpointer, cwd=tmp_path, subagent_service=subagent_service) is graph
    assert captured["tools"] == []
    assert len(captured["middleware"]) == 4
    assert isinstance(captured["middleware"][0], DateTimeMiddleware)
    assert isinstance(captured["middleware"][1], EmptyModelResponseRetryMiddleware)
    assert isinstance(captured["middleware"][2], ModelRetryMiddleware)
    assert isinstance(captured["middleware"][3], ToolCallLimitMiddleware)
    assert captured["system_prompt"] == manager.SYSTEM_PROMPT


def test_build_agent_graph_registers_service_middleware(monkeypatch: pytest.MonkeyPatch) -> None:
    """Manager receives separate experiment and subagent middleware."""
    captured: dict[str, object] = {}
    monkeypatch.setattr(manager, "_build_model", FakeChatModel)
    monkeypatch.setattr(manager, "build_manager_backend", lambda *_: object())
    monkeypatch.setattr(manager, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    manager.build_agent_graph(
        object(),  # type: ignore[arg-type]
        subagent_service=object(),  # type: ignore[arg-type]
        experiment_service=object(),  # type: ignore[arg-type]
        judge_inbox_service=object(),  # type: ignore[arg-type]
    )

    middleware = captured["middleware"]
    assert sum(isinstance(item, ExperimentToolsMiddleware) for item in middleware) == 1
    assert sum(isinstance(item, SubagentToolsMiddleware) for item in middleware) == 1
    assert sum(isinstance(item, JudgeInboxToolsMiddleware) for item in middleware) == 1
    judge_inbox_middleware = next(item for item in middleware if isinstance(item, JudgeInboxToolsMiddleware))
    assert {tool.name for tool in judge_inbox_middleware.tools} == {
        "list_blocked_judge_items",
        "resume_judge_item",
    }


def test_judge_inbox_middleware_explains_blocked_work_recovery() -> None:
    """The manager receives user-controlled recovery guidance and terminology."""

    async def run_test() -> None:
        middleware = JudgeInboxToolsMiddleware(cast(JudgeInboxService, object()))
        captured: dict[str, SystemMessage] = {}
        request = ModelRequest(
            model=object(),
            messages=[],
            system_message=SystemMessage(content="Base prompt."),
            state={},
            runtime=None,
        )

        async def handler(model_request: ModelRequest[None]) -> ModelResponse[None]:
            captured["system_message"] = model_request.system_message
            return ModelResponse(result=[AIMessage(content="ok")])

        await middleware.awrap_model_call(request, handler)

        context = " ".join(captured["system_message"].text.split())
        assert "judge requests user attention" in context
        assert "unexpected error" in context
        assert "does not necessarily mean the entire experiment is blocked or failed" in context
        assert "do not perform remediation unless the user asks" in context
        assert "responsible for coordinating recovery and unblocking" in context
        assert "experiment, task, subagent, or judging" in context
        assert "without correcting the user" in context

    asyncio.run(run_test())


def test_build_agent_graph_wires_api_middleware(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """build_agent_graph adds API middleware when configuration is provided."""
    captured: dict[str, object] = {}

    monkeypatch.setattr(manager, "_build_model", FakeChatModel)
    monkeypatch.setattr(manager, "build_manager_backend", lambda *_: object())
    monkeypatch.setattr(manager, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    manager.build_agent_graph(object(), cwd=tmp_path, api_config=APIConfig())  # type: ignore[arg-type]

    assert isinstance(captured["middleware"][-1], APIMiddleware)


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
