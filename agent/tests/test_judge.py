"""Tests for isolated DeepAgents judge construction."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from inventory_agent.agent import agent, judge
from inventory_agent.config import ModelConfig


def test_build_judge_graph_matches_manager_dependencies_except_api() -> None:
    """Manager and judge factories accept the same core dependencies."""
    manager_parameters = list(inspect.signature(agent.build_agent_graph).parameters)
    judge_parameters = list(inspect.signature(judge.build_judge_graph).parameters)

    assert judge_parameters == [name for name in manager_parameters if name != "api_config"]


@pytest.mark.parametrize("override", [False, True])
def test_build_judge_graph_uses_optional_judge_model(monkeypatch, override: bool) -> None:
    """The judge inherits the main model unless its own model is configured."""
    runtime_config = judge.config.get_config()
    judge_model = ModelConfig(url="http://judge.example/v1", name="judge-model") if override else None
    runtime_config = runtime_config.model_copy(update={"judge_model": judge_model})
    captured: dict[str, object] = {}
    built_models: list[ModelConfig] = []
    graph = object()

    monkeypatch.setattr(judge.config, "get_config", lambda: runtime_config)
    monkeypatch.setattr(judge, "build_chat_model", lambda model: built_models.append(model) or object())
    monkeypatch.setattr(judge, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or graph)

    result = judge.build_judge_graph(object())  # type: ignore[arg-type]

    assert result is graph
    assert built_models == [judge_model or runtime_config.model]
    assert captured["response_format"] is judge.JudgeDecision
    assert captured["checkpointer"] is not None
    assert captured["name"] == "inventory_judge"
    assert captured["subagents"] == []
    assert "do not apply them" in str(captured["system_prompt"])


def test_build_judge_graph_exposes_only_query_service_tools(monkeypatch) -> None:
    """Judge middleware cannot directly mutate experiment or subagent state."""
    captured: dict[str, object] = {}
    monkeypatch.setattr(judge, "build_chat_model", lambda model: object())
    monkeypatch.setattr(judge, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    judge.build_judge_graph(
        object(),  # type: ignore[arg-type]
        subagent_service=object(),  # type: ignore[arg-type]
        experiment_service=object(),  # type: ignore[arg-type]
    )

    middleware = captured["middleware"]
    experiment_middleware = next(item for item in middleware if isinstance(item, judge.ExperimentMiddleware))
    subagent_middleware = next(item for item in middleware if isinstance(item, judge.SubagentMiddleware))
    assert {tool.name for tool in experiment_middleware.tools} == judge._READ_ONLY_EXPERIMENT_TOOLS
    assert {tool.name for tool in subagent_middleware.tools} == judge._READ_ONLY_SUBAGENT_TOOLS


def test_build_judge_graph_mounts_full_project_paths(monkeypatch, tmp_path: Path) -> None:
    """Absolute persisted paths resolve with writes limited to plans."""
    plans_root = tmp_path / "plans"
    plans_root.mkdir()
    project_file = tmp_path / "README.md"
    project_file.write_text("project\n")
    captured: dict[str, object] = {}
    monkeypatch.setattr(judge.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(judge, "build_chat_model", lambda model: object())
    monkeypatch.setattr(judge, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    judge.build_judge_graph(object())  # type: ignore[arg-type]

    backend = captured["backend"]
    assert backend.read(str(project_file)).file_data["content"] == "project\n"  # type: ignore[index]
    assert backend.write(str(tmp_path / "blocked.md"), "blocked").error == "permission_denied"  # type: ignore[attr-defined]
    plan_file = plans_root / "experiment.md"
    assert backend.write(str(plan_file), "plan\n").error is None  # type: ignore[attr-defined]
    assert plan_file.read_text() == "plan\n"
    assert str(tmp_path) in str(captured["system_prompt"])
