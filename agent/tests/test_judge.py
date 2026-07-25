"""Tests for isolated DeepAgents judge construction."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from inventory_agent.agent import judge
from inventory_agent.config import ModelConfig
from inventory_agent.services.experiments.middleware import ExperimentReadToolsMiddleware
from inventory_agent.services.subagents.middleware import SubagentReadToolsMiddleware


def test_build_judge_graph_accepts_owning_read_services() -> None:
    """The judge graph reads experiment and subagent services directly."""
    judge_parameters = list(inspect.signature(judge.build_judge_graph).parameters)

    assert judge_parameters == ["checkpointer", "cwd", "experiment_service", "subagent_service"]


@pytest.mark.parametrize("override", [False, True])
def test_build_judge_graph_uses_optional_judge_model(monkeypatch, override: bool) -> None:
    """The judge inherits the main model unless its own model is configured."""
    runtime_config = judge.config.get_config()
    judge_model = ModelConfig(url="http://judge.example/v1", name="judge-model") if override else None
    runtime_config = runtime_config.model_copy(update={"judge_model": judge_model})
    captured: dict[str, object] = {}
    built_models: list[ModelConfig] = []
    registered_profiles: list[tuple[str, object]] = []
    graph = object()

    monkeypatch.setattr(judge.config, "get_config", lambda: runtime_config)
    monkeypatch.setattr(judge, "build_chat_model", lambda model: built_models.append(model) or object())
    monkeypatch.setattr(judge, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or graph)
    monkeypatch.setattr(
        judge,
        "register_harness_profile",
        lambda key, profile: registered_profiles.append((key, profile)),
    )

    result = judge.build_judge_graph(object())  # type: ignore[arg-type]

    assert result is graph
    assert registered_profiles[0][0] == "openai"
    profile = registered_profiles[0][1]
    assert isinstance(profile, judge.HarnessProfile)
    assert profile.excluded_middleware == frozenset({"TodoListMiddleware"})
    assert profile.general_purpose_subagent == judge.GeneralPurposeSubagentProfile(enabled=False)
    assert built_models == [judge_model or runtime_config.model]
    response_format = captured["response_format"]
    assert isinstance(response_format, judge.ProviderStrategy)
    assert response_format.schema is judge.JudgeResponse
    assert captured["checkpointer"] is not None
    assert captured["name"] == "inventory_judge"
    assert captured["subagents"] == []
    assert str(captured["system_prompt"]).startswith("# Inventory Agent Experiment Judge")
    assert "do not apply them" in str(captured["system_prompt"])
    assert "Return a `block` action" in str(captured["system_prompt"])
    normalized_system_prompt = " ".join(str(captured["system_prompt"]).split())
    assert "maps simulator observations to requested shipment quantities" in normalized_system_prompt
    assert "Failed, incomplete, or non-substantive output never supports advancement" in normalized_system_prompt
    assert "The experiment pipeline applies the actions" in normalized_system_prompt
    assert "Each decision may dispatch research or development, never both" in normalized_system_prompt
    assert "Warren B. Powell's Sequential Decision Analytics framing" in normalized_system_prompt
    assert "four universal policy classes" in normalized_system_prompt
    assert "Reinforcement learning is one possible method, not the default" in normalized_system_prompt
    assert "Every follow-up research prompt must be self-contained" in normalized_system_prompt
    assert "never refer to file paths" in normalized_system_prompt
    assert "Treat every configured research assistant as isolated" in normalized_system_prompt
    assert "AIQ" not in normalized_system_prompt
    assert "Research depth: <shallow or deep>" in normalized_system_prompt
    assert "Research these topics:" in normalized_system_prompt
    assert "Write a report covering:" in normalized_system_prompt
    assert "Include these sections:" in normalized_system_prompt
    assert "Do not add a preamble" in normalized_system_prompt
    assert "access or tool instructions" in normalized_system_prompt
    assert "reuse the completed developer job's `thread_id`" in normalized_system_prompt
    assert "new developer thread only when the work is genuinely independent" in normalized_system_prompt
    assert "Return an empty action list when no mutation or intervention is needed" in normalized_system_prompt
    assert "cannot run shell commands or edit project files or durable state directly" in normalized_system_prompt
    assert "return plan changes as structured `update_plan` actions" in normalized_system_prompt


def test_judge_decision_accepts_manual_block_action() -> None:
    """The structured judge response can request human intervention."""
    decision = judge.JudgeDecision.model_validate(
        {
            "completion_run_id": "run-1",
            "experiment_id": "experiment-1",
            "rationale": "The configured backend is unavailable.",
            "actions": [{"action": "block", "message": "Restore the backend and resume this job."}],
        }
    )

    assert isinstance(decision.actions[0], judge.BlockAction)
    assert decision.actions[0].message == "Restore the backend and resume this job."


def test_judge_decision_schema_contains_only_pipeline_actions() -> None:
    """The judge schema stays shallow enough for OpenAI-compatible models."""
    schema = json.dumps(judge.JudgeResponse.model_json_schema(), separators=(",", ":"))

    assert judge.JudgeDecision(
        completion_run_id="run-1",
        experiment_id="experiment-1",
        rationale="No mutation is needed.",
    ).actions == []
    assert '"update_plan"' in schema
    assert '"dispatch_research"' in schema
    assert '"dispatch_development"' in schema
    assert '"finalize"' in schema
    assert '"block"' in schema
    assert '"set_status"' not in schema
    assert '"wait"' not in schema
    assert "ExperimentKPIs" in schema
    assert '"kpis"' in schema
    assert "Request another research step." in schema
    assert '"minLength"' not in schema
    assert len(schema) < 3_600
    assert '"completion_run_id"' not in schema
    assert '"experiment_id"' not in schema


def test_build_judge_graph_exposes_only_read_tools(monkeypatch) -> None:
    """Judge middleware cannot directly mutate experiment or subagent state."""
    captured: dict[str, object] = {}
    monkeypatch.setattr(judge, "build_chat_model", lambda model: object())
    monkeypatch.setattr(judge, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    judge.build_judge_graph(
        object(),  # type: ignore[arg-type]
        experiment_service=object(),  # type: ignore[arg-type]
        subagent_service=object(),  # type: ignore[arg-type]
    )

    middleware = captured["middleware"]
    experiment_reads = next(item for item in middleware if isinstance(item, ExperimentReadToolsMiddleware))
    subagent_reads = next(item for item in middleware if isinstance(item, SubagentReadToolsMiddleware))
    assert {tool.name for item in (experiment_reads, subagent_reads) for tool in item.tools} == {
        "list_experiments",
        "get_experiment",
        "get_experiment_activity",
        "list_subagents",
        "get_subagent_status",
        "get_subagent_job",
        "list_subagent_jobs",
    }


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
