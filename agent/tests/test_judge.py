"""Tests for isolated DeepAgents judge construction."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from inventory_agent.agent import judge
from inventory_agent.services.experiments.middleware import ExperimentReadToolsMiddleware
from inventory_agent.services.subagents.middleware import SubagentReadToolsMiddleware


def test_build_judge_graph_accepts_owning_read_services() -> None:
    """The judge graph reads experiment and subagent services directly."""
    judge_parameters = list(inspect.signature(judge.build_judge_graph).parameters)

    assert judge_parameters == ["cwd", "experiment_service", "subagent_service"]


def test_build_judge_graph_uses_configured_judge_model(monkeypatch) -> None:
    """The judge uses its explicit model configuration."""
    runtime_config = judge.config.get_config()
    captured: dict[str, object] = {}
    built_models: list[object] = []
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

    result = judge.build_judge_graph()

    assert result is graph
    assert registered_profiles[0][0] == "openai"
    profile = registered_profiles[0][1]
    assert isinstance(profile, judge.HarnessProfile)
    assert profile.excluded_middleware == frozenset({"TodoListMiddleware"})
    assert profile.general_purpose_subagent == judge.GeneralPurposeSubagentProfile(enabled=False)
    assert built_models == [runtime_config.judge.model]
    response_format = captured["response_format"]
    assert isinstance(response_format, judge.ProviderStrategy)
    assert response_format.schema is judge.JudgeResponse
    assert "checkpointer" not in captured
    assert captured["name"] == "inventory_judge"
    assert captured["subagents"] == []
    assert str(captured["system_prompt"]).startswith("# Inventory Agent Experiment Judge")
    assert "Return a `block` action" in str(captured["system_prompt"])
    normalized_system_prompt = " ".join(str(captured["system_prompt"]).split())
    assert "Your only purpose is to independently evaluate" in normalized_system_prompt
    assert "use the `read_file` tool to read the experiment plan" in normalized_system_prompt
    assert "resulting experiment report at `report_md_path`" in normalized_system_prompt
    assert "only to verify that the requested work was completed" in normalized_system_prompt
    assert "Do not assess the quality of the code" in normalized_system_prompt
    assert "Do not reject completed work because you would have done it differently" in normalized_system_prompt
    assert "obtain every reported KPI value from the Inventory Lab experiment report" in normalized_system_prompt
    assert "do not infer KPI values from the chat log" in normalized_system_prompt
    assert "Repeated failures should result in blocking the experiment" in normalized_system_prompt
    assert "Return only the structured decision requested by the response schema" in normalized_system_prompt
    assert "Every decision must select exactly one action" in normalized_system_prompt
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
    assert "do not edit project files" in normalized_system_prompt
    assert (
        "do not edit project files, run shell commands, or mutate durable service state directly"
        in normalized_system_prompt
    )


def test_judge_decision_accepts_manual_block_action() -> None:
    """The structured judge response can request human intervention."""
    decision = judge.JudgeDecision.model_validate(
        {
            "completion_run_id": "run-1",
            "experiment_id": "experiment-1",
            "rationale": "The configured backend is unavailable.",
            "action": {"action": "block", "message": "Restore the backend and resume this job."},
        }
    )

    assert isinstance(decision.action, judge.BlockAction)
    assert decision.action.message == "Restore the backend and resume this job."


def test_judge_decision_schema_contains_only_pipeline_actions() -> None:
    """The judge schema stays shallow enough for OpenAI-compatible models."""
    schema = json.dumps(judge.JudgeResponse.model_json_schema(), separators=(",", ":"))

    assert '"action"' in schema
    assert '"update_plan"' not in schema
    assert '"dispatch_research"' in schema
    assert '"dispatch_development"' in schema
    assert '"finalize"' in schema
    assert '"block"' in schema
    assert '"set_status"' not in schema
    assert '"wait"' not in schema
    assert "ExperimentKPIs" in schema
    assert '"kpis"' in schema
    assert '"report_markdown"' not in schema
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
    """Absolute persisted paths resolve through the writable project backend."""
    project_file = tmp_path / "README.md"
    project_file.write_text("project\n")
    captured: dict[str, object] = {}
    monkeypatch.setattr(judge.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(judge, "build_chat_model", lambda model: object())
    monkeypatch.setattr(judge, "create_deep_agent", lambda **kwargs: captured.update(kwargs) or object())

    judge.build_judge_graph()

    backend = captured["backend"]
    assert backend.read(str(project_file)).file_data["content"] == "project\n"  # type: ignore[index]
    output_file = tmp_path / "output.md"
    assert backend.write(str(output_file), "output\n").error is None  # type: ignore[attr-defined]
    assert output_file.read_text() == "output\n"
    assert backend.virtual_mode is False  # type: ignore[attr-defined]
    assert str(tmp_path) in str(captured["system_prompt"])


def test_read_only_filesystem_backend_still_denies_writes(tmp_path: Path) -> None:
    """The retained read-only backend remains available for restricted mounts."""
    backend = judge.ReadOnlyFilesystemBackend(root_dir=tmp_path, virtual_mode=False)

    assert backend.write(str(tmp_path / "blocked.md"), "blocked").error == "permission_denied"
