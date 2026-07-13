"""Tests for experiment agent middleware tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from inventory_lab_assistant.experiments import ExperimentMiddleware, ExperimentService
from inventory_lab_assistant.experiments.registry import ExperimentRegistry


def _tools(tmp_path: Path):
    """Build isolated experiment tools keyed by name."""
    service = ExperimentService(registry=ExperimentRegistry(tmp_path / "experiments"))
    return {tool.name: tool for tool in ExperimentMiddleware(service).tools}


def test_experiment_middleware_exposes_service_tools(tmp_path: Path) -> None:
    """ExperimentMiddleware exposes the complete experiment service surface."""
    tools = _tools(tmp_path)

    assert list(tools) == [
        "list_experiments",
        "get_experiment",
        "create_experiment",
        "set_experiment_status",
        "add_experiment_researcher_job",
        "set_experiment_developer_job",
    ]


def test_experiment_middleware_appends_lifecycle_context(tmp_path: Path) -> None:
    """ExperimentMiddleware owns experiment flow guidance."""

    async def run_test() -> None:
        middleware = ExperimentMiddleware(ExperimentService(registry=ExperimentRegistry(tmp_path / "experiments")))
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

        text_blocks = [
            block["text"] for block in captured["system_message"].content_blocks if block.get("type") == "text"
        ]
        assert text_blocks[0] == "Base prompt."
        assert "Experiment service:" in text_blocks[1]
        assert "DRAFT -> RESEARCH -> DEVELOP -> EVALUATE" in text_blocks[1]
        assert "artifacts to the paths returned by `create_experiment`" in text_blocks[1]
        assert "SUCCESS and FAIL are terminal" in text_blocks[1]

    asyncio.run(run_test())


def test_experiment_tools_manage_complete_record(tmp_path: Path) -> None:
    """Agent tools create, transition, link, and update an experiment."""
    tools = _tools(tmp_path)
    created = json.loads(
        tools["create_experiment"].invoke(
            {"name": "Policy search", "slug": "policy-search", "repo_root": str(tmp_path)}
        )
    )
    experiment_id = created["id"]

    transitioned = json.loads(
        tools["set_experiment_status"].invoke({"experiment_id": experiment_id, "status": "RESEARCH"})
    )
    tools["add_experiment_researcher_job"].invoke({"experiment_id": experiment_id, "run_id": "research-1"})
    tools["set_experiment_developer_job"].invoke({"experiment_id": experiment_id, "run_id": "develop-1"})
    updated = json.loads(tools["get_experiment"].invoke({"experiment_id": experiment_id}))
    listed = json.loads(tools["list_experiments"].invoke({}))

    assert transitioned["status"] == "RESEARCH"
    assert updated["researcher_jobs"] == ["research-1"]
    assert updated["developer_job"] == "develop-1"
    assert updated["src_dir_path"] == str(tmp_path / "src" / "policy-search")
    assert updated["plan_md_path"] == str(tmp_path / "plans" / "policy-search.md")
    assert updated["run_dir_path"] == str(tmp_path / "runs" / "policy-search")
    assert updated["report_md_path"] == str(tmp_path / "src" / "policy-search" / "README.md")
    assert (tmp_path / "src" / "policy-search" / "README.md").is_file()
    assert (tmp_path / "plans" / "policy-search.md").is_file()
    assert listed == [updated]
