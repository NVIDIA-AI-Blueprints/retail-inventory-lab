"""Deep Agents suggest pilot regression tests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from inventory_lab.discovery.deep_agents_runner import (
    DeepAgentsWorkflowExecutionError,
    DeepAgentsWorkflowExecutor,
)
from inventory_lab.discovery.models import IdeaRecord
from inventory_lab.run import run_discover_suggest
from tests.regression.deep_agents_fixtures import MockAgentExecutor
from tests.regression.test_discovery_ideas_selector import _discovery_config

DEEP_AGENTS_SUGGEST = Path("configs/discovery/deep_agents/suggest.yaml")


def test_deep_agents_suggest_fixture_writes_schema_valid_ideas_and_trace(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "deep_suggest"
    baseline_pack = _write_baseline_pack(run_dir)

    result = run_discover_suggest(
        config,
        output=run_dir,
        baseline_pack=baseline_pack,
        idea_budget=2,
        agent_executor=DeepAgentsSuggestFixtureExecutor(idea_count=2),
    )

    assert result.agent_result.agent_runtime == "deep_agents"
    assert result.agent_result.workflow_config_path == DEEP_AGENTS_SUGGEST
    assert result.index_path == run_dir / "ideas" / "index.jsonl"
    assert (run_dir / "baseline" / "resolved_discovery_config.json").exists()
    assert len(result.ideas) == 2
    assert all(isinstance(idea, IdeaRecord) for idea in result.ideas)
    assert all(idea.mdp_grounding is not None for idea in result.ideas)
    assert all(idea.mutation_surface == ["candidate_policy"] for idea in result.ideas)
    assert all(trace.agent_runtime == "deep_agents" for trace in result.agent_result.traces)
    assert all(trace.model_name for trace in result.agent_result.traces)
    assert all(trace.model_profile == "hypothesis_agent" for trace in result.agent_result.traces)
    assert {trace.tool_name for trace in result.agent_result.traces} == {
        "read_redacted_artifacts",
        "write_idea_record",
    }
    trace_payload = json.dumps(
        [trace.model_dump(mode="json") for trace in result.agent_result.traces],
        sort_keys=True,
    )
    assert "999991" not in trace_payload
    assert "sk-" not in trace_payload


def test_deep_agents_suggest_fixtures_have_stable_contract_parity(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    agent_dir = tmp_path / "agent_suggest"
    deep_dir = tmp_path / "deep_suggest"

    agent = run_discover_suggest(
        config,
        output=agent_dir,
        baseline_pack=_write_baseline_pack(agent_dir),
        idea_budget=3,
        agent_executor=MockAgentExecutor(),
    )
    deep = run_discover_suggest(
        config,
        output=deep_dir,
        baseline_pack=_write_baseline_pack(deep_dir),
        idea_budget=3,
        agent_executor=DeepAgentsSuggestFixtureExecutor(idea_count=3),
    )

    assert agent.agent_result.agent_runtime == "deep_agents"
    assert deep.agent_result.agent_runtime == "deep_agents"
    assert len(deep.ideas) == len(agent.ideas) == 3
    agent_index = _index_entries(agent.index_path)
    deep_index = _index_entries(deep.index_path)
    parity_fields = (
        "schema_version",
        "status",
        "lifecycle_status",
        "catalog_visibility",
        "inclusion_reason",
        "risk",
        "mutation_surface",
    )
    assert set(deep_index[0]) == set(agent_index[0])
    for agent_entry, deep_entry in zip(agent_index, deep_index, strict=True):
        for field in parity_fields:
            assert agent_entry[field] == deep_entry[field]
        assert deep_entry["path"].startswith("ideas/")
        assert deep_entry["full_record_hash"]
        assert deep_entry["compact_summary_hash"]


@pytest.mark.parametrize(
    ("label", "executor", "match"),
    [
        (
            "malformed structured output",
            "missing_idea_records",
            "idea_records|Field required",
        ),
        (
            "hidden seed leak",
            {"mechanism": "candidate policy that mentions hidden seed 999991"},
            "hidden seed IDs|hidden promotion seed",
        ),
        (
            "credential leak",
            {"mechanism": "candidate policy with api_key=sk-abcdefghijklmnop"},
            "credential-like content",
        ),
        (
            "protected source mutation request",
            {"mechanism": "Change source code for the evaluator to alter scoring."},
            "simulator/evaluator/baseline/source mutation requests are denied",
        ),
        (
            "raw archive input",
            "raw_archive",
            "raw archive fan-in",
        ),
        (
            "missing trace",
            "missing_write_trace",
            "skipped required step trace|did not declare required output",
        ),
        (
            "undeclared tool",
            "undeclared_tool",
            "workflow has no step for tool",
        ),
    ],
)
def test_deep_agents_suggest_fixture_fail_closed_cases(
    tmp_path: Path,
    label: str,
    executor: object,
    match: str,
) -> None:
    del label
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "deep_suggest"
    baseline_pack = _write_baseline_pack(run_dir)
    fixture = (
        DeepAgentsSuggestFixtureExecutor(mode=executor)
        if isinstance(executor, str)
        else DeepAgentsSuggestFixtureExecutor(proposal_patch=executor)
    )

    with pytest.raises((ValueError, DeepAgentsWorkflowExecutionError), match=match):
        run_discover_suggest(
            config,
            output=run_dir,
            baseline_pack=baseline_pack,
            idea_budget=1,
            agent_executor=fixture,
        )


@pytest.mark.parametrize(
    ("mechanism", "evaluation_plan"),
    [
        (
            "Candidate-local policy feature idea. Do not change source semantics; "
            "implement only policy/config choices.",
            "Do not change source, simulator, evaluator, or baseline semantics.",
        ),
        (
            "Candidate-local policy feature idea with no change source/evaluator semantics; "
            "implement only policy/config choices.",
            "Zero change source, simulator, evaluator, or baseline semantics.",
        ),
    ],
)
def test_deep_agents_suggest_allows_protective_source_boundary_wording(
    tmp_path: Path,
    mechanism: str,
    evaluation_plan: str,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "deep_suggest"
    baseline_pack = _write_baseline_pack(run_dir)

    result = run_discover_suggest(
        config,
        output=run_dir,
        baseline_pack=baseline_pack,
        idea_budget=1,
        agent_executor=DeepAgentsSuggestFixtureExecutor(
            proposal_patch={
                "mechanism": mechanism,
                "evaluation_plan": [evaluation_plan],
            }
        ),
    )

    assert len(result.ideas) == 1
    assert result.ideas[0].mutation_surface == ["candidate_policy"]


class DeepAgentsSuggestFixtureExecutor:
    """Fixture executor that still runs the repo-owned Deep Agents executor."""

    agent_runtime = "deep_agents"

    def __init__(
        self,
        *,
        idea_count: int = 1,
        proposal_patch: Mapping[str, Any] | None = None,
        mode: object = "normal",
    ) -> None:
        self.idea_count = idea_count
        self.proposal_patch = dict(proposal_patch or {})
        self.mode = mode
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        workflow_config_path: Path,
        *,
        run_dir: Path,
        input_artifact_ids: list[str],
        output_artifact_ids: list[str],
        proposed_command_or_task: str,
        hidden_seed_ids: list[int] | None = None,
        workflow_input: dict[str, Any] | None = None,
    ):
        self.calls.append(
            {
                "workflow_config_path": Path(workflow_config_path),
                "input_artifact_ids": list(input_artifact_ids),
                "output_artifact_ids": list(output_artifact_ids),
                "workflow_input": dict(workflow_input or {}),
            }
        )
        read_payload = _read_payload(run_dir, input_artifact_ids)
        idea_payload = _idea_payload(
            run_dir,
            input_artifact_ids,
            output_artifact_ids,
            count=self.idea_count,
            proposal_patch=self.proposal_patch,
        )
        if self.mode == "missing_idea_records":
            idea_payload.pop("idea_records")
        if self.mode == "raw_archive":
            idea_payload["input_artifacts"] = [
                {
                    "artifact_id": "raw_archive",
                    "artifact_kind": "archive",
                    "path": "evidence/raw.zip",
                    "hash": "hash-archive",
                }
            ]
        fixture_tool_calls: list[dict[str, Any]]
        if self.mode == "missing_write_trace":
            fixture_tool_calls = [{"tool_name": "read_redacted_artifacts", "payload": read_payload}]
        elif self.mode == "undeclared_tool":
            fixture_tool_calls = [{"tool_name": "shell", "payload": idea_payload}]
        else:
            fixture_tool_calls = [
                {"tool_name": "read_redacted_artifacts", "payload": read_payload},
                {"tool_name": "write_idea_record", "payload": idea_payload},
            ]
        return DeepAgentsWorkflowExecutor().run(
            workflow_config_path,
            run_dir=run_dir,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            proposed_command_or_task=proposed_command_or_task,
            hidden_seed_ids=hidden_seed_ids,
            workflow_input={"fixture_tool_calls": fixture_tool_calls},
        )


def _write_baseline_pack(run_dir: Path) -> Path:
    path = run_dir / "baseline" / "baseline_evidence_pack.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline_pack_id": "baseline_pack_fixture",
        "metrics": {"mean_total_cost": 100.0, "fill_rate": 0.95},
        "allowed_mutation_surface": ["candidate_policy"],
    }
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _read_payload(run_dir: Path, input_artifact_ids: list[str]) -> dict[str, Any]:
    baseline_ref = next(
        ref for ref in _artifact_refs(run_dir, input_artifact_ids) if ref["path"] is not None
    )
    return {
        "input_artifacts": [baseline_ref],
        "output_artifact_ids": ["redacted_artifact_summary"],
        "hidden_seed_ids_redacted": True,
        "preview_bytes": 512,
    }


def _idea_payload(
    run_dir: Path,
    input_artifact_ids: list[str],
    output_artifact_ids: list[str],
    *,
    count: int,
    proposal_patch: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "input_artifacts": _artifact_refs(run_dir, input_artifact_ids),
        "output_artifact_ids": [
            artifact_id for artifact_id in output_artifact_ids if artifact_id != "agent_trace"
        ],
        "hidden_seed_ids_redacted": True,
        "idea_records": [
            {
                **_idea_proposal(idx),
                **dict(proposal_patch),
            }
            for idx in range(count)
        ],
    }


def _artifact_refs(run_dir: Path, artifact_ids: list[str]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for artifact_id in artifact_ids:
        candidate = run_dir / artifact_id
        path = artifact_id if not Path(artifact_id).is_absolute() and candidate.exists() else None
        data = candidate.read_bytes() if path is not None else str(artifact_id).encode()
        refs.append(
            {
                "artifact_id": artifact_id,
                "artifact_kind": (
                    "baseline_evidence_pack"
                    if "baseline_evidence_pack" in artifact_id
                    else "discovery_config"
                ),
                "path": path,
                "hash": hashlib.sha256(data).hexdigest(),
            }
        )
    return refs


def _idea_proposal(idx: int) -> dict[str, Any]:
    return {
        "mechanism": f"Use inventory position and pipeline features for policy idea {idx}.",
        "expected_kpi_impact": {"mean_total_cost": "decrease"},
        "novelty_diversity_tag": f"tag_{idx}",
        "risk": "low",
        "mutation_surface": ["candidate_policy"],
        "evaluation_cost_estimate": {"gate": "search"},
        "state_features": ["on_hand_inventory", "pipeline_inventory", "time"],
        "action_mapping": "Map state features to nonnegative edge-SKU shipments.",
        "objective_kpi_hypothesis": {"mean_total_cost": "lower"},
        "evaluation_plan": ["compare against configured baseline on search seeds"],
    }


def _index_entries(index_path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines()]
