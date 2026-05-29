"""Deep Agents runtime-foundation config and safety regressions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from inventory_lab.discovery.deep_agents_backends import (
    backend_routes_hash,
    load_deep_agents_backends_config,
)
from inventory_lab.discovery.deep_agents_graphs import load_deep_agents_workflow_config
from inventory_lab.discovery.deep_agents_permissions import (
    DENY_ALL_PATH,
    compile_permission_profile,
    load_deep_agents_permissions_config,
)
from inventory_lab.discovery.deep_agents_runner import DeepAgentsWorkflowExecutor
from inventory_lab.discovery.deep_agents_tools import (
    DeepAgentsToolContext,
    DeepAgentsWorkflowArtifactInput,
    write_workflow_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEEP_AGENTS_DIR = REPO_ROOT / "configs" / "discovery" / "deep_agents"


def test_deep_agents_configs_load_and_preserve_model_profile_strings() -> None:
    base = load_deep_agents_workflow_config(DEEP_AGENTS_DIR / "base_models.yaml")

    assert base.llms["super"].model_name == "nvidia/nvidia/nemotron-3-super-v3"
    assert base.llms["super"].provider_package == "langchain-nvidia-ai-endpoints"
    assert base.llms["super"].provider_class == "ChatNVIDIA"
    assert base.llms["super"].structured_output_strategy == "nvidia_guided_json"
    assert base.llms["chatgpt"].model_name == "openai/openai/gpt-5.5"
    assert base.llms["chatgpt"].provider_package == "langchain-openai"
    assert base.llms["chatgpt"].provider_class == "ChatOpenAI"
    assert base.llms["chatgpt"].structured_output_strategy == "json_schema"


def test_all_workflow_subagents_have_explicit_permission_profiles() -> None:
    permissions = load_deep_agents_permissions_config(DEEP_AGENTS_DIR / "permissions.yaml")
    workflow_paths = sorted(DEEP_AGENTS_DIR.glob("*.yaml"))

    for profile in permissions.profiles.values():
        tail = profile.rules[-1]
        assert tail.mode == "deny"
        assert set(tail.operations) == {"read", "write"}
        assert tail.paths == [DENY_ALL_PATH]

    for path in workflow_paths:
        if path.name in {"permissions.yaml", "backends.yaml", "base_models.yaml"}:
            continue
        workflow = load_deep_agents_workflow_config(path)
        assert workflow.supervisor is not None
        compile_permission_profile(permissions, workflow.supervisor.permission_profile)
        for subagent in workflow.subagents:
            compile_permission_profile(permissions, subagent.permission_profile)


def test_backend_routes_are_bounded_and_hashable() -> None:
    backends = load_deep_agents_backends_config(DEEP_AGENTS_DIR / "backends.yaml")

    assert backend_routes_hash(backends)
    assert {route.virtual_prefix for route in backends.routes} == {
        "/context/",
        "/evidence/",
        "/task/",
        "/workspace/",
        "/memories/",
        "/scratch/",
    }
    assert all("hidden" not in route.virtual_prefix for route in backends.routes)
    assert backends.allow_unmatched_paths is False


def test_deep_agents_tools_reject_unsafe_inputs(tmp_path: Path) -> None:
    context = _tool_context(tmp_path)
    valid_payload = _valid_write_payload()

    output = write_workflow_artifact(valid_payload, context=context, tool_name="write_idea_record")
    assert output.output_artifact_ids == ["idea_record"]
    assert (tmp_path / "ideas" / "idea_record.json").exists()

    unsafe_cases = [
        ("hidden seed", {"payload": {"notes": "do not expose 999991"}}),
        ("credential", {"payload": {"notes": "secret=sk-abcdefghijklmnop"}}),
        ("mutation", {"payload": {"notes": "change simulator reward logic"}}),
        ("unknown input", {"input_artifacts": [{"artifact_id": "unknown"}]}),
        ("traversal", {"relative_path": "../idea.json"}),
    ]
    for _label, patch in unsafe_cases:
        payload = _merge_payload(valid_payload, patch)
        with pytest.raises((ValueError, ValidationError)):
            write_workflow_artifact(payload, context=context, tool_name="write_idea_record")

    with pytest.raises(ValidationError):
        DeepAgentsWorkflowArtifactInput.model_validate(
            _merge_payload(
                valid_payload,
                {
                    "input_artifacts": [
                        {
                            "artifact_id": "baseline_evidence_pack",
                            "artifact_kind": "archive",
                            "path": "evidence/raw.zip",
                            "hash": "hash",
                        }
                    ]
                },
            )
        )
    with pytest.raises(ValidationError):
        DeepAgentsWorkflowArtifactInput.model_validate(
            {
                **valid_payload,
                "input_artifacts": [
                    {
                        "artifact_id": "baseline_evidence_pack",
                        "artifact_kind": "baseline_evidence_pack",
                        "path": "evidence/baseline.json",
                    }
                ],
            }
        )


def test_fixture_executor_writes_native_agent_trace(tmp_path: Path) -> None:
    executor = DeepAgentsWorkflowExecutor()
    evidence_hash = _write_baseline_evidence(tmp_path)
    result = executor.run(
        DEEP_AGENTS_DIR / "suggest.yaml",
        run_dir=tmp_path,
        input_artifact_ids=["baseline_evidence_pack", "discovery_config"],
        output_artifact_ids=["ideas/index.jsonl", "agent_trace"],
        proposed_command_or_task="fixture suggest",
        hidden_seed_ids=[999991],
        workflow_input={
            "fixture_tool_calls": [
                {
                    "tool_name": "read_redacted_artifacts",
                    "payload": _valid_read_payload(evidence_hash),
                },
                {
                    "tool_name": "write_idea_record",
                    "payload": _valid_idea_payload(evidence_hash),
                },
            ]
        },
    )

    assert result.agent_runtime == "deep_agents"
    assert result.trace_path.exists()
    trace = result.traces[0]
    assert trace.agent_runtime == "deep_agents"
    assert trace.runtime_compatibility == "native_deep_agents"
    assert trace.graph_id == "discovery_deep_agents_suggest"
    assert trace.backend_routes_hash
    assert trace.tool_calls
    assert trace.redaction_status == "passed"
    assert (tmp_path / "ideas" / "index.jsonl").exists()
    payloads = [
        json.loads(line)
        for line in result.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert payloads[0]["agent_runtime"] == "deep_agents"
    assert payloads[0]["tool_name"] == "read_redacted_artifacts"
    assert payloads[1]["tool_name"] == "write_idea_record"


def _tool_context(tmp_path: Path) -> DeepAgentsToolContext:
    backends = load_deep_agents_backends_config(DEEP_AGENTS_DIR / "backends.yaml")
    return DeepAgentsToolContext(
        run_dir=tmp_path,
        known_artifact_ids=frozenset({"baseline_evidence_pack"}),
        allowed_output_artifact_ids=frozenset({"idea_record", "agent_trace"}),
        hidden_seed_ids=(999991,),
        workflow_config_path="configs/discovery/deep_agents/suggest.yaml",
        backend_routes_hash=backend_routes_hash(backends),
        permissions=("write_artifacts", "write_ideas", "write_trace"),
    )


def _valid_write_payload() -> dict:
    return {
        "input_artifacts": [
            {
                "artifact_id": "baseline_evidence_pack",
                "artifact_kind": "baseline_evidence_pack",
                "path": "evidence/baseline_evidence_pack.json",
                "hash": "hash-baseline",
            }
        ],
        "output_artifact_ids": ["idea_record"],
        "hidden_seed_ids_redacted": True,
        "output_artifact_id": "idea_record",
        "artifact_kind": "idea_record",
        "relative_path": "ideas/idea_record.json",
        "payload": {"proposal": "candidate-local policy idea"},
        "input_artifact_hashes": {"evidence/baseline_evidence_pack.json": "hash-baseline"},
        "redaction_status": "passed",
    }


def _write_baseline_evidence(tmp_path: Path) -> str:
    path = tmp_path / "evidence" / "baseline_evidence_pack.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"baseline_pack_id": "baseline_pack_fixture"}\n', encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_read_payload(evidence_hash: str) -> dict:
    return {
        "input_artifacts": [
            {
                "artifact_id": "baseline_evidence_pack",
                "artifact_kind": "baseline_evidence_pack",
                "path": "evidence/baseline_evidence_pack.json",
                "hash": evidence_hash,
            }
        ],
        "output_artifact_ids": ["redacted_artifact_summary"],
        "hidden_seed_ids_redacted": True,
        "preview_bytes": 512,
    }


def _valid_idea_payload(evidence_hash: str) -> dict:
    return {
        "input_artifacts": [
            {
                "artifact_id": "baseline_evidence_pack",
                "artifact_kind": "baseline_evidence_pack",
                "path": "evidence/baseline_evidence_pack.json",
                "hash": evidence_hash,
            }
        ],
        "output_artifact_ids": ["ideas/index.jsonl"],
        "hidden_seed_ids_redacted": True,
        "idea_records": [
            {
                "mechanism": "Use inventory position and pipeline features for a local policy.",
                "expected_kpi_impact": {"mean_total_cost": "decrease"},
                "novelty_diversity_tag": "centralized_mlp",
                "risk": "low",
                "mutation_surface": ["candidate_policy"],
                "evaluation_cost_estimate": {"gate": "search"},
                "state_features": ["on_hand_inventory", "pipeline_inventory", "time"],
                "action_mapping": "Map state features to nonnegative edge-SKU shipments.",
                "objective_kpi_hypothesis": {"mean_total_cost": "lower"},
                "evaluation_plan": ["compare against configured baseline on search seeds"],
            }
        ],
    }


def _merge_payload(payload: dict, patch: dict) -> dict:
    merged = json.loads(json.dumps(payload))
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        elif (
            key == "input_artifacts"
            and isinstance(value, list)
            and isinstance(merged.get(key), list)
        ):
            replacement = json.loads(json.dumps(merged[key]))
            for index, item in enumerate(value):
                replacement[index].update(item)
            merged[key] = replacement
        else:
            merged[key] = value
    return merged
