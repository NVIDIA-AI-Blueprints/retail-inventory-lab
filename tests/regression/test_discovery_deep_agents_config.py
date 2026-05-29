"""Deep Agents runtime-foundation config and safety regressions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from inventory_lab.config.discovery import DeepAgentsModelProfileConfig
from inventory_lab.discovery.constants import RUNTIME_NEUTRAL_CODING_PROFILE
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
from inventory_lab.discovery.deep_agents_runner import (
    DeepAgentsWorkflowExecutionError,
    DeepAgentsWorkflowExecutor,
)
from inventory_lab.discovery.deep_agents_tools import (
    DeepAgentsToolContext,
    DeepAgentsWorkflowArtifactInput,
    write_workflow_artifact,
)
from inventory_lab.run import run_discover_plan_candidates
from tests.regression.test_discovery_task_packets import (
    _discovery_config,
    _write_baseline_pack,
    _write_ideas_and_selector,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEEP_AGENTS_DIR = REPO_ROOT / "configs" / "discovery" / "deep_agents"


def test_deep_agents_configs_load_and_preserve_model_profile_strings() -> None:
    base = load_deep_agents_workflow_config(DEEP_AGENTS_DIR / "base_models.yaml")

    assert base.llms["super"].model_name == "nvidia/nvidia/nemotron-3-super-v3"
    assert base.llms["super"].provider_package == "langchain-nvidia-ai-endpoints"
    assert base.llms["super"].provider_class == "ChatNVIDIA"
    assert base.llms["super"].endpoint_url == "https://inference-api.nvidia.com/v1"
    assert base.llms["super"].structured_output_strategy == "nvidia_guided_json"
    assert base.llms["chatgpt"].model_name == "openai/openai/gpt-5.5"
    assert base.llms["chatgpt"].provider_package == "langchain-openai"
    assert base.llms["chatgpt"].provider_class == "ChatOpenAI"
    assert base.llms["chatgpt"].endpoint_url == "https://inference-api.nvidia.com/v1"
    assert base.llms["chatgpt"].structured_output_strategy == "json_schema"


def test_deep_agents_model_profile_rejects_chat_completions_endpoint_url() -> None:
    with pytest.raises(ValidationError, match="provider base_url"):
        DeepAgentsModelProfileConfig(
            model_name="nvidia/example",
            endpoint_class="nvidia_inference_api",
            endpoint_url="https://inference-api.nvidia.com/v1/chat/completions",
            credential_env="inf_key",
        )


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


def test_plan_candidate_workflow_uses_typed_planning_tools() -> None:
    workflow = load_deep_agents_workflow_config(DEEP_AGENTS_DIR / "plan_candidates.yaml")

    assert workflow.tools["select_hypotheses"].input_model == "DeepAgentsSelectorDecisionInput"
    assert workflow.tools["select_hypotheses"].output_model == "DeepAgentsSelectorDecisionOutput"
    assert workflow.tools["write_prompt_artifact"].input_model == ("DeepAgentsPromptArtifactInput")
    assert workflow.tools["write_prompt_artifact"].output_model == (
        "DeepAgentsPromptArtifactOutput"
    )
    assert workflow.tools["write_task_packet"].input_model == "DeepAgentsTaskPacketInput"
    assert workflow.tools["write_task_packet"].output_model == "DeepAgentsTaskPacketOutput"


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
        json.loads(line) for line in result.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert payloads[0]["agent_runtime"] == "deep_agents"
    assert payloads[0]["tool_name"] == "read_redacted_artifacts"
    assert payloads[1]["tool_name"] == "write_idea_record"


def test_plan_candidates_fixture_writes_selector_prompt_and_task_packet(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "deep_agents_plan_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)

    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id for idea in ideas],
        idea_budget=2,
        candidate_budget=1,
        combine=True,
        baseline_pack=baseline_path,
        agent_executor=_PlanningFixtureExecutor(),
    )

    assert result.agent_result.agent_runtime == "deep_agents"
    assert [trace.tool_name for trace in result.agent_result.traces] == [
        "read_redacted_artifacts",
        "select_hypotheses",
        "write_prompt_artifact",
        "write_task_packet",
    ]
    assert result.context_pack_hash
    assert result.task_packet_bundle is not None
    packet = result.task_packet_bundle.task_packet
    assert packet.coding_agent_profile == RUNTIME_NEUTRAL_CODING_PROFILE
    assert packet.context_pack_ref["context_pack_hash"] == result.context_pack_hash
    assert packet.input_artifact_hashes["context/context_pack.json"] == result.context_pack_hash
    assert packet.prompt_hash
    prompt_text = result.task_packet_bundle.prompt_path.read_text(encoding="utf-8")
    task_text = result.task_packet_bundle.task_packet_path.read_text(encoding="utf-8")
    assert ".cursor/skills" not in prompt_text
    assert ".cursor/skills" not in task_text
    assert "999991" not in prompt_text
    assert "999991" not in task_text
    assert result.agent_result.trace_path.exists()


def test_plan_fixture_executor_rejects_missing_traces(tmp_path: Path) -> None:
    executor = DeepAgentsWorkflowExecutor()

    with pytest.raises(DeepAgentsWorkflowExecutionError, match="produced no traces"):
        executor.run(
            DEEP_AGENTS_DIR / "plan_candidates.yaml",
            run_dir=tmp_path,
            input_artifact_ids=["context/context_pack.json"],
            output_artifact_ids=[
                "selector/latest",
                "prompts/latest",
                "task_packets/latest",
                "agent_trace",
            ],
            proposed_command_or_task="fixture plan",
            hidden_seed_ids=[999991],
            workflow_input={"fixture_tool_calls": []},
        )


def test_plan_fixture_executor_rejects_redaction_failure(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "deep_agents_redaction_failure"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)

    with pytest.raises(ValueError, match="hidden seed IDs are denied"):
        run_discover_plan_candidates(
            config,
            run_dir=run_dir,
            idea_ids=[idea.idea_id for idea in ideas],
            idea_budget=2,
            candidate_budget=1,
            combine=True,
            baseline_pack=baseline_path,
            agent_executor=_PlanningFixtureExecutor(leak_hidden_seed=True),
        )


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


class _PlanningFixtureExecutor:
    agent_runtime = "deep_agents"

    def __init__(self, *, leak_hidden_seed: bool = False) -> None:
        self._executor = DeepAgentsWorkflowExecutor()
        self._leak_hidden_seed = leak_hidden_seed

    def run(
        self,
        workflow_config_path: Path,
        *,
        run_dir: Path,
        input_artifact_ids: list[str],
        output_artifact_ids: list[str],
        proposed_command_or_task: str,
        hidden_seed_ids: list[int] | None = None,
        workflow_input: dict | None = None,
    ):
        resolved_input = dict(workflow_input or {})
        context_ref = _context_pack_ref(run_dir, resolved_input)
        resolved_input["fixture_tool_calls"] = _planning_fixture_tool_calls(
            context_ref,
            resolved_input,
            leak_hidden_seed=self._leak_hidden_seed,
        )
        return self._executor.run(
            workflow_config_path,
            run_dir=run_dir,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            proposed_command_or_task=proposed_command_or_task,
            hidden_seed_ids=hidden_seed_ids,
            workflow_input=resolved_input,
        )


def _context_pack_ref(run_dir: Path, workflow_input: dict) -> dict:
    artifact_id = workflow_input["context_pack_artifact_id"]
    path = run_dir / artifact_id
    return {
        "artifact_id": artifact_id,
        "artifact_kind": "context_pack",
        "path": artifact_id,
        "hash": hashlib.sha256(path.read_bytes()).hexdigest(),
        "hash_basis": "persisted_bytes",
        "candidate_visible": False,
    }


def _planning_fixture_tool_calls(
    context_ref: dict,
    workflow_input: dict,
    *,
    leak_hidden_seed: bool,
) -> list[dict]:
    common = {
        "input_artifacts": [context_ref],
        "hidden_seed_ids_redacted": True,
        "discovery_config_path": workflow_input["discovery_config_path"],
        "context_pack_artifact_id": workflow_input["context_pack_artifact_id"],
        "context_pack_hash": workflow_input["context_pack_hash"],
    }
    user_preference_tags = list(workflow_input.get("user_preference_tags") or [])
    if leak_hidden_seed:
        user_preference_tags.append("999991")
    return [
        {
            "tool_name": "read_redacted_artifacts",
            "payload": {
                "input_artifacts": [context_ref],
                "output_artifact_ids": ["redacted_artifact_summary"],
                "hidden_seed_ids_redacted": True,
                "preview_bytes": 512,
            },
        },
        {
            "tool_name": "select_hypotheses",
            "payload": {
                **common,
                "output_artifact_ids": ["selector/latest"],
                "idea_ids": workflow_input["idea_ids"],
                "idea_budget": workflow_input["idea_budget"],
                "candidate_budget": workflow_input["candidate_budget"],
                "combine": workflow_input["combine"],
                "interactive": workflow_input["interactive"],
                "user_preference_tags": user_preference_tags,
            },
        },
        {
            "tool_name": "write_prompt_artifact",
            "payload": {
                **common,
                "output_artifact_ids": ["prompts/latest"],
                "baseline_pack": workflow_input.get("baseline_pack"),
            },
        },
        {
            "tool_name": "write_task_packet",
            "payload": {
                **common,
                "output_artifact_ids": ["task_packets/latest"],
                "baseline_pack": workflow_input.get("baseline_pack"),
            },
        },
    ]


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
