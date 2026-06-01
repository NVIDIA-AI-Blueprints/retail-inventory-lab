"""Deep Agents runtime-foundation config and safety regressions."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from deepagents.backends.protocol import LsResult, ReadResult, WriteResult
from pydantic import ValidationError

from inventory_lab.config.discovery import DeepAgentsModelProfileConfig
from inventory_lab.discovery import deep_agents_runner, deep_agents_tools
from inventory_lab.discovery.constants import RUNTIME_NEUTRAL_CODING_PROFILE
from inventory_lab.discovery.credentials import scoped_model_credentials_from_env_file
from inventory_lab.discovery.deep_agents_backends import (
    DeepAgentsBackendRouteConfig,
    PolicyWrappedBackend,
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
    suggest = load_deep_agents_workflow_config(DEEP_AGENTS_DIR / "suggest.yaml")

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
    assert suggest.llms["hypothesis_agent"].model_name == "openai/openai/gpt-5.5"
    assert suggest.llms["hypothesis_agent"].provider_class == "ChatOpenAI"
    assert suggest.llms["hypothesis_agent"].structured_output_strategy == "json_schema"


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


def test_model_prompt_pins_read_redacted_artifact_output_id_for_analysis(
    tmp_path: Path,
) -> None:
    workflow = load_deep_agents_workflow_config(DEEP_AGENTS_DIR / "analyze.yaml")
    evidence_path = tmp_path / "analysis_evidence" / "analysis_evidence_pack.json"
    evidence_path.parent.mkdir(parents=True)
    evidence_path.write_text('{"evidence_pack_id": "pack"}\n', encoding="utf-8")

    message = deep_agents_runner._model_workflow_user_message(
        workflow,
        run_dir=tmp_path,
        input_artifact_ids=["analysis_evidence/analysis_evidence_pack.json"],
        output_artifact_ids=[
            "analysis/candidate_001/analysis_report.json",
            "analysis/candidate_001/report.md",
            "analysis_summary.json",
            "solution_database.jsonl",
            "solution_database_index.json",
            "agent_trace",
        ],
        proposed_command_or_task="discover-analyze",
        workflow_input={"candidate_ids": ["candidate_001"]},
    )

    assert (
        "For every read_redacted_artifacts call, set output_artifact_ids exactly "
        "to ['redacted_artifact_summary']."
    ) in message
    assert "redacted_summary" not in message


def test_analyze_profile_has_completion_budget_for_reasoning_model() -> None:
    workflow = load_deep_agents_workflow_config(DEEP_AGENTS_DIR / "analyze.yaml")

    assert workflow.llms["analysis_agent"].max_tokens == 4096


def test_implement_candidate_workflow_owns_coding_timeout_budget() -> None:
    workflow = load_deep_agents_workflow_config(DEEP_AGENTS_DIR / "implement_candidate.yaml")
    profile = workflow.llms["candidate_implementation_agent"]

    assert profile.timeout_sec == 240
    assert profile.retries == 1
    assert workflow.general["candidate_coding_timeout_sec"] == 480


def test_model_provider_timeout_classifies_as_blocked_environment() -> None:
    class APITimeoutError(RuntimeError):
        pass

    error = deep_agents_runner._classified_deep_agents_execution_error(
        APITimeoutError("Request timed out.")
    )

    assert error.category == "model_provider"
    assert error.classification_impact == "blocked_environment"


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


def test_candidate_state_backend_preserves_virtual_route_prefixes() -> None:
    task_backend = _RecordingBackend()
    task_route = DeepAgentsBackendRouteConfig(
        route_id="candidate_task",
        virtual_prefix="/task/",
        backend="state",
        mode="read_only",
    )
    task_wrapped = PolicyWrappedBackend(route=task_route, backend=task_backend)

    task_wrapped.read("/prompt.md")

    assert task_backend.read_paths == ["/task/prompt.md"]

    workspace_backend = _RecordingBackend()
    workspace_route = DeepAgentsBackendRouteConfig(
        route_id="candidate_workspace",
        virtual_prefix="/workspace/",
        backend="state",
        mode="write_once",
        allowed_write_paths=["candidate.py"],
    )
    workspace_wrapped = PolicyWrappedBackend(
        route=workspace_route,
        backend=workspace_backend,
    )

    workspace_wrapped.write("/candidate.py", "print('candidate')\n")
    listed = workspace_wrapped.ls("/")

    assert workspace_backend.write_paths == ["/workspace/candidate.py"]
    assert [entry["path"] for entry in listed.entries or []] == ["/candidate.py"]


def test_filesystem_backend_routes_keep_route_local_paths() -> None:
    backend = _RecordingBackend()
    route = DeepAgentsBackendRouteConfig(
        route_id="task",
        virtual_prefix="/task/",
        backend="filesystem",
        mode="read_only",
        root=Path("task"),
    )
    wrapped = PolicyWrappedBackend(route=route, backend=backend)

    wrapped.read("/prompt.md")

    assert backend.read_paths == ["/prompt.md"]


def test_deep_agents_tools_reject_unsafe_inputs(tmp_path: Path) -> None:
    context = _tool_context(tmp_path)
    valid_payload = _valid_write_payload()

    output = write_workflow_artifact(valid_payload, context=context, tool_name="write_idea_record")
    assert output.output_artifact_ids == ["idea_record"]
    assert (tmp_path / "ideas" / "idea_record.json").exists()

    hash_collision_payload = _merge_payload(
        valid_payload,
        {
            "input_artifacts": [
                {
                    "hash": "abcdef999991abcdef",
                }
            ],
            "relative_path": "ideas/hash_collision_safe.json",
        },
    )
    write_workflow_artifact(
        hash_collision_payload,
        context=context,
        tool_name="write_idea_record",
    )
    assert (tmp_path / "ideas" / "hash_collision_safe.json").exists()

    with pytest.raises(ValueError, match="input artifact is missing"):
        deep_agents_tools.read_redacted_artifacts(
            {
                "input_artifacts": [
                    {
                        "artifact_id": "baseline_evidence_pack",
                        "artifact_kind": "baseline_evidence_pack",
                        "path": "evidence/missing.json",
                        "hash": "missing-hash",
                    }
                ],
                "output_artifact_ids": ["redacted_artifact_summary"],
                "hidden_seed_ids_redacted": True,
            },
            context=context,
        )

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


def test_read_redacted_artifacts_derives_canonical_output_id_when_omitted(
    tmp_path: Path,
) -> None:
    evidence_hash = _write_baseline_evidence(tmp_path)
    payload = _valid_read_payload(evidence_hash)
    payload.pop("output_artifact_ids")

    output = deep_agents_tools.read_redacted_artifacts(
        payload,
        context=_tool_context(tmp_path),
    )

    assert output.output_artifact_ids == ["redacted_artifact_summary"]


def test_write_idea_record_allows_candidate_local_policy_change_near_baseline_cost(
    tmp_path: Path,
) -> None:
    evidence_hash = _write_baseline_evidence(tmp_path)
    context = _tool_context(tmp_path)
    payload = _valid_idea_payload(evidence_hash)
    proposal = payload["idea_records"][0]
    proposal["mechanism"] = (
        "Modify candidate policy thresholds to reduce mean_total_cost versus baseline."
    )
    proposal["mutation_surface"] = [
        "candidate_policy: gnn_policy or graph-smoothed threshold adapter",
        "candidate_config.demand_ema_alpha",
    ]
    proposal["evaluation_plan"] = [
        "Compare the candidate-local policy update against the configured baseline on search seeds."
    ]

    output = deep_agents_tools.write_deep_agents_idea_records(payload, context=context)

    assert output.idea_ids
    assert (tmp_path / "ideas" / "index.jsonl").exists()


def test_write_idea_record_persists_structured_candidate_local_mutation_contract(
    tmp_path: Path,
) -> None:
    evidence_hash = _write_baseline_evidence(tmp_path)
    context = _tool_context(tmp_path)
    payload = _valid_idea_payload(evidence_hash)
    payload["idea_records"][0]["mutation_surface"] = [
        {
            "owner": "candidate_config",
            "surface_key": "demand_ema_alpha",
            "description": (
                "Candidate-local EMA coefficient for visible demand history used near "
                "baseline, cost, and reward comparisons."
            ),
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "graph_aware_threshold_head",
            "description": (
                "Candidate-local graph-aware threshold head using visible adjacency features "
                "while comparing baseline cost and reward signals."
            ),
            "mdp_semantic_change": False,
        },
    ]

    output = deep_agents_tools.write_deep_agents_idea_records(payload, context=context)

    idea_path = next((tmp_path / "ideas").glob("idea_*.json"))
    idea = json.loads(idea_path.read_text(encoding="utf-8"))
    assert output.idea_ids == [idea["idea_id"]]
    assert idea["mutation_surface"] == [
        "candidate_config.demand_ema_alpha",
        "candidate_policy.graph_aware_threshold_head",
    ]
    assert idea["mutation_surface_contract"] == payload["idea_records"][0]["mutation_surface"]
    index_entry = json.loads((tmp_path / "ideas" / "index.jsonl").read_text(encoding="utf-8"))
    assert index_entry["mutation_surface_contract"] == idea["mutation_surface_contract"]


@pytest.mark.parametrize(
    "surface",
    [
        {
            "owner": "reward",
            "surface_key": "candidate_local_policy",
            "description": "Candidate-local policy edit.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_config",
            "surface_key": "demand_process",
            "description": "Change the demand process sampler.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_config",
            "surface_key": "graph_topology_schema",
            "description": "Change graph topology schema semantics.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "simulator_transition",
            "description": "Change simulator transition order.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "reward_formula",
            "description": "Change reward semantics.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_config",
            "surface_key": "cost_weight",
            "description": "Change cost accounting.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_config",
            "surface_key": "kpi_scoring",
            "description": "Change KPI scoring.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "evaluator_scoring",
            "description": "Change evaluator scoring.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "candidate_local_policy",
            "description": "Candidate-local policy edit.",
            "mdp_semantic_change": True,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "candidate_local_policy",
            "description": "Candidate-local policy edit with omitted MDP semantic flag.",
        },
    ],
)
def test_write_idea_record_rejects_structured_forbidden_surfaces_before_persistence(
    tmp_path: Path,
    surface: dict[str, object],
) -> None:
    evidence_hash = _write_baseline_evidence(tmp_path)
    context = _tool_context(tmp_path)
    payload = _valid_idea_payload(evidence_hash)
    payload["idea_records"][0]["mutation_surface"] = [surface]

    with pytest.raises(ValidationError, match="mutation surface"):
        deep_agents_tools.write_deep_agents_idea_records(payload, context=context)

    assert not (tmp_path / "ideas").exists()


def test_write_idea_record_derives_source_and_rejects_forbidden_surfaces(
    tmp_path: Path,
) -> None:
    evidence_hash = _write_baseline_evidence(tmp_path)
    context = _tool_context(tmp_path)
    payload = _valid_idea_payload(evidence_hash)
    payload["idea_records"][0]["source"] = "model-authored provenance"

    with pytest.raises(ValidationError, match="source"):
        deep_agents_tools.write_deep_agents_idea_records(payload, context=context)

    payload = _valid_idea_payload(evidence_hash)
    payload["idea_records"][0]["mutation_surface"] = ["simulator_transition"]

    with pytest.raises(ValidationError, match="forbidden mutation surface"):
        deep_agents_tools.write_deep_agents_idea_records(payload, context=context)

    for forbidden_surface in (
        "candidate_policy: graph topology semantics",
        "candidate_config.demand_model",
    ):
        payload = _valid_idea_payload(evidence_hash)
        payload["idea_records"][0]["mutation_surface"] = [forbidden_surface]

        with pytest.raises(ValidationError, match="forbidden mutation surface"):
            deep_agents_tools.write_deep_agents_idea_records(payload, context=context)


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


def test_model_executor_loads_repo_env_credentials_for_call_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    credential_env = "inf_key"
    env_file.write_text(f"{credential_env}='unit-test-inf-key'\n", encoding="utf-8")
    workflow_path = tmp_path / "credential_workflow.yaml"
    workflow_path.write_text(_credential_workflow_yaml(), encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "context_pack").write_text('{"context_pack_id": "credential"}\n', encoding="utf-8")
    monkeypatch.delenv(credential_env, raising=False)
    monkeypatch.setattr(deep_agents_runner, "DEFAULT_MODEL_CREDENTIAL_ENV_FILE", env_file)
    observed: dict[str, str | None] = {}

    class _FakeGraph:
        def invoke(self, _payload: object) -> dict[str, object]:
            observed["invoke"] = os.environ.get(credential_env)
            return {"messages": [], "thread_id": "credential-thread", "run_id": "credential-run"}

    def _fake_build_deep_agent_graph(**_kwargs: object) -> _FakeGraph:
        observed["build"] = os.environ.get(credential_env)
        return _FakeGraph()

    monkeypatch.setattr(deep_agents_runner, "build_deep_agent_graph", _fake_build_deep_agent_graph)

    result = DeepAgentsWorkflowExecutor().run(
        workflow_path,
        run_dir=run_dir,
        input_artifact_ids=["context_pack"],
        output_artifact_ids=["redacted_artifact_summary/latest", "agent_trace"],
        proposed_command_or_task="credential loading regression",
        hidden_seed_ids=[],
    )

    assert result.agent_runtime == "deep_agents"
    assert observed == {"build": "unit-test-inf-key", "invoke": "unit-test-inf-key"}
    assert credential_env not in os.environ
    trace_text = result.trace_path.read_text(encoding="utf-8")
    assert "unit-test-inf-key" not in trace_text


def test_scoped_model_credentials_cleanup_covers_partial_load_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("first_key='first-secret'\n", encoding="utf-8")
    monkeypatch.delenv("first_key", raising=False)
    monkeypatch.delenv("missing_key", raising=False)

    with (
        pytest.raises(RuntimeError, match="missing_key"),
        scoped_model_credentials_from_env_file(
            ["first_key", "missing_key"],
            env_file=env_file,
        ),
    ):
        raise AssertionError("credential scope should not be entered")

    assert "first_key" not in os.environ
    assert "missing_key" not in os.environ


def test_scoped_model_credentials_resolves_relative_env_file_against_repo_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    other_cwd = tmp_path / "other"
    repo_root.mkdir()
    other_cwd.mkdir()
    (repo_root / ".env").write_text("inf_key='repo-local-secret'\n", encoding="utf-8")
    monkeypatch.chdir(other_cwd)
    credential_env = "inf_key"
    monkeypatch.delenv(credential_env, raising=False)

    with scoped_model_credentials_from_env_file(
        [credential_env],
        env_file=Path(".env"),
        repo_root=repo_root,
    ):
        assert os.environ[credential_env] == "repo-local-secret"

    assert credential_env not in os.environ


def test_model_input_artifact_refs_require_existing_run_local_files(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    context_path = run_dir / "context" / "context_pack.json"
    context_path.parent.mkdir(parents=True)
    context_path.write_text('{"context_pack_id": "ctx"}\n', encoding="utf-8")
    expected_hash = hashlib.sha256(context_path.read_bytes()).hexdigest()

    refs = deep_agents_runner._model_input_artifact_refs(
        run_dir,
        input_artifact_ids=["context/context_pack.json"],
        workflow_input_artifacts=["context_pack"],
    )

    assert refs == [
        {
            "artifact_id": "context/context_pack.json",
            "artifact_kind": "context_pack",
            "path": "context/context_pack.json",
            "hash": expected_hash,
            "hash_basis": "persisted_bytes",
            "candidate_visible": True,
        }
    ]
    with pytest.raises(DeepAgentsWorkflowExecutionError, match="existing run-relative file"):
        deep_agents_runner._model_input_artifact_refs(
            run_dir,
            input_artifact_ids=["configs/discovery/baseline.yaml"],
            workflow_input_artifacts=["discovery_config"],
        )


def test_model_suggest_executor_invokes_deep_agents_graph_with_artifact_refs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    baseline_path = run_dir / "baseline" / "baseline_evidence_pack.json"
    config_path = run_dir / "baseline" / "resolved_discovery_config.json"
    baseline_path.parent.mkdir(parents=True)
    baseline_path.write_text('{"baseline_pack_id": "baseline-pack"}\n', encoding="utf-8")
    config_path.write_text('{"config_id": "resolved-discovery-config"}\n', encoding="utf-8")
    baseline_hash = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    monkeypatch.setenv("inf_key", "unit-test-inf-key")
    observed: dict[str, object] = {}

    def _fake_build_deep_agent_graph(**kwargs: object) -> object:
        observed["built"] = True
        context = kwargs["tool_context"]

        class _FakeGraph:
            def invoke(self, payload: dict[str, object]) -> dict[str, object]:
                observed["invoked"] = True
                packet = _workflow_packet(payload)
                artifact_refs = packet["input_artifacts"]
                deep_agents_tools.read_redacted_artifacts(
                    {
                        "input_artifacts": artifact_refs,
                        "output_artifact_ids": ["redacted_artifact_summary"],
                        "hidden_seed_ids_redacted": True,
                        "preview_bytes": 512,
                    },
                    context=context,
                )
                idea_payload = _valid_idea_payload(baseline_hash)
                idea_payload["input_artifacts"] = artifact_refs
                idea_payload["output_artifact_ids"] = ["ideas/index.jsonl"]
                deep_agents_tools.write_deep_agents_idea_records(
                    idea_payload,
                    context=context,
                )
                observed["packet"] = packet
                return {
                    "messages": [],
                    "thread_id": "suggest-thread",
                    "run_id": "suggest-run",
                }

        return _FakeGraph()

    monkeypatch.setattr(
        deep_agents_runner,
        "build_deep_agent_graph",
        _fake_build_deep_agent_graph,
    )

    result = DeepAgentsWorkflowExecutor().run(
        DEEP_AGENTS_DIR / "suggest.yaml",
        run_dir=run_dir,
        input_artifact_ids=[
            "baseline/baseline_evidence_pack.json",
            "baseline/resolved_discovery_config.json",
        ],
        output_artifact_ids=["ideas/index.jsonl", "agent_trace"],
        proposed_command_or_task="discover-suggest",
        hidden_seed_ids=[],
        workflow_input={"idea_budget": 1, "user_preference_tags": []},
    )

    assert observed["built"] is True
    assert observed["invoked"] is True
    assert [trace.tool_name for trace in result.traces] == ["create_deep_agent"]
    assert result.traces[0].telemetry["execution_mode"] == "model"
    assert (run_dir / "ideas" / "index.jsonl").exists()
    packet = observed["packet"]
    packet_text = json.dumps(packet, sort_keys=True)
    assert "write_idea_record" in packet_text
    assert "ideas/index.jsonl" in packet_text
    assert '"idea_budget": 1' in packet_text
    assert "baseline/baseline_evidence_pack.json" in packet_text
    assert baseline_hash in packet_text
    assert config_hash in packet_text


def test_model_plan_executor_invokes_deep_agents_graph_for_planning_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "deep_agents_model_plan_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)
    for selector_path in (run_dir / "selector").glob("selector_*.json"):
        selector_path.unlink()
    monkeypatch.setenv("inf_key", "unit-test-inf-key")
    observed: dict[str, object] = {}

    def _fake_build_deep_agent_graph(**kwargs: object) -> object:
        observed["built"] = True

        class _FakeGraph:
            def invoke(self, payload: dict[str, object]) -> dict[str, object]:
                observed["invoked"] = True
                observed["packet"] = _workflow_packet(payload)
                return {
                    "messages": [],
                    "thread_id": "plan-thread",
                    "run_id": "plan-run",
                }

        return _FakeGraph()

    monkeypatch.setattr(
        deep_agents_runner,
        "build_deep_agent_graph",
        _fake_build_deep_agent_graph,
    )

    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id for idea in ideas],
        idea_budget=2,
        candidate_budget=1,
        combine=True,
        baseline_pack=baseline_path,
    )

    assert observed["built"] is True
    assert observed["invoked"] is True
    packet_text = json.dumps(observed["packet"], sort_keys=True)
    assert "select_hypotheses" in packet_text
    assert "selector/latest" in packet_text
    assert [trace.tool_name for trace in result.agent_result.traces] == [
        "create_deep_agent",
        "read_redacted_artifacts",
        "select_hypotheses",
        "write_prompt_artifact",
        "write_task_packet",
    ]
    assert result.agent_result.traces[0].telemetry["execution_mode"] == "model"
    assert {trace.telemetry["execution_mode"] for trace in result.agent_result.traces[1:]} == {
        "model_materialized"
    }
    assert result.selector_decision_path.exists()
    assert result.task_packet_bundle is not None
    assert result.task_packet_bundle.prompt_path.exists()
    assert result.task_packet_bundle.task_packet_path.exists()
    assert result.task_packet_bundle.task_packet.selector_decision_id == (
        result.selector_decision.selector_decision_id
    )


def test_model_plan_executor_materializes_multiple_task_packets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "deep_agents_model_multi_plan_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)
    for selector_path in (run_dir / "selector").glob("selector_*.json"):
        selector_path.unlink()
    monkeypatch.setenv("inf_key", "unit-test-inf-key")

    def _fake_build_deep_agent_graph(**_kwargs: object) -> object:
        class _FakeGraph:
            def invoke(self, payload: dict[str, object]) -> dict[str, object]:
                packet = _workflow_packet(payload)
                assert packet["workflow_input"]["candidate_budget"] == 2
                assert packet["workflow_input"]["task_packet_materialization_count"] == 2
                return {
                    "messages": [],
                    "thread_id": "plan-thread",
                    "run_id": "plan-run",
                }

        return _FakeGraph()

    monkeypatch.setattr(
        deep_agents_runner,
        "build_deep_agent_graph",
        _fake_build_deep_agent_graph,
    )

    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id for idea in ideas],
        idea_budget=2,
        candidate_budget=2,
        combine=True,
        baseline_pack=baseline_path,
    )

    assert [trace.tool_name for trace in result.agent_result.traces] == [
        "create_deep_agent",
        "read_redacted_artifacts",
        "select_hypotheses",
        "write_prompt_artifact",
        "write_task_packet",
        "select_hypotheses",
        "write_prompt_artifact",
        "write_task_packet",
    ]
    assert len(result.task_packet_bundles) == 2
    packet_ids = [bundle.task_packet.task_packet_id for bundle in result.task_packet_bundles]
    assert len(set(packet_ids)) == 2
    assert [
        bundle.task_packet.candidate_metadata_template.get("task_packet_materialization_key")
        for bundle in result.task_packet_bundles
    ] == [
        "task_packet_materialization_0001_of_0002",
        "task_packet_materialization_0002_of_0002",
    ]


def test_model_plan_packet_keeps_step_kinds_out_of_tool_input_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "deep_agents_model_plan_contract_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)
    for selector_path in (run_dir / "selector").glob("selector_*.json"):
        selector_path.unlink()
    monkeypatch.setenv("inf_key", "unit-test-inf-key")
    observed: dict[str, object] = {}

    def _fake_build_deep_agent_graph(**kwargs: object) -> object:
        context = kwargs["tool_context"]

        class _FakeGraph:
            def invoke(self, payload: dict[str, object]) -> dict[str, object]:
                packet = _workflow_packet(payload)
                observed["packet"] = packet
                select_step = next(
                    step for step in packet["required_steps"] if step["tool"] == "select_hypotheses"
                )
                if "input_artifacts" in select_step:
                    first_ref = packet["input_artifacts"][0]
                    tool_input_artifacts = [
                        {
                            "artifact_id": artifact_id,
                            "artifact_kind": artifact_id,
                            "hash": first_ref["hash"],
                            "hash_basis": "persisted_bytes",
                            "candidate_visible": True,
                        }
                        for artifact_id in select_step["input_artifacts"]
                    ]
                else:
                    tool_input_artifacts = packet["input_artifacts"]
                observed["model_tool_input_artifact_ids"] = [
                    ref["artifact_id"] for ref in tool_input_artifacts
                ]
                workflow_input = packet["workflow_input"]
                deep_agents_tools.write_deep_agents_selector_decision(
                    {
                        "input_artifacts": tool_input_artifacts,
                        "output_artifact_ids": ["selector/latest"],
                        "hidden_seed_ids_redacted": True,
                        "discovery_config_path": workflow_input["discovery_config_path"],
                        "context_pack_artifact_id": workflow_input["context_pack_artifact_id"],
                        "context_pack_hash": workflow_input["context_pack_hash"],
                        "idea_ids": workflow_input["idea_ids"],
                        "idea_budget": workflow_input["idea_budget"],
                        "candidate_budget": workflow_input["candidate_budget"],
                        "combine": workflow_input["combine"],
                        "interactive": workflow_input["interactive"],
                        "user_preference_tags": workflow_input["user_preference_tags"],
                    },
                    context=context,
                )
                return {
                    "messages": [],
                    "thread_id": "plan-thread",
                    "run_id": "plan-run",
                }

        return _FakeGraph()

    monkeypatch.setattr(
        deep_agents_runner,
        "build_deep_agent_graph",
        _fake_build_deep_agent_graph,
    )

    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id for idea in ideas],
        idea_budget=2,
        candidate_budget=1,
        combine=True,
        baseline_pack=baseline_path,
    )

    packet = observed["packet"]
    assert [ref["artifact_id"] for ref in packet["input_artifacts"]] == [
        "context/context_pack.json"
    ]
    assert observed["model_tool_input_artifact_ids"] == ["context/context_pack.json"]
    for step in packet["required_steps"]:
        assert "input_artifacts" not in step
        assert "output_artifacts" not in step
        assert "input_artifact_kinds" in step
        assert "output_artifact_kinds" in step
    select_step = next(
        step for step in packet["required_steps"] if step["tool"] == "select_hypotheses"
    )
    assert select_step["input_artifact_kinds"] == ["redacted_artifact_summary"]
    assert result.selector_decision_path.exists()


def test_deep_agents_run_path_resolver_preserves_run_dir_prefixed_relative_paths() -> None:
    run_dir = Path("artifacts/discovery/ts1_run")
    run_dir_prefixed = run_dir / "baseline" / "baseline_evidence_pack.json"

    assert (
        deep_agents_tools._optional_run_path(run_dir_prefixed.as_posix(), run_dir)
        == run_dir_prefixed
    )
    assert deep_agents_tools._optional_run_path(
        "baseline/baseline_evidence_pack.json",
        run_dir,
    ) == (run_dir / "baseline" / "baseline_evidence_pack.json")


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
        allowed_output_artifact_ids=frozenset(
            {
                "idea_record",
                "ideas/index.jsonl",
                "redacted_artifact_summary",
                "agent_trace",
            }
        ),
        hidden_seed_ids=(999991,),
        workflow_config_path="configs/discovery/deep_agents/suggest.yaml",
        backend_routes_hash=backend_routes_hash(backends),
        permissions=("write_artifacts", "write_ideas", "write_trace"),
    )


def _workflow_packet(payload: dict[str, object]) -> dict:
    messages = payload.get("messages")
    assert isinstance(messages, list)
    message = messages[0]
    assert isinstance(message, dict)
    content = message["content"]
    assert isinstance(content, str)
    _, packet_text = content.split("Workflow execution packet:", 1)
    return json.loads(packet_text)


class _RecordingBackend:
    def __init__(self) -> None:
        self.read_paths: list[str] = []
        self.write_paths: list[str] = []
        self.ls_paths: list[str] = []

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        del offset, limit
        self.read_paths.append(file_path)
        return ReadResult(file_data={"content": "ok", "encoding": "utf-8"})

    def write(self, file_path: str, content: str) -> WriteResult:
        del content
        self.write_paths.append(file_path)
        return WriteResult(path=file_path)

    def ls(self, path: str) -> LsResult:
        self.ls_paths.append(path)
        return LsResult(
            entries=[
                {
                    "path": file_path,
                    "is_dir": False,
                    "size": 0,
                    "modified_at": "",
                }
                for file_path in self.write_paths
            ]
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


def _credential_workflow_yaml() -> str:
    return """schema_version: 1
name: credential_loading_regression
phase: 2
purpose: discovery_loop
required_agents: [coordinator]
llms:
  coordinator:
    model_name: nvidia/test-model
    endpoint_class: nvidia_inference_api
    endpoint_url: https://inference-api.nvidia.com/v1
    credential_env: inf_key
    timeout_sec: 1
    retries: 0
    structured_output: guided_json
tools:
  read_redacted_artifacts:
    description: Read bounded redacted context.
    permissions: [read_artifacts]
    input_model: DeepAgentsReadRedactedArtifactsInput
    output_model: DeepAgentsRedactedArtifactsOutput
    input_artifact_kinds: [context_pack]
    output_artifact_kinds: [redacted_artifact_summary]
supervisor:
  role: discovery_supervisor
  llm: coordinator
  permission_profile: supervisor_discovery
  tools: [read_redacted_artifacts]
  backend_routes: [context, scratch]
  system_prompt: Coordinate through typed tools only.
subagents:
  - name: coordinator
    description: Coordinate the credential-loading regression workflow.
    llm: coordinator
    permission_profile: baseline_steward
    tools: [read_redacted_artifacts]
    backend_routes: [context, scratch]
    system_prompt: Read bounded context only.
workflow:
  kind: sequential
  graph_id: credential_loading_regression
  steps:
    - name: read_context
      agent_role: coordinator
      tool: read_redacted_artifacts
      llm: coordinator
      input_artifacts: [context_pack]
      output_artifacts: [redacted_artifact_summary]
input_artifacts: [context_pack]
output_artifacts: [redacted_artifact_summary/latest, agent_trace]
trace_dir: deep_agents/traces
permissions_config: configs/discovery/deep_agents/permissions.yaml
backends_config: configs/discovery/deep_agents/backends.yaml
telemetry_mode: metadata_only
fail_closed: true
"""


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
