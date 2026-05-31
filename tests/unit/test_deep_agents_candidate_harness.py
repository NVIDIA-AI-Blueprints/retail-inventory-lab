"""Unit coverage for the Deep Agents candidate harness boundary."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deepagents.backends.protocol import WriteResult

from inventory_lab.discovery.candidate_workspace_contract import (
    CANDIDATE_METADATA_PATH,
    CANDIDATE_MODULE_PATH,
    CANDIDATE_NOTES_PATH,
    CANDIDATE_RUN_LOG_PATH,
    CANDIDATE_SESSION_OUTPUT_PATH,
    candidate_artifact_output_dir,
    task_packet_expected_outputs,
)
from inventory_lab.discovery.constants import RUNTIME_NEUTRAL_CODING_PROFILE
from inventory_lab.discovery.deep_agents_backends import (
    PolicyWrappedBackend,
    candidate_virtual_workspace_backends_config,
)
from inventory_lab.discovery.deep_agents_candidate_harness import (
    run_deep_agents_candidate_harness,
)
from inventory_lab.discovery.deep_agents_runner import (
    DeepAgentsCandidateRunner,
    DeepAgentsCandidateRunRequest,
    DeepAgentsCandidateRunResult,
    _deep_agents_state_files,
    _extract_workspace_files,
    _register_candidate_harness_profile,
)
from inventory_lab.discovery.models import CodingTaskPacket
from inventory_lab.discovery.prompts import stable_hash

NOW = "2026-05-20T00:00:00+00:00"


@dataclass
class FakeDeepAgentsCandidateRunner(DeepAgentsCandidateRunner):
    output_files: Mapping[str, str]
    session_events: tuple[Mapping[str, object], ...] = ({"type": "done"},)
    tool_calls: tuple[str, ...] = ("read_file", "write_file")
    symlink_paths: tuple[str, ...] = ()
    side_effect_path: Path | None = None
    request: DeepAgentsCandidateRunRequest | None = None

    def run(self, request: DeepAgentsCandidateRunRequest) -> DeepAgentsCandidateRunResult:
        self.request = request
        if self.side_effect_path is not None:
            self.side_effect_path.parent.mkdir(parents=True, exist_ok=True)
            self.side_effect_path.write_text("outside workspace", encoding="utf-8")
        return DeepAgentsCandidateRunResult(
            output_files=self.output_files,
            session_events=self.session_events,
            graph_id="discovery_deep_agents_implement_candidate",
            thread_id="thread-test",
            run_id="run-test",
            backend_routes_hash="routes-hash",
            permission_profile_hash="permissions-hash",
            response_hash=stable_hash({"outputs": sorted(self.output_files)}),
            tool_calls=self.tool_calls,
            symlink_paths=self.symlink_paths,
        )


def _successful_runner() -> FakeDeepAgentsCandidateRunner:
    return FakeDeepAgentsCandidateRunner(
        output_files={
            CANDIDATE_MODULE_PATH: _candidate_source(),
            CANDIDATE_METADATA_PATH: _candidate_metadata(),
            CANDIDATE_NOTES_PATH: "candidate-local notes\n",
        }
    )


def test_candidate_harness_profile_disables_non_filesystem_tools(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_register_harness_profile(key: str, profile: object) -> None:
        captured["key"] = key
        captured["profile"] = profile

    monkeypatch.setattr("deepagents.register_harness_profile", fake_register_harness_profile)

    _register_candidate_harness_profile("openai/openai/gpt-5.5")

    profile = captured["profile"]
    assert captured["key"] == "openai:openai/openai/gpt-5.5"
    assert profile.excluded_tools == frozenset({"execute", "task", "write_todos"})
    general_purpose = profile.general_purpose_subagent
    assert general_purpose is not None
    assert general_purpose.enabled is False


def test_deep_agents_state_files_use_backend_file_data_shape() -> None:
    files = _deep_agents_state_files({"/task/prompt.md": "hello\n"})

    assert files["/task/prompt.md"]["content"] == "hello\n"
    assert files["/task/prompt.md"]["encoding"] == "utf-8"
    assert files["/task/prompt.md"]["created_at"]
    assert files["/task/prompt.md"]["modified_at"]


def test_extract_workspace_files_accepts_deep_agents_routed_output_shape() -> None:
    extracted = _extract_workspace_files(
        {
            "/candidate.py": {"content": "candidate source\n"},
            "/candidate_metadata.json": {"content": "{}\n"},
            "/task/prompt.md": {"content": "prompt\n"},
        }
    )

    assert extracted == {
        CANDIDATE_MODULE_PATH: "candidate source\n",
        CANDIDATE_METADATA_PATH: "{}\n",
    }


def test_candidate_virtual_workspace_allows_workspace_output_writes() -> None:
    config = candidate_virtual_workspace_backends_config()
    route = next(route for route in config.routes if route.route_id == "candidate_workspace")
    backend = PolicyWrappedBackend(route=route, backend=_FakeBackend())

    accepted = backend.write("/candidate.py", "import torch\n")
    accepted_routed = backend.write("/workspace/candidate_metadata.json", "{}\n")
    rejected = backend.write("/other.py", "import torch\n")

    assert accepted.error is None
    assert accepted.path == "/candidate.py"
    assert accepted_routed.error is None
    assert accepted_routed.path == "/candidate_metadata.json"
    assert rejected.error == "backend write path is not allowlisted"


class _FakeBackend:
    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=None, path=file_path)


def test_deep_agents_harness_exports_only_after_virtual_validation(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "tracked.txt").write_text("unchanged", encoding="utf-8")
    run_dir = repo_root / "artifacts" / "discovery" / "run_001"
    runner = _successful_runner()

    result = run_deep_agents_candidate_harness(
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[999_991],
        run_dir=run_dir,
        repo_root=repo_root,
        runner=runner,
    )

    assert result.run_record.status == "succeeded"
    assert result.run_record.candidate_harness_runtime == "deep_agents"
    assert result.run_record.agent_runtime == "deep_agents"
    assert result.run_record.virtual_workspace is True
    assert result.run_record.filesystem_tool_access == "built_in_filesystem_only"
    assert result.accepted_artifact_dir is not None
    assert (result.accepted_artifact_dir / CANDIDATE_MODULE_PATH).exists()
    assert not Path(result.manifest.workspace_path).exists()
    assert runner.request is not None
    assert sorted(runner.request.virtual_input_files) == [
        "/task/candidate_metadata_template.json",
        "/task/prompt.md",
        "/task/task_packet.json",
    ]

    run_log = json.loads((result.accepted_artifact_dir / CANDIDATE_RUN_LOG_PATH).read_text())
    assert run_log["shell"] is False
    assert run_log["mcp"] is False
    assert run_log["web"] is False
    assert run_log["custom_tools"] is False


def test_deep_agents_harness_rejects_prompt_repo_local_skill_path(tmp_path: Path) -> None:
    runner = _successful_runner()

    result = run_deep_agents_candidate_harness(
        task_packet=_task_packet(),
        prompt_text=_prompt_text() + "\nRead .cursor/skills/gpu-hot-path-review/SKILL.md.",
        hidden_seed_ids=[],
        run_dir=tmp_path / "run",
        repo_root=tmp_path,
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert ".cursor/skills/*" in str(result.run_record.failure_reason)
    assert runner.request is None


def test_deep_agents_harness_redacts_hidden_seed_from_session(tmp_path: Path) -> None:
    runner = FakeDeepAgentsCandidateRunner(
        output_files={
            CANDIDATE_MODULE_PATH: _candidate_source(),
            CANDIDATE_METADATA_PATH: _candidate_metadata(),
        },
        session_events=({"type": "assistant", "text": "checked 999991"},),
    )

    result = run_deep_agents_candidate_harness(
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[999_991],
        run_dir=tmp_path / "run",
        repo_root=tmp_path,
        runner=runner,
    )

    assert result.run_record.status == "succeeded"
    assert result.accepted_artifact_dir is not None
    session_text = (result.accepted_artifact_dir / CANDIDATE_SESSION_OUTPUT_PATH).read_text()
    assert "999991" not in session_text
    assert "[REDACTED_HIDDEN_PROMOTION_SEED]" in session_text


def test_deep_agents_harness_rejects_credential_leak(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("inf_key", "secret-token")
    runner = FakeDeepAgentsCandidateRunner(
        output_files={
            CANDIDATE_MODULE_PATH: _candidate_source() + "\n# secret-token\n",
            CANDIDATE_METADATA_PATH: _candidate_metadata(),
        }
    )

    result = run_deep_agents_candidate_harness(
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        run_dir=tmp_path / "run",
        repo_root=tmp_path,
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.redaction_status == "failed"
    assert result.run_record.failure_category == "hidden_seed_access"
    assert result.accepted_artifact_dir is None


def test_deep_agents_harness_rejects_forbidden_virtual_outputs(tmp_path: Path) -> None:
    bad_cases: list[tuple[str, FakeDeepAgentsCandidateRunner, str]] = [
        (
            "non-allowlisted",
            FakeDeepAgentsCandidateRunner(
                output_files={
                    CANDIDATE_MODULE_PATH: _candidate_source(),
                    CANDIDATE_METADATA_PATH: _candidate_metadata(),
                    "extra.json": "{}\n",
                }
            ),
            "not allowlisted",
        ),
        (
            "path traversal",
            FakeDeepAgentsCandidateRunner(
                output_files={
                    "../candidate.py": _candidate_source(),
                    CANDIDATE_METADATA_PATH: _candidate_metadata(),
                }
            ),
            "relative workspace path",
        ),
        (
            "symlink",
            FakeDeepAgentsCandidateRunner(
                output_files={
                    CANDIDATE_MODULE_PATH: _candidate_source(),
                    CANDIDATE_METADATA_PATH: _candidate_metadata(),
                },
                symlink_paths=("candidate.py",),
            ),
            "symlink",
        ),
        (
            "custom tool",
            FakeDeepAgentsCandidateRunner(
                output_files={
                    CANDIDATE_MODULE_PATH: _candidate_source(),
                    CANDIDATE_METADATA_PATH: _candidate_metadata(),
                },
                tool_calls=("shell",),
            ),
            "custom tool",
        ),
    ]

    for label, runner, reason in bad_cases:
        result = run_deep_agents_candidate_harness(
            task_packet=_task_packet(),
            prompt_text=_prompt_text(),
            hidden_seed_ids=[],
            run_dir=tmp_path / label,
            repo_root=tmp_path,
            runner=runner,
        )

        assert result.run_record.status == "rejected", label
        assert result.run_record.failure_category == "forbidden_side_effect", label
        assert reason in str(result.run_record.failure_reason), label
        assert result.accepted_artifact_dir is None


def test_deep_agents_harness_rejects_source_tree_side_effect(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = _successful_runner()
    runner.side_effect_path = repo_root / "src" / "inventory_lab" / "side_effect.py"

    result = run_deep_agents_candidate_harness(
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        run_dir=repo_root / "run",
        repo_root=repo_root,
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "forbidden_side_effect"
    assert "changed repo files outside workspace" in str(result.run_record.failure_reason)


def test_deep_agents_harness_rejects_invalid_metadata_and_static_scan_cases(
    tmp_path: Path,
) -> None:
    invalid_metadata = json.loads(_candidate_metadata())
    invalid_metadata["action_format"] = "not_an_action_format"
    cases = [
        (
            "invalid_metadata",
            _candidate_source(),
            json.dumps(invalid_metadata),
            "candidate metadata is invalid",
        ),
        (
            "forbidden_import",
            "import os\n\n" + _candidate_source(),
            _candidate_metadata(),
            "forbidden import",
        ),
        (
            "host_sync",
            _candidate_source().replace(
                "return torch.zeros(",
                "observation.cpu()\n        return torch.zeros(",
            ),
            _candidate_metadata(),
            "host-synchronization",
        ),
        (
            "direct_eval",
            _candidate_source().replace(
                "return torch.zeros(",
                "eval('1')\n        return torch.zeros(",
            ),
            _candidate_metadata(),
            "forbidden call 'eval()'",
        ),
        (
            "eval_in_act",
            _module_eval_candidate_source().replace(
                "return torch.zeros(",
                "self.eval()\n        return torch.zeros(",
            ),
            _candidate_metadata(),
            "eval() mode switch inside act()",
        ),
    ]

    for label, source, metadata, reason in cases:
        result = run_deep_agents_candidate_harness(
            task_packet=_task_packet(),
            prompt_text=_prompt_text(),
            hidden_seed_ids=[],
            run_dir=tmp_path / label,
            repo_root=tmp_path,
            runner=FakeDeepAgentsCandidateRunner(
                output_files={
                    CANDIDATE_MODULE_PATH: source,
                    CANDIDATE_METADATA_PATH: metadata,
                }
            ),
        )

        assert result.run_record.status == "rejected", label
        assert result.run_record.failure_category == "static_check_failed", label
        assert reason in str(result.run_record.failure_reason), label


def test_deep_agents_harness_allows_module_eval_setup_outside_act(tmp_path: Path) -> None:
    result = run_deep_agents_candidate_harness(
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        run_dir=tmp_path / "module_eval_setup",
        repo_root=tmp_path,
        runner=FakeDeepAgentsCandidateRunner(
            output_files={
                CANDIDATE_MODULE_PATH: _module_eval_candidate_source(),
                CANDIDATE_METADATA_PATH: _candidate_metadata(),
            }
        ),
    )

    assert result.run_record.status == "succeeded"
    assert result.accepted_artifact_dir is not None


def test_deep_agents_harness_rejects_missing_runtime_hot_path_contract(
    tmp_path: Path,
) -> None:
    evaluation_plan = {"gate": "runtime_gpu_hot_path"}
    task_packet = _task_packet().model_copy(
        deep=True,
        update={
            "evaluation_plan": evaluation_plan,
            "contract_refs": {
                **_task_packet().contract_refs,
                "evaluation_plan": {
                    "version": "evaluation_plan.v1",
                    "hash": stable_hash(evaluation_plan),
                },
            },
        },
    )
    runner = _successful_runner()

    result = run_deep_agents_candidate_harness(
        task_packet=task_packet,
        prompt_text=_prompt_text() + " runtime_gpu_hot_path max_act_time_ratio act_timing_warmup "
        "act_timing_repeats runtime_sync_policy cuda_event cpu_runtime_diagnostic "
        "gpu_synchronization_evidence CPU timing is diagnostic only",
        hidden_seed_ids=[],
        run_dir=tmp_path / "run",
        repo_root=tmp_path,
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "runtime_hot_path_contract" in str(result.run_record.failure_reason)
    assert runner.request is None


def test_deep_agents_harness_rejects_missing_ts1_neural_contract(tmp_path: Path) -> None:
    api_contract = {"action_shape": "(B, 37)"}
    metadata = json.loads(_candidate_metadata())
    metadata.update(
        {
            "family": "policy_representation",
            "representation": "centralized_mlp",
            "policy_search_representation": "centralized_mlp",
            "implementation_mechanism": "agent_candidate",
            "action_format": "raw_representation",
            "uses_observation": True,
            "action_decoder": "evaluator_owned_nonnegativity_decode",
            "feature_contract": {
                "observation_scope": "global",
                "state_features": ["on-hand inventory I[n,k]"],
                "action_decoder": "evaluator_owned_nonnegativity_decode",
            },
        }
    )
    base = _task_packet()
    task_packet = base.model_copy(
        deep=True,
        update={
            "candidate_api_contract": api_contract,
            "candidate_metadata_template": metadata,
            "contract_refs": {
                **base.contract_refs,
                "candidate_api_contract": {
                    "version": "candidate_api_contract.v1",
                    "hash": stable_hash(api_contract),
                },
            },
        },
    )
    runner = _successful_runner()

    result = run_deep_agents_candidate_harness(
        task_packet=task_packet,
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        run_dir=tmp_path / "run",
        repo_root=tmp_path,
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "ts1_neural_implementation_contract" in str(result.run_record.failure_reason)
    assert runner.request is None


def _default_mdp_declaration() -> dict:
    return {
        "state_variables": {"reads": ["observation"], "changes": []},
        "decision_variables": {
            "emits": "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs",
            "changes": [],
        },
        "exogenous_information": {"reads": [], "changes": []},
        "transition_function": {"reads": "simulator outputs only", "changes": []},
        "objective_function": {
            "training_proxy": None,
            "final_metric": "mean_total_cost",
            "changes": [],
        },
    }


def _candidate_metadata() -> str:
    payload = {
        "family": "direct_policy",
        "representation": "no_order",
        "policy_search_representation": "direct_policy",
        "implementation_mechanism": "agent_candidate",
        "hypothesis": "candidate-local no-order policy for harness smoke",
        "mdp_declaration": _default_mdp_declaration(),
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy"],
        "device": "cpu",
        "budgets": {"timeout_sec": 10, "memory_bytes": -1, "device": "cpu"},
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _candidate_source() -> str:
    return """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
    """


def _module_eval_candidate_source() -> str:
    return """
import torch


class CandidatePolicy(torch.nn.Module):
    family = "direct_policy"

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(1))

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device
        self.to(device)
        self.eval()

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        ) + self.offset * 0.0
    """


def _prompt_text() -> str:
    return (
        "Implement `candidate.py` and `candidate_metadata.json` using "
        "`task_packet.json` and `candidate_metadata_template.json`. Define "
        "`CandidatePolicy` and `CANDIDATE_METADATA`. Preserve "
        "`expected_outputs.required_metadata_fields`. Include the "
        "ts1_neural_implementation_contract when neural metadata is requested. "
        "Implement `reset(*, batch_size: int, device: str)` and "
        "`act(observation, context)`. The observation is a flat 2-D torch.Tensor "
        "and uses observation values. Use `context.action_dim` for output shape "
        "(B, |F|). Neural implementations must be torch.nn.Module-backed, "
        "module-backed, use evaluator-owned action decoding, vectorized "
        "device-native act, setup outside rollout-facing act, and no action-scale "
        "probes for centralized_mlp, decentralized_mlp, or gnn_policy. "
        "The runtime_gpu_hot_path contract uses validated "
        "DiscoveryConfig.runtime_gpu_hot_path.budget, max_act_time_ratio, "
        "act_timing_warmup, act_timing_repeats, runtime_sync_policy, cuda_event, "
        "cpu_runtime_diagnostic, gpu_synchronization_evidence, and CPU timing is "
        "diagnostic only. Use no static torch tensor factories inside act; "
        "torch.arange and torch.zeros setup should use reusable masks, offsets, "
        "and shape buffers in reset. Do not use .cpu(), .numpy(), .item(), tolist(), "
        "per-environment Python loops, filesystem, network, subprocess, or "
        "agent calls in act()."
    )


def _task_packet() -> CodingTaskPacket:
    api_contract = {"action_shape": "(B, |F|)"}
    governance = {"no_simulator_semantic_changes": True}
    evaluation = {"gate": "static_scan"}
    context_hash = "hash-context-pack"
    return CodingTaskPacket(
        task_packet_id="task_001",
        created_at=NOW,
        prompt_id="prompt_001",
        idea_ids=["idea_001"],
        selector_decision_id="selector_001",
        baseline_pack_id="baseline_pack_001",
        allowed_mutation_surface=["candidate_policy"],
        candidate_api_contract=api_contract,
        candidate_metadata_template=json.loads(_candidate_metadata()),
        expected_outputs=task_packet_expected_outputs("task_001"),
        artifact_output_dir=candidate_artifact_output_dir("task_001"),
        review_gate_requirements={"static_scan": True},
        evaluation_plan=evaluation,
        governance_constraints=governance,
        task_packet_hash="hash-task",
        prompt_hash="hash-prompt",
        input_artifact_hashes={
            "context/context_pack.json": context_hash,
            "task_packets/task_001.json": "hash-task",
        },
        context_pack_ref={
            "context_pack_artifact_id": "context/context_pack.json",
            "context_pack_id": "context_pack_001",
            "context_pack_hash": context_hash,
        },
        contract_refs={
            "candidate_api_contract": {
                "version": "candidate_api_contract.v1",
                "hash": stable_hash(api_contract),
            },
            "governance_constraints": {
                "version": "governance_constraints.v1",
                "hash": stable_hash(governance),
            },
            "evaluation_plan": {
                "version": "evaluation_plan.v1",
                "hash": stable_hash(evaluation),
            },
        },
        budget_report={
            "task_packet": {
                "max_items": 16,
                "max_chars_per_item": 1500,
                "max_total_chars": 12000,
                "max_bytes": 65536,
                "raw_source_count": 5,
                "included_count": 5,
                "omitted_count": 0,
                "emitted_chars": 1000,
                "emitted_bytes": 1000,
                "truncation_reason": None,
                "inclusion_reason": "unit_test_task_packet",
            }
        },
        coding_agent_profile=RUNTIME_NEUTRAL_CODING_PROFILE,
    )
