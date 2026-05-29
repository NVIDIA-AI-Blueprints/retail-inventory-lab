"""Unit tests for the repo-owned OpenCode harness."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from inventory_lab.discovery.candidate_workspace_contract import (
    CANDIDATE_METADATA_PATH,
    CANDIDATE_MODULE_PATH,
    CANDIDATE_NOTES_PATH,
    candidate_artifact_output_dir,
    candidate_workspace_allowed_output_paths,
    candidate_workspace_required_outputs,
    task_packet_expected_outputs,
)
from inventory_lab.discovery.constants import (
    OPENCODE_REQUIRED_CODING_PROFILE,
)
from inventory_lab.discovery.models import CodingTaskPacket, OpenCodeJobManifest
from inventory_lab.discovery.opencode_harness import (
    OPENCODE_PROJECT_CONFIG_PATH,
    OPENCODE_PROMPT_PATH,
    OPENCODE_RUN_MESSAGE,
    OPENCODE_SESSION_OUTPUT_PATH,
    OpenCodeHarnessConfig,
    OpenCodeOutputLimits,
    OpenCodeProcessResult,
    OpenCodeProcessRunner,
    opencode_command_template_hash,
    run_opencode_harness,
)
from inventory_lab.discovery.prompts import stable_hash
from inventory_lab.discovery.seed_visibility import find_seed_id_leaks

NOW = "2026-05-20T00:00:00+00:00"


@dataclass
class FakeOpenCodeRunner(OpenCodeProcessRunner):
    writes: Mapping[str, str]
    exit_code: int | None = 0
    timeout_exceeded: bool = False
    session_output: str = '{"event":"done"}\n'
    side_effect_path: Path | None = None
    argv: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: Path | None = None

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_sec: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> OpenCodeProcessResult:
        self.argv = list(argv)
        self.env = dict(env)
        self.cwd = cwd
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text(self.session_output, encoding="utf-8")
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.write_text("", encoding="utf-8")
        for relative, content in self.writes.items():
            destination = cwd / Path(relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        if self.side_effect_path is not None:
            self.side_effect_path.parent.mkdir(parents=True, exist_ok=True)
            self.side_effect_path.write_text("outside workspace", encoding="utf-8")
        return OpenCodeProcessResult(
            exit_code=self.exit_code,
            timeout_exceeded=self.timeout_exceeded,
        )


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


def _prompt_text() -> str:
    return (
        "Implement `candidate.py` and `candidate_metadata.json` using "
        "`task_packet.json` and `candidate_metadata_template.json`. Define "
        "`CandidatePolicy` and `CANDIDATE_METADATA`. Implement "
        "metadata using task_packet.json expected_outputs.required_metadata_fields. "
        "`reset(*, batch_size: int, device: str)`. `act(observation, context)`. "
        "The observation is a flat 2-D torch.Tensor. "
        "Use context.action_dim as the action-width source of truth. "
        "If the metadata template names a neural "
        "policy-search representation, use a torch.nn.Module-backed policy. "
        "Do not use .cpu(), .numpy(), .item(), "
        "tolist(), tensor truthiness, tensor-to-Python conversion, "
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
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
    )


def _manifest(repo_root: Path) -> OpenCodeJobManifest:
    run_dir = repo_root / "artifacts" / "discovery" / "run_001"
    workspace_path = run_dir / "opencode" / "task_001"
    required_outputs = candidate_workspace_required_outputs()
    config = OpenCodeHarnessConfig(opencode_executable="fake-opencode")
    return OpenCodeJobManifest(
        manifest_id="opencode_job_001",
        created_at=NOW,
        task_packet_id="task_001",
        prompt_hash="hash-prompt",
        input_artifact_hashes={"task_packets/task_001.json": "hash-task"},
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
        run_dir=str(run_dir),
        workspace_path=str(workspace_path),
        timeout_sec=30,
        command_template_hash=opencode_command_template_hash(config),
        redaction_status="not_scanned",
        required_outputs=required_outputs,
        allowed_output_paths=candidate_workspace_allowed_output_paths(),
        output_hashes={},
        validation_intent={"review": "discover-review", "evaluation": "discover-evaluate"},
    )


def _successful_runner() -> FakeOpenCodeRunner:
    return FakeOpenCodeRunner(
        writes={
            CANDIDATE_MODULE_PATH: _candidate_source(),
            CANDIDATE_METADATA_PATH: _candidate_metadata(),
            CANDIDATE_NOTES_PATH: "candidate-local implementation notes\n",
        }
    )


def test_opencode_harness_success_uses_prompt_file_and_finalizes_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "secret-token")
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai-key")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "tracked.txt").write_text("unchanged", encoding="utf-8")
    runner = _successful_runner()
    config = OpenCodeHarnessConfig(opencode_executable="fake-opencode")

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[999_991],
        repo_root=repo_root,
        runtime_config=config,
        runner=runner,
    )

    assert result.run_record.status == "succeeded"
    assert result.output_summary is not None
    assert result.manifest.redaction_status == "passed"
    assert result.manifest.output_hashes == result.run_record.output_hashes
    assert result.manifest.required_outputs == candidate_workspace_required_outputs()
    assert result.manifest.allowed_output_paths == candidate_workspace_allowed_output_paths()
    assert result.accepted_artifact_dir is not None
    assert (result.accepted_artifact_dir / CANDIDATE_MODULE_PATH).exists()
    assert (Path(result.manifest.workspace_path) / OPENCODE_PROMPT_PATH).exists()
    opencode_config_path = Path(result.manifest.workspace_path) / OPENCODE_PROJECT_CONFIG_PATH
    assert opencode_config_path.exists()
    opencode_config = json.loads(opencode_config_path.read_text(encoding="utf-8"))
    assert opencode_config["enabled_providers"] == ["openai"]
    assert (
        opencode_config["provider"]["openai"]["models"]["openai/gpt-5.5"]["id"]
        == OPENCODE_REQUIRED_CODING_PROFILE
    )
    assert opencode_config["provider"]["openai"]["options"]["apiKey"] == "{env:inf_key}"
    assert opencode_config["permission"]["bash"] == "deny"
    assert opencode_config["permission"]["codesearch"] == "deny"
    assert opencode_config["permission"]["doom_loop"] == "deny"
    assert opencode_config["permission"]["external_directory"] == "deny"
    assert opencode_config["permission"]["glob"] == "deny"
    assert opencode_config["permission"]["grep"] == "deny"
    assert opencode_config["permission"]["list"] == "deny"
    assert opencode_config["permission"]["lsp"] == "deny"
    assert opencode_config["permission"]["question"] == "deny"
    assert opencode_config["permission"]["skill"] == "deny"
    assert opencode_config["permission"]["task"] == "deny"
    assert opencode_config["permission"]["todowrite"] == "deny"
    assert opencode_config["permission"]["webfetch"] == "deny"
    assert opencode_config["permission"]["websearch"] == "deny"
    read_permissions = opencode_config["permission"]["read"]
    assert "*" not in read_permissions
    assert read_permissions["*.env"] == "deny"
    assert read_permissions["*.env.*"] == "deny"
    assert read_permissions["*.env.example"] == "deny"
    assert read_permissions["task_packet.json"] == "allow"
    assert read_permissions["candidate_metadata_template.json"] == "allow"
    assert read_permissions[CANDIDATE_MODULE_PATH] == "allow"
    assert read_permissions[CANDIDATE_METADATA_PATH] == "allow"
    assert read_permissions[str(Path(result.manifest.workspace_path) / "task_packet.json")] == (
        "allow"
    )
    assert read_permissions["docs/**"] == "deny"
    assert read_permissions["src/**"] == "deny"
    assert read_permissions["configs/**"] == "deny"
    assert read_permissions["PLAN.md"] == "deny"
    assert read_permissions[str(repo_root / "docs/**")] == "deny"
    assert read_permissions[str(repo_root / "src/**")] == "deny"
    assert read_permissions[str(repo_root / "configs/**")] == "deny"
    assert read_permissions[str(repo_root / "PLAN.md")] == "deny"
    assert (
        str(Path(result.manifest.workspace_path).parent / "sibling" / "task_packet.json")
        not in read_permissions
    )
    assert opencode_config["mcp"] == {}
    assert _prompt_text() not in runner.argv
    assert runner.argv[:8] == [
        "fake-opencode",
        "run",
        "--model",
        OPENCODE_REQUIRED_CODING_PROFILE,
        "--dir",
        result.manifest.workspace_path,
        "--format",
        "json",
    ]
    assert "--pure" in runner.argv
    assert runner.argv[runner.argv.index("--pure") + 1] == OPENCODE_RUN_MESSAGE
    assert "--file" in runner.argv
    assert runner.argv[runner.argv.index("--file") + 1] == OPENCODE_PROMPT_PATH
    assert runner.env["inf_key"] == "secret-token"
    assert "OPENAI_API_KEY" not in runner.env
    assert Path(runner.env["HOME"]).is_relative_to(Path(result.manifest.run_dir))
    assert not Path(runner.env["HOME"]).is_relative_to(Path(result.manifest.workspace_path))
    assert runner.env["GIT_CEILING_DIRECTORIES"] == str(Path(result.manifest.workspace_path).parent)


def test_opencode_harness_rejects_session_reads_outside_workspace(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    outside_path = repo_root / "src" / "inventory_lab" / "discovery" / "evaluator.py"
    outside_path.parent.mkdir(parents=True)
    outside_path.write_text("# candidate-invisible evaluator internals\n", encoding="utf-8")
    session_output = (
        json.dumps(
            {
                "type": "tool_use",
                "part": {
                    "tool": "read",
                    "state": {
                        "status": "completed",
                        "input": {"filePath": str(outside_path)},
                    },
                },
            }
        )
        + "\n"
    )
    runner = FakeOpenCodeRunner(
        writes={
            CANDIDATE_MODULE_PATH: _candidate_source(),
            CANDIDATE_METADATA_PATH: _candidate_metadata(),
        },
        session_output=session_output,
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "forbidden_side_effect"
    assert "outside the controlled workspace" in str(result.run_record.failure_reason)
    assert str(outside_path) in str(result.run_record.failure_reason)


def test_opencode_harness_allows_denied_outside_read_attempts(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    outside_path = repo_root / "docs" / "agent_governance.md"
    session_output = (
        json.dumps(
            {
                "type": "tool_use",
                "part": {
                    "tool": "read",
                    "state": {
                        "status": "error",
                        "input": {"filePath": str(outside_path)},
                        "error": "permission denied",
                    },
                },
            }
        )
        + "\n"
    )
    runner = FakeOpenCodeRunner(
        writes={
            CANDIDATE_MODULE_PATH: _candidate_source(),
            CANDIDATE_METADATA_PATH: _candidate_metadata(),
        },
        session_output=session_output,
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "succeeded"
    assert result.output_summary is not None


def test_opencode_harness_rejects_prompt_missing_task_packet_contract_before_launch(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = _successful_runner()

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=(
            "Implement candidate.py and candidate_metadata.json with CandidatePolicy "
            "and CANDIDATE_METADATA."
        ),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "task_packet.json" in str(result.run_record.failure_reason)
    assert "act(observation, context)" in str(result.run_record.failure_reason)
    assert runner.argv == []


def test_opencode_harness_rejects_prompt_with_candidate_invisible_artifact_path(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = _successful_runner()

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=(
            _prompt_text() + "\nRead context/context_pack.json and ideas/idea_dynamic_policy.json "
            "from the run directory before implementation."
        ),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "candidate-invisible run-dir artifact path" in str(result.run_record.failure_reason)
    assert "context/context_pack.json" in str(result.run_record.failure_reason)
    assert "ideas/*.json" in str(result.run_record.failure_reason)
    assert runner.argv == []


def test_opencode_harness_rejects_prompt_missing_reset_contract_before_launch(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = _successful_runner()

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text().replace(
            "`reset(*, batch_size: int, device: str)`. ",
            "",
        ),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "reset(*, batch_size: int, device: str)" in str(result.run_record.failure_reason)
    assert runner.argv == []


def test_opencode_harness_rejects_prompt_missing_observation_tensor_contract(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = _successful_runner()

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text().replace(
            "The observation is a flat 2-D torch.Tensor. ",
            "Take observation as a dict or struct of named state fields. ",
        ),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "observation is a flat 2-d torch.tensor" in str(result.run_record.failure_reason)
    assert runner.argv == []


def test_opencode_harness_rejects_prompt_missing_metadata_fields_contract_before_launch(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = _successful_runner()

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=(
            "Implement candidate.py and candidate_metadata.json using "
            "task_packet.json and candidate_metadata_template.json. Define "
            "CandidatePolicy and CANDIDATE_METADATA. Implement "
            "reset(*, batch_size: int, device: str). act(observation, context). "
            "Use context.action_dim as the action-width source of truth. "
            "If the metadata template names a neural "
            "policy-search representation, use a torch.nn.Module-backed policy. "
            "Do not use .cpu(), .numpy(), .item(), "
            "tolist(), tensor truthiness, tensor-to-Python conversion, "
            "per-environment Python loops, filesystem, network, subprocess, or "
            "agent calls in act()."
        ),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "expected_outputs.required_metadata_fields" in str(result.run_record.failure_reason)
    assert runner.argv == []


def test_opencode_harness_rejects_permissive_unsafe_prompt_before_launch(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = _successful_runner()

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=(
            "Implement candidate.py and candidate_metadata.json using "
            "task_packet.json and candidate_metadata_template.json. Define "
            "CandidatePolicy and CANDIDATE_METADATA. Implement "
            "reset(*, batch_size: int, device: str). act(observation, context). "
            "Use context.action_dim as the action-width source of truth. "
            "If the metadata template names a neural "
            "policy-search representation, use a torch.nn.Module-backed policy. "
            "You may use .cpu(), .numpy(), .item(), "
            "tolist(), per-environment Python loops, filesystem, network, "
            "subprocess, and agent calls in act() when useful."
        ),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    reason = str(result.run_record.failure_reason)
    assert ".cpu()" in reason
    assert "filesystem" in reason
    assert "agent calls in act" in reason
    assert runner.argv == []


def test_opencode_harness_rejects_candidate_metadata_representation_drift(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    metadata = json.loads(_candidate_metadata())
    metadata["representation"] = "gnn_policy"
    metadata["policy_search_representation"] = "gnn_policy"
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        }
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "semantic_drift"
    assert "representation" in str(result.run_record.failure_reason)
    assert "policy_search_representation" in str(result.run_record.failure_reason)


def test_opencode_harness_loads_missing_credential_from_repo_env_file(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("inf_key", raising=False)
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    secret = "nvapi-dotenv-secret"
    (repo_root / ".env").write_text(f"inf_key='{secret}'\n", encoding="utf-8")
    runner = _successful_runner()

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "succeeded"
    assert runner.env["inf_key"] == secret
    workspace_path = Path(result.manifest.workspace_path)
    run_log_text = (workspace_path / "run" / "opencode.log").read_text(encoding="utf-8")
    opencode_config_text = (workspace_path / OPENCODE_PROJECT_CONFIG_PATH).read_text(
        encoding="utf-8"
    )
    assert secret not in run_log_text
    assert secret not in opencode_config_text
    assert "{env:inf_key}" in opencode_config_text


def test_opencode_harness_redacts_hidden_seed_from_session_output(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": _candidate_metadata(),
        },
        session_output='{"event":"assistant","text":"checked hidden seed 999991"}\n',
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[999_991],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "succeeded"
    workspace_path = Path(result.manifest.workspace_path)
    session_text = (workspace_path / OPENCODE_SESSION_OUTPUT_PATH).read_text(encoding="utf-8")
    run_log = json.loads((workspace_path / "run" / "opencode.log").read_text(encoding="utf-8"))
    assert find_seed_id_leaks(session_text, [999_991]) == []
    assert "[REDACTED_HIDDEN_PROMOTION_SEED]" in session_text
    assert (
        result.run_record.opencode_session_output_hash
        == hashlib.sha256(session_text.encode("utf-8")).hexdigest()
    )
    assert (
        run_log["process_output_redaction"][OPENCODE_SESSION_OUTPUT_PATH][
            "hidden_seed_tokens_redacted"
        ]
        == 1
    )


def test_opencode_harness_redacts_credential_from_session_output_and_fails_closed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "999991")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": _candidate_metadata(),
        },
        session_output='{"event":"assistant","text":"credential 999991"}\n',
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[999_991],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.redaction_status == "failed"
    assert result.run_record.failure_category == "hidden_seed_access"
    workspace_path = Path(result.manifest.workspace_path)
    session_text = (workspace_path / OPENCODE_SESSION_OUTPUT_PATH).read_text(encoding="utf-8")
    run_log = json.loads((workspace_path / "run" / "opencode.log").read_text(encoding="utf-8"))
    assert "999991" not in session_text
    assert "[REDACTED_CREDENTIAL]" in session_text
    assert (
        run_log["process_output_redaction"][OPENCODE_SESSION_OUTPUT_PATH][
            "credential_values_redacted"
        ]
        == 1
    )


def test_opencode_harness_uses_task_packet_context_artifact_id_for_hash_citation(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    payload = _task_packet().model_dump(mode="json")
    context_hash = payload["context_pack_ref"]["context_pack_hash"]
    payload["context_pack_ref"]["context_pack_artifact_id"] = "context/custom_pack.json"
    payload["input_artifact_hashes"] = {
        "context/custom_pack.json": context_hash,
        "task_packets/task_001.json": "hash-task",
    }

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=CodingTaskPacket.model_validate(payload),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=_successful_runner(),
    )

    assert result.run_record.status == "succeeded"


def test_opencode_harness_ignores_stale_nonaccepted_artifact_dir_bytes(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    manifest = _manifest(repo_root)
    stale_pyc = (
        Path(manifest.run_dir)
        / _task_packet().artifact_output_dir
        / "__pycache__"
        / "candidate.cpython-311.pyc"
    )
    stale_pyc.parent.mkdir(parents=True, exist_ok=True)
    stale_pyc.write_bytes(b"\x00\xffnot utf-8")

    result = run_opencode_harness(
        manifest=manifest,
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=_successful_runner(),
    )

    assert result.run_record.status == "succeeded"
    assert result.output_summary is not None
    assert "__pycache__/candidate.cpython-311.pyc" not in (
        result.output_summary.accepted_output_paths
    )
    assert stale_pyc.exists()


def test_opencode_harness_rejects_prompt_generator_task_packet_before_launch(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    payload = _task_packet().model_dump(mode="json")
    payload["candidate_api_contract"] = {"api_version": "1.0", "methods": ["POST"]}
    payload["candidate_metadata_template"] = {
        "allowed_imports": ["json", "os"],
        "budgets": {"compute_units": 4, "memory_mb": 512},
        "device": "cpu",
        "family": "openai",
        "hypothesis": "Generate candidate code from prompt",
        "mdp_declaration": "Standard MDP",
        "mutation_scope": ["candidate_config"],
        "policy_search_representation": "gpt-5.5",
        "representation": "gpt-5.5",
    }
    payload["contract_refs"]["candidate_api_contract"]["hash"] = stable_hash(
        payload["candidate_api_contract"]
    )
    runner = _successful_runner()

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=CodingTaskPacket.model_validate(payload),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "candidate_metadata_template" in str(result.run_record.failure_reason)
    assert runner.argv == []


def test_opencode_harness_rejects_task_packet_manifest_output_mismatch_before_launch(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    payload = _task_packet().model_dump(mode="json")
    bad_outputs = task_packet_expected_outputs("task_001")
    accepted_outputs = bad_outputs["accepted_artifacts_after_harness_copy"]
    assert isinstance(accepted_outputs, dict)
    bad_outputs["candidate_file"] = accepted_outputs["candidate_file"]
    bad_outputs["candidate_metadata_file"] = accepted_outputs["candidate_metadata_file"]
    payload["expected_outputs"] = bad_outputs
    runner = _successful_runner()

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=CodingTaskPacket.model_validate(payload),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "expected_outputs.candidate_file" in str(result.run_record.failure_reason)
    assert runner.argv == []


def test_opencode_harness_rejects_hidden_seed_before_writing_prompt(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    manifest = _manifest(repo_root)

    result = run_opencode_harness(
        manifest=manifest,
        task_packet=_task_packet(),
        prompt_text=_prompt_text() + " Do not reveal hidden promotion seed 999991.",
        hidden_seed_ids=[999_991],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=_successful_runner(),
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "hidden_seed_access"
    assert result.run_record.redaction_status == "failed"
    assert not (Path(manifest.workspace_path) / OPENCODE_PROMPT_PATH).exists()


def test_opencode_harness_rejects_nonallowlisted_workspace_file(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": _candidate_metadata(),
            "unexpected.txt": "not allowed",
        }
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "forbidden_side_effect"
    assert "not allowlisted" in str(result.run_record.failure_reason)


def test_opencode_harness_ignores_legacy_workspace_home_state(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": _candidate_metadata(),
            ".opencode-home/auth.json": "{}\n",
        }
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "succeeded"
    assert Path(runner.env["HOME"]) == Path(result.manifest.run_dir) / "opencode_home"


def test_opencode_harness_rejects_source_tree_side_effect(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "tracked.txt").write_text("unchanged", encoding="utf-8")
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": _candidate_metadata(),
        },
        side_effect_path=repo_root / "outside.txt",
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "forbidden_side_effect"
    assert "outside workspace/run_dir" in str(result.run_record.failure_reason)


def test_opencode_harness_rejects_command_template_mismatch(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    manifest = _manifest(repo_root).model_copy(update={"command_template_hash": "stale"})

    result = run_opencode_harness(
        manifest=manifest,
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=_successful_runner(),
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert "command_template_hash" in str(result.run_record.failure_reason)


def test_opencode_harness_requires_pure_safe_mode_flag(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    config = OpenCodeHarnessConfig(
        opencode_executable="fake-opencode",
        safe_mode_flags=(),
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=config,
        runner=_successful_runner(),
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "forbidden_side_effect"
    assert "safe-mode flags" in str(result.run_record.failure_reason)


def test_opencode_harness_rejects_dangerous_permission_bypass_flag(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    config = OpenCodeHarnessConfig(
        opencode_executable="fake-opencode",
        safe_mode_flags=("--pure", "--dangerously-skip-permissions"),
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=config,
        runner=_successful_runner(),
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "forbidden_side_effect"
    assert "dangerous OpenCode flag" in str(result.run_record.failure_reason)


def test_opencode_harness_rejects_opencode_config_modification(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(
        writes={
            "candidate.py": _candidate_source(),
            "candidate_metadata.json": _candidate_metadata(),
            OPENCODE_PROJECT_CONFIG_PATH: "{}\n",
        }
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "forbidden_side_effect"
    assert OPENCODE_PROJECT_CONFIG_PATH in str(result.run_record.failure_reason)


def test_opencode_harness_maps_timeout_to_timeout_category(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(writes={}, exit_code=None, timeout_exceeded=True)

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "timeout"
    assert result.run_record.failure_category == "timeout"
    assert result.run_record.timeout_exceeded is True


def test_opencode_harness_maps_nonzero_without_candidate_to_import_failed(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(writes={}, exit_code=1)

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "failed"
    assert result.run_record.failure_category == "import_failed"


def test_opencode_harness_maps_nonzero_with_candidate_to_static_check_failed(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(writes={"candidate.py": _candidate_source()}, exit_code=1)

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "failed"
    assert result.run_record.failure_category == "static_check_failed"


def test_opencode_harness_maps_invalid_metadata_to_static_check_failed(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    runner = FakeOpenCodeRunner(
        writes={"candidate.py": _candidate_source(), "candidate_metadata.json": "not json"}
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"


def test_opencode_harness_maps_accepted_bytes_budget_to_memory_budget(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    config = OpenCodeHarnessConfig(
        opencode_executable="fake-opencode",
        output_limits=OpenCodeOutputLimits(memory_budget_bytes=1),
    )

    result = run_opencode_harness(
        manifest=_manifest(repo_root),
        task_packet=_task_packet(),
        prompt_text=_prompt_text(),
        hidden_seed_ids=[],
        repo_root=repo_root,
        runtime_config=config,
        runner=_successful_runner(),
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "memory_budget_exceeded"
