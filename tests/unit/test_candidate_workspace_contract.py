"""Unit tests for the runtime-neutral candidate workspace contract."""

from __future__ import annotations

from pathlib import Path

from inventory_lab.discovery.candidate_workspace_contract import (
    CANDIDATE_METADATA_PATH,
    CANDIDATE_METADATA_TEMPLATE_PATH,
    CANDIDATE_MODULE_PATH,
    CANDIDATE_NOTES_PATH,
    CANDIDATE_TASK_PACKET_PATH,
    candidate_workspace_allowed_output_paths,
    candidate_workspace_contract_metadata,
    candidate_workspace_required_outputs,
    forbidden_candidate_workspace_prompt_path_references,
    missing_candidate_workspace_prompt_contract_tokens,
    task_packet_expected_outputs,
)
from inventory_lab.discovery.deep_agents_graphs import load_deep_agents_workflow_config
from inventory_lab.discovery.deep_agents_permissions import (
    assert_candidate_implementation_profile_isolated,
    load_deep_agents_permissions_config,
)
from inventory_lab.discovery.opencode_contract import (
    forbidden_opencode_prompt_path_references,
    missing_opencode_prompt_contract_tokens,
    opencode_allowed_output_paths,
    opencode_required_outputs,
)


def _complete_prompt() -> str:
    return (
        "Implement `candidate.py` and `candidate_metadata.json` using "
        "`task_packet.json` and `candidate_metadata_template.json`. Define "
        "`CandidatePolicy` and `CANDIDATE_METADATA`. Preserve "
        "`expected_outputs.required_metadata_fields`. Implement "
        "`reset(*, batch_size: int, device: str)` and "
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
        "diagnostic only. Do not use .cpu(), .numpy(), .item(), tolist(), "
        "per-environment Python loops, filesystem, network, subprocess, or "
        "agent calls in act()."
    )


def test_candidate_workspace_contract_owns_required_outputs_and_metadata() -> None:
    required = candidate_workspace_required_outputs()
    expected = task_packet_expected_outputs("task_123")
    metadata = candidate_workspace_contract_metadata("task_123")

    assert required == {
        "candidate_module": CANDIDATE_MODULE_PATH,
        "candidate_metadata": CANDIDATE_METADATA_PATH,
        "run_log": "run/opencode.log",
        "file_hash_manifest": "run/file_hashes.json",
    }
    assert candidate_workspace_allowed_output_paths() == [
        CANDIDATE_MODULE_PATH,
        CANDIDATE_METADATA_PATH,
        "run/opencode.log",
        "run/file_hashes.json",
        CANDIDATE_NOTES_PATH,
    ]
    assert expected["candidate_file"] == CANDIDATE_MODULE_PATH
    assert expected["candidate_metadata_file"] == CANDIDATE_METADATA_PATH
    assert expected["accepted_artifact_output_dir"] == "candidates/task_123"
    assert metadata["required_outputs"] == required
    assert metadata["task_packet_expected_outputs"] == expected


def test_opencode_contract_names_are_legacy_wrappers() -> None:
    prompt = _complete_prompt()

    assert opencode_required_outputs() == candidate_workspace_required_outputs()
    assert opencode_allowed_output_paths() == candidate_workspace_allowed_output_paths()
    assert missing_opencode_prompt_contract_tokens(prompt) == (
        missing_candidate_workspace_prompt_contract_tokens(prompt)
    )
    assert forbidden_opencode_prompt_path_references(prompt) == (
        forbidden_candidate_workspace_prompt_path_references(prompt)
    )


def test_candidate_workspace_prompt_rejects_forbidden_legacy_cases() -> None:
    prompt = _complete_prompt()

    assert missing_candidate_workspace_prompt_contract_tokens(prompt) == []
    assert (
        CANDIDATE_TASK_PACKET_PATH
        in missing_candidate_workspace_prompt_contract_tokens(
            prompt.replace(f"`{CANDIDATE_TASK_PACKET_PATH}`", "`task.json`")
        )
    )
    permissive = prompt.replace(
        "Do not use .cpu(), .numpy(), .item(), tolist(),",
        "You may use .cpu(), .numpy(), .item(), tolist(),",
    ).replace(
        "and no action-scale probes for centralized_mlp, decentralized_mlp, or gnn_policy",
        "for centralized_mlp, decentralized_mlp, or gnn_policy",
    )
    missing = missing_candidate_workspace_prompt_contract_tokens(permissive)
    assert ".cpu()" in missing
    assert ".numpy()" in missing
    assert ".item()" in missing
    assert "tolist()" in missing


def test_candidate_workspace_prompt_rejects_candidate_invisible_paths() -> None:
    forbidden = forbidden_candidate_workspace_prompt_path_references(
        _complete_prompt()
        + "\nRead context/context_pack.json, ideas/idea_001.json, "
        "candidate_evidence/candidate_001.json, artifacts/discovery/run, and "
        ".cursor/skills/gpu-hot-path-review/SKILL.md."
    )

    assert forbidden == [
        ".cursor/skills/*",
        "context/context_pack.json",
        "ideas/*.json",
        "candidate_evidence/*.json",
        "artifacts/discovery/*",
    ]


def test_task_packet_expected_outputs_reference_candidate_workspace_files() -> None:
    expected = task_packet_expected_outputs("task_001")

    assert expected["candidate_file"] == CANDIDATE_MODULE_PATH
    assert expected["candidate_metadata_file"] == CANDIDATE_METADATA_PATH
    assert expected["optional_notes_file"] == CANDIDATE_NOTES_PATH
    assert CANDIDATE_METADATA_TEMPLATE_PATH != CANDIDATE_METADATA_PATH


def test_deep_agents_candidate_config_uses_builtin_filesystem_only() -> None:
    workflow = load_deep_agents_workflow_config(
        Path("configs/discovery/deep_agents/implement_candidate.yaml")
    )
    permissions = load_deep_agents_permissions_config(workflow.permissions_config)

    assert workflow.general["candidate_coding_tools"] == "built_in_filesystem_only"
    assert workflow.general["custom_tools_exposed_to_candidate"] == []
    assert workflow.tools == {}
    assert workflow.supervisor is not None
    assert workflow.supervisor.tools == []
    assert workflow.subagents[0].tools == []
    assert_candidate_implementation_profile_isolated(permissions)
