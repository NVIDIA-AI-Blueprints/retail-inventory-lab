"""Historical OpenCode compatibility wrappers for the candidate workspace contract."""

from __future__ import annotations

from collections.abc import Mapping

from .candidate_workspace_contract import (
    CANDIDATE_FILE_HASH_MANIFEST_PATH,
    CANDIDATE_FORBIDDEN_GENERIC_OUTPUT_PATH,
    CANDIDATE_METADATA_PATH,
    CANDIDATE_METADATA_TEMPLATE_PATH,
    CANDIDATE_MODULE_PATH,
    CANDIDATE_NOTES_PATH,
    CANDIDATE_PROMPT_PATH,
    CANDIDATE_RUN_LOG_PATH,
    CANDIDATE_TASK_PACKET_PATH,
    CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS,
    candidate_artifact_output_dir,
    candidate_workspace_allowed_output_paths,
    candidate_workspace_contract_metadata,
    candidate_workspace_required_outputs,
    evaluation_plan_requires_runtime_hot_path_contract,
    forbidden_candidate_workspace_prompt_path_references,
    missing_candidate_workspace_prompt_contract_tokens,
    task_packet_expected_outputs,
)

OPENCODE_CANDIDATE_METADATA_PATH = CANDIDATE_METADATA_PATH
OPENCODE_CANDIDATE_MODULE_PATH = CANDIDATE_MODULE_PATH
OPENCODE_FILE_HASH_MANIFEST_PATH = CANDIDATE_FILE_HASH_MANIFEST_PATH
OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH = CANDIDATE_FORBIDDEN_GENERIC_OUTPUT_PATH
OPENCODE_METADATA_TEMPLATE_PATH = CANDIDATE_METADATA_TEMPLATE_PATH
OPENCODE_NOTES_PATH = CANDIDATE_NOTES_PATH
OPENCODE_PROMPT_PATH = CANDIDATE_PROMPT_PATH
OPENCODE_PROMPT_REQUIRED_TOKENS = CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS
OPENCODE_RUN_LOG_PATH = CANDIDATE_RUN_LOG_PATH
OPENCODE_TASK_PACKET_PATH = CANDIDATE_TASK_PACKET_PATH


def opencode_required_outputs() -> dict[str, str]:
    """Return historical OpenCode aliases for candidate workspace outputs."""
    return candidate_workspace_required_outputs()


def opencode_allowed_output_paths() -> list[str]:
    """Return historical OpenCode aliases for candidate workspace allowlists."""
    return candidate_workspace_allowed_output_paths()


def missing_opencode_prompt_contract_tokens(
    markdown_text: str,
    *,
    require_runtime_hot_path: bool = True,
    require_ts1_neural_contract: bool = False,
) -> list[str]:
    """Return missing candidate workspace tokens for legacy OpenCode callers."""
    return missing_candidate_workspace_prompt_contract_tokens(
        markdown_text,
        require_runtime_hot_path=require_runtime_hot_path,
        require_ts1_neural_contract=require_ts1_neural_contract,
    )


def forbidden_opencode_prompt_path_references(markdown_text: str) -> list[str]:
    """Return forbidden candidate-invisible paths for legacy OpenCode callers."""
    return forbidden_candidate_workspace_prompt_path_references(markdown_text)


def opencode_contract_metadata(task_packet_id: str | None = None) -> dict[str, object]:
    """Return legacy diagnostic metadata for the runtime-neutral workspace contract."""
    payload = candidate_workspace_contract_metadata(task_packet_id)
    payload["legacy_alias"] = "opencode_contract"
    return payload


def opencode_evaluation_plan_requires_runtime_hot_path_contract(
    evaluation_plan: Mapping[str, object],
) -> bool:
    """Compatibility alias for legacy OpenCode call sites."""
    return evaluation_plan_requires_runtime_hot_path_contract(evaluation_plan)


__all__ = [
    "OPENCODE_CANDIDATE_METADATA_PATH",
    "OPENCODE_CANDIDATE_MODULE_PATH",
    "OPENCODE_FILE_HASH_MANIFEST_PATH",
    "OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH",
    "OPENCODE_METADATA_TEMPLATE_PATH",
    "OPENCODE_NOTES_PATH",
    "OPENCODE_PROMPT_PATH",
    "OPENCODE_PROMPT_REQUIRED_TOKENS",
    "OPENCODE_RUN_LOG_PATH",
    "OPENCODE_TASK_PACKET_PATH",
    "candidate_artifact_output_dir",
    "evaluation_plan_requires_runtime_hot_path_contract",
    "forbidden_opencode_prompt_path_references",
    "missing_opencode_prompt_contract_tokens",
    "opencode_allowed_output_paths",
    "opencode_contract_metadata",
    "opencode_evaluation_plan_requires_runtime_hot_path_contract",
    "opencode_required_outputs",
    "task_packet_expected_outputs",
]
