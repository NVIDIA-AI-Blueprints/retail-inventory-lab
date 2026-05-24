"""Shared OpenCode workspace and artifact-output contract."""

from __future__ import annotations

OPENCODE_CANDIDATE_MODULE_PATH = "candidate.py"
OPENCODE_CANDIDATE_METADATA_PATH = "candidate_metadata.json"
OPENCODE_RUN_LOG_PATH = "run/opencode.log"
OPENCODE_FILE_HASH_MANIFEST_PATH = "run/file_hashes.json"
OPENCODE_NOTES_PATH = "notes.md"


def opencode_required_outputs() -> dict[str, str]:
    """Return required workspace-local outputs for an OpenCode candidate job."""
    return {
        "candidate_module": OPENCODE_CANDIDATE_MODULE_PATH,
        "candidate_metadata": OPENCODE_CANDIDATE_METADATA_PATH,
        "run_log": OPENCODE_RUN_LOG_PATH,
        "file_hash_manifest": OPENCODE_FILE_HASH_MANIFEST_PATH,
    }


def opencode_allowed_output_paths() -> list[str]:
    """Return the default allowlist for workspace-local OpenCode outputs."""
    return [*opencode_required_outputs().values(), OPENCODE_NOTES_PATH]


def candidate_artifact_output_dir(task_packet_id: str) -> str:
    """Return the run-dir-relative directory where the harness copies accepted outputs."""
    return f"candidates/{task_packet_id}"


def task_packet_expected_outputs(task_packet_id: str) -> dict[str, object]:
    """Return the canonical task-packet output contract.

    ``candidate_file`` and ``candidate_metadata_file`` are OpenCode workspace
    paths. ``accepted_artifacts_after_harness_copy`` records where the repo
    harness stores validated copies for review/evaluation.
    """
    artifact_dir = candidate_artifact_output_dir(task_packet_id)
    return {
        "candidate_file": OPENCODE_CANDIDATE_MODULE_PATH,
        "candidate_metadata_file": OPENCODE_CANDIDATE_METADATA_PATH,
        "optional_notes_file": OPENCODE_NOTES_PATH,
        "accepted_artifact_output_dir": artifact_dir,
        "accepted_artifacts_after_harness_copy": {
            "candidate_file": f"{artifact_dir}/{OPENCODE_CANDIDATE_MODULE_PATH}",
            "candidate_metadata_file": f"{artifact_dir}/{OPENCODE_CANDIDATE_METADATA_PATH}",
        },
        "candidate_metadata_symbol": "CANDIDATE_METADATA in candidate.py",
        "required_metadata_fields": [
            "task_packet_id",
            "idea_ids",
            "selector_decision_id",
            "family",
            "representation",
            "policy_search_representation",
            "hypothesis",
            "mdp_declaration",
            "allowed_imports",
            "mutation_scope",
            "device",
            "budgets",
        ],
    }


__all__ = [
    "OPENCODE_CANDIDATE_METADATA_PATH",
    "OPENCODE_CANDIDATE_MODULE_PATH",
    "OPENCODE_FILE_HASH_MANIFEST_PATH",
    "OPENCODE_NOTES_PATH",
    "OPENCODE_RUN_LOG_PATH",
    "candidate_artifact_output_dir",
    "opencode_allowed_output_paths",
    "opencode_required_outputs",
    "task_packet_expected_outputs",
]
