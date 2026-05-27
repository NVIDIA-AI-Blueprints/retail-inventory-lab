"""Shared OpenCode workspace and artifact-output contract."""

from __future__ import annotations

import re

OPENCODE_CANDIDATE_MODULE_PATH = "candidate.py"
OPENCODE_CANDIDATE_METADATA_PATH = "candidate_metadata.json"
OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH = "output.json"
OPENCODE_METADATA_TEMPLATE_PATH = "candidate_metadata_template.json"
OPENCODE_PROMPT_PATH = "prompt.md"
OPENCODE_RUN_LOG_PATH = "run/opencode.log"
OPENCODE_FILE_HASH_MANIFEST_PATH = "run/file_hashes.json"
OPENCODE_NOTES_PATH = "notes.md"
OPENCODE_TASK_PACKET_PATH = "task_packet.json"

OPENCODE_PROMPT_REQUIRED_TOKENS = (
    OPENCODE_CANDIDATE_MODULE_PATH,
    OPENCODE_CANDIDATE_METADATA_PATH,
    "candidatepolicy",
    "candidate_metadata",
    OPENCODE_TASK_PACKET_PATH,
    OPENCODE_METADATA_TEMPLATE_PATH,
    "expected_outputs.required_metadata_fields",
    "torch.nn.module",
    "act(observation, context)",
    ".cpu()",
    ".numpy()",
    ".item()",
    "tolist()",
    "per-environment python loops",
    "filesystem",
    "network",
    "subprocess",
    "agent calls in act",
)

_ACT_API_REQUIRED_TOKEN = "act(observation, context)"
_ACT_API_PROMPT_PATTERNS = (
    re.compile(
        r"\b(?:def\s+)?act\s*\(\s*(?:self\s*,\s*)?"
        r"observation(?:\s*:[^,)]*)?\s*,"
        r"\s*context(?:\s*:[^)]*)?\s*\)"
        r"(?:\s*->\s*[^:\n]+)?"
    ),
)
_FORBIDDEN_PROMPT_PREFIX = (
    r"\b(?:no|do\s+not|don't|must\s+not|should\s+not|never|without|avoid|"
    r"forbid(?:den)?|prohibit(?:ed)?|disallow(?:ed)?)\b"
)
_FORBIDDEN_PROMPT_SUFFIX = (
    r"\b(?:forbidden|prohibited|disallowed|not\s+allowed|must\s+not\s+be\s+used|"
    r"should\s+not\s+be\s+used)\b"
)
_FORBIDDEN_PROMPT_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    ".cpu()": (
        re.compile(rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}{re.escape('.cpu()')}"),
        re.compile(rf"{re.escape('.cpu()')}[\s\S]{{0,160}}{_FORBIDDEN_PROMPT_SUFFIX}"),
    ),
    ".numpy()": (
        re.compile(rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}{re.escape('.numpy()')}"),
        re.compile(rf"{re.escape('.numpy()')}[\s\S]{{0,160}}{_FORBIDDEN_PROMPT_SUFFIX}"),
    ),
    ".item()": (
        re.compile(rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}{re.escape('.item()')}"),
        re.compile(rf"{re.escape('.item()')}[\s\S]{{0,160}}{_FORBIDDEN_PROMPT_SUFFIX}"),
    ),
    "tolist()": (
        re.compile(rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}{re.escape('tolist()')}"),
        re.compile(rf"{re.escape('tolist()')}[\s\S]{{0,160}}{_FORBIDDEN_PROMPT_SUFFIX}"),
    ),
    "per-environment python loops": (
        re.compile(
            rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}"
            r"per[-\s]environment\s+python\s+loops?"
        ),
        re.compile(
            r"per[-\s]environment\s+python\s+loops?[\s\S]{0,160}"
            rf"{_FORBIDDEN_PROMPT_SUFFIX}"
        ),
    ),
    "filesystem": (
        re.compile(rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}\bfile\s*system\b"),
        re.compile(rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}\bfilesystem\b"),
        re.compile(rf"\bfile\s*system\b[\s\S]{{0,160}}{_FORBIDDEN_PROMPT_SUFFIX}"),
        re.compile(rf"\bfilesystem\b[\s\S]{{0,160}}{_FORBIDDEN_PROMPT_SUFFIX}"),
    ),
    "network": (
        re.compile(rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}\bnetwork(?:ing)?\b"),
        re.compile(rf"\bnetwork(?:ing)?\b[\s\S]{{0,160}}{_FORBIDDEN_PROMPT_SUFFIX}"),
    ),
    "subprocess": (
        re.compile(rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}\bsubprocess(?:es)?\b"),
        re.compile(rf"\bsubprocess(?:es)?\b[\s\S]{{0,160}}{_FORBIDDEN_PROMPT_SUFFIX}"),
    ),
    "agent calls in act": (
        re.compile(
            rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}"
            r"\bagent calls?\b[\s\S]{0,160}\bact(?:\(\))?\b"
        ),
        re.compile(
            r"\bagent calls?\b[\s\S]{0,160}\bact(?:\(\))?\b"
            rf"[\s\S]{{0,160}}{_FORBIDDEN_PROMPT_SUFFIX}"
        ),
        re.compile(
            rf"{_FORBIDDEN_PROMPT_PREFIX}[\s\S]{{0,600}}"
            r"\bcall\s+agents?\b[\s\S]{0,160}\bact(?:\(\))?\b"
        ),
    ),
}


def missing_opencode_prompt_contract_tokens(markdown_text: str) -> list[str]:
    """Return required OpenCode prompt contract tokens absent from markdown."""
    normalized = markdown_text.replace("`", "").lower()
    missing: list[str] = []
    for token in OPENCODE_PROMPT_REQUIRED_TOKENS:
        if token == _ACT_API_REQUIRED_TOKEN:
            if not any(pattern.search(normalized) for pattern in _ACT_API_PROMPT_PATTERNS):
                missing.append(token)
            continue
        if token in _FORBIDDEN_PROMPT_PATTERNS:
            if not _has_forbidden_construct_constraint(normalized, token):
                missing.append(token)
            continue
        if token not in normalized:
            missing.append(token)
    return missing


def _has_forbidden_construct_constraint(normalized_markdown: str, token: str) -> bool:
    return any(pattern.search(normalized_markdown) for pattern in _FORBIDDEN_PROMPT_PATTERNS[token])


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
    "OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH",
    "OPENCODE_METADATA_TEMPLATE_PATH",
    "OPENCODE_NOTES_PATH",
    "OPENCODE_PROMPT_PATH",
    "OPENCODE_PROMPT_REQUIRED_TOKENS",
    "OPENCODE_RUN_LOG_PATH",
    "OPENCODE_TASK_PACKET_PATH",
    "candidate_artifact_output_dir",
    "missing_opencode_prompt_contract_tokens",
    "opencode_allowed_output_paths",
    "opencode_required_outputs",
    "task_packet_expected_outputs",
]
