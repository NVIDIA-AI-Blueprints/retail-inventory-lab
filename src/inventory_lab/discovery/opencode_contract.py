"""Shared OpenCode workspace and artifact-output contract."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from .constants import (
    OPENCODE_CANDIDATE_METADATA_PATH,
    OPENCODE_CANDIDATE_MODULE_PATH,
    OPENCODE_FILE_HASH_MANIFEST_PATH,
    OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH,
    OPENCODE_METADATA_TEMPLATE_PATH,
    OPENCODE_NOTES_PATH,
    OPENCODE_PROMPT_PATH,
    OPENCODE_PROMPT_REQUIRED_TOKENS,
    OPENCODE_RUN_LOG_PATH,
    OPENCODE_TASK_PACKET_PATH,
    RUNTIME_HOT_PATH_CONTRACT_FIELD,
    RUNTIME_HOT_PATH_CONTRACT_NAME,
    RUNTIME_HOT_PATH_GATE_KIND,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    candidate_artifact_output_dir,
    opencode_allowed_output_paths,
    opencode_required_outputs,
    task_packet_expected_outputs,
)

_ACT_API_REQUIRED_TOKEN = "act(observation, context)"
_OBSERVATION_CONTRACT_REQUIRED_TOKEN = "observation is a flat 2-d torch.tensor"
_RESET_API_REQUIRED_TOKEN = "reset(*, batch_size: int, device: str)"
_RESET_API_PROMPT_PATTERNS = (
    re.compile(
        r"\b(?:def\s+)?reset\s*\(\s*(?:self\s*,\s*)?"
        r"(?:\*\s*,\s*)?batch_size(?:\s*:[^,)]*)?\s*,"
        r"\s*device(?:\s*:[^)]*)?\s*\)"
        r"(?:\s*->\s*[^:\n]+)?"
    ),
)
_ACT_API_PROMPT_PATTERNS = (
    re.compile(
        r"\b(?:def\s+)?act\s*\(\s*(?:self\s*,\s*)?"
        r"observation(?:\s*:[^,)]*)?\s*,"
        r"\s*context(?:\s*:[^)]*)?\s*\)"
        r"(?:\s*->\s*[^:\n]+)?"
    ),
)
_OBSERVATION_CONTRACT_PROMPT_PATTERNS = (
    re.compile(
        r"\b(?:the\s+)?observation"
        r"(?:\s+argument)?"
        r"(?:\s+(?:in|for|passed\s+to|provided\s+to)\s+act(?:\(\))?)?"
        r"\s+is\s+a\s+flat\s+2[-\s]?d\s+torch\.tensor\b"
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
_CANDIDATE_INVISIBLE_PROMPT_PATH_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    ".cursor/skills/*": (
        re.compile(r"(?<![\w.-])\.cursor/skills/[^\s`'\"<>]+"),
        re.compile(r"(?<![\w.-])cursor/skills/[^\s`'\"<>]+"),
    ),
    "context/context_pack.json": (
        re.compile(r"(?<![\w.-])context/context_pack\.json(?![\w.-])"),
        re.compile(r"\bcontext_pack\.json\b"),
    ),
    "ideas/*.json": (
        re.compile(r"(?<![\w.-])ideas/[A-Za-z0-9_.-]+\.json(?![\w.-])"),
    ),
    "candidate_evidence/*.json": (
        re.compile(r"(?<![\w.-])candidate_evidence/[A-Za-z0-9_.-]+\.json(?![\w.-])"),
    ),
    "artifacts/discovery/*": (
        re.compile(r"(?<![\w.-])artifacts/discovery/[^\s`'\"<>]+"),
    ),
}
_RUNTIME_HOT_PATH_PROMPT_TOKENS = (
    RUNTIME_HOT_PATH_CONTRACT_NAME,
    "validated discoveryconfig.runtime_gpu_hot_path.budget",
    "max_act_time_ratio",
    "act_timing_warmup",
    "act_timing_repeats",
    "runtime_sync_policy",
    "cuda_event",
    "cpu_runtime_diagnostic",
    "gpu_synchronization_evidence",
    "cpu timing is diagnostic only",
)
_TS1_NEURAL_PROMPT_TOKENS = (
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    "centralized_mlp",
    "decentralized_mlp",
    "gnn_policy",
    "module-backed",
    "no action-scale probes",
    "uses observation values",
    "output shape (b, |f|)",
    "evaluator-owned action decoding",
    "vectorized device-native act",
    "setup outside rollout-facing act",
)


def missing_opencode_prompt_contract_tokens(
    markdown_text: str,
    *,
    require_runtime_hot_path: bool = True,
    require_ts1_neural_contract: bool = False,
) -> list[str]:
    """Return required OpenCode prompt contract tokens absent from markdown."""
    normalized = markdown_text.replace("`", "").lower()
    missing: list[str] = []
    for token in _required_prompt_tokens(
        require_runtime_hot_path=require_runtime_hot_path,
        require_ts1_neural_contract=require_ts1_neural_contract,
    ):
        if token == _RESET_API_REQUIRED_TOKEN:
            if not any(pattern.search(normalized) for pattern in _RESET_API_PROMPT_PATTERNS):
                missing.append(token)
            continue
        if token == _ACT_API_REQUIRED_TOKEN:
            if not any(pattern.search(normalized) for pattern in _ACT_API_PROMPT_PATTERNS):
                missing.append(token)
            continue
        if token == _OBSERVATION_CONTRACT_REQUIRED_TOKEN:
            if not any(
                pattern.search(normalized) for pattern in _OBSERVATION_CONTRACT_PROMPT_PATTERNS
            ):
                missing.append(token)
            continue
        if token in _FORBIDDEN_PROMPT_PATTERNS:
            if not _has_forbidden_construct_constraint(normalized, token):
                missing.append(token)
            continue
        if token not in normalized:
            missing.append(token)
    return missing


def evaluation_plan_requires_runtime_hot_path_contract(
    evaluation_plan: Mapping[str, object],
) -> bool:
    """Return whether an evaluation plan declares the runtime hot-path gate."""
    if RUNTIME_HOT_PATH_CONTRACT_FIELD in evaluation_plan:
        return True
    for key in ("gate", "gate_kind", "kind", "name"):
        if evaluation_plan.get(key) == RUNTIME_HOT_PATH_GATE_KIND:
            return True
    gates = evaluation_plan.get("candidate_visible_gates")
    if not isinstance(gates, Sequence) or isinstance(gates, (str, bytes)):
        return False
    for gate in gates:
        if not isinstance(gate, Mapping):
            continue
        for key in ("gate", "gate_kind", "kind", "name"):
            if gate.get(key) == RUNTIME_HOT_PATH_GATE_KIND:
                return True
    return False


def forbidden_opencode_prompt_path_references(markdown_text: str) -> list[str]:
    """Return candidate-invisible artifact path references in an OpenCode prompt."""
    normalized = markdown_text.replace("\\", "/")
    violations: list[str] = []
    for label, patterns in _CANDIDATE_INVISIBLE_PROMPT_PATH_PATTERNS.items():
        if any(pattern.search(normalized) for pattern in patterns):
            violations.append(label)
    return violations


def _required_prompt_tokens(
    *,
    require_runtime_hot_path: bool,
    require_ts1_neural_contract: bool,
) -> tuple[str, ...]:
    tokens = OPENCODE_PROMPT_REQUIRED_TOKENS
    runtime_tokens = set(_RUNTIME_HOT_PATH_PROMPT_TOKENS)
    ts1_neural_tokens = set(_TS1_NEURAL_PROMPT_TOKENS)
    if not require_runtime_hot_path:
        tokens = tuple(token for token in tokens if token not in runtime_tokens)
    if not require_ts1_neural_contract:
        tokens = tuple(token for token in tokens if token not in ts1_neural_tokens)
    return tokens


def _has_forbidden_construct_constraint(normalized_markdown: str, token: str) -> bool:
    return any(pattern.search(normalized_markdown) for pattern in _FORBIDDEN_PROMPT_PATTERNS[token])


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
    "opencode_required_outputs",
    "task_packet_expected_outputs",
]
