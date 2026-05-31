"""Runtime-neutral candidate workspace contract.

This module owns the live candidate-local workspace contract used by prompt
rendering, task packets, contract checks, and the Deep Agents candidate
harness. Historical runtime names are handled only by explicit legacy readers.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

CANDIDATE_WORKSPACE_CONTRACT_NAME = "candidate_workspace_contract"
CANDIDATE_WORKSPACE_CONTRACT_VERSION = "candidate_workspace_contract.v1"
CANDIDATE_WORKSPACE_CONTRACT_OWNER = "src/inventory_lab/discovery/candidate_workspace_contract.py"

CANDIDATE_MODULE_PATH = "candidate.py"
CANDIDATE_METADATA_PATH = "candidate_metadata.json"
CANDIDATE_FORBIDDEN_GENERIC_OUTPUT_PATH = "output.json"
CANDIDATE_METADATA_TEMPLATE_PATH = "candidate_metadata_template.json"
CANDIDATE_PROMPT_PATH = "prompt.md"
CANDIDATE_WORKSPACE_CONFIG_PATH = "candidate_harness.json"
CANDIDATE_RUN_LOG_PATH = "run/candidate_harness.log"
CANDIDATE_FILE_HASH_MANIFEST_PATH = "run/file_hashes.json"
CANDIDATE_SESSION_OUTPUT_PATH = "run/candidate_harness_session.jsonl"
CANDIDATE_STDERR_PATH = "run/candidate_harness.stderr"
CANDIDATE_NOTES_PATH = "notes.md"
CANDIDATE_TASK_PACKET_PATH = "task_packet.json"

CANDIDATE_WORKSPACE_REQUIRED_METADATA_FIELDS = (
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
)

_CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_ITEMS = (
    ("candidate_module", CANDIDATE_MODULE_PATH),
    ("candidate_metadata", CANDIDATE_METADATA_PATH),
    ("run_log", CANDIDATE_RUN_LOG_PATH),
    ("file_hash_manifest", CANDIDATE_FILE_HASH_MANIFEST_PATH),
)
CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_KEYS = tuple(
    key for key, _ in _CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_ITEMS
)
CANDIDATE_WORKSPACE_ALLOWED_OUTPUT_PATHS = tuple(
    [path for _, path in _CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_ITEMS] + [CANDIDATE_NOTES_PATH]
)

_RUNTIME_HOT_PATH_CONTRACT_NAME = "runtime_gpu_hot_path"
_RUNTIME_HOT_PATH_CONTRACT_FIELD = "runtime_hot_path_contract"
_RUNTIME_HOT_PATH_GATE_KIND = "runtime_gpu_hot_path"
_TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD = "ts1_neural_implementation_contract"

CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS = (
    CANDIDATE_MODULE_PATH,
    CANDIDATE_METADATA_PATH,
    "candidatepolicy",
    "candidate_metadata",
    CANDIDATE_TASK_PACKET_PATH,
    CANDIDATE_METADATA_TEMPLATE_PATH,
    "expected_outputs.required_metadata_fields",
    _TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    "centralized_mlp",
    "decentralized_mlp",
    "gnn_policy",
    "torch.nn.module",
    "torch.nn.module.eval() may be used only during setup outside rollout-facing act()",
    "module-backed",
    "no action-scale probes",
    "reset(*, batch_size: int, device: str)",
    "act(observation, context)",
    "observation is a flat 2-d torch.tensor",
    "uses observation values",
    "context.action_dim",
    "output shape (b, |f|)",
    "evaluator-owned action decoding",
    "vectorized device-native act",
    "setup outside rollout-facing act",
    "no static torch tensor factories inside act",
    "torch.arange",
    "torch.zeros",
    "reusable masks, offsets, and shape buffers in reset",
    ".cpu()",
    ".numpy()",
    ".item()",
    "tolist()",
    "per-environment python loops",
    _RUNTIME_HOT_PATH_CONTRACT_NAME,
    "validated discoveryconfig.runtime_gpu_hot_path.budget",
    "max_act_time_ratio",
    "act_timing_warmup",
    "act_timing_repeats",
    "runtime_sync_policy",
    "cuda_event",
    "cpu_runtime_diagnostic",
    "gpu_synchronization_evidence",
    "cpu timing is diagnostic only",
    "filesystem",
    "network",
    "subprocess",
    "agent calls in act",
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
    "ideas/*.json": (re.compile(r"(?<![\w.-])ideas/[A-Za-z0-9_.-]+\.json(?![\w.-])"),),
    "candidate_evidence/*.json": (
        re.compile(r"(?<![\w.-])candidate_evidence/[A-Za-z0-9_.-]+\.json(?![\w.-])"),
    ),
    "artifacts/discovery/*": (re.compile(r"(?<![\w.-])artifacts/discovery/[^\s`'\"<>]+"),),
}
_RUNTIME_HOT_PATH_PROMPT_TOKENS = (
    _RUNTIME_HOT_PATH_CONTRACT_NAME,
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
    _TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    "centralized_mlp",
    "decentralized_mlp",
    "gnn_policy",
    "module-backed",
    "torch.nn.module.eval() may be used only during setup outside rollout-facing act()",
    "no action-scale probes",
    "uses observation values",
    "output shape (b, |f|)",
    "evaluator-owned action decoding",
    "vectorized device-native act",
    "setup outside rollout-facing act",
)


def candidate_workspace_required_outputs() -> dict[str, str]:
    """Return required workspace-local outputs for a candidate job."""
    return dict(_CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_ITEMS)


def candidate_workspace_allowed_output_paths() -> list[str]:
    """Return the default allowlist for workspace-local candidate outputs."""
    return list(CANDIDATE_WORKSPACE_ALLOWED_OUTPUT_PATHS)


def candidate_artifact_output_dir(task_packet_id: str) -> str:
    """Return the run-dir-relative directory where accepted outputs are copied."""
    return f"candidates/{task_packet_id}"


def candidate_workspace_required_metadata_fields() -> list[str]:
    """Return metadata fields every task-packet-generated candidate must preserve."""
    return list(CANDIDATE_WORKSPACE_REQUIRED_METADATA_FIELDS)


def task_packet_expected_outputs(task_packet_id: str) -> dict[str, object]:
    """Return the canonical task-packet output contract."""
    artifact_dir = candidate_artifact_output_dir(task_packet_id)
    return {
        "candidate_file": CANDIDATE_MODULE_PATH,
        "candidate_metadata_file": CANDIDATE_METADATA_PATH,
        "optional_notes_file": CANDIDATE_NOTES_PATH,
        "accepted_artifact_output_dir": artifact_dir,
        "accepted_artifacts_after_harness_copy": {
            "candidate_file": f"{artifact_dir}/{CANDIDATE_MODULE_PATH}",
            "candidate_metadata_file": f"{artifact_dir}/{CANDIDATE_METADATA_PATH}",
        },
        "candidate_metadata_symbol": "CANDIDATE_METADATA in candidate.py",
        "required_metadata_fields": candidate_workspace_required_metadata_fields(),
    }


def candidate_workspace_contract_metadata(task_packet_id: str | None = None) -> dict[str, object]:
    """Return structured metadata for contract diagnostics and task-packet checks."""
    payload: dict[str, object] = {
        "schema_version": 1,
        "contract_name": CANDIDATE_WORKSPACE_CONTRACT_NAME,
        "contract_version": CANDIDATE_WORKSPACE_CONTRACT_VERSION,
        "required_outputs": candidate_workspace_required_outputs(),
        "required_output_keys": list(CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_KEYS),
        "allowed_output_paths": candidate_workspace_allowed_output_paths(),
        "required_metadata_fields": candidate_workspace_required_metadata_fields(),
        "prompt_required_tokens": list(CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS),
    }
    if task_packet_id is not None:
        payload["artifact_output_dir"] = candidate_artifact_output_dir(task_packet_id)
        payload["task_packet_expected_outputs"] = task_packet_expected_outputs(task_packet_id)
    return payload


def missing_candidate_workspace_prompt_contract_tokens(
    markdown_text: str,
    *,
    require_runtime_hot_path: bool = True,
    require_ts1_neural_contract: bool = False,
) -> list[str]:
    """Return required candidate workspace prompt contract tokens absent from markdown."""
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
    if _RUNTIME_HOT_PATH_CONTRACT_FIELD in evaluation_plan:
        return True
    for key in ("gate", "gate_kind", "kind", "name"):
        if evaluation_plan.get(key) == _RUNTIME_HOT_PATH_GATE_KIND:
            return True
    gates = evaluation_plan.get("candidate_visible_gates")
    if not isinstance(gates, Sequence) or isinstance(gates, (str, bytes)):
        return False
    for gate in gates:
        if not isinstance(gate, Mapping):
            continue
        for key in ("gate", "gate_kind", "kind", "name"):
            if gate.get(key) == _RUNTIME_HOT_PATH_GATE_KIND:
                return True
    return False


def forbidden_candidate_workspace_prompt_path_references(markdown_text: str) -> list[str]:
    """Return candidate-invisible artifact path references in a candidate prompt."""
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
    tokens = CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS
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
    "CANDIDATE_FILE_HASH_MANIFEST_PATH",
    "CANDIDATE_FORBIDDEN_GENERIC_OUTPUT_PATH",
    "CANDIDATE_METADATA_PATH",
    "CANDIDATE_METADATA_TEMPLATE_PATH",
    "CANDIDATE_MODULE_PATH",
    "CANDIDATE_NOTES_PATH",
    "CANDIDATE_PROMPT_PATH",
    "CANDIDATE_RUN_LOG_PATH",
    "CANDIDATE_SESSION_OUTPUT_PATH",
    "CANDIDATE_STDERR_PATH",
    "CANDIDATE_TASK_PACKET_PATH",
    "CANDIDATE_WORKSPACE_ALLOWED_OUTPUT_PATHS",
    "CANDIDATE_WORKSPACE_CONFIG_PATH",
    "CANDIDATE_WORKSPACE_CONTRACT_NAME",
    "CANDIDATE_WORKSPACE_CONTRACT_OWNER",
    "CANDIDATE_WORKSPACE_CONTRACT_VERSION",
    "CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS",
    "CANDIDATE_WORKSPACE_REQUIRED_METADATA_FIELDS",
    "CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_KEYS",
    "candidate_artifact_output_dir",
    "candidate_workspace_allowed_output_paths",
    "candidate_workspace_contract_metadata",
    "candidate_workspace_required_metadata_fields",
    "candidate_workspace_required_outputs",
    "evaluation_plan_requires_runtime_hot_path_contract",
    "forbidden_candidate_workspace_prompt_path_references",
    "missing_candidate_workspace_prompt_contract_tokens",
    "task_packet_expected_outputs",
]
