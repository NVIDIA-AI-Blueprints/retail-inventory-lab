"""Shared constants for discovery orchestration boundaries."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .candidate_workspace_contract import (
    CANDIDATE_WORKSPACE_REQUIRED_METADATA_FIELDS,
    candidate_workspace_required_metadata_fields,
)
from .candidate_workspace_contract import (
    candidate_artifact_output_dir as _candidate_workspace_artifact_output_dir,
)
from .candidate_workspace_contract import (
    task_packet_expected_outputs as _candidate_workspace_task_packet_expected_outputs,
)

DEFAULT_AGENT_MODEL_PROFILE = "openai/openai/gpt-5.5"
RUNTIME_NEUTRAL_CODING_PROFILE = "candidate_implementation_agent"
SUPPORTED_CODING_AGENT_PROFILES = (RUNTIME_NEUTRAL_CODING_PROFILE,)
REQUIRED_REVIEW_AGENT_PROFILE = DEFAULT_AGENT_MODEL_PROFILE

FORBIDDEN_MUTATION_SURFACES = (
    "simulator_transition",
    "simulator_feasibility",
    "reward",
    "cost",
    "kpi",
    "demand",
    "lead_time",
    "graph",
    "rollout",
    "evaluator_scoring",
)
CANDIDATE_LOCAL_MUTATION_SURFACE_OWNERS = {
    "action_clipping_config": "candidate_config",
    "action_representation": "candidate_policy",
    "aggregation_type": "candidate_config",
    "bias_floor_parameters": "candidate_config",
    "candidate_visible_adjacency_usage": "candidate_policy",
    "demand_ema_alpha": "candidate_config",
    "feature_normalization_config": "candidate_config",
    "graph_feature_normalization": "candidate_config",
    "group_scale_parameters": "candidate_config",
    "implementation_mechanism": "candidate_policy",
    "index_embedding_dim": "candidate_config",
    "message_passing_depth": "candidate_config",
    "order_clamp_config": "candidate_config",
    "output_head_config": "candidate_config",
    "policy_search_representation": "candidate_policy",
    "representation": "candidate_policy",
    "shared_weight_config": "candidate_config",
    "torch_module": "candidate_config",
}
CANDIDATE_LOCAL_MUTATION_SURFACE_OWNER_KEYS = ("candidate_policy", "candidate_config")
CANDIDATE_LOCAL_MUTATION_SURFACE_OWNER_ALIASES = {
    "candidate_config": "candidate_config",
    "candidate_configuration": "candidate_config",
    "candidate_policy": "candidate_policy",
    "candidate_policy_code": "candidate_policy",
}
CANDIDATE_LOCAL_MUTATION_SURFACE_DESCRIPTIONS = {
    "action_clipping_config": "Candidate-local action clipping parameters after policy output.",
    "action_representation": "Candidate-local action representation or decoder choice.",
    "aggregation_type": "Candidate-local feature aggregation setting.",
    "bias_floor_parameters": "Candidate-local output bias or floor parameters.",
    "candidate_policy": "Candidate-local policy implementation surface.",
    "candidate_config": "Candidate-local policy configuration surface.",
    "candidate_visible_adjacency_usage": (
        "Candidate-local use of candidate-visible adjacency features."
    ),
    "demand_ema_alpha": (
        "Candidate-local EMA coefficient for already candidate-visible demand history features."
    ),
    "feature_normalization_config": "Candidate-local feature normalization configuration.",
    "graph_feature_normalization": (
        "Candidate-local normalization of candidate-visible graph features."
    ),
    "group_scale_parameters": "Candidate-local grouped output scale parameters.",
    "implementation_mechanism": "Candidate-local implementation mechanism selection.",
    "index_embedding_dim": "Candidate-local index embedding dimension.",
    "message_passing_depth": "Candidate-local message-passing depth.",
    "order_clamp_config": "Candidate-local order clamp configuration.",
    "output_head_config": "Candidate-local output head configuration.",
    "policy_search_representation": "Candidate-local policy-search representation label.",
    "representation": "Candidate-local representation label.",
    "shared_weight_config": "Candidate-local shared-weight configuration.",
    "torch_module": "Candidate-local torch module architecture setting.",
}
FORBIDDEN_MUTATION_SURFACE_BROAD_WORD_ROOTS = (
    "baseline",
    "cost",
    "evaluator",
    "kpi",
    "reward",
    "rollout",
    "simulator",
    "source",
)
FORBIDDEN_MUTATION_SURFACE_COMPOUND_CONTEXT = {
    "demand": (
        "configuration",
        "distribution",
        "generation",
        "generator",
        "model",
        "process",
        "sampler",
    ),
    "graph": (
        "configuration",
        "schema",
        "semantic",
        "semantics",
        "topology",
    ),
}
CANDIDATE_FORBIDDEN_CALLS = (
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "breakpoint",
)

TASK_PACKET_REQUIRED_METADATA_FIELDS = CANDIDATE_WORKSPACE_REQUIRED_METADATA_FIELDS

TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD = "ts1_neural_implementation_contract"
TS1_NEURAL_IMPLEMENTATION_CONTRACT_NAME = "ts1_neural_implementation"
TS1_NEURAL_IMPLEMENTATION_CONTRACT_SOURCE = "repo_constants_validated_config"
TS1_NEURAL_POLICY_REPRESENTATIONS = (
    "centralized_mlp",
    "decentralized_mlp",
    "gnn_policy",
)
TS1_NEURAL_REQUIRED_FIELDS = (
    "schema_version",
    "contract_name",
    "source",
    "policy_search_representations",
    "candidate_policy_class",
    "metadata_preservation_fields",
    "observation_contract",
    "observation_value_use_required",
    "action_width_source",
    "output_shape",
    "output_semantics",
    "action_format",
    "evaluator_owned_action_decoding",
    "module_backed_required",
    "vectorized_device_native_act_required",
    "setup_outside_act_required",
    "rollout_act_forbidden",
    "representation_guidance",
    "candidate_harness_visibility",
)

RUNTIME_HOT_PATH_CONTRACT_NAME = "runtime_gpu_hot_path"
RUNTIME_HOT_PATH_GATE_KIND = "runtime_gpu_hot_path"
RUNTIME_HOT_PATH_CONTRACT_FIELD = "runtime_hot_path_contract"
RUNTIME_HOT_PATH_BUDGET_SOURCE = "validated DiscoveryConfig.runtime_gpu_hot_path.budget"
RUNTIME_HOT_PATH_REQUIRED_FIELDS = (
    "schema_version",
    "contract_name",
    "budget_source",
    "gate_name",
    "gate_kind",
    "seed_split",
    "timeout_sec",
    "memory_bytes",
    "device",
    "device_source",
    "num_envs",
    "episode_horizon",
    "max_act_time_ratio",
    "act_timing_warmup",
    "act_timing_repeats",
    "runtime_sync_policy",
    "ratio_budget_metric",
    "timing_source",
    "cuda_timing_source",
    "cpu_timing_source",
    "cuda_runtime_category",
    "cpu_runtime_category",
    "gpu_synchronization_evidence_required",
    "cpu_timing_is_diagnostic_only",
    "gpu_claim_requires_cuda_event",
    "enforced_failure_category",
)

TS2_PASS_THROUGH_OUTPUT_DIR = "ts2_stress"
TS2_PASS_THROUGH_SUMMARY_KEY = "ts2_pass_through"
TS2_PASS_THROUGH_GATE_NAME = "ts2_scaled_stress"
TS2_PASS_THROUGH_GATE_KIND = "ts2_scaled_ranking"
TS2_PASS_THROUGH_SCENARIO = "test_structure_2"
TS2_PASS_THROUGH_ACTION_SHAPE = "(B, 7740)"
TS2_PASS_THROUGH_EXPERIMENT = "configs/experiments/ts2_smoke_experiment.yaml"
TS2_PASS_THROUGH_MANIFEST_PATH = "ts2_pass_through_manifest.json"
TS2_PASS_THROUGH_RESOLUTION_PATH = "ts2_pass_through_resolution.json"
TS2_PASS_THROUGH_RESULT_PATH = "ts2_pass_through_result.json"

FINAL_REPORT_DIR = "final_report"
FINAL_FINDINGS_REPORT_JSON = "final_findings_report.json"
FINAL_FINDINGS_REPORT_MD = "final_findings_report.md"
FINAL_REPORT_MISSING_TS2_MANIFEST_CODE = "missing_ts2_pass_through_manifest"


def forbidden_mutation_surfaces() -> list[str]:
    """Return forbidden simulator-semantic mutation surfaces."""
    return list(FORBIDDEN_MUTATION_SURFACES)


def candidate_local_mutation_surface_owners() -> dict[str, str]:
    """Return known candidate-local semantic surface owners."""
    return dict(CANDIDATE_LOCAL_MUTATION_SURFACE_OWNERS)


def candidate_local_mutation_surface_contract() -> list[dict[str, object]]:
    """Return the canonical structured candidate-local mutation surface contract."""
    entries = [
        _mutation_surface_entry_payload(
            owner=owner,
            surface_key=owner,
            description=CANDIDATE_LOCAL_MUTATION_SURFACE_DESCRIPTIONS[owner],
        )
        for owner in CANDIDATE_LOCAL_MUTATION_SURFACE_OWNER_KEYS
    ]
    entries.extend(
        _mutation_surface_entry_payload(
            owner=owner,
            surface_key=surface_key,
            description=CANDIDATE_LOCAL_MUTATION_SURFACE_DESCRIPTIONS.get(
                surface_key,
                f"Candidate-local {owner} surface {surface_key}.",
            ),
        )
        for surface_key, owner in sorted(CANDIDATE_LOCAL_MUTATION_SURFACE_OWNERS.items())
    )
    return entries


def canonical_mutation_surface_owner(owner: str) -> str | None:
    """Return the canonical owner key for a candidate-local owner label."""
    token = _normalize_mutation_surface_key(owner)
    return CANDIDATE_LOCAL_MUTATION_SURFACE_OWNER_ALIASES.get(token)


def canonical_mutation_surface_entry(surface: object) -> dict[str, object]:
    """Return one normalized structured mutation-surface entry.

    Legacy string labels are converted to structured candidate-local descriptors
    when possible. Structured inputs must explicitly carry
    ``mdp_semantic_change: false`` so simulator-semantic requests fail closed
    at the producer boundary instead of being inferred later from free text.
    """
    if isinstance(surface, str):
        label = surface.strip()
        if not label:
            raise ValueError("mutation surface labels must not be empty")
        owner = mutation_surface_owner(label)
        if owner is None:
            owner = _mutation_surface_owner_token(label)
        surface_key = _surface_key_from_label(label, owner=owner)
        return _mutation_surface_entry_payload(
            owner=owner,
            surface_key=surface_key,
            description=CANDIDATE_LOCAL_MUTATION_SURFACE_DESCRIPTIONS.get(surface_key, label),
        )

    raw = _surface_mapping(surface)
    missing = [
        field
        for field in ("owner", "surface_key", "description", "mdp_semantic_change")
        if field not in raw
    ]
    if missing:
        raise ValueError(
            "structured mutation surface entry missing explicit field(s): "
            + ", ".join(missing)
        )
    if raw["mdp_semantic_change"] is not False:
        raise ValueError("structured mutation surface entries must set mdp_semantic_change=false")
    owner = str(raw["owner"]).strip()
    surface_key = str(raw["surface_key"]).strip()
    description = str(raw["description"]).strip()
    if not owner or not surface_key or not description:
        raise ValueError("structured mutation surface entry fields must not be empty")
    canonical_owner = canonical_mutation_surface_owner(owner) or _normalize_mutation_surface_key(
        owner
    )
    return _mutation_surface_entry_payload(
        owner=canonical_owner,
        surface_key=_normalize_mutation_surface_key(surface_key),
        description=description,
    )


def mutation_surface_contract_entries(surfaces: Iterable[object]) -> list[dict[str, object]]:
    """Return structured mutation-surface entries for legacy or structured inputs."""
    entries = [canonical_mutation_surface_entry(surface) for surface in surfaces]
    if not entries:
        raise ValueError("mutation surface contract must not be empty")
    return entries


def mutation_surface_labels(surfaces: Iterable[object]) -> list[str]:
    """Return stable legacy labels for mutation-surface entries."""
    labels: list[str] = []
    for surface in surfaces:
        if isinstance(surface, str):
            label = surface.strip()
        else:
            entry = canonical_mutation_surface_entry(surface)
            label = f"{entry['owner']}.{entry['surface_key']}"
        if not label:
            raise ValueError("mutation surface labels must not be empty")
        labels.append(label)
    return labels


def validate_mutation_surface_contract(
    surfaces: Iterable[object],
    *,
    allowed_mutation_surface: Iterable[str],
) -> list[dict[str, object]]:
    """Validate mutation surfaces against the shared fail-closed contract."""
    entries = mutation_surface_contract_entries(surfaces)
    disallowed = sorted(
        {
            *disallowed_mutation_surfaces(
                entries,
                allowed_mutation_surface=allowed_mutation_surface,
            ),
            *forbidden_requested_mutation_surfaces(entries),
        }
    )
    if disallowed:
        raise ValueError(f"forbidden mutation surface(s): {disallowed}")
    return entries


def mutation_surface_is_within_allowed(
    surface: object,
    allowed_mutation_surface: Iterable[str],
) -> bool:
    """Return whether ``surface`` is an allowed owner or child surface."""
    candidate = mutation_surface_label(surface)
    owner = mutation_surface_owner(candidate)
    if owner is None:
        return False
    for allowed in allowed_mutation_surface:
        allowed_surface = allowed.strip()
        if mutation_surface_owner(allowed_surface) is None:
            continue
        if (
            candidate == allowed_surface
            or candidate.startswith(f"{allowed_surface}.")
            or candidate.startswith(f"{allowed_surface}:")
            or (_is_mutation_surface_root(allowed_surface) and owner == allowed_surface)
        ):
            return True
    return False


def mutation_surface_owner(surface: object) -> str | None:
    """Return the configured owner root for a mutation surface label."""
    candidate = mutation_surface_label(surface)
    if not candidate:
        return None
    structured = _maybe_structured_surface_entry(surface)
    if structured is not None:
        owner = str(structured["owner"])
        canonical_owner = canonical_mutation_surface_owner(owner)
        return canonical_owner or owner
    semantic_owner = _candidate_local_semantic_surface_owner(candidate)
    if semantic_owner is not None:
        return semantic_owner
    owner = _mutation_surface_owner_token(candidate)
    if not _valid_mutation_surface_text(owner):
        return None
    return owner


def disallowed_mutation_surfaces(
    surfaces: Iterable[object],
    *,
    allowed_mutation_surface: Iterable[str],
) -> list[str]:
    """Return mutation surfaces outside the allowed owner roots."""
    allowed = tuple(allowed_mutation_surface)
    return sorted(
        {
            mutation_surface_label(surface)
            for surface in surfaces
            if _surface_requests_mdp_semantic_change(surface)
            or _surface_mentions_forbidden_owner(surface)
            or not mutation_surface_is_within_allowed(surface, allowed)
        }
    )


def forbidden_requested_mutation_surfaces(surfaces: Iterable[object]) -> list[str]:
    """Return surfaces that target forbidden simulator-semantic owners."""
    forbidden = tuple(forbidden_mutation_surfaces())
    return sorted(
        {
            mutation_surface_label(surface)
            for surface in surfaces
            if _surface_requests_mdp_semantic_change(surface)
            or _surface_mentions_forbidden_owner(surface)
            or mutation_surface_is_within_allowed(surface, forbidden)
        }
    )


def _valid_mutation_surface_text(surface: str) -> bool:
    parts = surface.split(".")
    return bool(surface) and all(part and part.strip() == part for part in parts)


def _candidate_local_semantic_surface_owner(surface: str) -> str | None:
    key = _mutation_surface_owner_token(surface)
    return CANDIDATE_LOCAL_MUTATION_SURFACE_OWNERS.get(key)


def _mutation_surface_entry_payload(
    *,
    owner: str,
    surface_key: str,
    description: str,
) -> dict[str, object]:
    return {
        "owner": _normalize_mutation_surface_key(owner),
        "surface_key": _normalize_mutation_surface_key(surface_key),
        "description": description.strip(),
        "mdp_semantic_change": False,
    }


def mutation_surface_label(surface: object) -> str:
    """Return a stable label for string or structured mutation-surface input."""
    if isinstance(surface, str):
        return surface.strip()
    structured = _maybe_structured_surface_entry(surface)
    if structured is not None:
        return f"{structured['owner']}.{structured['surface_key']}"
    return str(surface).strip()


def _surface_mapping(surface: object) -> Mapping[str, object]:
    if isinstance(surface, Mapping):
        return surface
    if hasattr(surface, "model_dump"):
        dumped = surface.model_dump(mode="json")  # type: ignore[attr-defined]
        if isinstance(dumped, Mapping):
            return dumped
    raise ValueError("mutation surfaces must be strings or structured entries")


def _maybe_structured_surface_entry(surface: object) -> dict[str, object] | None:
    if isinstance(surface, str):
        return None
    try:
        return canonical_mutation_surface_entry(surface)
    except ValueError:
        return None


def _surface_key_from_label(label: str, *, owner: str) -> str:
    token = _mutation_surface_owner_token(label)
    if token in CANDIDATE_LOCAL_MUTATION_SURFACE_OWNERS:
        return token
    owner_token = _normalize_mutation_surface_key(owner)
    normalized = label.strip()
    lower = normalized.lower()
    for separator in (".", ":"):
        prefix = f"{owner_token}{separator}"
        if lower.startswith(prefix):
            return _normalize_mutation_surface_key(normalized[len(prefix) :])
    if lower.startswith(f"{owner_token} "):
        return _normalize_mutation_surface_key(normalized[len(owner_token) + 1 :])
    return _normalize_mutation_surface_key(token)


def _normalize_mutation_surface_key(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    chars = [char if char.isalnum() or char == "_" else "_" for char in normalized]
    key = "_".join(part for part in "".join(chars).split("_") if part)
    return key


def _mutation_surface_owner_token(surface: str) -> str:
    before_colon = surface.split(":", 1)[0]
    before_dot = before_colon.split(".", 1)[0]
    return _normalize_mutation_surface_key(before_dot.split(None, 1)[0])


def _surface_mentions_forbidden_owner(surface: object) -> bool:
    structured = _maybe_structured_surface_entry(surface)
    if structured is not None:
        return _structured_surface_mentions_forbidden_owner(structured)
    text = _mutation_surface_search_text(surface)
    tokens = _mutation_surface_text_tokens(text)
    searchable_tokens = tuple(
        token for token in tokens if token not in CANDIDATE_LOCAL_MUTATION_SURFACE_OWNERS
    )
    searchable_words = _mutation_surface_words_from_tokens(searchable_tokens)
    for forbidden in FORBIDDEN_MUTATION_SURFACES:
        normalized = forbidden.lower()
        forbidden_words = _mutation_surface_text_words(forbidden)
        if normalized in searchable_tokens or (
            len(forbidden_words) > 1
            and _contains_word_sequence(searchable_words, forbidden_words)
        ):
            return True
    for root in FORBIDDEN_MUTATION_SURFACE_BROAD_WORD_ROOTS:
        if root in searchable_words:
            return True
    for root, context_words in FORBIDDEN_MUTATION_SURFACE_COMPOUND_CONTEXT.items():
        if root in searchable_words and any(word in searchable_words for word in context_words):
            return True
    return any(
        token in searchable_tokens
        for token in ("simulator", "evaluator", "baseline", "source")
    )


def _structured_surface_mentions_forbidden_owner(surface: Mapping[str, object]) -> bool:
    key_text = f"{surface['owner']} {surface['surface_key']}"
    key_tokens = tuple(
        token
        for token in _mutation_surface_text_tokens(key_text)
        if token not in CANDIDATE_LOCAL_MUTATION_SURFACE_OWNERS
    )
    key_words = _mutation_surface_words_from_tokens(key_tokens)
    description_words = _mutation_surface_text_words(str(surface["description"]))
    combined_words = (*key_words, *description_words)
    for forbidden in FORBIDDEN_MUTATION_SURFACES:
        normalized = forbidden.lower()
        forbidden_words = _mutation_surface_text_words(forbidden)
        if normalized in key_tokens:
            return True
        if len(forbidden_words) > 1 and (
            _contains_word_sequence(key_words, forbidden_words)
            or _contains_word_sequence(description_words, forbidden_words)
        ):
            return True
    for root in FORBIDDEN_MUTATION_SURFACE_BROAD_WORD_ROOTS:
        if root in key_words or root in description_words:
            return True
    for root, context_words in FORBIDDEN_MUTATION_SURFACE_COMPOUND_CONTEXT.items():
        if root in combined_words and any(word in combined_words for word in context_words):
            return True
    return any(token in key_tokens for token in ("simulator", "evaluator", "baseline", "source"))


def _mutation_surface_text_tokens(surface: str) -> tuple[str, ...]:
    normalized = surface.lower().replace("-", "_")
    token_chars = [char if char.isalnum() or char == "_" else " " for char in normalized]
    return tuple("".join(token_chars).split())


def _mutation_surface_text_words(surface: str) -> tuple[str, ...]:
    normalized = surface.lower()
    word_chars = [char if char.isalnum() else " " for char in normalized]
    return tuple("".join(word_chars).split())


def _mutation_surface_words_from_tokens(tokens: Iterable[str]) -> tuple[str, ...]:
    return tuple(word for token in tokens for word in _mutation_surface_text_words(token))


def _mutation_surface_search_text(surface: object) -> str:
    if isinstance(surface, str):
        return surface
    entry = _maybe_structured_surface_entry(surface)
    if entry is None:
        return str(surface)
    return " ".join(str(entry[field]) for field in ("owner", "surface_key", "description"))


def _surface_requests_mdp_semantic_change(surface: object) -> bool:
    if isinstance(surface, str):
        return False
    try:
        raw = _surface_mapping(surface)
    except ValueError:
        return True
    return raw.get("mdp_semantic_change") is not False


def _contains_word_sequence(words: tuple[str, ...], sequence: tuple[str, ...]) -> bool:
    if not sequence or len(sequence) > len(words):
        return False
    width = len(sequence)
    return any(words[index : index + width] == sequence for index in range(len(words) - width + 1))


def _is_mutation_surface_root(surface: str) -> bool:
    return "." not in surface and ":" not in surface


def candidate_forbidden_calls() -> list[str]:
    """Return forbidden candidate source calls enforced by static scan."""
    return list(CANDIDATE_FORBIDDEN_CALLS)


def candidate_artifact_output_dir(task_packet_id: str) -> str:
    """Return the run-dir-relative directory where accepted outputs are copied."""
    return _candidate_workspace_artifact_output_dir(task_packet_id)


def task_packet_required_metadata_fields() -> list[str]:
    """Return metadata fields every task-packet-generated candidate must preserve."""
    return candidate_workspace_required_metadata_fields()


def task_packet_expected_outputs(task_packet_id: str) -> dict[str, object]:
    """Return the canonical task-packet output contract."""
    return _candidate_workspace_task_packet_expected_outputs(task_packet_id)


def ts2_pass_through_manifest_relative_path() -> str:
    """Return the canonical run-dir-relative TS2 pass-through manifest path."""
    return f"{TS2_PASS_THROUGH_OUTPUT_DIR}/{TS2_PASS_THROUGH_MANIFEST_PATH}"


def ts2_pass_through_candidate_result_relative_path(node_id: str) -> str:
    """Return the canonical run-dir-relative TS2 result path for one candidate."""
    return f"{TS2_PASS_THROUGH_OUTPUT_DIR}/{node_id}/{TS2_PASS_THROUGH_RESULT_PATH}"


def final_findings_report_json_relative_path() -> str:
    """Return the canonical run-dir-relative final report JSON path."""
    return f"{FINAL_REPORT_DIR}/{FINAL_FINDINGS_REPORT_JSON}"


def final_findings_report_markdown_relative_path() -> str:
    """Return the canonical run-dir-relative final report markdown path."""
    return f"{FINAL_REPORT_DIR}/{FINAL_FINDINGS_REPORT_MD}"


__all__ = [
    "CANDIDATE_FORBIDDEN_CALLS",
    "CANDIDATE_LOCAL_MUTATION_SURFACE_OWNER_KEYS",
    "DEFAULT_AGENT_MODEL_PROFILE",
    "FINAL_FINDINGS_REPORT_JSON",
    "FINAL_FINDINGS_REPORT_MD",
    "FINAL_REPORT_DIR",
    "FINAL_REPORT_MISSING_TS2_MANIFEST_CODE",
    "FORBIDDEN_MUTATION_SURFACES",
    "REQUIRED_REVIEW_AGENT_PROFILE",
    "RUNTIME_HOT_PATH_BUDGET_SOURCE",
    "RUNTIME_HOT_PATH_CONTRACT_FIELD",
    "RUNTIME_HOT_PATH_CONTRACT_NAME",
    "RUNTIME_HOT_PATH_GATE_KIND",
    "RUNTIME_HOT_PATH_REQUIRED_FIELDS",
    "RUNTIME_NEUTRAL_CODING_PROFILE",
    "SUPPORTED_CODING_AGENT_PROFILES",
    "TASK_PACKET_REQUIRED_METADATA_FIELDS",
    "TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD",
    "TS1_NEURAL_IMPLEMENTATION_CONTRACT_NAME",
    "TS1_NEURAL_IMPLEMENTATION_CONTRACT_SOURCE",
    "TS1_NEURAL_POLICY_REPRESENTATIONS",
    "TS1_NEURAL_REQUIRED_FIELDS",
    "TS2_PASS_THROUGH_ACTION_SHAPE",
    "TS2_PASS_THROUGH_EXPERIMENT",
    "TS2_PASS_THROUGH_GATE_KIND",
    "TS2_PASS_THROUGH_GATE_NAME",
    "TS2_PASS_THROUGH_MANIFEST_PATH",
    "TS2_PASS_THROUGH_OUTPUT_DIR",
    "TS2_PASS_THROUGH_RESOLUTION_PATH",
    "TS2_PASS_THROUGH_RESULT_PATH",
    "TS2_PASS_THROUGH_SCENARIO",
    "TS2_PASS_THROUGH_SUMMARY_KEY",
    "candidate_artifact_output_dir",
    "candidate_forbidden_calls",
    "candidate_local_mutation_surface_contract",
    "candidate_local_mutation_surface_owners",
    "canonical_mutation_surface_entry",
    "canonical_mutation_surface_owner",
    "disallowed_mutation_surfaces",
    "final_findings_report_json_relative_path",
    "final_findings_report_markdown_relative_path",
    "forbidden_mutation_surfaces",
    "forbidden_requested_mutation_surfaces",
    "mutation_surface_contract_entries",
    "mutation_surface_is_within_allowed",
    "mutation_surface_label",
    "mutation_surface_labels",
    "mutation_surface_owner",
    "task_packet_expected_outputs",
    "task_packet_required_metadata_fields",
    "ts2_pass_through_candidate_result_relative_path",
    "ts2_pass_through_manifest_relative_path",
    "validate_mutation_surface_contract",
]
