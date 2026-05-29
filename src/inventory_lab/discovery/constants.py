"""Shared constants for discovery orchestration boundaries."""

from __future__ import annotations

OPENCODE_REQUIRED_CODING_PROFILE = "openai/openai/gpt-5.5"
RUNTIME_NEUTRAL_CODING_PROFILE = "candidate_implementation_agent"
HISTORICAL_OPENCODE_CODING_PROFILE_ALIAS = OPENCODE_REQUIRED_CODING_PROFILE
SUPPORTED_CODING_AGENT_PROFILES = (
    RUNTIME_NEUTRAL_CODING_PROFILE,
    HISTORICAL_OPENCODE_CODING_PROFILE_ALIAS,
)
REQUIRED_REVIEW_AGENT_PROFILE = OPENCODE_REQUIRED_CODING_PROFILE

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

OPENCODE_CANDIDATE_MODULE_PATH = "candidate.py"
OPENCODE_CANDIDATE_METADATA_PATH = "candidate_metadata.json"
OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH = "output.json"
OPENCODE_METADATA_TEMPLATE_PATH = "candidate_metadata_template.json"
OPENCODE_PROMPT_PATH = "prompt.md"
OPENCODE_PROJECT_CONFIG_PATH = "opencode.json"
OPENCODE_RUN_LOG_PATH = "run/opencode.log"
OPENCODE_FILE_HASH_MANIFEST_PATH = "run/file_hashes.json"
OPENCODE_SESSION_OUTPUT_PATH = "run/opencode_session.jsonl"
OPENCODE_STDERR_PATH = "run/opencode.stderr"
OPENCODE_NOTES_PATH = "notes.md"
OPENCODE_TASK_PACKET_PATH = "task_packet.json"

_OPENCODE_REQUIRED_OUTPUT_ITEMS = (
    ("candidate_module", OPENCODE_CANDIDATE_MODULE_PATH),
    ("candidate_metadata", OPENCODE_CANDIDATE_METADATA_PATH),
    ("run_log", OPENCODE_RUN_LOG_PATH),
    ("file_hash_manifest", OPENCODE_FILE_HASH_MANIFEST_PATH),
)
OPENCODE_REQUIRED_OUTPUT_KEYS = tuple(key for key, _ in _OPENCODE_REQUIRED_OUTPUT_ITEMS)
OPENCODE_ALLOWED_OUTPUT_PATHS = tuple(
    [path for _, path in _OPENCODE_REQUIRED_OUTPUT_ITEMS] + [OPENCODE_NOTES_PATH]
)

TASK_PACKET_REQUIRED_METADATA_FIELDS = (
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
    "open_code_visibility",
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

OPENCODE_PROMPT_REQUIRED_TOKENS = (
    OPENCODE_CANDIDATE_MODULE_PATH,
    OPENCODE_CANDIDATE_METADATA_PATH,
    "candidatepolicy",
    "candidate_metadata",
    OPENCODE_TASK_PACKET_PATH,
    OPENCODE_METADATA_TEMPLATE_PATH,
    "expected_outputs.required_metadata_fields",
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    "centralized_mlp",
    "decentralized_mlp",
    "gnn_policy",
    "torch.nn.module",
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
    ".cpu()",
    ".numpy()",
    ".item()",
    "tolist()",
    "per-environment python loops",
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
    "filesystem",
    "network",
    "subprocess",
    "agent calls in act",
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


def forbidden_mutation_surfaces() -> list[str]:
    """Return forbidden simulator-semantic mutation surfaces."""
    return list(FORBIDDEN_MUTATION_SURFACES)


def opencode_required_outputs() -> dict[str, str]:
    """Return required workspace-local outputs for an OpenCode candidate job."""
    return dict(_OPENCODE_REQUIRED_OUTPUT_ITEMS)


def opencode_allowed_output_paths() -> list[str]:
    """Return the default allowlist for workspace-local OpenCode outputs."""
    return list(OPENCODE_ALLOWED_OUTPUT_PATHS)


def candidate_artifact_output_dir(task_packet_id: str) -> str:
    """Return the run-dir-relative directory where accepted outputs are copied."""
    return f"candidates/{task_packet_id}"


def task_packet_required_metadata_fields() -> list[str]:
    """Return metadata fields every task-packet-generated candidate must preserve."""
    return list(TASK_PACKET_REQUIRED_METADATA_FIELDS)


def task_packet_expected_outputs(task_packet_id: str) -> dict[str, object]:
    """Return the canonical task-packet output contract."""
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
        "required_metadata_fields": task_packet_required_metadata_fields(),
    }


def ts2_pass_through_manifest_relative_path() -> str:
    """Return the canonical run-dir-relative TS2 pass-through manifest path."""
    return f"{TS2_PASS_THROUGH_OUTPUT_DIR}/{TS2_PASS_THROUGH_MANIFEST_PATH}"


def ts2_pass_through_candidate_result_relative_path(node_id: str) -> str:
    """Return the canonical run-dir-relative TS2 result path for one candidate."""
    return f"{TS2_PASS_THROUGH_OUTPUT_DIR}/{node_id}/{TS2_PASS_THROUGH_RESULT_PATH}"


__all__ = [
    "FINAL_FINDINGS_REPORT_JSON",
    "FINAL_FINDINGS_REPORT_MD",
    "FINAL_REPORT_DIR",
    "FORBIDDEN_MUTATION_SURFACES",
    "HISTORICAL_OPENCODE_CODING_PROFILE_ALIAS",
    "OPENCODE_ALLOWED_OUTPUT_PATHS",
    "OPENCODE_CANDIDATE_METADATA_PATH",
    "OPENCODE_CANDIDATE_MODULE_PATH",
    "OPENCODE_FILE_HASH_MANIFEST_PATH",
    "OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH",
    "OPENCODE_METADATA_TEMPLATE_PATH",
    "OPENCODE_NOTES_PATH",
    "OPENCODE_PROJECT_CONFIG_PATH",
    "OPENCODE_PROMPT_PATH",
    "OPENCODE_PROMPT_REQUIRED_TOKENS",
    "OPENCODE_REQUIRED_CODING_PROFILE",
    "OPENCODE_REQUIRED_OUTPUT_KEYS",
    "OPENCODE_RUN_LOG_PATH",
    "OPENCODE_SESSION_OUTPUT_PATH",
    "OPENCODE_STDERR_PATH",
    "OPENCODE_TASK_PACKET_PATH",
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
    "forbidden_mutation_surfaces",
    "opencode_allowed_output_paths",
    "opencode_required_outputs",
    "task_packet_expected_outputs",
    "task_packet_required_metadata_fields",
    "ts2_pass_through_candidate_result_relative_path",
    "ts2_pass_through_manifest_relative_path",
]
