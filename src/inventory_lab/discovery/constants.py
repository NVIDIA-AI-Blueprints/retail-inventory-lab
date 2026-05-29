"""Shared constants for discovery orchestration boundaries."""

from __future__ import annotations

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


def forbidden_mutation_surfaces() -> list[str]:
    """Return forbidden simulator-semantic mutation surfaces."""
    return list(FORBIDDEN_MUTATION_SURFACES)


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


__all__ = [
    "CANDIDATE_FORBIDDEN_CALLS",
    "DEFAULT_AGENT_MODEL_PROFILE",
    "FINAL_FINDINGS_REPORT_JSON",
    "FINAL_FINDINGS_REPORT_MD",
    "FINAL_REPORT_DIR",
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
    "forbidden_mutation_surfaces",
    "task_packet_expected_outputs",
    "task_packet_required_metadata_fields",
    "ts2_pass_through_candidate_result_relative_path",
    "ts2_pass_through_manifest_relative_path",
]
