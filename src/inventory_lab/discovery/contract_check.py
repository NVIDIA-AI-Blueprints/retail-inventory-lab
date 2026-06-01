"""Offline discovery contract preflight.

The checker is a static producer/consumer diagnostic aid. It reads repository
files and validated config models, but it does not invoke agent runtimes,
candidate generation, evaluator rollouts, TS2 stress, promotion, or final
report generation.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from inventory_lab.config.compute import (
    DEFAULT_COMPUTE_CONFIG_PATH,
    find_repo_root,
    load_compute_config,
    resolve_device_sentinel,
)
from inventory_lab.config.discovery import DiscoveryConfig

from .candidate_workspace_contract import (
    CANDIDATE_FILE_HASH_MANIFEST_PATH,
    CANDIDATE_METADATA_PATH,
    CANDIDATE_MODULE_PATH,
    CANDIDATE_NOTES_PATH,
    CANDIDATE_RUN_LOG_PATH,
    CANDIDATE_WORKSPACE_CONTRACT_OWNER,
    CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS,
    CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_KEYS,
    candidate_artifact_output_dir,
    candidate_workspace_allowed_output_paths,
    candidate_workspace_required_outputs,
    forbidden_candidate_workspace_prompt_path_references,
    missing_candidate_workspace_prompt_contract_tokens,
    task_packet_expected_outputs,
)
from .constants import (
    FINAL_FINDINGS_REPORT_JSON,
    FINAL_FINDINGS_REPORT_MD,
    FINAL_REPORT_DIR,
    FINAL_REPORT_MISSING_TS2_MANIFEST_CODE,
    RUNTIME_HOT_PATH_BUDGET_SOURCE,
    RUNTIME_HOT_PATH_CONTRACT_FIELD,
    RUNTIME_HOT_PATH_CONTRACT_NAME,
    RUNTIME_HOT_PATH_REQUIRED_FIELDS,
    TASK_PACKET_REQUIRED_METADATA_FIELDS,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    TS1_NEURAL_REQUIRED_FIELDS,
    TS2_PASS_THROUGH_ACTION_SHAPE,
    TS2_PASS_THROUGH_EXPERIMENT,
    TS2_PASS_THROUGH_GATE_KIND,
    TS2_PASS_THROUGH_GATE_NAME,
    TS2_PASS_THROUGH_MANIFEST_PATH,
    TS2_PASS_THROUGH_OUTPUT_DIR,
    TS2_PASS_THROUGH_RESOLUTION_PATH,
    TS2_PASS_THROUGH_RESULT_PATH,
    TS2_PASS_THROUGH_SCENARIO,
    final_findings_report_json_relative_path,
    final_findings_report_markdown_relative_path,
    ts2_pass_through_candidate_result_relative_path,
    ts2_pass_through_manifest_relative_path,
)
from .context_pack import assert_context_pack_redacted, validate_context_pack_hash
from .deep_agents_backends import load_deep_agents_backends_config
from .deep_agents_graphs import load_deep_agents_workflow_config
from .deep_agents_permissions import (
    compile_permission_profile,
    load_deep_agents_permissions_config,
)
from .deep_agents_tools import REGISTERED_DEEP_AGENTS_TOOLS, validate_deep_agents_tool_declaration
from .models import (
    AgentTraceRecord,
    CodingTaskPacket,
    ContractCheckDiagnostic,
    ContractCheckRedaction,
    ContractCheckReport,
    ContractCheckSummary,
    ContractDiagnosticClassificationImpact,
    ContractDiagnosticSeverity,
    ContractRepairAction,
    DiscoveryContextPack,
    RuntimeHotPathContract,
    Ts1NeuralImplementationContract,
    _default_repair_action,
    contract_diagnostic,
    redact_contract_diagnostic,
    redact_contract_diagnostic_text,
)
from .prompts import (
    candidate_api_contract,
    governance_constraints,
    prompt_contract_refs,
    prompt_evaluation_plan,
    render_coding_prompt,
    runtime_hot_path_contract,
    stable_hash,
    ts1_neural_implementation_contract,
)
from .reproducibility import gate_action_shape, gate_kind, gate_target
from .seed_visibility import find_seed_id_leaks

_DISCOVERY_CONFIG_CONTRACT = "src/inventory_lab/config/discovery.py DiscoveryConfig"
_DISCOVERY_TARGET_CONTRACT = "src/inventory_lab/config/discovery.py DiscoveryTargetConfig"
_DISCOVERY_WORKFLOW_CONTRACT = "src/inventory_lab/config/discovery.py DiscoveryWorkflowConfig"
_DISCOVERY_CANDIDATE_CONTRACT = "src/inventory_lab/config/discovery.py DiscoveryCandidateConfig"
_DISCOVERY_AGENT_RUNTIME_CONTRACT = "src/inventory_lab/config/discovery.py AgentRuntimeConfig"
_DEEP_AGENTS_CONFIG_CONTRACT = "configs/discovery/deep_agents/*.yaml"
_DEEP_AGENTS_PERMISSION_CONTRACT = "configs/discovery/deep_agents/permissions.yaml"
_DEEP_AGENTS_BACKEND_CONTRACT = "configs/discovery/deep_agents/backends.yaml"
_DEEP_AGENTS_TRACE_CONTRACT = "src/inventory_lab/discovery/models.py AgentTraceRecord"
_PLANNING_ARTIFACT_CONTRACT = (
    "DiscoveryContextPack -> prompt metadata -> CodingTaskPacket planning artifact contract"
)
_LANGGRAPH_TOPOLOGY_CONTRACT = "langgraph.json"
_DEEP_AGENTS_CONFIG_DIR = Path("configs/discovery/deep_agents")
_DEEP_AGENTS_PERMISSIONS_CONFIG = _DEEP_AGENTS_CONFIG_DIR / "permissions.yaml"
_DEEP_AGENTS_BACKENDS_CONFIG = _DEEP_AGENTS_CONFIG_DIR / "backends.yaml"
_DEEP_AGENTS_EXPECTED_CONFIG_PATHS: tuple[Path, ...] = (
    _DEEP_AGENTS_CONFIG_DIR / "base_models.yaml",
    _DEEP_AGENTS_CONFIG_DIR / "suggest.yaml",
    _DEEP_AGENTS_CONFIG_DIR / "plan_candidates.yaml",
    _DEEP_AGENTS_CONFIG_DIR / "implement_candidate.yaml",
    _DEEP_AGENTS_CONFIG_DIR / "analyze.yaml",
    _DEEP_AGENTS_CONFIG_DIR / "promote.yaml",
    _DEEP_AGENTS_CONFIG_DIR / "discovery_loop.yaml",
    _DEEP_AGENTS_PERMISSIONS_CONFIG,
    _DEEP_AGENTS_BACKENDS_CONFIG,
)
_DISCOVERY_CONSTANTS_PATH = "src/inventory_lab/discovery/constants.py"
_CANDIDATE_WORKSPACE_PATH = CANDIDATE_WORKSPACE_CONTRACT_OWNER
_CANDIDATE_REQUIRED_OUTPUTS_CONTRACT = (
    f"{_CANDIDATE_WORKSPACE_PATH} candidate_workspace_required_outputs"
)
_CANDIDATE_ALLOWED_OUTPUTS_CONTRACT = (
    f"{_CANDIDATE_WORKSPACE_PATH} candidate_workspace_allowed_output_paths"
)
_CANDIDATE_TASK_PACKET_OUTPUTS_CONTRACT = (
    f"{_CANDIDATE_WORKSPACE_PATH} task_packet_expected_outputs"
)
_CANDIDATE_ARTIFACT_OUTPUT_DIR_CONTRACT = (
    f"{_CANDIDATE_WORKSPACE_PATH} candidate_artifact_output_dir"
)
_CANDIDATE_PROMPT_TOKENS_CONTRACT = (
    f"{_CANDIDATE_WORKSPACE_PATH} CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS"
)
_RUNTIME_HOT_PATH_CONTRACT = RUNTIME_HOT_PATH_BUDGET_SOURCE
_TS1_NEURAL_IMPLEMENTATION_CONTRACT = (
    "src/inventory_lab/discovery/prompts.py ts1_neural_implementation_contract"
)
_TS2_PASS_THROUGH_CONTRACT = f"{_DISCOVERY_CONSTANTS_PATH} TS2_PASS_THROUGH_*"
_FINAL_REPORT_CONTRACT = f"{_DISCOVERY_CONSTANTS_PATH} FINAL_REPORT_*"
_NN_STUDY_PROGRESS_CONTRACT = "src/inventory_lab/discovery/runner.py NNStudyProgress"
_WORKFLOW_CONTRACT = "src/inventory_lab/discovery/workflow.py workflow_success_contract"
_RUN_DIR_OPTION_CONTRACT = (
    "docs/algorithmic-discovery/discovery-subsystem.md Contract Diagnostic Preflight"
)

_REQUIRED_CLI_COMMANDS = (
    "discover-contract-check",
    "discover-ts2-pass-through",
    "discover-final-report",
    "discover-workflow-once",
    "discover-until-winner",
)
_PLANNING_ARTIFACT_REPO_PATH_MARKERS = (
    ".cursor/skills",
    "configs/discovery/seeds",
    "src/inventory_lab",
    "tests/",
    "docs/",
)
_PLANNING_ARTIFACT_CREDENTIAL_PATH_MARKERS = (".env",)
_PLANNING_ARTIFACT_HIDDEN_MARKER_RE = re.compile(r"\bhidden_(?:promotion|stress)[A-Za-z0-9_.-]*")
_PLANNING_ARTIFACT_ALLOWED_HIDDEN_MARKERS = {
    "hidden_promotion_seed",
    "hidden_promotion_seed_id",
    "hidden_promotion_seed_ids",
    "hidden_promotion_seed_ids_absent",
    "hidden_promotion_seed_ids_visible",
    "hidden_seed_ids_absent",
    "hidden_stress_details",
    "hidden_stress_details_absent",
    "hidden_stress_details_in_candidate_context",
    "hidden_stress_paths",
    "hidden_stress_paths_absent",
}


@dataclass(frozen=True)
class _PlanningArtifactSurface:
    key: str
    label: str
    marker_code: str
    owner: str
    consumer: str
    repair_action: ContractRepairAction
    source_shape_is_hard_error: bool


_CANDIDATE_PROMPT_SURFACE = _PlanningArtifactSurface(
    key="candidate_visible_prompt",
    label="candidate-visible prompt",
    marker_code="PLANNING_ARTIFACT_CANDIDATE_PROMPT_MARKER_EXPOSURE",
    owner="Candidate-visible prompt artifacts",
    consumer="candidate implementation agent and candidate harness",
    repair_action="clean_regenerate",
    source_shape_is_hard_error=True,
)
_AGENT_CONTEXT_SURFACE = _PlanningArtifactSurface(
    key="agent_visible_context",
    label="agent-visible context",
    marker_code="PLANNING_ARTIFACT_AGENT_CONTEXT_MARKER_EXPOSURE",
    owner="Agent-visible planning context artifacts",
    consumer="Deep Agents planning workflow",
    repair_action="clean_regenerate",
    source_shape_is_hard_error=True,
)
_MAINTAINER_METADATA_SURFACE = _PlanningArtifactSurface(
    key="maintainer_metadata",
    label="maintainer-only metadata",
    marker_code="PLANNING_ARTIFACT_MAINTAINER_METADATA_MARKER_DRIFT",
    owner="Maintainer-only planning metadata",
    consumer="contract preflight and operator repair routing",
    repair_action="delegate_repair",
    source_shape_is_hard_error=False,
)
_TASK_PACKET_SURFACE = _PlanningArtifactSurface(
    key="task_packet_contract",
    label="task-packet contract",
    marker_code="PLANNING_ARTIFACT_TASK_PACKET_MARKER_EXPOSURE",
    owner="Coding task-packet artifacts",
    consumer="candidate implementation agent and candidate harness",
    repair_action="clean_regenerate",
    source_shape_is_hard_error=True,
)

def run_discovery_contract_check(
    discovery_config_path: Path,
    *,
    run_dir: Path | None = None,
    repo_root: Path | None = None,
    cli_path: Path | None = None,
    workflow_path: Path | None = None,
    runner_path: Path | None = None,
    analysis_path: Path | None = None,
) -> ContractCheckReport:
    """Return an offline contract-check report for a discovery config."""
    root = repo_root or find_repo_root(Path(__file__))
    diagnostics: list[ContractCheckDiagnostic] = []
    config_path = Path(discovery_config_path)

    raw_config = _read_yaml_mapping(config_path, diagnostics)
    if raw_config is not None:
        _check_raw_discovery_config(raw_config, config_path=config_path, diagnostics=diagnostics)

    discovery_config: DiscoveryConfig | None = None
    if raw_config is not None:
        discovery_config = _load_discovery_config_for_check(
            config_path,
            raw_config=raw_config,
            repo_root=root,
            diagnostics=diagnostics,
        )
    if discovery_config is not None:
        _check_validated_discovery_config(
            discovery_config,
            config_path=config_path,
            diagnostics=diagnostics,
        )
        _check_candidate_workspace_task_packet_contract(
            discovery_config,
            diagnostics=diagnostics,
        )
        _check_prompt_contract_tokens(
            discovery_config,
            config_path=config_path,
            diagnostics=diagnostics,
        )
        _check_ts2_gate_contract(discovery_config, diagnostics=diagnostics)

    _check_static_source_contracts(
        cli_path=cli_path or root / "src" / "inventory_lab" / "cli.py",
        workflow_path=workflow_path
        or root / "src" / "inventory_lab" / "discovery" / "workflow.py",
        runner_path=runner_path or root / "src" / "inventory_lab" / "discovery" / "runner.py",
        analysis_path=analysis_path or root / "src" / "inventory_lab" / "discovery" / "analysis.py",
        diagnostics=diagnostics,
    )
    _check_deep_agents_foundation(root, diagnostics=diagnostics)
    hidden_seed_ids = _hidden_seed_ids_from_raw_config(config_path, raw_config)
    _check_optional_run_dir(run_dir, diagnostics=diagnostics)
    _check_deep_agents_traces(run_dir, diagnostics=diagnostics)
    _check_planning_artifact_contracts(
        run_dir,
        hidden_seed_ids=hidden_seed_ids,
        diagnostics=diagnostics,
    )
    diagnostics = _redact_contract_check_diagnostics(
        diagnostics,
        hidden_seed_ids=hidden_seed_ids,
    )
    summary = _build_summary(diagnostics)
    status = "failed" if summary.error_count else "passed"
    next_action = _aggregate_next_action(diagnostics)
    redaction = _redaction_for_report(
        config_path=config_path,
        raw_config=raw_config,
        diagnostics=diagnostics,
        hidden_seed_ids=hidden_seed_ids,
        run_dir=run_dir,
    )
    return ContractCheckReport(
        status=status,
        discovery_config_path=_safe_path(config_path),
        run_dir=_safe_path(run_dir) if run_dir is not None else None,
        summary=summary,
        next_action=next_action,
        diagnostics=diagnostics,
        redaction=redaction,
    )


def report_exit_code(report: ContractCheckReport) -> int:
    """Return the CLI exit code for a valid contract-check report."""
    if any(diagnostic.severity in {"error", "fatal"} for diagnostic in report.diagnostics):
        return 1
    return 0


def report_to_json(report: ContractCheckReport) -> str:
    """Serialize a contract-check report as stable pretty JSON."""
    return json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True)


def report_to_human(report: ContractCheckReport) -> str:
    """Render a concise human-readable contract-check summary."""
    lines = [
        f"discover-contract-check: {report.status}",
        f"Config: {report.discovery_config_path}",
        f"Run dir: {report.run_dir if report.run_dir is not None else 'not provided'}",
        f"Offline: {str(report.offline).lower()}",
        (
            "Diagnostics: "
            f"{report.summary.error_count} errors, "
            f"{report.summary.warning_count} warnings, "
            f"{report.summary.info_count} info"
        ),
        f"Highest severity: {report.summary.highest_severity}",
        f"Next action: {report.next_action}",
    ]
    for diagnostic in report.diagnostics:
        lines.append(
            "- "
            f"{diagnostic.code} [{diagnostic.severity}] "
            f"field={diagnostic.missing_or_invalid_field or 'n/a'} "
            f"repair_action={diagnostic.repair_action} "
            f"producer={diagnostic.producer} "
            f"consumer={diagnostic.consumer} "
            f"owner={diagnostic.owner} "
            f"contract={diagnostic.owning_contract} "
            f"path={diagnostic.path_or_command}: "
            f"{diagnostic.redacted_remediation_hint}"
        )
    return "\n".join(lines)


def _read_yaml_mapping(
    path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> dict[str, Any] | None:
    if not path.exists():
        diagnostics.append(
            _diagnostic(
                code="CONFIG_FILE_MISSING",
                severity="fatal",
                field="discovery_config_path",
                producer=_safe_path(path),
                consumer="inventory-lab discover-contract-check",
                owner="Discovery config",
                owning_contract=_DISCOVERY_CONFIG_CONTRACT,
                path_or_command=_safe_path(path),
                hint="Provide a readable discovery YAML path.",
                repair_action="manual_review",
            )
        )
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except OSError as exc:
        diagnostics.append(
            _diagnostic(
                code="CONFIG_FILE_UNREADABLE",
                severity="fatal",
                field="discovery_config_path",
                producer=_safe_path(path),
                consumer="inventory-lab discover-contract-check",
                owner="Discovery config",
                owning_contract=_DISCOVERY_CONFIG_CONTRACT,
                path_or_command=_safe_path(path),
                hint=f"Make the discovery YAML readable; parser error type: {type(exc).__name__}.",
                repair_action="manual_review",
            )
        )
        return None
    except yaml.YAMLError as exc:
        diagnostics.append(
            _diagnostic(
                code="CONFIG_YAML_INVALID",
                severity="error",
                field="discovery_config_path",
                producer=_safe_path(path),
                consumer=_DISCOVERY_CONFIG_CONTRACT,
                owner="Discovery config",
                owning_contract=_DISCOVERY_CONFIG_CONTRACT,
                path_or_command=_safe_path(path),
                hint=(
                    "Repair YAML syntax before discovery runs; parser error type: "
                    f"{type(exc).__name__}."
                ),
            )
        )
        return None
    if not isinstance(raw, dict):
        diagnostics.append(
            _diagnostic(
                code="CONFIG_YAML_NOT_MAPPING",
                severity="error",
                field="discovery_config",
                producer=_safe_path(path),
                consumer=_DISCOVERY_CONFIG_CONTRACT,
                owner="Discovery config",
                owning_contract=_DISCOVERY_CONFIG_CONTRACT,
                path_or_command=_safe_path(path),
                hint="Discovery YAML must be a mapping at the top level.",
            )
        )
        return None
    return raw


def _load_discovery_config_for_check(
    path: Path,
    *,
    raw_config: Mapping[str, Any],
    repo_root: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> DiscoveryConfig | None:
    raw = json.loads(json.dumps(raw_config, default=str))
    try:
        compute_path = repo_root / DEFAULT_COMPUTE_CONFIG_PATH
        sentinel_budgets = _gate_budgets_with_sentinel(raw)
        if sentinel_budgets:
            compute = load_compute_config(compute_path)
            for gate_name, budget in sentinel_budgets:
                resolve_device_sentinel(
                    budget,
                    compute,
                    context=f"Discovery gate {gate_name!r} under {_safe_path(path)}",
                )
        return DiscoveryConfig(**raw)
    except ValidationError as exc:
        diagnostics.append(
            _diagnostic(
                code="CONFIG_VALIDATION_FAILED",
                severity="error",
                field=_validation_field_summary(exc),
                producer=_safe_path(path),
                consumer=_DISCOVERY_CONFIG_CONTRACT,
                owner="Discovery config",
                owning_contract=_DISCOVERY_CONFIG_CONTRACT,
                path_or_command=_safe_path(path),
                hint=(
                    "Fix the discovery config field reported by the schema before "
                    "running discovery workloads."
                ),
            )
        )
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                code="CONFIG_LOAD_FAILED",
                severity="error",
                field="discovery_config",
                producer=_safe_path(path),
                consumer=_DISCOVERY_CONFIG_CONTRACT,
                owner="Discovery config",
                owning_contract=_DISCOVERY_CONFIG_CONTRACT,
                path_or_command=_safe_path(path),
                hint=(
                    "Repair discovery config references before running discovery; "
                    f"loader error type: {type(exc).__name__}."
                ),
            )
        )
    return None


def _check_raw_discovery_config(
    raw: Mapping[str, Any],
    *,
    config_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    workflow = raw.get("workflow")
    if workflow is None or (
        isinstance(workflow, dict) and "target_nn_candidates" not in workflow
    ):
        return
    target_nn_candidates = (
        workflow.get("target_nn_candidates") if isinstance(workflow, dict) else None
    )
    if (
        not isinstance(target_nn_candidates, int)
        or isinstance(target_nn_candidates, bool)
        or target_nn_candidates <= 0
    ):
        diagnostics.append(
            _diagnostic(
                code="CONFIG_WORKFLOW_TARGET_DRIFT",
                severity="error",
                field="workflow.target_nn_candidates",
                producer=_safe_path(config_path),
                consumer="discover-run, NNStudyProgress, discover-final-report",
                owner="Discovery workflow config",
                owning_contract=_DISCOVERY_WORKFLOW_CONTRACT,
                path_or_command=_safe_path(config_path),
                hint=(
                    "Set workflow.target_nn_candidates to the positive integer "
                    "completed-NN target for this discovery config."
                ),
            )
        )

    target = raw.get("target")
    if isinstance(target, dict):
        if target.get("scenario") != "test_structure_1":
            diagnostics.append(
                _diagnostic(
                    code="CONFIG_TARGET_SCENARIO_DRIFT",
                    severity="error",
                    field="target.scenario",
                    producer=_safe_path(config_path),
                    consumer="discover-run, discover-final-report",
                    owner="Discovery config target",
                    owning_contract=_DISCOVERY_TARGET_CONTRACT,
                    path_or_command=_safe_path(config_path),
                    hint="Keep the default discovery target on TS1 test_structure_1.",
                )
            )
        if str(target.get("experiment")) != "configs/experiments/ts1_experiment.yaml":
            diagnostics.append(
                _diagnostic(
                    code="CONFIG_TARGET_EXPERIMENT_DRIFT",
                    severity="error",
                    field="target.experiment",
                    producer=_safe_path(config_path),
                    consumer="discover-baseline, discover-run",
                    owner="Discovery config target",
                    owning_contract=_DISCOVERY_TARGET_CONTRACT,
                    path_or_command=_safe_path(config_path),
                    hint=(
                        "Keep the default TS1 target experiment wired to "
                        "configs/experiments/ts1_experiment.yaml."
                    ),
                )
            )
    else:
        diagnostics.append(
            _diagnostic(
                code="CONFIG_TARGET_MISSING",
                severity="error",
                field="target",
                producer=_safe_path(config_path),
                consumer=_DISCOVERY_CONFIG_CONTRACT,
                owner="Discovery config target",
                owning_contract=_DISCOVERY_TARGET_CONTRACT,
                path_or_command=_safe_path(config_path),
                hint="Add the discovery target section before running discovery.",
            )
        )
    _check_raw_agent_runtime_config(raw, config_path=config_path, diagnostics=diagnostics)
    _check_raw_runtime_hot_path_budget(raw, config_path=config_path, diagnostics=diagnostics)


def _check_raw_agent_runtime_config(
    raw: Mapping[str, Any],
    *,
    config_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    agent_runtime = raw.get("agent_runtime")
    if not isinstance(agent_runtime, Mapping):
        diagnostics.append(
            _agent_runtime_diag(
                "CONFIG_AGENT_RUNTIME_MISSING",
                "agent_runtime",
                config_path,
                (
                    "Add agent_runtime.runtime: deep_agents with the validated "
                    "Deep Agents discovery loop workflow."
                ),
            )
        )
        return
    workflow = agent_runtime.get("workflow")
    if not isinstance(workflow, Mapping):
        diagnostics.append(
            _agent_runtime_diag(
                "CONFIG_AGENT_RUNTIME_WORKFLOW_MISSING",
                "agent_runtime.workflow",
                config_path,
                "Add agent_runtime.workflow with workflow and trace paths.",
            )
        )
        return
    runtime = agent_runtime.get("runtime")
    if runtime == "deep_agents":
        expected_pairs = {
            "agent_runtime.workflow.workflow_config": (
                workflow.get("workflow_config"),
                "configs/discovery/deep_agents/discovery_loop.yaml",
            ),
            "agent_runtime.workflow.trace_dir": (
                workflow.get("trace_dir"),
                "deep_agents/traces",
            ),
        }
        for field, (actual, expected) in expected_pairs.items():
            if actual != expected:
                diagnostics.append(
                    _agent_runtime_diag(
                        "CONFIG_AGENT_RUNTIME_DEEP_AGENTS_MISMATCH",
                        field,
                        config_path,
                        "Route discovery planning through Deep Agents workflow config.",
                    )
                )
        return
    diagnostics.append(
        _agent_runtime_diag(
            "CONFIG_AGENT_RUNTIME_UNKNOWN",
            "agent_runtime.runtime",
            config_path,
            "Use runtime: deep_agents.",
        )
    )


def _check_raw_runtime_hot_path_budget(
    raw: Mapping[str, Any],
    *,
    config_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    gates = raw.get("gates")
    runtime_gate: Mapping[str, Any] | None = None
    if isinstance(gates, Sequence) and not isinstance(gates, (str, bytes)):
        for gate in gates:
            if not isinstance(gate, Mapping):
                continue
            gate_kind = gate.get("kind") or gate.get("name")
            if gate_kind == RUNTIME_HOT_PATH_CONTRACT_NAME:
                runtime_gate = gate
                break
    if runtime_gate is None:
        diagnostics.append(
            _diagnostic(
                code="RUNTIME_HOT_PATH_GATE_MISSING",
                severity="error",
                field="gates.runtime_gpu_hot_path",
                producer=_safe_path(config_path),
                consumer=(
                    "prompt/task-packet/Deep Agents runtime-neutral candidate hot-path contract"
                ),
                owner="Runtime hot-path discovery config",
                owning_contract=_RUNTIME_HOT_PATH_CONTRACT,
                path_or_command=_safe_path(config_path),
                hint="Restore the runtime_gpu_hot_path gate before rendering candidate contracts.",
                impact="blocked_artifact_contract",
            )
        )
        return
    budget = runtime_gate.get("budget")
    if not isinstance(budget, Mapping):
        diagnostics.append(
            _runtime_hot_path_diag(
                "RUNTIME_HOT_PATH_BUDGET_MISSING",
                "gates.runtime_gpu_hot_path.budget",
                config_path,
                "Restore the runtime_gpu_hot_path budget mapping.",
            )
        )
        return
    for field in (
        "max_act_time_ratio",
        "act_timing_warmup",
        "act_timing_repeats",
        "runtime_sync_policy",
    ):
        if field not in budget:
            diagnostics.append(
                _runtime_hot_path_diag(
                    "RUNTIME_HOT_PATH_BUDGET_FIELD_MISSING",
                    f"gates.runtime_gpu_hot_path.budget.{field}",
                    config_path,
                    f"Restore {field} in the runtime_gpu_hot_path gate budget.",
                )
            )


def _check_validated_discovery_config(
    config: DiscoveryConfig,
    *,
    config_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    required_representations = {"centralized_mlp", "decentralized_mlp", "gnn_policy"}
    missing_representations = sorted(
        required_representations - set(config.candidate.policy_search_representations)
    )
    if missing_representations:
        diagnostics.append(
            _diagnostic(
                code="CONFIG_NEURAL_REPRESENTATION_DRIFT",
                severity="error",
                field="candidate.policy_search_representations",
                producer=_safe_path(config_path),
                consumer="task packets, runner NN resolver, final report",
                owner="Discovery candidate config",
                owning_contract=_DISCOVERY_CANDIDATE_CONTRACT,
                path_or_command=_safe_path(config_path),
                hint=(
                    "Restore the TS1 neural policy-search representations: "
                    + ", ".join(missing_representations)
                    + "."
                ),
            )
        )
    if config.candidate.action_shape != "(B, 375)":
        diagnostics.append(
            _diagnostic(
                code="CONFIG_ACTION_SHAPE_DRIFT",
                severity="error",
                field="candidate.action_shape",
                producer=_safe_path(config_path),
                consumer="CandidatePolicy API, evaluator, prompt/task-packet contract",
                owner="Discovery candidate config",
                owning_contract=_DISCOVERY_CANDIDATE_CONTRACT,
                path_or_command=_safe_path(config_path),
                hint="Restore the TS1 candidate action shape to (B, 375).",
            )
        )
    if "raw_representation" not in config.candidate.action_formats:
        diagnostics.append(
            _diagnostic(
                code="CONFIG_RAW_REPRESENTATION_MISSING",
                severity="error",
                field="candidate.action_formats",
                producer=_safe_path(config_path),
                consumer="prompt/task-packet neural candidate contract",
                owner="Discovery candidate config",
                owning_contract=_DISCOVERY_CANDIDATE_CONTRACT,
                path_or_command=_safe_path(config_path),
                hint=(
                    "Keep raw_representation enabled so evaluator-owned action "
                    "decoding is explicit."
                ),
            )
        )
    _check_validated_runtime_hot_path_contract(
        config,
        config_path=config_path,
        diagnostics=diagnostics,
    )
    _check_validated_ts1_neural_implementation_contract(
        config,
        config_path=config_path,
        diagnostics=diagnostics,
    )


def _check_validated_runtime_hot_path_contract(
    config: DiscoveryConfig,
    *,
    config_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    try:
        contract = runtime_hot_path_contract(config)
        RuntimeHotPathContract.model_validate(contract)
    except (ValueError, ValidationError) as exc:
        diagnostics.append(
            _runtime_hot_path_diag(
                "RUNTIME_HOT_PATH_CONTRACT_INVALID",
                "runtime_hot_path_contract",
                config_path,
                (
                    "Restore the config-sourced runtime hot-path budget before "
                    f"rendering candidate contracts; validator error type: {type(exc).__name__}."
                ),
            )
        )
        return
    evaluation = prompt_evaluation_plan(config)
    evaluation_hot_path = evaluation.get(RUNTIME_HOT_PATH_CONTRACT_FIELD)
    missing_fields = sorted(
        set(RUNTIME_HOT_PATH_REQUIRED_FIELDS)
        - set(evaluation_hot_path if isinstance(evaluation_hot_path, Mapping) else {})
    )
    if missing_fields:
        diagnostics.append(
            _runtime_hot_path_diag(
                "RUNTIME_HOT_PATH_CONTRACT_FIELD_DRIFT",
                "evaluation_plan.runtime_hot_path_contract",
                config_path,
                "Restore runtime hot-path contract field(s): " + ", ".join(missing_fields) + ".",
            )
        )
    if evaluation_hot_path != contract:
        diagnostics.append(
            _runtime_hot_path_diag(
                "RUNTIME_HOT_PATH_CONTRACT_SURFACE_DRIFT",
                "evaluation_plan.runtime_hot_path_contract",
                config_path,
                ("Render the config-sourced runtime_hot_path_contract into evaluation_plan."),
            )
        )


def _check_validated_ts1_neural_implementation_contract(
    config: DiscoveryConfig,
    *,
    config_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    try:
        expected_contract = ts1_neural_implementation_contract(config)
        Ts1NeuralImplementationContract.model_validate(expected_contract)
    except (ValueError, ValidationError) as exc:
        diagnostics.append(
            _diagnostic(
                code="TS1_NEURAL_IMPLEMENTATION_CONTRACT_INVALID",
                severity="error",
                field=TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
                producer=_TS1_NEURAL_IMPLEMENTATION_CONTRACT,
                consumer="Candidate workspace prompt/task-packet implementation contract",
                owner="TS1 neural implementation contract",
                owning_contract=_TS1_NEURAL_IMPLEMENTATION_CONTRACT,
                path_or_command=_safe_path(config_path),
                hint=(
                    "Restore the repo-owned TS1 neural implementation contract; "
                    f"validator error type: {type(exc).__name__}."
                ),
            )
        )
        return

    api_contract = candidate_api_contract(config)
    rendered_contract = api_contract.get(TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD)
    if not isinstance(rendered_contract, Mapping):
        diagnostics.append(
            _diagnostic(
                code="TS1_NEURAL_IMPLEMENTATION_CONTRACT_MISSING",
                severity="error",
                field=f"candidate_api_contract.{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}",
                producer="src/inventory_lab/discovery/prompts.py candidate_api_contract",
                consumer="CodingTaskPacket and candidate harness preflight",
                owner="TS1 neural implementation contract",
                owning_contract=_TS1_NEURAL_IMPLEMENTATION_CONTRACT,
                path_or_command="candidate_api_contract",
                hint=(
                    "Render ts1_neural_implementation_contract inside "
                    "candidate_api_contract before launching the candidate harness."
                ),
            )
        )
        return

    missing_fields = sorted(set(TS1_NEURAL_REQUIRED_FIELDS) - set(rendered_contract))
    if missing_fields:
        diagnostics.append(
            _diagnostic(
                code="TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD_DRIFT",
                severity="error",
                field=f"candidate_api_contract.{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}",
                producer="src/inventory_lab/discovery/prompts.py candidate_api_contract",
                consumer="CodingTaskPacket and candidate harness preflight",
                owner="TS1 neural implementation contract",
                owning_contract=_TS1_NEURAL_IMPLEMENTATION_CONTRACT,
                path_or_command="candidate_api_contract",
                hint=(
                    "Restore TS1 neural implementation contract field(s): "
                    + ", ".join(missing_fields)
                    + "."
                ),
            )
        )
    try:
        Ts1NeuralImplementationContract.model_validate(rendered_contract)
    except ValidationError as exc:
        diagnostics.append(
            _diagnostic(
                code="TS1_NEURAL_IMPLEMENTATION_CONTRACT_SURFACE_INVALID",
                severity="error",
                field=f"candidate_api_contract.{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}",
                producer="src/inventory_lab/discovery/prompts.py candidate_api_contract",
                consumer="CodingTaskPacket and candidate harness preflight",
                owner="TS1 neural implementation contract",
                owning_contract=_TS1_NEURAL_IMPLEMENTATION_CONTRACT,
                path_or_command="candidate_api_contract",
                hint=(
                    "Keep the rendered TS1 neural implementation contract aligned "
                    f"with its model; validator error type: {type(exc).__name__}."
                ),
            )
        )
    if rendered_contract != expected_contract:
        diagnostics.append(
            _diagnostic(
                code="TS1_NEURAL_IMPLEMENTATION_CONTRACT_SURFACE_DRIFT",
                severity="error",
                field=f"candidate_api_contract.{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}",
                producer="src/inventory_lab/discovery/prompts.py candidate_api_contract",
                consumer="CodingTaskPacket and candidate harness preflight",
                owner="TS1 neural implementation contract",
                owning_contract=_TS1_NEURAL_IMPLEMENTATION_CONTRACT,
                path_or_command="candidate_api_contract",
                hint=(
                    "Render the canonical TS1 neural implementation contract into "
                    "candidate_api_contract without manual drift."
                ),
            )
        )
    rendered_json = json.dumps(rendered_contract, sort_keys=True, default=str)
    if ".cursor/skills" in rendered_json:
        diagnostics.append(
            _diagnostic(
                code="TS1_NEURAL_IMPLEMENTATION_SKILL_PATH_LEAK",
                severity="error",
                field=f"candidate_api_contract.{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}",
                producer="src/inventory_lab/discovery/prompts.py candidate_api_contract",
                consumer="Candidate workspace prompt/task-packet implementation contract",
                owner="TS1 neural implementation contract",
                owning_contract=_TS1_NEURAL_IMPLEMENTATION_CONTRACT,
                path_or_command="candidate_api_contract",
                hint=(
                    "Do not expose repo-local skill paths or file bodies to candidate "
                    "implementation agents."
                ),
                impact="blocked_artifact_contract",
            )
        )


def _check_candidate_workspace_task_packet_contract(
    config: DiscoveryConfig,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    del config
    task_packet_id = "task_contract_check"
    required_outputs = candidate_workspace_required_outputs()
    allowed_outputs = candidate_workspace_allowed_output_paths()
    expected_outputs = task_packet_expected_outputs(task_packet_id)
    artifact_dir = candidate_artifact_output_dir(task_packet_id)

    expected_required_outputs = {
        "candidate_module": CANDIDATE_MODULE_PATH,
        "candidate_metadata": CANDIDATE_METADATA_PATH,
        "run_log": CANDIDATE_RUN_LOG_PATH,
        "file_hash_manifest": CANDIDATE_FILE_HASH_MANIFEST_PATH,
    }
    expected_required_keys = set(CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_KEYS)
    if set(required_outputs) != expected_required_keys:
        diagnostics.append(
            _diagnostic(
                code="CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_KEYS_DRIFT",
                severity="error",
                field="candidate_workspace_required_outputs",
                producer=_CANDIDATE_WORKSPACE_PATH,
                consumer="src/inventory_lab/discovery/models.py candidate harness manifest",
                owner="Candidate workspace output contract",
                owning_contract=_CANDIDATE_REQUIRED_OUTPUTS_CONTRACT,
                path_or_command=_CANDIDATE_WORKSPACE_PATH,
                hint="Keep candidate workspace output keys aligned with the harness manifest.",
                impact="blocked_artifact_contract",
            )
        )
    if required_outputs != expected_required_outputs:
        diagnostics.append(
            _diagnostic(
                code="CANDIDATE_WORKSPACE_REQUIRED_OUTPUTS_DRIFT",
                severity="error",
                field="candidate_workspace_required_outputs",
                producer=_CANDIDATE_WORKSPACE_PATH,
                consumer="candidate harness manifest writer",
                owner="Candidate workspace output contract",
                owning_contract=_CANDIDATE_REQUIRED_OUTPUTS_CONTRACT,
                path_or_command=_CANDIDATE_WORKSPACE_PATH,
                hint=(
                    "Restore the canonical candidate workspace output names before "
                    "launching the candidate harness."
                ),
                impact="blocked_artifact_contract",
            )
        )
    for output_path in required_outputs.values():
        if output_path not in allowed_outputs:
            diagnostics.append(
                _diagnostic(
                    code="CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_NOT_ALLOWLISTED",
                    severity="error",
                    field="candidate_workspace_allowed_output_paths",
                    producer=_CANDIDATE_WORKSPACE_PATH,
                    consumer="runtime-neutral candidate harness workspace allowlist",
                    owner="Candidate workspace output contract",
                    owning_contract=_CANDIDATE_ALLOWED_OUTPUTS_CONTRACT,
                    path_or_command=output_path,
                    hint="Every required candidate workspace output must be allowlisted.",
                    impact="blocked_artifact_contract",
                )
            )
    if CANDIDATE_NOTES_PATH not in allowed_outputs:
        diagnostics.append(
            _diagnostic(
                code="CANDIDATE_WORKSPACE_OPTIONAL_NOTES_NOT_ALLOWLISTED",
                severity="warning",
                field="candidate_workspace_allowed_output_paths",
                producer=_CANDIDATE_WORKSPACE_PATH,
                consumer="prompt expected-output guidance",
                owner="Candidate workspace output contract",
                owning_contract=_CANDIDATE_ALLOWED_OUTPUTS_CONTRACT,
                path_or_command=CANDIDATE_NOTES_PATH,
                hint=(
                    "Keep notes.md allowlisted so optional candidate-local notes remain bounded."
                ),
                impact="none",
            )
        )

    if expected_outputs.get("candidate_file") != required_outputs.get("candidate_module"):
        diagnostics.append(
            _diagnostic(
                code="TASK_PACKET_CANDIDATE_OUTPUT_DRIFT",
                severity="error",
                field="expected_outputs.candidate_file",
                producer="src/inventory_lab/discovery/task_packets.py",
                consumer="runtime-neutral candidate harness",
                owner="Prompt/task-packet output contract",
                owning_contract=_CANDIDATE_TASK_PACKET_OUTPUTS_CONTRACT,
                path_or_command="task_packet.expected_outputs.candidate_file",
                hint=(
                    "Make task-packet candidate_file match the candidate "
                    "workspace-root candidate module path."
                ),
                impact="blocked_artifact_contract",
            )
        )
    if expected_outputs.get("candidate_metadata_file") != required_outputs.get(
        "candidate_metadata"
    ):
        diagnostics.append(
            _diagnostic(
                code="TASK_PACKET_METADATA_OUTPUT_DRIFT",
                severity="error",
                field="expected_outputs.candidate_metadata_file",
                producer="src/inventory_lab/discovery/task_packets.py",
                consumer="runtime-neutral candidate harness",
                owner="Prompt/task-packet output contract",
                owning_contract=_CANDIDATE_TASK_PACKET_OUTPUTS_CONTRACT,
                path_or_command="task_packet.expected_outputs.candidate_metadata_file",
                hint=(
                    "Make task-packet candidate_metadata_file match the canonical "
                    "workspace metadata path."
                ),
                impact="blocked_artifact_contract",
            )
        )
    if expected_outputs.get("accepted_artifact_output_dir") != artifact_dir:
        diagnostics.append(
            _diagnostic(
                code="TASK_PACKET_ARTIFACT_DIR_DRIFT",
                severity="error",
                field="expected_outputs.accepted_artifact_output_dir",
                producer="src/inventory_lab/discovery/task_packets.py",
                consumer="runtime-neutral candidate harness accepted output copy",
                owner="Prompt/task-packet output contract",
                owning_contract=_CANDIDATE_ARTIFACT_OUTPUT_DIR_CONTRACT,
                path_or_command="task_packet.expected_outputs.accepted_artifact_output_dir",
                hint=(
                    "Keep accepted artifact output directories under candidates/<task_packet_id>."
                ),
                impact="blocked_artifact_contract",
            )
        )
    required_metadata_fields = expected_outputs.get("required_metadata_fields")
    if not isinstance(required_metadata_fields, list):
        required_metadata_fields = []
    required_metadata = set(TASK_PACKET_REQUIRED_METADATA_FIELDS)
    missing_metadata = sorted(required_metadata - {str(item) for item in required_metadata_fields})
    if missing_metadata:
        diagnostics.append(
            _diagnostic(
                code="TASK_PACKET_REQUIRED_METADATA_DRIFT",
                severity="error",
                field="expected_outputs.required_metadata_fields",
                producer="src/inventory_lab/discovery/task_packets.py",
                consumer="candidate workspace prompt and candidate metadata validator",
                owner="Prompt/task-packet metadata contract",
                owning_contract=_CANDIDATE_TASK_PACKET_OUTPUTS_CONTRACT,
                path_or_command="task_packet.expected_outputs.required_metadata_fields",
                hint="Restore required task-packet metadata fields: "
                + ", ".join(missing_metadata)
                + ".",
                impact="blocked_artifact_contract",
            )
        )


def _check_prompt_contract_tokens(
    config: DiscoveryConfig,
    *,
    config_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    try:
        api_contract = candidate_api_contract(config)
        governance = governance_constraints(config)
        evaluation = prompt_evaluation_plan(config)
    except ValueError as exc:
        diagnostics.append(
            _runtime_hot_path_diag(
                "PROMPT_RUNTIME_HOT_PATH_CONTRACT_UNRENDERABLE",
                "prompt.runtime_hot_path_contract",
                config_path,
                (
                    "Restore the runtime hot-path config fields so prompt and "
                    f"task-packet contracts can render; error type: {type(exc).__name__}."
                ),
            )
        )
        return
    refs = prompt_contract_refs(
        candidate_api=api_contract,
        governance=governance,
        evaluation=evaluation,
    )
    if set(refs) != {"candidate_api_contract", "governance_constraints", "evaluation_plan"}:
        diagnostics.append(
            _diagnostic(
                code="PROMPT_CONTRACT_REFS_DRIFT",
                severity="error",
                field="contract_refs",
                producer="src/inventory_lab/discovery/prompts.py",
                consumer="CodingTaskPacket and candidate harness",
                owner="Prompt contract references",
                owning_contract="src/inventory_lab/discovery/prompts.py prompt_contract_refs",
                path_or_command="prompt.contract_refs",
                hint=(
                    "Restore candidate_api_contract, governance_constraints, "
                    "and evaluation_plan contract refs."
                ),
            )
        )

    markdown = render_coding_prompt(
        {
            "scenario": config.target.scenario,
            "primary_metric": config.target.primary_metric,
            "candidate_family": config.candidate.family,
            "representations": list(config.candidate.representations),
            "action_shape": config.candidate.action_shape,
            "context_pack_ref": {
                "context_pack_artifact_id": "context/context_pack.json",
                "context_pack_id": "context_pack_contract_check",
                "context_pack_hash": "contract-check-hash",
                "selected_idea_ids": ["idea_contract_check"],
                "candidate_evidence_pack_hashes": [],
            },
            "baseline": {
                "baseline_pack_id": "baseline_pack_contract_check",
                "baseline_policy_ref": "configs/policies/ss_policy_ts1.yaml",
                "metrics": {},
                "known_limitations": [],
            },
            "selected_ideas": [
                {
                    "idea_id": "idea_contract_check",
                    "mechanism": "candidate-local neural policy representation",
                    "expected_kpi_impact": {"mean_total_cost": "decrease"},
                    "risk": "contract check fixture",
                    "mutation_surface": ["candidate_policy"],
                    "prior_evidence_artifact_ids": ["baseline_pack_contract_check"],
                }
            ],
            "candidate_api_contract": api_contract,
            "governance_constraints": governance,
            "evaluation_plan": evaluation,
            "contract_refs": refs,
            "allowed_imports": list(config.candidate.allowed_imports),
            "allowed_mutation_surface": list(config.candidate.mutation_scope),
        }
    )
    missing_tokens = missing_candidate_workspace_prompt_contract_tokens(
        markdown,
        require_ts1_neural_contract=(TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD in api_contract),
    )
    if missing_tokens:
        diagnostics.append(
            _diagnostic(
                code="PROMPT_REQUIRED_TOKEN_DRIFT",
                severity="error",
                field="CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS",
                producer="src/inventory_lab/discovery/prompts.py render_coding_prompt",
                consumer=("runtime-neutral candidate harness prelaunch prompt validator"),
                owner="Candidate workspace prompt token contract",
                owning_contract=_CANDIDATE_PROMPT_TOKENS_CONTRACT,
                path_or_command="render_coding_prompt",
                hint=(
                    "Restore required prompt tokens or update the shared token "
                    "owner before the candidate harness launches."
                ),
            )
        )
    if not CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS:
        diagnostics.append(
            _diagnostic(
                code="PROMPT_REQUIRED_TOKENS_EMPTY",
                severity="error",
                field="CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS",
                producer=_CANDIDATE_WORKSPACE_PATH,
                consumer="candidate workspace prompt validator",
                owner="Candidate workspace prompt token contract",
                owning_contract=_CANDIDATE_PROMPT_TOKENS_CONTRACT,
                path_or_command=_CANDIDATE_WORKSPACE_PATH,
                hint="Keep the required prompt-token tuple populated.",
            )
        )


def _check_ts2_gate_contract(
    config: DiscoveryConfig,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    gate = next((item for item in config.gates if item.name == TS2_PASS_THROUGH_GATE_NAME), None)
    if gate is None:
        diagnostics.append(
            _diagnostic(
                code="TS2_GATE_MISSING",
                severity="error",
                field=f"gates.{TS2_PASS_THROUGH_GATE_NAME}",
                producer="configs/discovery/baseline.yaml",
                consumer="discover-ts2-pass-through, discover-final-report",
                owner="TS2 pass-through gate",
                owning_contract=_TS2_PASS_THROUGH_CONTRACT,
                path_or_command=TS2_PASS_THROUGH_GATE_NAME,
                hint=(f"Restore the {TS2_PASS_THROUGH_GATE_NAME} gate before TS2 pass-through."),
                impact="blocked_artifact_contract",
            )
        )
        return

    actual_kind = gate_kind(gate)
    target = gate_target(config, gate)
    action_shape = gate_action_shape(config, gate)
    if actual_kind != TS2_PASS_THROUGH_GATE_KIND:
        diagnostics.append(
            _ts2_gate_diag(
                "kind",
                f"Set {TS2_PASS_THROUGH_GATE_NAME} kind to {TS2_PASS_THROUGH_GATE_KIND}.",
            )
        )
    if target.get("scenario") != TS2_PASS_THROUGH_SCENARIO:
        diagnostics.append(
            _ts2_gate_diag(
                "target.scenario",
                (
                    f"Set {TS2_PASS_THROUGH_GATE_NAME} target.scenario to "
                    f"{TS2_PASS_THROUGH_SCENARIO}."
                ),
            )
        )
    if str(target.get("experiment")) != TS2_PASS_THROUGH_EXPERIMENT:
        diagnostics.append(
            _ts2_gate_diag(
                "target.experiment",
                (
                    f"Set {TS2_PASS_THROUGH_GATE_NAME} target.experiment to "
                    f"{TS2_PASS_THROUGH_EXPERIMENT}."
                ),
            )
        )
    if action_shape != TS2_PASS_THROUGH_ACTION_SHAPE:
        diagnostics.append(
            _ts2_gate_diag(
                "gate_action_shape",
                f"Keep TS2 pass-through action shape at {TS2_PASS_THROUGH_ACTION_SHAPE}.",
            )
        )
    expected_manifest_path = f"{TS2_PASS_THROUGH_OUTPUT_DIR}/{TS2_PASS_THROUGH_MANIFEST_PATH}"
    if ts2_pass_through_manifest_relative_path() != expected_manifest_path:
        diagnostics.append(
            _diagnostic(
                code="TS2_PASS_THROUGH_ARTIFACT_NAME_DRIFT",
                severity="error",
                field="ts2_pass_through_manifest_relative_path",
                producer=_DISCOVERY_CONSTANTS_PATH,
                consumer="discover-ts2-pass-through, discover-final-report",
                owner="TS2 pass-through artifacts",
                owning_contract=_TS2_PASS_THROUGH_CONTRACT,
                path_or_command=expected_manifest_path,
                hint="Keep TS2 manifest path helpers aligned with the shared artifact names.",
                impact="blocked_artifact_contract",
            )
        )
    if "/" in TS2_PASS_THROUGH_RESOLUTION_PATH or "/" in TS2_PASS_THROUGH_RESULT_PATH:
        diagnostics.append(
            _diagnostic(
                code="TS2_PASS_THROUGH_ARTIFACT_NAME_DRIFT",
                severity="error",
                field="TS2_PASS_THROUGH_*_PATH",
                producer=_DISCOVERY_CONSTANTS_PATH,
                consumer="discover-ts2-pass-through, discover-final-report",
                owner="TS2 pass-through artifacts",
                owning_contract=_TS2_PASS_THROUGH_CONTRACT,
                path_or_command=_DISCOVERY_CONSTANTS_PATH,
                hint="Keep TS2 pass-through artifact filenames workspace-local.",
                impact="blocked_artifact_contract",
            )
        )


def _check_static_source_contracts(
    *,
    cli_path: Path,
    workflow_path: Path,
    runner_path: Path,
    analysis_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    _check_cli_command_contract(cli_path, diagnostics=diagnostics)
    _check_workflow_public_contract(workflow_path, diagnostics=diagnostics)
    _check_nn_study_progress_public_contract(runner_path, diagnostics=diagnostics)
    _check_ts2_pass_through_public_contract(runner_path, diagnostics=diagnostics)
    _check_final_report_public_contract(analysis_path, diagnostics=diagnostics)


def _check_cli_command_contract(
    cli_path: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    module = _load_public_contract_module(
        cli_path,
        module_name="inventory_lab._contract_cli_probe",
        default_module_name="inventory_lab.cli",
        diagnostics=diagnostics,
        code="CLI_API_PROBE_FAILED",
        field="inventory_lab.cli.app",
        producer="src/inventory_lab/cli.py",
        consumer="workflow preflight and repair automation",
        owner="CLI command surface",
        owning_contract="src/inventory_lab/cli.py Typer app",
        hint="Keep the inventory-lab Typer app importable for command preflight.",
    )
    if module is None:
        return
    typer_app = getattr(module, "app", None)
    command_names = _typer_command_names(typer_app)
    if not command_names:
        diagnostics.append(
            _diagnostic(
                code="CLI_DISCOVERY_APP_MISSING",
                severity="error",
                field="app.registered_commands",
                producer="src/inventory_lab/cli.py Typer app",
                consumer="workflow preflight and repair automation",
                owner="CLI command surface",
                owning_contract="src/inventory_lab/cli.py Typer app",
                path_or_command="inventory-lab",
                hint="Expose the Typer app with registered discovery commands.",
            )
        )
        return
    for command_name in _REQUIRED_CLI_COMMANDS:
        if command_name not in command_names:
            diagnostics.append(
                _diagnostic(
                    code="CLI_DISCOVERY_COMMAND_MISSING",
                    severity="error",
                    field=command_name,
                    producer="src/inventory_lab/cli.py Typer app",
                    consumer="workflow preflight and repair automation",
                    owner="CLI command surface",
                    owning_contract="src/inventory_lab/cli.py Typer app",
                    path_or_command=f"inventory-lab {command_name}",
                    hint=f"Register inventory-lab {command_name} on the Typer app.",
                )
            )
    _check_cli_workflow_preflight_defaults(module, diagnostics=diagnostics)


def _check_cli_workflow_preflight_defaults(
    module: Any,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    from inventory_lab.discovery.workflow import DEFAULT_CONTRACT_CHECK_OUTPUT

    for function_name in ("discover_workflow_once", "discover_until_winner"):
        callback = getattr(module, function_name, None)
        if not callable(callback):
            continue
        try:
            parameter = inspect.signature(callback).parameters["contract_check_output"]
        except (KeyError, TypeError, ValueError):
            diagnostics.append(
                _diagnostic(
                    code="CLI_WORKFLOW_PREFLIGHT_DEFAULT_DRIFT",
                    severity="error",
                    field=f"{function_name}.contract_check_output",
                    producer="src/inventory_lab/cli.py",
                    consumer="discover-workflow-once and discover-until-winner",
                    owner="Workflow contract preflight output",
                    owning_contract=_WORKFLOW_CONTRACT,
                    path_or_command=function_name,
                    hint="Keep workflow CLI preflight defaults wired to shared workflow constants.",
                )
            )
            continue
        default = parameter.default
        if default is inspect.Signature.empty or Path(default) != DEFAULT_CONTRACT_CHECK_OUTPUT:
            diagnostics.append(
                _diagnostic(
                    code="CLI_WORKFLOW_PREFLIGHT_DEFAULT_DRIFT",
                    severity="error",
                    field=f"{function_name}.contract_check_output",
                    producer="src/inventory_lab/cli.py",
                    consumer="discover-workflow-once and discover-until-winner",
                    owner="Workflow contract preflight output",
                    owning_contract=_WORKFLOW_CONTRACT,
                    path_or_command=function_name,
                    hint=(
                        "Use DEFAULT_CONTRACT_CHECK_OUTPUT for the workflow contract "
                        "preflight JSON path."
                    ),
                )
            )


def _check_workflow_public_contract(
    workflow_path: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    module = _load_public_contract_module(
        workflow_path,
        module_name="inventory_lab.discovery._contract_workflow_probe",
        default_module_name="inventory_lab.discovery.workflow",
        diagnostics=diagnostics,
        code="WORKFLOW_API_PROBE_FAILED",
        field="workflow_success_contract",
        producer="src/inventory_lab/discovery/workflow.py",
        consumer="discover-workflow-once and repair automation",
        owner="Workflow success contract",
        owning_contract=_WORKFLOW_CONTRACT,
        hint="Keep the workflow public contract probe importable.",
    )
    if module is None:
        return
    probe = getattr(module, "workflow_success_contract", None)
    if not callable(probe):
        diagnostics.append(
            _diagnostic(
                code="WORKFLOW_API_PROBE_MISSING",
                severity="error",
                field="workflow_success_contract",
                producer="src/inventory_lab/discovery/workflow.py",
                consumer="discover-workflow-once and repair automation",
                owner="Workflow success contract",
                owning_contract=_WORKFLOW_CONTRACT,
                path_or_command="workflow_success_contract",
                hint="Expose workflow_success_contract() for preflight.",
            )
        )
        return
    try:
        contract = dict(probe())
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                code="WORKFLOW_API_PROBE_FAILED",
                severity="error",
                field="workflow_success_contract",
                producer="src/inventory_lab/discovery/workflow.py",
                consumer="discover-workflow-once and repair automation",
                owner="Workflow success contract",
                owning_contract=_WORKFLOW_CONTRACT,
                path_or_command="workflow_success_contract",
                hint=f"Repair the workflow contract probe; error type: {type(exc).__name__}.",
            )
        )
        return
    expected = {
        "contract_preflight_output": (
            "artifacts/discovery/contract_checks/ts1_contract_preflight.json"
        ),
        "parent_safe_preflight_dirname": "repair_workflows/contract_checks",
        "artifact_backed_field": "artifact_backed",
        "target_satisfied_field": "target_nn_candidates_satisfied",
        "blocked_final_report_classifications": (
            "blocked_artifact_contract",
            "blocked_environment",
        ),
    }
    _check_public_contract_mapping(
        contract,
        expected,
        code="WORKFLOW_SUCCESS_CONTRACT_DRIFT",
        producer="src/inventory_lab/discovery/workflow.py workflow_success_contract",
        consumer="discover-workflow-once and repair automation",
        owner="Workflow success contract",
        owning_contract=_WORKFLOW_CONTRACT,
        path_or_command="workflow_success_contract",
        hint="Keep workflow success and preflight path semantics aligned to shared constants.",
        diagnostics=diagnostics,
    )
    _check_workflow_success_behavior(module, diagnostics=diagnostics)


def _check_workflow_success_behavior(
    module: Any,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    blocker = getattr(module, "workflow_result_success_blocker", None)
    exit_code = getattr(module, "workflow_result_exit_code", None)
    if not callable(blocker) or not callable(exit_code):
        diagnostics.append(
            _diagnostic(
                code="WORKFLOW_API_PROBE_MISSING",
                severity="error",
                field="workflow_result_success_blocker",
                producer="src/inventory_lab/discovery/workflow.py",
                consumer="discover-workflow-once CLI exit semantics",
                owner="Workflow success contract",
                owning_contract=_WORKFLOW_CONTRACT,
                path_or_command="workflow_result_success_blocker",
                hint="Expose workflow_result_success_blocker() and workflow_result_exit_code().",
            )
        )
        return

    class _Summary:
        artifact_backed = True
        target_nn_candidates_satisfied = True
        completed_nn_candidates = 5
        target_nn_candidates = 5
        error = None

    class _Result:
        classification = "completed_no_winner"
        target_count_summary = _Summary()

    class _BlockedResult(_Result):
        classification = "blocked_artifact_contract"

    class _UnsatisfiedSummary(_Summary):
        target_nn_candidates_satisfied = False
        completed_nn_candidates = 4

    class _UnsatisfiedResult(_Result):
        target_count_summary = _UnsatisfiedSummary()

    checks = (
        (blocker(_Result()) is None and exit_code(_Result()) == 0),
        (blocker(_BlockedResult()) is not None and exit_code(_BlockedResult()) == 1),
        (
            blocker(_UnsatisfiedResult()) is not None
            and exit_code(_UnsatisfiedResult()) == 1
        ),
    )
    if not all(checks):
        diagnostics.append(
            _diagnostic(
                code="WORKFLOW_SUCCESS_CONTRACT_DRIFT",
                severity="error",
                field="workflow_result_success_blocker",
                producer="src/inventory_lab/discovery/workflow.py",
                consumer="discover-workflow-once CLI exit semantics",
                owner="Workflow success contract",
                owning_contract=_WORKFLOW_CONTRACT,
                path_or_command="workflow_result_success_blocker",
                hint=(
                    "Require artifact-backed NN target satisfaction and block final "
                    "reports classified as blocked_environment or blocked_artifact_contract."
                ),
            )
        )


def _check_nn_study_progress_public_contract(
    runner_path: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    module = _load_public_contract_module(
        runner_path,
        module_name="inventory_lab.discovery._contract_runner_probe",
        default_module_name="inventory_lab.discovery.runner",
        diagnostics=diagnostics,
        code="NN_STUDY_PROGRESS_API_PROBE_FAILED",
        field="nn_study_progress_artifact_contract",
        producer="src/inventory_lab/discovery/runner.py",
        consumer="discover-run and discover-final-report",
        owner="configured-NN progress artifact contract",
        owning_contract=_NN_STUDY_PROGRESS_CONTRACT,
        hint="Keep the NNStudyProgress public contract probe importable.",
    )
    if module is None:
        return
    if not callable(getattr(module, "build_nn_study_progress", None)):
        diagnostics.append(
            _diagnostic(
                code="NN_STUDY_PROGRESS_API_PROBE_MISSING",
                severity="error",
                field="build_nn_study_progress",
                producer="src/inventory_lab/discovery/runner.py",
                consumer="discover-run and discover-final-report",
                owner="configured-NN progress artifact contract",
                owning_contract=_NN_STUDY_PROGRESS_CONTRACT,
                path_or_command="build_nn_study_progress",
                hint="Expose build_nn_study_progress() for runner progress summaries.",
            )
        )
    model = getattr(module, "NNStudyProgress", None)
    model_fields = getattr(model, "model_fields", {}) if model is not None else {}
    required_model_fields = {
        "target_nn_candidates",
        "completed_count",
        "attempted_count",
        "failed_attempt_count",
        "remaining_count",
        "target_satisfied",
        "completed_node_ids",
        "attempted_failed_node_ids",
        "non_counting_node_ids",
        "candidates",
    }
    if not required_model_fields.issubset(set(model_fields)):
        diagnostics.append(
            _diagnostic(
                code="NN_STUDY_PROGRESS_API_PROBE_MISSING",
                severity="error",
                field="NNStudyProgress.model_fields",
                producer="src/inventory_lab/discovery/runner.py",
                consumer="discover-run and discover-final-report",
                owner="configured-NN progress artifact contract",
                owning_contract=_NN_STUDY_PROGRESS_CONTRACT,
                path_or_command="NNStudyProgress",
                hint="Keep NNStudyProgress target, completion, and candidate fields present.",
            )
        )
    probe = getattr(module, "nn_study_progress_artifact_contract", None)
    if not callable(probe):
        diagnostics.append(
            _diagnostic(
                code="NN_STUDY_PROGRESS_API_PROBE_MISSING",
                severity="error",
                field="nn_study_progress_artifact_contract",
                producer="src/inventory_lab/discovery/runner.py",
                consumer="discover-run and discover-final-report",
                owner="configured-NN progress artifact contract",
                owning_contract=_NN_STUDY_PROGRESS_CONTRACT,
                path_or_command="nn_study_progress_artifact_contract",
                hint="Expose nn_study_progress_artifact_contract() for preflight.",
            )
        )
        return
    try:
        contract = dict(probe())
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                code="NN_STUDY_PROGRESS_API_PROBE_FAILED",
                severity="error",
                field="nn_study_progress_artifact_contract",
                producer="src/inventory_lab/discovery/runner.py",
                consumer="discover-run and discover-final-report",
                owner="configured-NN progress artifact contract",
                owning_contract=_NN_STUDY_PROGRESS_CONTRACT,
                path_or_command="nn_study_progress_artifact_contract",
                hint=(
                    "Repair the NNStudyProgress contract probe; "
                    f"error type: {type(exc).__name__}."
                ),
            )
        )
        return
    expected = {
        "model": "NNStudyProgress",
        "target_field": "target_nn_candidates",
        "completed_field": "completed_count",
        "target_satisfied_field": "target_satisfied",
        "target_satisfied_rule": "completed_count >= target_nn_candidates",
        "candidate_completed_status": "completed",
    }
    _check_public_contract_mapping(
        contract,
        expected,
        code="NN_STUDY_PROGRESS_CONTRACT_DRIFT",
        producer="src/inventory_lab/discovery/runner.py nn_study_progress_artifact_contract",
        consumer="discover-run and discover-final-report",
        owner="configured-NN progress artifact contract",
        owning_contract=_NN_STUDY_PROGRESS_CONTRACT,
        path_or_command="nn_study_progress_artifact_contract",
        hint="Keep NNStudyProgress target and completion semantics artifact-backed.",
        diagnostics=diagnostics,
    )


def _check_ts2_pass_through_public_contract(
    runner_path: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    module = _load_public_contract_module(
        runner_path,
        module_name="inventory_lab.discovery._contract_runner_probe",
        default_module_name="inventory_lab.discovery.runner",
        diagnostics=diagnostics,
        code="TS2_PASS_THROUGH_API_PROBE_FAILED",
        field="ts2_pass_through_artifact_contract",
        producer="src/inventory_lab/discovery/runner.py",
        consumer="discover-ts2-pass-through and discover-final-report",
        owner="TS2 pass-through artifacts",
        owning_contract=_TS2_PASS_THROUGH_CONTRACT,
        hint="Keep the TS2 pass-through public contract probe importable.",
    )
    if module is None:
        return
    probe = getattr(module, "ts2_pass_through_artifact_contract", None)
    if not callable(probe):
        diagnostics.append(
            _diagnostic(
                code="TS2_PASS_THROUGH_API_PROBE_MISSING",
                severity="error",
                field="ts2_pass_through_artifact_contract",
                producer="src/inventory_lab/discovery/runner.py",
                consumer="discover-ts2-pass-through and discover-final-report",
                owner="TS2 pass-through artifacts",
                owning_contract=_TS2_PASS_THROUGH_CONTRACT,
                path_or_command="src/inventory_lab/discovery/runner.py",
                hint="Expose ts2_pass_through_artifact_contract() for preflight.",
            )
        )
        return
    try:
        contract = dict(probe())
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                code="TS2_PASS_THROUGH_API_PROBE_FAILED",
                severity="error",
                field="ts2_pass_through_artifact_contract",
                producer="src/inventory_lab/discovery/runner.py",
                consumer="discover-ts2-pass-through and discover-final-report",
                owner="TS2 pass-through artifacts",
                owning_contract=_TS2_PASS_THROUGH_CONTRACT,
                path_or_command="ts2_pass_through_artifact_contract",
                hint=f"Repair the TS2 artifact contract probe; error type: {type(exc).__name__}.",
            )
        )
        return
    expected = {
        "gate_name": TS2_PASS_THROUGH_GATE_NAME,
        "gate_kind": TS2_PASS_THROUGH_GATE_KIND,
        "scenario": TS2_PASS_THROUGH_SCENARIO,
        "action_shape": TS2_PASS_THROUGH_ACTION_SHAPE,
        "output_dir": TS2_PASS_THROUGH_OUTPUT_DIR,
        "manifest_path": TS2_PASS_THROUGH_MANIFEST_PATH,
        "manifest_relative_path": ts2_pass_through_manifest_relative_path(),
        "resolution_path": TS2_PASS_THROUGH_RESOLUTION_PATH,
        "result_path": TS2_PASS_THROUGH_RESULT_PATH,
        "candidate_result_relative_path_template": (
            ts2_pass_through_candidate_result_relative_path("{node_id}")
        ),
    }
    _check_public_contract_mapping(
        contract,
        expected,
        code="TS2_PASS_THROUGH_ARTIFACT_NAME_DRIFT",
        producer="src/inventory_lab/discovery/runner.py ts2_pass_through_artifact_contract",
        consumer="discover-ts2-pass-through and discover-final-report",
        owner="TS2 pass-through artifacts",
        owning_contract=_TS2_PASS_THROUGH_CONTRACT,
        path_or_command="ts2_pass_through_artifact_contract",
        hint="Keep TS2 pass-through gate and artifact paths aligned to shared constants.",
        diagnostics=diagnostics,
    )
    if "/" in TS2_PASS_THROUGH_RESOLUTION_PATH or "/" in TS2_PASS_THROUGH_RESULT_PATH:
        diagnostics.append(
            _diagnostic(
                code="TS2_PASS_THROUGH_ARTIFACT_NAME_DRIFT",
                severity="error",
                field="TS2_PASS_THROUGH_*_PATH",
                producer=_DISCOVERY_CONSTANTS_PATH,
                consumer="discover-ts2-pass-through, discover-final-report",
                owner="TS2 pass-through artifacts",
                owning_contract=_TS2_PASS_THROUGH_CONTRACT,
                path_or_command=_DISCOVERY_CONSTANTS_PATH,
                hint="Keep TS2 pass-through artifact filenames workspace-local.",
            )
        )


def _check_final_report_public_contract(
    analysis_path: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    module = _load_public_contract_module(
        analysis_path,
        module_name="inventory_lab.discovery._contract_analysis_probe",
        default_module_name="inventory_lab.discovery.analysis",
        diagnostics=diagnostics,
        code="FINAL_REPORT_API_PROBE_FAILED",
        field="final_findings_report_artifact_contract",
        producer="src/inventory_lab/discovery/analysis.py",
        consumer="inventory-lab discover-final-report",
        owner="Final findings report",
        owning_contract=_FINAL_REPORT_CONTRACT,
        hint="Keep the final findings report public contract probe importable.",
    )
    if module is None:
        return
    if not callable(getattr(module, "generate_final_findings_report", None)):
        diagnostics.append(
            _diagnostic(
                code="FINAL_REPORT_API_PROBE_MISSING",
                severity="error",
                field="generate_final_findings_report",
                producer="src/inventory_lab/discovery/analysis.py",
                consumer="inventory-lab discover-final-report",
                owner="Final findings report",
                owning_contract=(
                    "src/inventory_lab/discovery/analysis.py generate_final_findings_report"
                ),
                path_or_command="generate_final_findings_report",
                hint="Expose generate_final_findings_report for final-report CLI execution.",
            )
        )
    probe = getattr(module, "final_findings_report_artifact_contract", None)
    if not callable(probe):
        diagnostics.append(
            _diagnostic(
                code="FINAL_REPORT_API_PROBE_MISSING",
                severity="error",
                field="final_findings_report_artifact_contract",
                producer="src/inventory_lab/discovery/analysis.py",
                consumer="inventory-lab discover-final-report",
                owner="Final findings report",
                owning_contract=_FINAL_REPORT_CONTRACT,
                path_or_command="final_findings_report_artifact_contract",
                hint="Expose final_findings_report_artifact_contract() for preflight.",
            )
        )
        return
    try:
        contract = dict(probe())
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                code="FINAL_REPORT_API_PROBE_FAILED",
                severity="error",
                field="final_findings_report_artifact_contract",
                producer="src/inventory_lab/discovery/analysis.py",
                consumer="inventory-lab discover-final-report",
                owner="Final findings report",
                owning_contract=_FINAL_REPORT_CONTRACT,
                path_or_command="final_findings_report_artifact_contract",
                hint=f"Repair the final-report artifact probe; error type: {type(exc).__name__}.",
            )
        )
        return
    expected = {
        "report_dir": FINAL_REPORT_DIR,
        "json_filename": FINAL_FINDINGS_REPORT_JSON,
        "markdown_filename": FINAL_FINDINGS_REPORT_MD,
        "json_relative_path": final_findings_report_json_relative_path(),
        "markdown_relative_path": final_findings_report_markdown_relative_path(),
        "ts2_manifest_relative_path": ts2_pass_through_manifest_relative_path(),
        "missing_ts2_manifest_blocker": FINAL_REPORT_MISSING_TS2_MANIFEST_CODE,
        "artifact_blocked_classification": "blocked_artifact_contract",
    }
    _check_public_contract_mapping(
        contract,
        expected,
        code="FINAL_REPORT_ARTIFACT_CONTRACT_DRIFT",
        producer="src/inventory_lab/discovery/analysis.py final_findings_report_artifact_contract",
        consumer="inventory-lab discover-final-report",
        owner="Final findings report",
        owning_contract=_FINAL_REPORT_CONTRACT,
        path_or_command="final_findings_report_artifact_contract",
        hint="Keep final-report artifact paths and blocker codes aligned to shared constants.",
        diagnostics=diagnostics,
    )


def _load_public_contract_module(
    path: Path,
    *,
    module_name: str,
    default_module_name: str,
    diagnostics: list[ContractCheckDiagnostic],
    code: str,
    field: str,
    producer: str,
    consumer: str,
    owner: str,
    owning_contract: str,
    hint: str,
) -> Any | None:
    try:
        default_module = importlib.import_module(default_module_name)
    except Exception:
        default_module = None
    default_path = Path(getattr(default_module, "__file__", "")) if default_module else None
    try:
        if default_path is not None and path.resolve() == default_path.resolve():
            return default_module
    except OSError:
        pass
    if not path.exists() or not path.is_file():
        diagnostics.append(
            _diagnostic(
                code=code,
                severity="error",
                field=field,
                producer=producer,
                consumer=consumer,
                owner=owner,
                owning_contract=owning_contract,
                path_or_command=_safe_path(path),
                hint=f"{hint} Source path is not a readable file.",
            )
        )
        return None
    try:
        unique_name = f"{module_name}_{abs(hash(path.resolve().as_posix()))}"
    except OSError:
        unique_name = f"{module_name}_{abs(hash(path.as_posix()))}"
    spec = importlib.util.spec_from_file_location(unique_name, path)
    if spec is None or spec.loader is None:
        diagnostics.append(
            _diagnostic(
                code=code,
                severity="error",
                field=field,
                producer=producer,
                consumer=consumer,
                owner=owner,
                owning_contract=owning_contract,
                path_or_command=_safe_path(path),
                hint=f"{hint} Python importlib could not create a module spec.",
            )
        )
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                code=code,
                severity="error",
                field=field,
                producer=producer,
                consumer=consumer,
                owner=owner,
                owning_contract=owning_contract,
                path_or_command=_safe_path(path),
                hint=f"{hint} Import error type: {type(exc).__name__}.",
            )
        )
        return None
    finally:
        sys.modules.pop(unique_name, None)
    return module


def _typer_command_names(typer_app: Any) -> set[str]:
    command_names: set[str] = set()
    for command_info in getattr(typer_app, "registered_commands", ()) or ():
        name = getattr(command_info, "name", None)
        callback = getattr(command_info, "callback", None)
        if name is None and callback is not None:
            name = str(getattr(callback, "__name__", "")).replace("_", "-")
        if isinstance(name, str) and name.strip():
            command_names.add(name.strip())
    return command_names


def _check_public_contract_mapping(
    contract: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    code: str,
    producer: str,
    consumer: str,
    owner: str,
    owning_contract: str,
    path_or_command: str,
    hint: str,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    for field, expected_value in expected.items():
        actual_value = contract.get(field)
        if actual_value != expected_value:
            diagnostics.append(
                _diagnostic(
                    code=code,
                    severity="error",
                    field=field,
                    producer=producer,
                    consumer=consumer,
                    owner=owner,
                    owning_contract=owning_contract,
                    path_or_command=path_or_command,
                    hint=(
                        f"{hint} Field {field} expected {expected_value!r}, got {actual_value!r}."
                    ),
                )
            )


def _check_deep_agents_foundation(
    repo_root: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    missing_runtime = _missing_deep_agents_runtime_packages()
    if missing_runtime:
        diagnostics.append(
            _deep_agents_diag(
                "DEEP_AGENTS_RUNTIME_MISSING",
                "python_packages",
                "deepagents",
                (
                    "Install the Deep Agents runtime packages before running live "
                    f"agent workflows; missing: {', '.join(missing_runtime)}."
                ),
                impact="blocked_environment",
            )
        )
    config_paths = [repo_root / path for path in _DEEP_AGENTS_EXPECTED_CONFIG_PATHS]
    for path in config_paths:
        if not path.exists():
            diagnostics.append(
                _deep_agents_diag(
                    "DEEP_AGENTS_CONFIG_MISSING",
                    path.relative_to(repo_root).as_posix(),
                    path.relative_to(repo_root).as_posix(),
                    "Add the required Deep Agents foundation config file.",
                )
            )
            return
    permissions_path = repo_root / _DEEP_AGENTS_PERMISSIONS_CONFIG
    backends_path = repo_root / _DEEP_AGENTS_BACKENDS_CONFIG
    permissions = None
    backends = None
    try:
        permissions = load_deep_agents_permissions_config(permissions_path)
    except Exception as exc:
        diagnostics.append(
            _deep_agents_diag(
                "DEEP_AGENTS_PERMISSIONS_INVALID",
                "permissions",
                _DEEP_AGENTS_PERMISSIONS_CONFIG.as_posix(),
                f"Repair permissions.yaml; validation error type: {type(exc).__name__}.",
            )
        )
    try:
        backends = load_deep_agents_backends_config(backends_path)
    except Exception as exc:
        diagnostics.append(
            _deep_agents_diag(
                "DEEP_AGENTS_BACKENDS_INVALID",
                "backends",
                _DEEP_AGENTS_BACKENDS_CONFIG.as_posix(),
                f"Repair backends.yaml; validation error type: {type(exc).__name__}.",
            )
        )
    if permissions is not None:
        for profile_name in permissions.profiles:
            try:
                compile_permission_profile(permissions, profile_name)
            except Exception as exc:
                diagnostics.append(
                    _deep_agents_diag(
                        "DEEP_AGENTS_PERMISSION_PROFILE_UNSAFE",
                        f"permissions.profiles.{profile_name}",
                        _DEEP_AGENTS_PERMISSIONS_CONFIG.as_posix(),
                        (
                            "Every Deep Agents permission profile must be explicit and "
                            f"end in deny-all behavior; error type: {type(exc).__name__}."
                        ),
                    )
                )
    if backends is not None:
        for route in backends.routes:
            if any(
                marker in route.virtual_prefix.lower()
                for marker in ("hidden", ".env", ".cursor", "src", "tests", "docs")
            ):
                diagnostics.append(
                    _deep_agents_diag(
                        "DEEP_AGENTS_BACKEND_ROUTE_UNSAFE",
                        f"backends.routes.{route.route_id}",
                        _DEEP_AGENTS_BACKENDS_CONFIG.as_posix(),
                        "Backend routes must expose only bounded virtual paths.",
                    )
                )
    workflow_config_paths = [
        path for path in config_paths if path.name not in {"permissions.yaml", "backends.yaml"}
    ]
    for path in workflow_config_paths:
        try:
            workflow = load_deep_agents_workflow_config(path)
        except Exception as exc:
            diagnostics.append(
                _deep_agents_diag(
                    "DEEP_AGENTS_WORKFLOW_CONFIG_INVALID",
                    path.relative_to(repo_root).as_posix(),
                    path.relative_to(repo_root).as_posix(),
                    (
                        "Repair Deep Agents workflow config; validation error type: "
                        f"{type(exc).__name__}."
                    ),
                )
            )
            continue
        if workflow.purpose != "base_models":
            if workflow.supervisor is None:
                diagnostics.append(
                    _deep_agents_diag(
                        "DEEP_AGENTS_SUPERVISOR_MISSING",
                        "supervisor",
                        path.relative_to(repo_root).as_posix(),
                        "Declare an explicit supervisor permission and backend spec.",
                    )
                )
            elif (
                permissions is not None
                and workflow.supervisor.permission_profile not in permissions.profiles
            ):
                diagnostics.append(
                    _deep_agents_diag(
                        "DEEP_AGENTS_PERMISSION_PROFILE_MISSING",
                        f"supervisor.permission_profile={workflow.supervisor.permission_profile}",
                        path.relative_to(repo_root).as_posix(),
                        "Supervisor permission profile must be declared in permissions.yaml.",
                    )
                )
            if permissions is not None:
                for subagent in workflow.subagents:
                    if subagent.permission_profile not in permissions.profiles:
                        diagnostics.append(
                            _deep_agents_diag(
                                "DEEP_AGENTS_SUBAGENT_PERMISSION_MISSING",
                                f"subagents.{subagent.name}.permission_profile",
                                path.relative_to(repo_root).as_posix(),
                                "Every subagent permission profile must be explicit.",
                            )
                        )
            for name, tool_config in workflow.tools.items():
                try:
                    validate_deep_agents_tool_declaration(name, tool_config)
                except Exception as exc:
                    diagnostics.append(
                        _deep_agents_diag(
                            "DEEP_AGENTS_TOOL_UNDECLARED",
                            f"tools.{name}",
                            path.relative_to(repo_root).as_posix(),
                            (
                                "Workflow tools must match the repo-owned typed tool "
                                f"registry; error type: {type(exc).__name__}."
                            ),
                        )
                    )
            for step in workflow.workflow.steps:
                if step.tool not in REGISTERED_DEEP_AGENTS_TOOLS:
                    diagnostics.append(
                        _deep_agents_diag(
                            "DEEP_AGENTS_STEP_TOOL_UNDECLARED",
                            f"workflow.steps.{step.name}.tool",
                            path.relative_to(repo_root).as_posix(),
                            "Workflow steps may reference only declared repo-owned tools.",
                        )
                    )
    _check_langgraph_topology(repo_root, diagnostics=diagnostics)


def _missing_deep_agents_runtime_packages() -> list[str]:
    packages = ("deepagents", "langchain_core")
    return [package for package in packages if importlib.util.find_spec(package) is None]


def _check_langgraph_topology(
    repo_root: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    path = repo_root / "langgraph.json"
    if not path.exists():
        diagnostics.append(
            _deep_agents_diag(
                "DEEP_AGENTS_LANGGRAPH_TOPOLOGY_MISSING",
                "langgraph.json",
                "langgraph.json",
                "Add local synchronous create_deep_agent graph topology registration.",
            )
        )
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        diagnostics.append(
            _deep_agents_diag(
                "DEEP_AGENTS_LANGGRAPH_TOPOLOGY_INVALID",
                "langgraph.json",
                "langgraph.json",
                f"Repair langgraph.json; parse error type: {type(exc).__name__}.",
            )
        )
        return
    if payload.get("execution_mode") != "local_synchronous_create_deep_agent":
        diagnostics.append(
            _deep_agents_diag(
                "DEEP_AGENTS_LANGGRAPH_TOPOLOGY_INVALID",
                "execution_mode",
                "langgraph.json",
                "langgraph.json must record local synchronous create_deep_agent execution.",
            )
        )
    if payload.get("not_a_deployment_server_manifest") is not True:
        diagnostics.append(
            _deep_agents_diag(
                "DEEP_AGENTS_LANGGRAPH_TOPOLOGY_INVALID",
                "not_a_deployment_server_manifest",
                "langgraph.json",
                "langgraph.json must not be treated as a deployment-server manifest.",
            )
        )
    graphs = payload.get("graphs")
    if not isinstance(graphs, dict) or not graphs:
        diagnostics.append(
            _deep_agents_diag(
                "DEEP_AGENTS_LANGGRAPH_TOPOLOGY_INVALID",
                "graphs",
                "langgraph.json",
                "langgraph.json must list local graph topology registrations.",
            )
        )


def _check_deep_agents_traces(
    run_dir: Path | None,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    if run_dir is None or not run_dir.exists() or not run_dir.is_dir():
        return
    trace_dir = run_dir / "deep_agents" / "traces"
    if not trace_dir.exists():
        return
    for trace_path in sorted(trace_dir.glob("*.json*")):
        try:
            lines = trace_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            diagnostics.append(
                _deep_agents_trace_diag(
                    "DEEP_AGENTS_TRACE_UNREADABLE",
                    trace_path,
                    f"Make trace artifact readable; error type: {type(exc).__name__}.",
                )
            )
            continue
        if not lines:
            diagnostics.append(
                _deep_agents_trace_diag(
                    "DEEP_AGENTS_TRACE_MALFORMED",
                    trace_path,
                    "Deep Agents trace files must contain at least one AgentTraceRecord.",
                )
            )
            continue
        for index, line in enumerate(lines, start=1):
            try:
                payload = json.loads(line)
                AgentTraceRecord.model_validate(payload)
            except Exception as exc:
                diagnostics.append(
                    _deep_agents_trace_diag(
                        "DEEP_AGENTS_TRACE_MALFORMED",
                        trace_path,
                        (
                            "Repair malformed AgentTraceRecord line "
                            f"{index}; validation error type: {type(exc).__name__}."
                        ),
                    )
                )


def _check_optional_run_dir(
    run_dir: Path | None,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    if run_dir is None:
        return
    if not run_dir.exists():
        diagnostics.append(
            _diagnostic(
                code="RUN_DIR_NOT_PRESENT",
                severity="warning",
                field="run_dir",
                producer="operator supplied --run-dir",
                consumer="discover-contract-check optional artifact inspection",
                owner="Optional run-dir inspection",
                owning_contract=_RUN_DIR_OPTION_CONTRACT,
                path_or_command=_safe_path(run_dir),
                hint=(
                    "Run-dir artifact inspection was skipped because the "
                    "directory does not exist yet."
                ),
                impact="none",
            )
        )
        return
    if not run_dir.is_dir():
        diagnostics.append(
            _diagnostic(
                code="RUN_DIR_NOT_DIRECTORY",
                severity="error",
                field="run_dir",
                producer="operator supplied --run-dir",
                consumer="discover-contract-check optional artifact inspection",
                owner="Optional run-dir inspection",
                owning_contract=_RUN_DIR_OPTION_CONTRACT,
                path_or_command=_safe_path(run_dir),
                hint="Provide a discovery run directory, not a file.",
                repair_action="manual_review",
            )
        )


def _check_planning_artifact_contracts(
    run_dir: Path | None,
    *,
    hidden_seed_ids: Sequence[int],
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    if run_dir is None or not run_dir.exists() or not run_dir.is_dir():
        return
    planning_paths = [
        *(run_dir / "selector").glob("selector_*.json"),
        *(run_dir / "prompts").glob("prompt_*.*"),
        *(run_dir / "task_packets").glob("task_*.json"),
    ]
    context_pack_path = run_dir / "context" / "context_pack.json"
    if context_pack_path.exists():
        planning_paths.append(context_pack_path)
    if not planning_paths:
        return
    for path in sorted(planning_paths):
        surface = _planning_artifact_surface(path, run_dir=run_dir)
        _scan_planning_artifact_text(
            path,
            hidden_seed_ids=hidden_seed_ids,
            surface=surface,
            diagnostics=diagnostics,
        )
    context_pack = _load_context_pack_for_artifact_check(
        context_pack_path,
        hidden_seed_ids=hidden_seed_ids,
        diagnostics=diagnostics,
    )
    prompt_hashes = _check_prompt_artifact_hashes(
        run_dir,
        context_pack=context_pack,
        diagnostics=diagnostics,
    )
    for task_packet_path in sorted((run_dir / "task_packets").glob("task_*.json")):
        _check_task_packet_artifact(
            task_packet_path,
            run_dir=run_dir,
            context_pack=context_pack,
            prompt_hashes=prompt_hashes,
            diagnostics=diagnostics,
        )


def _load_context_pack_for_artifact_check(
    context_pack_path: Path,
    *,
    hidden_seed_ids: Sequence[int],
    diagnostics: list[ContractCheckDiagnostic],
) -> DiscoveryContextPack | None:
    if not context_pack_path.exists():
        return None
    try:
        payload = json.loads(context_pack_path.read_text(encoding="utf-8"))
        pack = DiscoveryContextPack.model_validate(payload)
        validate_context_pack_hash(pack)
        assert_context_pack_redacted(pack, hidden_seed_ids=hidden_seed_ids)
    except Exception as exc:
        diagnostics.append(
            _planning_artifact_diag(
                "CONTEXT_PACK_ARTIFACT_INVALID",
                "context/context_pack.json",
                context_pack_path,
                (
                    "Repair the DiscoveryContextPack before planning artifacts are "
                    f"consumed; validation error type: {type(exc).__name__}."
                ),
            )
        )
        return None
    return pack


def _check_prompt_artifact_hashes(
    run_dir: Path,
    *,
    context_pack: DiscoveryContextPack | None,
    diagnostics: list[ContractCheckDiagnostic],
) -> dict[str, str]:
    prompt_hashes: dict[str, str] = {}
    for metadata_path in sorted((run_dir / "prompts").glob("prompt_*.json")):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            diagnostics.append(
                _planning_artifact_diag(
                    "PROMPT_METADATA_INVALID",
                    "prompt_metadata",
                    metadata_path,
                    f"Repair prompt metadata JSON; parse error type: {type(exc).__name__}.",
                )
            )
            continue
        prompt_id = metadata.get("prompt_id")
        prompt_hash = metadata.get("prompt_hash")
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            diagnostics.append(
                _planning_artifact_diag(
                    "PROMPT_METADATA_FIELD_MISSING",
                    "prompt_id",
                    metadata_path,
                    "Prompt metadata must retain the prompt_id written by the prompt builder.",
                )
            )
            continue
        if not isinstance(prompt_hash, str) or not prompt_hash.strip():
            diagnostics.append(
                _planning_artifact_diag(
                    "PROMPT_METADATA_FIELD_MISSING",
                    "prompt_hash",
                    metadata_path,
                    "Prompt metadata must retain the prompt_hash written by the prompt builder.",
                )
            )
            continue
        markdown_path = run_dir / "prompts" / f"{prompt_id}.md"
        if not markdown_path.exists():
            diagnostics.append(
                _planning_artifact_diag(
                    "PROMPT_MARKDOWN_MISSING",
                    "prompt_markdown",
                    markdown_path,
                    "Keep prompt markdown beside prompt metadata.",
                )
            )
            continue
        prompt_body = markdown_path.read_text(encoding="utf-8", errors="replace")
        if prompt_body.endswith("\n"):
            prompt_body = prompt_body[:-1]
        expected_hash = stable_hash({"markdown": prompt_body})
        if prompt_hash != expected_hash:
            diagnostics.append(
                _planning_artifact_diag(
                    "PROMPT_HASH_DRIFT",
                    "prompt_hash",
                    metadata_path,
                    "Regenerate prompt artifacts through the repo-owned prompt builder.",
                )
            )
        prompt_hashes[prompt_id] = prompt_hash
        _check_prompt_context_pack_hash(
            metadata,
            metadata_path=metadata_path,
            context_pack=context_pack,
            diagnostics=diagnostics,
        )
    return prompt_hashes


def _check_prompt_context_pack_hash(
    metadata: Mapping[str, Any],
    *,
    metadata_path: Path,
    context_pack: DiscoveryContextPack | None,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    context_ref = metadata.get("context_pack_ref")
    context_hash = (
        context_ref.get("context_pack_hash") if isinstance(context_ref, Mapping) else None
    )
    if not isinstance(context_hash, str) or not context_hash.strip():
        diagnostics.append(
            _planning_artifact_diag(
                "PROMPT_CONTEXT_PACK_HASH_MISSING",
                "context_pack_ref.context_pack_hash",
                metadata_path,
                "Prompt metadata must cite the context_pack_hash it was built from.",
            )
        )
        return
    if context_pack is not None and context_hash != context_pack.context_pack_hash:
        diagnostics.append(
            _planning_artifact_diag(
                "PROMPT_CONTEXT_PACK_HASH_DRIFT",
                "context_pack_ref.context_pack_hash",
                metadata_path,
                "Regenerate prompt metadata from the current DiscoveryContextPack.",
            )
        )


def _check_task_packet_artifact(
    task_packet_path: Path,
    *,
    run_dir: Path,
    context_pack: DiscoveryContextPack | None,
    prompt_hashes: Mapping[str, str],
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    try:
        payload = json.loads(task_packet_path.read_text(encoding="utf-8"))
        if _task_packet_requests_simulator_semantic_mutation(payload):
            diagnostics.append(
                _planning_artifact_diag(
                    "TASK_PACKET_SIMULATOR_SEMANTIC_MUTATION",
                    "allowed_mutation_surface_contract.mdp_semantic_change",
                    task_packet_path,
                    "Task packets must not request simulator-semantic mutation.",
                    impact="blocked_artifact_contract",
                    repair_action="manual_review",
                )
            )
            return
        task_packet = CodingTaskPacket.model_validate(payload)
    except Exception as exc:
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_ARTIFACT_INVALID",
                "CodingTaskPacket",
                task_packet_path,
                f"Repair task packet JSON; validation error type: {type(exc).__name__}.",
            )
        )
        return
    _check_task_packet_hash(task_packet, task_packet_path, diagnostics=diagnostics)
    _check_task_packet_context_pack_hash(
        task_packet,
        task_packet_path=task_packet_path,
        context_pack=context_pack,
        diagnostics=diagnostics,
    )
    _check_task_packet_prompt_hash(
        task_packet,
        task_packet_path=task_packet_path,
        run_dir=run_dir,
        prompt_hashes=prompt_hashes,
        diagnostics=diagnostics,
    )
    _check_task_packet_runtime_hot_path(
        task_packet,
        task_packet_path=task_packet_path,
        diagnostics=diagnostics,
    )
    _check_task_packet_ts1_contract(
        task_packet,
        task_packet_path=task_packet_path,
        diagnostics=diagnostics,
        )


def _task_packet_requests_simulator_semantic_mutation(payload: object) -> bool:
    if not isinstance(payload, Mapping):
        return False
    contract = payload.get("allowed_mutation_surface_contract")
    if not isinstance(contract, Sequence) or isinstance(contract, (str, bytes)):
        return False
    return any(
        isinstance(entry, Mapping) and entry.get("mdp_semantic_change") is not False
        for entry in contract
    )


def _check_task_packet_hash(
    task_packet: CodingTaskPacket,
    task_packet_path: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    hash_payload = task_packet.model_dump(mode="json")
    hash_payload["task_packet_hash"] = "pending"
    expected_hash = stable_hash(hash_payload)
    if task_packet.task_packet_hash != expected_hash:
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_HASH_DRIFT",
                "task_packet_hash",
                task_packet_path,
                "Regenerate task packets through the repo-owned task-packet builder.",
            )
        )


def _check_task_packet_context_pack_hash(
    task_packet: CodingTaskPacket,
    *,
    task_packet_path: Path,
    context_pack: DiscoveryContextPack | None,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    context_ref = task_packet.context_pack_ref
    context_artifact_id = context_ref.get("context_pack_artifact_id")
    context_hash = context_ref.get("context_pack_hash")
    if not isinstance(context_artifact_id, str) or not isinstance(context_hash, str):
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_CONTEXT_PACK_HASH_MISSING",
                "context_pack_ref.context_pack_hash",
                task_packet_path,
                "Task packets must cite the context pack artifact ID and hash.",
            )
        )
        return
    if task_packet.input_artifact_hashes.get(context_artifact_id) != context_hash:
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_CONTEXT_PACK_HASH_DRIFT",
                "input_artifact_hashes.context_pack",
                task_packet_path,
                "Keep task-packet input_artifact_hashes aligned to context_pack_ref.",
            )
        )
    if context_pack is not None and context_hash != context_pack.context_pack_hash:
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_CONTEXT_PACK_HASH_DRIFT",
                "context_pack_ref.context_pack_hash",
                task_packet_path,
                "Regenerate task packets from the current DiscoveryContextPack.",
            )
        )


def _check_task_packet_prompt_hash(
    task_packet: CodingTaskPacket,
    *,
    task_packet_path: Path,
    run_dir: Path,
    prompt_hashes: Mapping[str, str],
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    prompt_metadata_path = run_dir / "prompts" / f"{task_packet.prompt_id}.json"
    prompt_markdown_path = run_dir / "prompts" / f"{task_packet.prompt_id}.md"
    if not prompt_metadata_path.exists() or not prompt_markdown_path.exists():
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_PROMPT_ARTIFACT_MISSING",
                "prompt_id",
                task_packet_path,
                "Keep prompt markdown and metadata artifacts cited by each task packet.",
            )
        )
        return
    if prompt_hashes.get(task_packet.prompt_id) != task_packet.prompt_hash:
        diagnostics.append(
            _planning_artifact_diag(
                "PROMPT_TASK_PACKET_HASH_DRIFT",
                "prompt_hash",
                task_packet_path,
                "Regenerate prompt and task-packet artifacts in one planning workflow.",
            )
        )


def _check_task_packet_runtime_hot_path(
    task_packet: CodingTaskPacket,
    *,
    task_packet_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    hot_path = task_packet.evaluation_plan.get(RUNTIME_HOT_PATH_CONTRACT_FIELD)
    if not isinstance(hot_path, Mapping):
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_RUNTIME_HOT_PATH_MISSING",
                f"evaluation_plan.{RUNTIME_HOT_PATH_CONTRACT_FIELD}",
                task_packet_path,
                "Task packets must render the runtime hot-path contract.",
                impact="blocked_artifact_contract",
            )
        )
        return
    missing_fields = sorted(set(RUNTIME_HOT_PATH_REQUIRED_FIELDS) - set(hot_path))
    if missing_fields:
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_RUNTIME_HOT_PATH_FIELD_MISSING",
                f"evaluation_plan.{RUNTIME_HOT_PATH_CONTRACT_FIELD}",
                task_packet_path,
                "Restore runtime hot-path field(s): " + ", ".join(missing_fields) + ".",
                impact="blocked_artifact_contract",
            )
        )
    if hot_path.get("budget_source") != RUNTIME_HOT_PATH_BUDGET_SOURCE:
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_RUNTIME_HOT_PATH_STALE_BUDGET",
                f"evaluation_plan.{RUNTIME_HOT_PATH_CONTRACT_FIELD}.budget_source",
                task_packet_path,
                "Render runtime hot-path budgets from the validated DiscoveryConfig source.",
                impact="blocked_artifact_contract",
            )
        )
    try:
        RuntimeHotPathContract.model_validate(hot_path)
    except ValidationError as exc:
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_RUNTIME_HOT_PATH_INVALID",
                f"evaluation_plan.{RUNTIME_HOT_PATH_CONTRACT_FIELD}",
                task_packet_path,
                (
                    "Repair runtime hot-path contract shape; validation error type: "
                    f"{type(exc).__name__}."
                ),
                impact="blocked_artifact_contract",
            )
        )


def _check_task_packet_ts1_contract(
    task_packet: CodingTaskPacket,
    *,
    task_packet_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    contract = task_packet.candidate_api_contract.get(TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD)
    if contract is None:
        return
    rendered = json.dumps(contract, sort_keys=True, default=str)
    if ".cursor/skills" in rendered:
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_TS1_SKILL_PATH_EXPOSURE",
                f"candidate_api_contract.{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}",
                task_packet_path,
                "Do not expose repo-local skill paths in candidate-visible contracts.",
                impact="blocked_artifact_contract",
            )
        )
    try:
        Ts1NeuralImplementationContract.model_validate(contract)
    except ValidationError as exc:
        diagnostics.append(
            _planning_artifact_diag(
                "TASK_PACKET_TS1_CONTRACT_INVALID",
                f"candidate_api_contract.{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}",
                task_packet_path,
                (
                    "Repair TS1 neural implementation contract shape; validation "
                    f"error type: {type(exc).__name__}."
                ),
            )
        )


def _planning_artifact_surface(path: Path, *, run_dir: Path) -> _PlanningArtifactSurface:
    try:
        relative = path.relative_to(run_dir)
    except ValueError:
        return _MAINTAINER_METADATA_SURFACE
    if relative.parts[:1] == ("prompts",) and path.suffix == ".md":
        return _CANDIDATE_PROMPT_SURFACE
    if relative.parts[:1] == ("prompts",) and path.suffix == ".json":
        return _MAINTAINER_METADATA_SURFACE
    if relative.parts[:1] == ("task_packets",):
        return _TASK_PACKET_SURFACE
    if relative.parts[:1] in {("context",), ("selector",)}:
        return _AGENT_CONTEXT_SURFACE
    return _MAINTAINER_METADATA_SURFACE


def _scan_planning_artifact_text(
    path: Path,
    *,
    hidden_seed_ids: Sequence[int],
    surface: _PlanningArtifactSurface,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    if not path.exists() or not path.is_file():
        return
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        diagnostics.append(
            _planning_artifact_diag(
                "PLANNING_ARTIFACT_UNREADABLE",
                f"{surface.key}:{path.name}",
                path,
                f"Make planning artifact readable; error type: {type(exc).__name__}.",
                surface=surface,
            )
        )
        return
    leaked = find_seed_id_leaks(text, hidden_seed_ids)
    if leaked:
        diagnostics.append(
            _planning_artifact_diag(
                "PLANNING_ARTIFACT_HIDDEN_SEED_LEAK",
                f"{surface.key}:{path.name}",
                path,
                (
                    f"Regenerate the {surface.label} from seed-redacted typed tools; "
                    "hidden promotion seed IDs must stay absent on every surface."
                ),
                surface=surface,
                impact="blocked_artifact_contract",
                repair_action="clean_regenerate",
            )
        )
    lowered = text.lower()
    hidden_markers = _hidden_detail_markers(lowered)
    if hidden_markers:
        diagnostics.append(
            _planning_artifact_diag(
                "PLANNING_ARTIFACT_HIDDEN_STRESS_LEAK",
                f"{surface.key}:{path.name}",
                path,
                (
                    f"Regenerate the {surface.label}; hidden promotion or stress details "
                    "must stay absent on every surface."
                ),
                surface=surface,
                impact="blocked_artifact_contract",
                repair_action="clean_regenerate",
            )
        )
    if _contains_obvious_credential_value(text) or any(
        marker in lowered for marker in _PLANNING_ARTIFACT_CREDENTIAL_PATH_MARKERS
    ):
        diagnostics.append(
            _planning_artifact_diag(
                "PLANNING_ARTIFACT_CREDENTIAL_LEAK",
                f"{surface.key}:{path.name}",
                path,
                (
                    f"Remove credential material or credential-bearing paths from the "
                    f"{surface.label} before retrying."
                ),
                surface=surface,
                impact="blocked_artifact_contract",
                repair_action="manual_review",
            )
        )
    repo_markers = [marker for marker in _PLANNING_ARTIFACT_REPO_PATH_MARKERS if marker in lowered]
    if repo_markers:
        diagnostics.append(
            _planning_artifact_marker_diag(
                surface,
                path,
                "Remove candidate-invisible repo path markers from this visibility surface.",
            )
        )
    if path.suffix == ".md":
        forbidden_prompt_paths = forbidden_candidate_workspace_prompt_path_references(text)
        if forbidden_prompt_paths:
            diagnostics.append(
                _planning_artifact_diag(
                    "PLANNING_ARTIFACT_CANDIDATE_INVISIBLE_PATH_EXPOSURE",
                    f"{surface.key}:{path.name}",
                    path,
                    "Prompt markdown must not expose candidate-invisible run artifacts.",
                    surface=surface,
                    impact="blocked_artifact_contract",
                    repair_action="clean_regenerate",
                )
            )


def _hidden_detail_markers(lowered_text: str) -> list[str]:
    return sorted(
        {
            marker
            for marker in _PLANNING_ARTIFACT_HIDDEN_MARKER_RE.findall(lowered_text)
            if marker not in _PLANNING_ARTIFACT_ALLOWED_HIDDEN_MARKERS
        }
    )


def _gate_budgets_with_sentinel(raw: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    gates = raw.get("gates")
    if not isinstance(gates, list):
        return out
    for idx, gate in enumerate(gates):
        if not isinstance(gate, dict):
            continue
        budget = gate.get("budget")
        if isinstance(budget, dict) and budget.get("device_source") is not None:
            out.append((str(gate.get("name", f"gate[{idx}]")), budget))
    return out


def _build_summary(diagnostics: Sequence[ContractCheckDiagnostic]) -> ContractCheckSummary:
    severity_rank = {"info": 1, "warning": 2, "error": 3, "fatal": 4}
    highest = "none"
    if diagnostics:
        highest = max(
            (diagnostic.severity for diagnostic in diagnostics),
            key=lambda severity: severity_rank[severity],
        )
    return ContractCheckSummary(
        diagnostic_count=len(diagnostics),
        error_count=sum(1 for item in diagnostics if item.severity in {"error", "fatal"}),
        warning_count=sum(1 for item in diagnostics if item.severity == "warning"),
        info_count=sum(1 for item in diagnostics if item.severity == "info"),
        highest_severity=highest,
    )


def _aggregate_next_action(
    diagnostics: Sequence[ContractCheckDiagnostic],
) -> ContractRepairAction:
    hard_diagnostics = [
        diagnostic
        for diagnostic in diagnostics
        if diagnostic.severity in {"error", "fatal"}
    ]
    if not hard_diagnostics:
        return "continue"
    action_rank: dict[ContractRepairAction, int] = {
        "continue": 0,
        "clean_regenerate": 10,
        "delegate_repair": 20,
        "manual_review": 30,
        "blocked_environment": 40,
    }
    return max(
        (diagnostic.repair_action for diagnostic in hard_diagnostics),
        key=lambda action: action_rank[action],
    )


def _redaction_for_report(
    *,
    config_path: Path,
    raw_config: Mapping[str, Any] | None,
    diagnostics: Sequence[ContractCheckDiagnostic],
    hidden_seed_ids: Sequence[int] | None = None,
    run_dir: Path | None,
) -> ContractCheckRedaction:
    del raw_config
    resolved_hidden_seed_ids = list(hidden_seed_ids or [])
    payload = {
        "config_path": _safe_path(config_path),
        "run_dir": _safe_path(run_dir) if run_dir is not None else None,
        "diagnostics": [diagnostic.model_dump(mode="json") for diagnostic in diagnostics],
    }
    rendered = json.dumps(payload, sort_keys=True, default=str)
    return ContractCheckRedaction(
        hidden_seed_ids_absent=not any(
            str(seed_id) in rendered for seed_id in resolved_hidden_seed_ids
        ),
        hidden_stress_details_absent=True,
        credentials_absent=not _contains_obvious_credential_value(rendered),
    )


def _redact_contract_check_diagnostics(
    diagnostics: Sequence[ContractCheckDiagnostic],
    *,
    hidden_seed_ids: Sequence[int],
) -> list[ContractCheckDiagnostic]:
    return [
        ContractCheckDiagnostic.model_validate(
            redact_contract_diagnostic(
                diagnostic,
                hidden_seed_ids=[int(seed_id) for seed_id in hidden_seed_ids],
            ).model_dump(mode="json")
        )
        for diagnostic in diagnostics
    ]


def _hidden_seed_ids_from_raw_config(
    config_path: Path,
    raw_config: Mapping[str, Any] | None,
) -> list[int]:
    if raw_config is None:
        return []
    seeds = raw_config.get("seeds")
    if not isinstance(seeds, Mapping):
        return []
    promotion_path_raw = seeds.get("promotion")
    if not isinstance(promotion_path_raw, str):
        return []
    promotion_path = Path(promotion_path_raw)
    if not promotion_path.is_absolute():
        candidates = [promotion_path, config_path.parent / promotion_path]
    else:
        candidates = [promotion_path]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
        except Exception:
            return []
        if isinstance(raw, Mapping) and isinstance(raw.get("seed_ids"), list):
            return [int(item) for item in raw["seed_ids"] if isinstance(item, int)]
    return []


def _contains_obvious_credential_value(text: str) -> bool:
    lowered = text.lower()
    forbidden_value_markers = ("sk-", "nvapi-", "bearer ")
    return any(marker in lowered for marker in forbidden_value_markers)


def _validation_field_summary(exc: ValidationError) -> str:
    fields: list[str] = []
    for error in exc.errors()[:5]:
        loc = error.get("loc")
        if isinstance(loc, tuple):
            fields.append(".".join(str(part) for part in loc))
        elif loc:
            fields.append(str(loc))
    return ", ".join(fields) if fields else "discovery_config"


def _safe_path(path: Path | None) -> str:
    if path is None:
        return ""
    return redact_contract_diagnostic_text(path.as_posix())


def _ts2_gate_diag(field: str, hint: str) -> ContractCheckDiagnostic:
    return _diagnostic(
        code="TS2_GATE_WIRING_DRIFT",
        severity="error",
        field=f"gates.{TS2_PASS_THROUGH_GATE_NAME}.{field}",
        producer="configs/discovery/baseline.yaml",
        consumer="discover-ts2-pass-through, discover-final-report",
        owner="TS2 pass-through gate",
        owning_contract=_TS2_PASS_THROUGH_CONTRACT,
        path_or_command=TS2_PASS_THROUGH_GATE_NAME,
        hint=hint,
        impact="blocked_artifact_contract",
    )


def _runtime_hot_path_diag(
    code: str,
    field: str,
    config_path: Path,
    hint: str,
) -> ContractCheckDiagnostic:
    return _diagnostic(
        code=code,
        severity="error",
        field=field,
        producer=_safe_path(config_path),
        consumer=(
            "prompt markdown, task packet JSON, agent-runtime schema, "
            "and runtime-neutral candidate harness preflight"
        ),
        owner="Runtime hot-path candidate-visible contract",
        owning_contract=_RUNTIME_HOT_PATH_CONTRACT,
        path_or_command=RUNTIME_HOT_PATH_CONTRACT_NAME,
        hint=hint,
        impact="blocked_artifact_contract",
    )


def _agent_runtime_diag(
    code: str,
    field: str,
    config_path: Path,
    hint: str,
) -> ContractCheckDiagnostic:
    return _diagnostic(
        code=code,
        severity="error",
        field=field,
        producer=_safe_path(config_path),
        consumer="public discovery CLI/API agent workflow config",
        owner="Deep Agents agent runtime config",
        owning_contract=_DISCOVERY_AGENT_RUNTIME_CONTRACT,
        path_or_command="agent_runtime",
        hint=hint,
    )


def _deep_agents_diag(
    code: str,
    field: str,
    path_or_command: str,
    hint: str,
    *,
    impact: ContractDiagnosticClassificationImpact | None = None,
    repair_action: ContractRepairAction | None = None,
) -> ContractCheckDiagnostic:
    return _diagnostic(
        code=code,
        severity="error",
        field=field,
        producer=path_or_command,
        consumer="Deep Agents workflow executor and contract preflight",
        owner="Deep Agents runtime foundation",
        owning_contract=_DEEP_AGENTS_CONFIG_CONTRACT,
        path_or_command=path_or_command,
        hint=hint,
        impact=impact,
        repair_action=repair_action,
    )


def _deep_agents_trace_diag(
    code: str,
    path: Path,
    hint: str,
) -> ContractCheckDiagnostic:
    return _diagnostic(
        code=code,
        severity="error",
        field=_safe_path(path),
        producer=_safe_path(path),
        consumer="Deep Agents trace validators and final reports",
        owner="Deep Agents local trace artifacts",
        owning_contract=_DEEP_AGENTS_TRACE_CONTRACT,
        path_or_command=_safe_path(path),
        hint=hint,
        repair_action="clean_regenerate",
    )


def _planning_artifact_diag(
    code: str,
    field: str,
    path: Path,
    hint: str,
    *,
    surface: _PlanningArtifactSurface | None = None,
    impact: ContractDiagnosticClassificationImpact | None = None,
    repair_action: ContractRepairAction | None = None,
) -> ContractCheckDiagnostic:
    resolved_surface = surface or _TASK_PACKET_SURFACE
    return _diagnostic(
        code=code,
        severity="error",
        field=field,
        producer=_safe_path(path),
        consumer=resolved_surface.consumer,
        owner=resolved_surface.owner,
        owning_contract=_PLANNING_ARTIFACT_CONTRACT,
        path_or_command=_safe_path(path),
        hint=hint,
        impact=impact,
        repair_action=repair_action or resolved_surface.repair_action,
    )


def _planning_artifact_marker_diag(
    surface: _PlanningArtifactSurface,
    path: Path,
    hint: str,
) -> ContractCheckDiagnostic:
    severity: ContractDiagnosticSeverity = (
        "error" if surface.source_shape_is_hard_error else "warning"
    )
    impact: ContractDiagnosticClassificationImpact = (
        "blocked_artifact_contract" if severity == "error" else "none"
    )
    return _diagnostic(
        code=surface.marker_code,
        severity=severity,
        field=f"{surface.key}:{path.name}",
        producer=_safe_path(path),
        consumer=surface.consumer,
        owner=surface.owner,
        owning_contract=_PLANNING_ARTIFACT_CONTRACT,
        path_or_command=_safe_path(path),
        hint=f"{hint} Surface: {surface.label}.",
        impact=impact,
        repair_action=surface.repair_action,
    )


def _diagnostic(
    *,
    code: str,
    severity: ContractDiagnosticSeverity,
    field: str | None,
    producer: str,
    consumer: str,
    owner: str,
    owning_contract: str,
    path_or_command: str,
    hint: str,
    impact: ContractDiagnosticClassificationImpact | None = None,
    repair_action: ContractRepairAction | None = None,
) -> ContractCheckDiagnostic:
    resolved_impact: ContractDiagnosticClassificationImpact = (
        impact if impact is not None else "none"
    )
    resolved_repair_action = repair_action or _default_repair_action(
        severity=severity,
        classification_impact=resolved_impact,
    )
    return ContractCheckDiagnostic(
        **contract_diagnostic(
            code=code,
            severity=severity,
            classification_impact=resolved_impact,
            repair_action=resolved_repair_action,
            missing_or_invalid_field=field,
            producer=producer,
            consumer=consumer,
            owner=owner,
            owning_contract=owning_contract,
            path_or_command=path_or_command,
            redacted_remediation_hint=hint,
        ).model_dump(mode="json")
    )


__all__ = [
    "report_exit_code",
    "report_to_human",
    "report_to_json",
    "run_discovery_contract_check",
]
