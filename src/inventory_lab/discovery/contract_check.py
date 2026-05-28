"""Offline discovery contract preflight.

The checker is a static producer/consumer diagnostic aid. It reads repository
files and validated config models, but it does not invoke NAT, OpenCode,
candidate generation, evaluator rollouts, TS2 stress, promotion, or final
report generation.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping, Sequence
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

from .constants import (
    FINAL_REPORT_DIR,
    OPENCODE_CANDIDATE_METADATA_PATH,
    OPENCODE_CANDIDATE_MODULE_PATH,
    OPENCODE_FILE_HASH_MANIFEST_PATH,
    OPENCODE_NOTES_PATH,
    OPENCODE_PROMPT_REQUIRED_TOKENS,
    OPENCODE_REQUIRED_OUTPUT_KEYS,
    OPENCODE_RUN_LOG_PATH,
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
    candidate_artifact_output_dir,
    opencode_allowed_output_paths,
    opencode_required_outputs,
    task_packet_expected_outputs,
    ts2_pass_through_manifest_relative_path,
)
from .deep_agents_backends import load_deep_agents_backends_config
from .deep_agents_graphs import load_deep_agents_workflow_config
from .deep_agents_permissions import (
    compile_permission_profile,
    load_deep_agents_permissions_config,
)
from .deep_agents_tools import REGISTERED_DEEP_AGENTS_TOOLS, validate_deep_agents_tool_declaration
from .models import (
    AgentTraceRecord,
    ContractCheckDiagnostic,
    ContractCheckRedaction,
    ContractCheckReport,
    ContractCheckSummary,
    ContractDiagnosticClassificationImpact,
    ContractDiagnosticSeverity,
    RuntimeHotPathContract,
    Ts1NeuralImplementationContract,
    contract_diagnostic,
    redact_contract_diagnostic,
    redact_contract_diagnostic_text,
)
from .opencode_contract import missing_opencode_prompt_contract_tokens
from .prompts import (
    candidate_api_contract,
    governance_constraints,
    prompt_contract_refs,
    prompt_evaluation_plan,
    render_coding_prompt,
    runtime_hot_path_contract,
    ts1_neural_implementation_contract,
)
from .reproducibility import gate_action_shape, gate_kind, gate_target

_README_WORKFLOW_HEADING = "### Runnable discovery workflow"
_README_WORKFLOW_END_HEADING = "### Trainable checkpoint tier"
_ALLOWED_ASSIGNMENT_RE = re.compile(
    r"(?P<name>DISCOVERY_TASK_PACKET|DISCOVERY_FINALIST_CANDIDATE_REF|"
    r"DISCOVERY_CANDIDATE_NODE_ID)=\$\((?P<body>.+)\)"
)
_FORBIDDEN_SHELL_TOKENS = {"|", "||", "&&", ";", "<", ">", ">>"}
_DISCOVERY_CONFIG_CONTRACT = "src/inventory_lab/config/discovery.py DiscoveryConfig"
_DISCOVERY_TARGET_CONTRACT = "src/inventory_lab/config/discovery.py DiscoveryTargetConfig"
_DISCOVERY_WORKFLOW_CONTRACT = "src/inventory_lab/config/discovery.py DiscoveryWorkflowConfig"
_DISCOVERY_CANDIDATE_CONTRACT = "src/inventory_lab/config/discovery.py DiscoveryCandidateConfig"
_DISCOVERY_AGENT_RUNTIME_CONTRACT = "src/inventory_lab/config/discovery.py AgentRuntimeConfig"
_DEEP_AGENTS_CONFIG_CONTRACT = "configs/discovery/deep_agents/*.yaml"
_DEEP_AGENTS_PERMISSION_CONTRACT = "configs/discovery/deep_agents/permissions.yaml"
_DEEP_AGENTS_BACKEND_CONTRACT = "configs/discovery/deep_agents/backends.yaml"
_DEEP_AGENTS_TRACE_CONTRACT = "src/inventory_lab/discovery/models.py AgentTraceRecord"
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
_OPENCODE_REQUIRED_OUTPUTS_CONTRACT = f"{_DISCOVERY_CONSTANTS_PATH} opencode_required_outputs"
_OPENCODE_ALLOWED_OUTPUTS_CONTRACT = f"{_DISCOVERY_CONSTANTS_PATH} opencode_allowed_output_paths"
_OPENCODE_TASK_PACKET_OUTPUTS_CONTRACT = f"{_DISCOVERY_CONSTANTS_PATH} task_packet_expected_outputs"
_OPENCODE_ARTIFACT_OUTPUT_DIR_CONTRACT = (
    f"{_DISCOVERY_CONSTANTS_PATH} candidate_artifact_output_dir"
)
_OPENCODE_PROMPT_TOKENS_CONTRACT = f"{_DISCOVERY_CONSTANTS_PATH} OPENCODE_PROMPT_REQUIRED_TOKENS"
_RUNTIME_HOT_PATH_CONTRACT = RUNTIME_HOT_PATH_BUDGET_SOURCE
_TS1_NEURAL_IMPLEMENTATION_CONTRACT = (
    "src/inventory_lab/discovery/prompts.py ts1_neural_implementation_contract"
)
_TS2_PASS_THROUGH_CONTRACT = f"{_DISCOVERY_CONSTANTS_PATH} TS2_PASS_THROUGH_*"
_REPAIR_SKILL_CONTRACT = ".cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md"
_RUN_DIR_OPTION_CONTRACT = (
    "docs/algorithmic-discovery/discovery-subsystem.md Contract Diagnostic Preflight"
)

_REQUIRED_README_COMMANDS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "README_WORKFLOW_DOC_CHECK_MISSING",
        "uv run python scripts/check_discovery_docs.py",
        ("uv run python scripts/check_discovery_docs.py",),
    ),
    (
        "README_WORKFLOW_REVIEW_MISSING",
        "discover-review smoke command",
        ("uv run inventory-lab discover-review", "builtin:no_order"),
    ),
    (
        "README_WORKFLOW_SMOKE_EVALUATE_MISSING",
        "discover-evaluate baseline_smoke command",
        ("uv run inventory-lab discover-evaluate", "--gate baseline_smoke", "--single-gate"),
    ),
    (
        "README_WORKFLOW_TS1_BASELINE_MISSING",
        "discover-baseline ts1_search_ranking command",
        ("uv run inventory-lab discover-baseline", "--gate ts1_search_ranking"),
    ),
    (
        "README_WORKFLOW_SUGGEST_MISSING",
        "discover-suggest command",
        ("uv run inventory-lab discover-suggest",),
    ),
    (
        "README_WORKFLOW_PLAN_MISSING",
        "discover-plan-candidates command",
        ("uv run inventory-lab discover-plan-candidates", "--interactive"),
    ),
    (
        "README_WORKFLOW_IMPLEMENT_MISSING",
        "discover-implement-candidate command",
        ("uv run inventory-lab discover-implement-candidate", "--task-packet"),
    ),
    (
        "README_WORKFLOW_TRAINABLE_MISSING",
        "discover-trainable-checkpoint ranking command",
        ("uv run inventory-lab discover-trainable-checkpoint", "--stage ts1_ranking_training"),
    ),
    (
        "README_WORKFLOW_CONTEXT_INSPECTION_MISSING",
        "context pack inspection command",
        ("uv run python -c", "context/context_pack.json", "context_pack_hash"),
    ),
    (
        "README_WORKFLOW_DISCOVER_RUN_MISSING",
        "discover-run 10-NN command",
        ("uv run inventory-lab discover-run", "--max-candidates 10", "--resume"),
    ),
    (
        "README_WORKFLOW_ANALYZE_MISSING",
        "discover-analyze command",
        ("uv run inventory-lab discover-analyze", "--all-evaluated"),
    ),
    (
        "README_WORKFLOW_TS2_PASS_THROUGH_MISSING",
        "discover-ts2-pass-through command",
        (
            "uv run inventory-lab discover-ts2-pass-through",
            f"--output artifacts/discovery/ts1_run/{TS2_PASS_THROUGH_OUTPUT_DIR}",
        ),
    ),
    (
        "README_WORKFLOW_PROMOTION_RUN_MISSING",
        "held_out_promotion discover-run command",
        ("uv run inventory-lab discover-run", "--gate held_out_promotion", "--single-gate"),
    ),
    (
        "README_WORKFLOW_ANALYSIS_CONTEXT_INSPECTION_MISSING",
        "analysis evidence inspection command",
        ("uv run python -c", "analysis_evidence/analysis_evidence_pack.json"),
    ),
    (
        "README_WORKFLOW_PROMOTE_MISSING",
        "discover-promote command",
        ("uv run inventory-lab discover-promote", "--allow-blocked"),
    ),
    (
        "README_WORKFLOW_FINAL_REPORT_MISSING",
        "discover-final-report command",
        (
            "uv run inventory-lab discover-final-report",
            f"--output artifacts/discovery/ts1_run/{FINAL_REPORT_DIR}",
        ),
    ),
)


def run_discovery_contract_check(
    discovery_config_path: Path,
    *,
    run_dir: Path | None = None,
    repo_root: Path | None = None,
    readme_path: Path | None = None,
    cli_path: Path | None = None,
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
        _check_opencode_task_packet_contract(discovery_config, diagnostics=diagnostics)
        _check_prompt_contract_tokens(
            discovery_config,
            config_path=config_path,
            diagnostics=diagnostics,
        )
        _check_ts2_gate_contract(discovery_config, diagnostics=diagnostics)

    _check_readme_workflow(
        readme_path or root / "README.md",
        diagnostics=diagnostics,
    )
    _check_static_source_contracts(
        cli_path=cli_path or root / "src" / "inventory_lab" / "cli.py",
        runner_path=runner_path or root / "src" / "inventory_lab" / "discovery" / "runner.py",
        analysis_path=analysis_path or root / "src" / "inventory_lab" / "discovery" / "analysis.py",
        diagnostics=diagnostics,
    )
    _check_deep_agents_foundation(root, diagnostics=diagnostics)
    _check_optional_run_dir(run_dir, diagnostics=diagnostics)
    _check_deep_agents_traces(run_dir, diagnostics=diagnostics)

    hidden_seed_ids = _hidden_seed_ids_from_raw_config(config_path, raw_config)
    diagnostics = _redact_contract_check_diagnostics(
        diagnostics,
        hidden_seed_ids=hidden_seed_ids,
    )
    summary = _build_summary(diagnostics)
    status = "failed" if summary.error_count else "passed"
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
    ]
    for diagnostic in report.diagnostics:
        lines.append(
            "- "
            f"{diagnostic.code} [{diagnostic.severity}] "
            f"field={diagnostic.missing_or_invalid_field or 'n/a'} "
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
    target_nn_candidates = (
        workflow.get("target_nn_candidates") if isinstance(workflow, dict) else None
    )
    if target_nn_candidates != 10:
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
                hint="Restore the bounded 10-NN study target to workflow.target_nn_candidates: 10.",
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
    nat = raw.get("nat")
    if not isinstance(agent_runtime, Mapping):
        diagnostics.append(
            _agent_runtime_diag(
                "CONFIG_AGENT_RUNTIME_MISSING",
                "agent_runtime",
                config_path,
                (
                    "Add agent_runtime.runtime: nat_legacy as the Phase 1 temporary "
                    "compatibility layer over the legacy NAT adapter."
                ),
            )
        )
        return
    if not isinstance(nat, Mapping):
        diagnostics.append(
            _agent_runtime_diag(
                "CONFIG_AGENT_RUNTIME_LEGACY_NAT_MISSING",
                "nat",
                config_path,
                "Keep the legacy nat block while Phase 1 routes through the NAT adapter.",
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
                "Add agent_runtime.workflow with the legacy NAT workflow and trace paths.",
            )
        )
        return
    expected_pairs = {
        "agent_runtime.runtime": (agent_runtime.get("runtime"), "nat_legacy"),
        "agent_runtime.workflow.workflow_config": (
            workflow.get("workflow_config"),
            nat.get("workflow_config"),
        ),
        "agent_runtime.workflow.trace_dir": (workflow.get("trace_dir"), nat.get("trace_dir")),
        "agent_runtime.legacy_compatibility_adapter": (
            agent_runtime.get("legacy_compatibility_adapter"),
            "nat",
        ),
    }
    for field, (actual, expected) in expected_pairs.items():
        if actual != expected:
            diagnostics.append(
                _agent_runtime_diag(
                    "CONFIG_AGENT_RUNTIME_LEGACY_MISMATCH",
                    field,
                    config_path,
                    (
                        "Keep agent_runtime aligned with the legacy NAT block until "
                        "a later phase replaces the compatibility adapter."
                    ),
                )
            )
    if list(agent_runtime.get("permissions") or []) != list(nat.get("permissions") or []):
        diagnostics.append(
            _agent_runtime_diag(
                "CONFIG_AGENT_RUNTIME_PERMISSION_MISMATCH",
                "agent_runtime.permissions",
                config_path,
                (
                    "Keep Phase 1 agent_runtime.permissions identical to nat.permissions; "
                    "this is compatibility wiring, not migration completion."
                ),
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
                    "prompt/task-packet/agent-runtime legacy NAT/OpenCode runtime "
                    "hot-path contract"
                ),
                owner="Runtime hot-path discovery config",
                owning_contract=_RUNTIME_HOT_PATH_CONTRACT,
                path_or_command=_safe_path(config_path),
                hint="Restore the runtime_gpu_hot_path gate before rendering candidate contracts.",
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
                consumer="OpenCode prompt/task-packet candidate implementation contract",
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
                consumer="CodingTaskPacket and OpenCode harness preflight",
                owner="TS1 neural implementation contract",
                owning_contract=_TS1_NEURAL_IMPLEMENTATION_CONTRACT,
                path_or_command="candidate_api_contract",
                hint=(
                    "Render ts1_neural_implementation_contract inside "
                    "candidate_api_contract before launching OpenCode."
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
                consumer="CodingTaskPacket and OpenCode harness preflight",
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
                consumer="CodingTaskPacket and OpenCode harness preflight",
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
                consumer="CodingTaskPacket and OpenCode harness preflight",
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
                consumer="OpenCode prompt/task-packet candidate implementation contract",
                owner="TS1 neural implementation contract",
                owning_contract=_TS1_NEURAL_IMPLEMENTATION_CONTRACT,
                path_or_command="candidate_api_contract",
                hint="Do not expose repo-local skill paths or file bodies to OpenCode.",
            )
        )


def _check_opencode_task_packet_contract(
    config: DiscoveryConfig,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    del config
    task_packet_id = "task_contract_check"
    required_outputs = opencode_required_outputs()
    allowed_outputs = opencode_allowed_output_paths()
    expected_outputs = task_packet_expected_outputs(task_packet_id)
    artifact_dir = candidate_artifact_output_dir(task_packet_id)

    expected_required_outputs = {
        "candidate_module": OPENCODE_CANDIDATE_MODULE_PATH,
        "candidate_metadata": OPENCODE_CANDIDATE_METADATA_PATH,
        "run_log": OPENCODE_RUN_LOG_PATH,
        "file_hash_manifest": OPENCODE_FILE_HASH_MANIFEST_PATH,
    }
    expected_required_keys = set(OPENCODE_REQUIRED_OUTPUT_KEYS)
    if set(required_outputs) != expected_required_keys:
        diagnostics.append(
            _diagnostic(
                code="OPENCODE_REQUIRED_OUTPUT_KEYS_DRIFT",
                severity="error",
                field="opencode_required_outputs",
                producer=_DISCOVERY_CONSTANTS_PATH,
                consumer="src/inventory_lab/discovery/models.py OpenCodeJobManifest",
                owner="OpenCode output contract",
                owning_contract=_OPENCODE_REQUIRED_OUTPUTS_CONTRACT,
                path_or_command=_DISCOVERY_CONSTANTS_PATH,
                hint="Keep OpenCode required output keys aligned with OpenCodeJobManifest.",
            )
        )
    if required_outputs != expected_required_outputs:
        diagnostics.append(
            _diagnostic(
                code="OPENCODE_REQUIRED_OUTPUTS_DRIFT",
                severity="error",
                field="opencode_required_outputs",
                producer=_DISCOVERY_CONSTANTS_PATH,
                consumer="src/inventory_lab/discovery/opencode_harness.py OpenCodeJobManifest",
                owner="OpenCode output contract",
                owning_contract=_OPENCODE_REQUIRED_OUTPUTS_CONTRACT,
                path_or_command=_DISCOVERY_CONSTANTS_PATH,
                hint=(
                    "Restore the canonical OpenCode workspace output names "
                    "before launching OpenCode."
                ),
            )
        )
    for output_path in required_outputs.values():
        if output_path not in allowed_outputs:
            diagnostics.append(
                _diagnostic(
                    code="OPENCODE_REQUIRED_OUTPUT_NOT_ALLOWLISTED",
                    severity="error",
                    field="opencode_allowed_output_paths",
                    producer=_DISCOVERY_CONSTANTS_PATH,
                    consumer=(
                        "src/inventory_lab/discovery/opencode_harness.py workspace allowlist"
                    ),
                    owner="OpenCode output contract",
                    owning_contract=_OPENCODE_ALLOWED_OUTPUTS_CONTRACT,
                    path_or_command=output_path,
                    hint="Every required OpenCode output must be present in the allowlist.",
                )
            )
    if OPENCODE_NOTES_PATH not in allowed_outputs:
        diagnostics.append(
            _diagnostic(
                code="OPENCODE_OPTIONAL_NOTES_NOT_ALLOWLISTED",
                severity="warning",
                field="opencode_allowed_output_paths",
                producer=_DISCOVERY_CONSTANTS_PATH,
                consumer="prompt expected-output guidance",
                owner="OpenCode output contract",
                owning_contract=_OPENCODE_ALLOWED_OUTPUTS_CONTRACT,
                path_or_command=OPENCODE_NOTES_PATH,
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
                consumer="src/inventory_lab/discovery/opencode_harness.py",
                owner="Prompt/task-packet output contract",
                owning_contract=_OPENCODE_TASK_PACKET_OUTPUTS_CONTRACT,
                path_or_command="task_packet.expected_outputs.candidate_file",
                hint=(
                    "Make task-packet candidate_file match the OpenCode "
                    "workspace-root candidate module path."
                ),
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
                consumer="src/inventory_lab/discovery/opencode_harness.py",
                owner="Prompt/task-packet output contract",
                owning_contract=_OPENCODE_TASK_PACKET_OUTPUTS_CONTRACT,
                path_or_command="task_packet.expected_outputs.candidate_metadata_file",
                hint=(
                    "Make task-packet candidate_metadata_file match the canonical "
                    "workspace metadata path."
                ),
            )
        )
    if expected_outputs.get("accepted_artifact_output_dir") != artifact_dir:
        diagnostics.append(
            _diagnostic(
                code="TASK_PACKET_ARTIFACT_DIR_DRIFT",
                severity="error",
                field="expected_outputs.accepted_artifact_output_dir",
                producer="src/inventory_lab/discovery/task_packets.py",
                consumer="src/inventory_lab/discovery/opencode_harness.py accepted output copy",
                owner="Prompt/task-packet output contract",
                owning_contract=_OPENCODE_ARTIFACT_OUTPUT_DIR_CONTRACT,
                path_or_command="task_packet.expected_outputs.accepted_artifact_output_dir",
                hint=(
                    "Keep accepted artifact output directories under candidates/<task_packet_id>."
                ),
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
                consumer="OpenCode prompt and candidate metadata validator",
                owner="Prompt/task-packet metadata contract",
                owning_contract=_OPENCODE_TASK_PACKET_OUTPUTS_CONTRACT,
                path_or_command="task_packet.expected_outputs.required_metadata_fields",
                hint="Restore required task-packet metadata fields: "
                + ", ".join(missing_metadata)
                + ".",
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
                consumer="CodingTaskPacket and OpenCode harness",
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
    missing_tokens = missing_opencode_prompt_contract_tokens(
        markdown,
        require_ts1_neural_contract=(TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD in api_contract),
    )
    if missing_tokens:
        diagnostics.append(
            _diagnostic(
                code="PROMPT_REQUIRED_TOKEN_DRIFT",
                severity="error",
                field="OPENCODE_PROMPT_REQUIRED_TOKENS",
                producer="src/inventory_lab/discovery/prompts.py render_coding_prompt",
                consumer=(
                    "src/inventory_lab/discovery/opencode_harness.py prelaunch prompt validator"
                ),
                owner="OpenCode prompt token contract",
                owning_contract=_OPENCODE_PROMPT_TOKENS_CONTRACT,
                path_or_command="render_coding_prompt",
                hint=(
                    "Restore required prompt tokens or update the shared token "
                    "owner before OpenCode launches."
                ),
            )
        )
    if not OPENCODE_PROMPT_REQUIRED_TOKENS:
        diagnostics.append(
            _diagnostic(
                code="PROMPT_REQUIRED_TOKENS_EMPTY",
                severity="error",
                field="OPENCODE_PROMPT_REQUIRED_TOKENS",
                producer=_DISCOVERY_CONSTANTS_PATH,
                consumer="OpenCode prompt validator",
                owner="OpenCode prompt token contract",
                owning_contract=_OPENCODE_PROMPT_TOKENS_CONTRACT,
                path_or_command=_DISCOVERY_CONSTANTS_PATH,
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
            )
        )


def _check_readme_workflow(
    readme_path: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    try:
        readme = readme_path.read_text(encoding="utf-8")
    except OSError as exc:
        diagnostics.append(
            _diagnostic(
                code="README_UNREADABLE",
                severity="error",
                field="README.md",
                producer=_safe_path(readme_path),
                consumer=_REPAIR_SKILL_CONTRACT,
                owner="README workflow",
                owning_contract="README.md ### Runnable discovery workflow",
                path_or_command=_safe_path(readme_path),
                hint=f"Make README.md readable; parser error type: {type(exc).__name__}.",
            )
        )
        return
    try:
        block = _extract_readme_bash_block(readme)
    except ValueError as exc:
        diagnostics.append(
            _diagnostic(
                code="README_WORKFLOW_BLOCK_MISSING",
                severity="error",
                field="README.md###Runnable discovery workflow",
                producer=_safe_path(readme_path),
                consumer=_REPAIR_SKILL_CONTRACT,
                owner="README workflow",
                owning_contract="README.md ### Runnable discovery workflow",
                path_or_command="README.md",
                hint=(
                    "Restore the fenced bash block under Runnable discovery "
                    f"workflow; parser error type: {type(exc).__name__}."
                ),
            )
        )
        return

    try:
        commands = _logical_bash_commands(block)
    except ValueError as exc:
        diagnostics.append(
            _diagnostic(
                code="README_WORKFLOW_SHELL_SHAPE_DRIFT",
                severity="error",
                field="README.md bash block command shape",
                producer="README.md",
                consumer=_REPAIR_SKILL_CONTRACT,
                owner="README workflow shell shape",
                owning_contract=_REPAIR_SKILL_CONTRACT,
                path_or_command="README.md runnable workflow",
                hint=(
                    "Repair the runnable workflow bash block so every logical "
                    f"command parses cleanly; parser error type: {type(exc).__name__}."
                ),
            )
        )
        return
    _check_readme_shell_shape(commands, diagnostics=diagnostics)
    normalized_commands = [_normalize_command(command) for command in commands]
    for code, description, required_parts in _REQUIRED_README_COMMANDS:
        if not _has_command_with_parts(normalized_commands, required_parts):
            diagnostics.append(
                _diagnostic(
                    code=code,
                    severity="error",
                    field="README.md runnable workflow command",
                    producer="README.md",
                    consumer=_REPAIR_SKILL_CONTRACT,
                    owner="README workflow",
                    owning_contract="README.md ### Runnable discovery workflow",
                    path_or_command=description,
                    hint=f"Restore the documented {description} in the runnable workflow block.",
                )
            )
    assignments = {
        match.group("name")
        for command in commands
        if (match := _ALLOWED_ASSIGNMENT_RE.fullmatch(command)) is not None
    }
    if assignments != {
        "DISCOVERY_TASK_PACKET",
        "DISCOVERY_FINALIST_CANDIDATE_REF",
        "DISCOVERY_CANDIDATE_NODE_ID",
    }:
        diagnostics.append(
            _diagnostic(
                code="README_WORKFLOW_ASSIGNMENT_DRIFT",
                severity="error",
                field="README.md durable assignment commands",
                producer="README.md",
                consumer=_REPAIR_SKILL_CONTRACT,
                owner="README workflow",
                owning_contract="README.md ### Runnable discovery workflow",
                path_or_command="README.md durable assignments",
                hint=(
                    "Keep exactly the approved durable assignment commands for "
                    "task packet, TS2 finalist ref, and promotion node id."
                ),
            )
        )
    for token in (
        "10 completed NN candidates",
        "TS2 pass-through",
        "final findings report",
        "blocked_artifact_contract",
    ):
        if token not in readme:
            diagnostics.append(
                _diagnostic(
                    code="README_10NN_CONTRACT_TEXT_MISSING",
                    severity="error",
                    field=token,
                    producer="README.md",
                    consumer="operators and repair workflow",
                    owner="README workflow",
                    owning_contract="README.md ## Discovery Workflow",
                    path_or_command="README.md",
                    hint="Restore the documented bounded 10-NN workflow contract text.",
                )
            )


def _check_readme_shell_shape(
    commands: Sequence[str],
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    for command in commands:
        assignment = _ALLOWED_ASSIGNMENT_RE.fullmatch(command)
        command_for_tokens = assignment.group("body") if assignment is not None else command
        if "$(" in command and assignment is None:
            diagnostics.append(
                _diagnostic(
                    code="README_WORKFLOW_UNAPPROVED_ASSIGNMENT",
                    severity="error",
                    field="README.md command substitution",
                    producer="README.md",
                    consumer=_REPAIR_SKILL_CONTRACT,
                    owner="README workflow shell shape",
                    owning_contract=_REPAIR_SKILL_CONTRACT,
                    path_or_command=_truncate_command(command),
                    hint="Use only the approved durable command-substitution assignment forms.",
                )
            )
            continue
        try:
            tokens = _shell_tokens(command_for_tokens)
        except ValueError as exc:
            diagnostics.append(
                _diagnostic(
                    code="README_WORKFLOW_SHELL_SHAPE_DRIFT",
                    severity="error",
                    field="README.md shell command parse",
                    producer="README.md",
                    consumer=_REPAIR_SKILL_CONTRACT,
                    owner="README workflow shell shape",
                    owning_contract=_REPAIR_SKILL_CONTRACT,
                    path_or_command=_truncate_command(command),
                    hint=(
                        "Repair the README command so the shell parser can "
                        f"inspect it; parser error type: {type(exc).__name__}."
                    ),
                )
            )
            continue
        forbidden = sorted(_FORBIDDEN_SHELL_TOKENS.intersection(tokens))
        if forbidden:
            diagnostics.append(
                _diagnostic(
                    code="README_WORKFLOW_SHELL_SHAPE_DRIFT",
                    severity="error",
                    field="README.md shell control operator",
                    producer="README.md",
                    consumer=_REPAIR_SKILL_CONTRACT,
                    owner="README workflow shell shape",
                    owning_contract=_REPAIR_SKILL_CONTRACT,
                    path_or_command=_truncate_command(command),
                    hint=(
                        "Remove shell chaining, pipes, and redirection so each "
                        "README step has one failure envelope."
                    ),
                )
            )


def _check_static_source_contracts(
    *,
    cli_path: Path,
    runner_path: Path,
    analysis_path: Path,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
    cli_text = _read_source_text(cli_path, diagnostics=diagnostics, code="CLI_SOURCE_UNREADABLE")
    runner_text = _read_source_text(
        runner_path,
        diagnostics=diagnostics,
        code="RUNNER_SOURCE_UNREADABLE",
    )
    analysis_text = _read_source_text(
        analysis_path,
        diagnostics=diagnostics,
        code="ANALYSIS_SOURCE_UNREADABLE",
    )
    if cli_text is not None:
        for command_name in (
            "discover-contract-check",
            "discover-ts2-pass-through",
            "discover-final-report",
        ):
            if f'@app.command("{command_name}")' not in cli_text:
                diagnostics.append(
                    _diagnostic(
                        code="CLI_DISCOVERY_COMMAND_MISSING",
                        severity="error",
                        field=command_name,
                        producer="src/inventory_lab/cli.py",
                        consumer="README workflow and repair automation",
                        owner="CLI command surface",
                        owning_contract="src/inventory_lab/cli.py",
                        path_or_command=f"inventory-lab {command_name}",
                        hint=(
                            f"Expose inventory-lab {command_name} before documenting the workflow."
                        ),
                    )
                )
    if runner_text is not None:
        for token in (
            "TS2_PASS_THROUGH_GATE_NAME",
            "TS2_PASS_THROUGH_GATE_KIND",
            "TS2_PASS_THROUGH_SCENARIO",
            "TS2_PASS_THROUGH_ACTION_SHAPE",
            "TS2_PASS_THROUGH_OUTPUT_DIR",
            "TS2_PASS_THROUGH_MANIFEST_PATH",
            "TS2_PASS_THROUGH_RESOLUTION_PATH",
            "TS2_PASS_THROUGH_RESULT_PATH",
        ):
            if token not in runner_text:
                diagnostics.append(
                    _diagnostic(
                        code="TS2_PASS_THROUGH_ARTIFACT_NAME_DRIFT",
                        severity="error",
                        field=token,
                        producer="src/inventory_lab/discovery/runner.py",
                        consumer="discover-final-report and repair workflow closeout",
                        owner="TS2 pass-through artifacts",
                        owning_contract=_TS2_PASS_THROUGH_CONTRACT,
                        path_or_command="src/inventory_lab/discovery/runner.py",
                        hint=(
                            "Import TS2 pass-through gate and artifact names from the "
                            "shared discovery constants owner."
                        ),
                    )
                )
    if analysis_text is not None:
        for token in (
            "def generate_final_findings_report",
            "FINAL_FINDINGS_REPORT_JSON",
            "FINAL_FINDINGS_REPORT_MD",
            "FINAL_REPORT_DIR",
            "ts2_pass_through_manifest_relative_path",
            "blocked_artifact_contract",
            "missing_ts2_pass_through_manifest",
        ):
            if token not in analysis_text:
                diagnostics.append(
                    _diagnostic(
                        code="FINAL_REPORT_ARTIFACT_CONTRACT_DRIFT",
                        severity="error",
                        field=token,
                        producer="src/inventory_lab/discovery/analysis.py",
                        consumer="inventory-lab discover-final-report",
                        owner="Final findings report",
                        owning_contract=_DISCOVERY_CONSTANTS_PATH,
                        path_or_command="src/inventory_lab/discovery/analysis.py",
                        hint=(
                            "Import final-report and TS2 artifact paths from the "
                            "shared discovery constants owner."
                        ),
                    )
                )


def _check_deep_agents_foundation(
    repo_root: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
) -> None:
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
        path
        for path in config_paths
        if path.name not in {"permissions.yaml", "backends.yaml"}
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
            )
        )


def _extract_readme_bash_block(readme_text: str) -> str:
    if _README_WORKFLOW_HEADING not in readme_text:
        raise ValueError("missing Runnable discovery workflow heading")
    section = readme_text.split(_README_WORKFLOW_HEADING, maxsplit=1)[1]
    if _README_WORKFLOW_END_HEADING in section:
        section = section.split(_README_WORKFLOW_END_HEADING, maxsplit=1)[0]
    block_start = section.index("```bash") + len("```bash")
    block_end = section.index("```", block_start)
    return section[block_start:block_end].strip()


def _logical_bash_commands(block: str) -> list[str]:
    commands: list[str] = []
    current: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            current.append(stripped[:-1].strip())
            continue
        current.append(stripped)
        commands.append(" ".join(current))
        current = []
    if current:
        raise ValueError("bash block ended during a line continuation")
    return commands


def _shell_tokens(command: str) -> list[str]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars="|&;()<>")
    lexer.whitespace_split = True
    return list(lexer)


def _normalize_command(command: str) -> str:
    return " ".join(command.split())


def _has_command_with_parts(commands: Sequence[str], parts: Sequence[str]) -> bool:
    return any(all(part in command for part in parts) for command in commands)


def _read_source_text(
    path: Path,
    *,
    diagnostics: list[ContractCheckDiagnostic],
    code: str,
) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        diagnostics.append(
            _diagnostic(
                code=code,
                severity="error",
                field=_safe_path(path),
                producer=_safe_path(path),
                consumer="inventory-lab discover-contract-check",
                owner="Source contract",
                owning_contract=_safe_path(path),
                path_or_command=_safe_path(path),
                hint=f"Make the source file readable; parser error type: {type(exc).__name__}.",
            )
        )
        return None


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


def _truncate_command(command: str) -> str:
    normalized = _normalize_command(command)
    if len(normalized) <= 180:
        return normalized
    return normalized[:177].rstrip() + "..."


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
            "prompt markdown, task packet JSON, agent-runtime schema "
            "(legacy NAT compatibility), and OpenCode preflight"
        ),
        owner="Runtime hot-path candidate-visible contract",
        owning_contract=_RUNTIME_HOT_PATH_CONTRACT,
        path_or_command=RUNTIME_HOT_PATH_CONTRACT_NAME,
        hint=hint,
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
        owner="Phase 1 agent runtime compatibility config",
        owning_contract=_DISCOVERY_AGENT_RUNTIME_CONTRACT,
        path_or_command="agent_runtime",
        hint=hint,
    )


def _deep_agents_diag(
    code: str,
    field: str,
    path_or_command: str,
    hint: str,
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
) -> ContractCheckDiagnostic:
    resolved_impact: ContractDiagnosticClassificationImpact
    if impact is not None:
        resolved_impact = impact
    elif severity in {"error", "fatal"}:
        resolved_impact = "blocked_artifact_contract"
    else:
        resolved_impact = "none"
    return ContractCheckDiagnostic(
        **contract_diagnostic(
            code=code,
            severity=severity,
            classification_impact=resolved_impact,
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
