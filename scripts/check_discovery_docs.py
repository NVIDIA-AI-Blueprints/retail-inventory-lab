"""Discovery documentation hygiene checks.

This script enforces the discovery-subsystem documentation contract: the core
docs, configs, and modules that the discovery surface depends on must exist and
must reference each other consistently, and retired pre-discovery namespaces
must not leak back into source, configs, tests, scripts, docs, or skills.

It is intentionally narrow: it is not a substitute for full tests or human
review. It originated as the Phase 0 closeout linter and is retained as an
ongoing guardrail for the discovery docs and retired-token surface.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGETED_WORKFLOW_VALIDATION_COMMAND = (
    "uv run python -m pytest "
    "tests/regression/test_discovery_candidate_harness.py::"
    "test_deep_agents_neural_candidate_reaches_runtime_hot_path_gate -q"
)
# Docs drift checks should use TARGETED_WORKFLOW_VALIDATION_COMMAND above as
# the single source for the expanded targeted workflow command.

REQUIRED_PATHS = [
    "PLAN.md",
    "README.md",
    "docs/README.md",
    "docs/agent_governance.md",
    "docs/agent_roles_and_routing.md",
    "docs/multi-agent-architecture.md",
    "docs/config_schema.md",
    "docs/discovery_operations.md",
    "docs/researcher_ui_contract.md",
    "docs/algorithmic-discovery/discovery-subsystem.md",
    "docs/future-work.md",
    "configs/discovery",
    "configs/discovery/baseline.yaml",
    "configs/discovery/seeds/search_v1.yaml",
    "configs/discovery/seeds/validation_v1.yaml",
    "configs/discovery/seeds/hidden_promotion_v1.yaml",
    "configs/networks/test_structure_1/README.md",
    "src/inventory_lab/config/discovery.py",
    "src/inventory_lab/discovery/contract_check.py",
]

REQUIRED_TOKENS = {
    "PLAN.md": [
        "docs/algorithmic-discovery/discovery-subsystem.md",
        "scripts/check_discovery_docs.py",
        "src/inventory_lab/config/discovery.py",
        "configs/discovery/seeds/",
    ],
    "docs/agent_governance.md": [
        "configured agent runtime",
        "Deep Agents is the production runtime",
        "deny-by-default",
        "permissions cover only built-in filesystem tools",
        "custom tool must enforce",
        "Shell and MCP tools are not production discovery tools",
        "scripts/smoke_deep_agents.py",
        "scripts/run_live_deep_agents_candidate_harness_smoke.py",
        "compatibility-path diagnostics",
    ],
    "README.md": [
        "configs/discovery/",
        "artifacts/discovery",
        "discover-evaluate",
        "Discovery Loop Console",
        "Manual UI smoke evidence",
        "ui_launches/<launch_id>",
        "Discovery smoke",
        "TS1 search",
        "Trainable/checkpoint search",
        "promotion review",
        "non-ranking",
        "10 completed NN candidates",
        "TS2 pass-through",
        "final findings report",
        "completed_no_winner",
        "blocked_artifact_contract",
        "`(s,S)` outperformance is a reported",
        "repair automation continues to",
        "discover-contract-check",
        "Contract diagnostic preflight",
        "offline check of README workflow parsing",
        "artifacts/discovery/contract_checks/ts1_contract_preflight.json",
        "candidate generation or evaluator work",
        "--format human|json",
        "does not generate candidates",
        "`missing_or_invalid_field`",
        "`redacted_remediation_hint`",
        "Targeted workflow validation",
        TARGETED_WORKFLOW_VALIDATION_COMMAND,
        "no-direct-skill-access boundary",
        "Forbidden non-fixes",
        "runtime_hot_path_gate.json",
        "evaluation_diagnosis.json",
        "repair_context",
        "candidate_to_baseline_ratio",
        "gpu_synchronization_evidence",
        "ts1_neural_implementation_contract",
        "candidate_metadata_template",
        "candidate_harness_run_record",
        "candidate_workspace_summary",
        "configured-agent-runtime policy discovery",
        "Deep Agents is the production runtime",
        "legacy compatibility paths",
        "scripts/smoke_deep_agents.py",
        "scripts/run_live_deep_agents_candidate_harness_smoke.py",
    ],
    "docs/README.md": [
        "Deep Agents production boundaries",
        "historical compatibility notes",
        "Deep Agents architecture",
    ],
    "docs/agent_roles_and_routing.md": [
        "configured agent runtime",
        "Deep Agents is the production runtime",
        "historical compatibility",
        "AgentTraceRecord",
        "web tools are not production discovery",
        "DeepAgentsCandidateHarness",
    ],
    "docs/multi-agent-architecture.md": [
        "Deep Agents is the production agent runtime",
        "Legacy Compatibility Appendix",
        "deny-by-default",
        "Shell, MCP, web, and network tools are not production discovery",
        "candidate_harness_manifest",
    ],
    "docs/config_schema.md": [
        "DiscoveryConfig",
        "agent_runtime",
        "deep_agents",
        "candidate_context_role",
        "configs/discovery/seeds/search_v1.yaml",
        "Gate budgets must define timeout and memory behavior",
    ],
    "docs/discovery_operations.md": [
        "## Discovery Loop Console Operations",
        "### Artifact-Grounded Prerequisites",
        "### Audit And Runner Lifecycle",
        "### Cancellation, Resume, And Dashboard Services",
        "### Redaction And Failure Triage",
        "### Discovery Smoke",
        "### TS1 10-NN Study",
        "### Trainable/Checkpoint Search",
        "### Final Report And Promotion Review Workflow",
        "ranking-eligible baseline evidence",
        "non-ranking wiring evidence",
        "10 completed NN candidates",
        "TS2 pass-through",
        "final findings report",
        "completed_no_winner",
        "`(s,S)` outperformance is a required reported metric",
        "unavailable one-candidate promotion-review selection is not a repairable command",
        "discover-contract-check",
        "Contract Diagnostic Preflight",
        "stays static and offline",
        "artifacts/discovery/contract_checks/ts1_contract_preflight.json",
        "Passing preflight example",
        "Warning preflight example",
        "Hard-error preflight example",
        "--format human|json",
        "does not invoke agent runtimes or candidate harnesses",
        "replace final report evidence",
        "redacted_remediation_hint",
        "Targeted Generated-Candidate Workflow Validation",
        TARGETED_WORKFLOW_VALIDATION_COMMAND,
        "no-direct-skill-access boundary",
        "Forbidden non-fixes",
        "runtime_hot_path_gate.json",
        "evaluation_diagnosis.json",
        "repair_context",
        "candidate_to_baseline_ratio",
        "gpu_synchronization_evidence",
        "ts1_neural_implementation_contract",
        "candidate_metadata_template",
        "candidate_harness_run_record",
        "candidate_workspace_summary",
        "configured-agent-runtime",
        "scripts/smoke_deep_agents.py",
        "scripts/run_live_deep_agents_candidate_harness_smoke.py",
    ],
    "docs/researcher_ui_contract.md": [
        "baseline/baseline_evidence_pack.json",
        "Discovery Loop Console",
        "Step readiness is artifact-grounded",
        "ui_launch_latest_state",
        "service_health",
        "ui_human_decision_confirmation",
        "ranking_eligible",
        "candidate_context_role",
        "requires_agent_runtime",
        "agent_runtime",
        "candidate_workspace_summary",
    ],
    "docs/algorithmic-discovery/discovery-subsystem.md": [
        "## Execution Isolation",
        "### Common Random Numbers",
        "## Revised 10-NN Study Contract",
        "Default TS1 evaluator budgets",
        "targets exactly 10 completed",
        "TS2 pass-through applies to every TS1-passing NN candidate",
        "final findings report",
        "completed_no_winner",
        "uv run python scripts/check_discovery_docs.py",
        "they journal NN candidate count",
        "## Contract Diagnostic Preflight",
        "discover-contract-check",
        "Default behavior is offline and cheap",
        "Exit-code semantics",
        "`classification_impact`",
        "### Contract Ownership Map",
        "artifacts/discovery/contract_checks/ts1_contract_preflight.json",
        "preflight_report_path",
        "diagnostic count",
        "hard-error status",
        "next action",
        "replace final report evidence",
        "README runnable workflow command parsing",
        "Discovery config target and 10-NN count",
        "Prompt and task-packet expected outputs",
        "Runtime-neutral candidate workspace outputs",
        "TS2 pass-through artifacts",
        "Final report blocked inputs",
        "Blocked classification diagnostics",
        "Targeted generated-candidate workflow slice",
        "Targeted Workflow Validation Slice",
        TARGETED_WORKFLOW_VALIDATION_COMMAND,
        "no-direct-skill-access boundary",
        "Forbidden non-fixes",
        "runtime_hot_path_gate.json",
        "evaluation_diagnosis.json",
        "repair_context",
        "candidate_to_baseline_ratio",
        "gpu_synchronization_evidence",
        "ts1_neural_implementation_contract",
        "candidate_metadata_template",
        "candidate_harness_run_record",
        "candidate_workspace_summary",
    ],
    ".cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md": [
        "## Workflow Outcome Contract",
        'Success is not "all README commands exited zero."',
        "10 completed TS1 neural-network candidates",
        "TS2 pass-through evidence for every TS1-passing NN candidate",
        "durable final findings report",
        "completed_no_winner",
        "blocked_artifact_contract",
        "Do not launch `terminal-error-fix` for `completed_no_winner`",
        "nn_candidate_count_observed",
        "ts1_completion_observed",
        "ts2_pass_through_completed",
        "final_report_located",
        "result_classified",
        "optional_promotion_path_unavailable",
        "discover-final-report",
        "discover-contract-check",
        "offline preflight",
        "diagnostic aid only",
        "preflight_completed",
        "preflight_report_path",
        "diagnostic_count",
        "hard_error",
        "next_action",
        "delegate_repair",
        "blocked_artifact_contract",
    ],
    ".cursor/skills/terminal-error-fix/SKILL.md": [
        "preflight_report_path",
        "preflight_diagnostics",
        "preflight_next_action",
        "discover-contract-check",
        "delegate_repair",
        "blocked_artifact_contract",
    ],
    "src/inventory_lab/cli.py": [
        '@app.command("discover-contract-check")',
        "ContractCheckRunDirOpt",
        "ContractCheckOutputOpt",
        "ContractCheckFormatOpt",
        "report_to_human",
        "report_to_json",
    ],
    ".claude/commands/run-discovery-workflow-and-resolve-errors.md": [
        ".cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md",
        "authoritative workflow body",
        "final findings report contract",
    ],
}

RETIRED_TOKENS = [
    "configs/evolution/",
    "src/inventory_lab/evolution/",
    "artifacts/evolution/",
    "evolve-evaluate",
]

NO_RETIRED_TOKEN_TARGETS = [
    "README.md",
    "docs/README.md",
    "docs/config_schema.md",
    "src",
    "configs",
    "tests",
    "scripts",
    "docs",
    ".cursor/skills",
]

ALLOWED_RETIRED_TOKEN_FILES = {
    "scripts/check_discovery_docs.py",
    "docs/algorithmic-discovery/discovery-subsystem.md",
    ".cursor/skills/code-review/SKILL.md",
}

DOC_AUTHORITY_TARGETS = [
    "README.md",
    "docs/discovery_operations.md",
    "docs/researcher_ui_contract.md",
]

FORBIDDEN_DOC_CLAIMS = [
    "UI can approve candidates",
    "UI approves candidates",
    "dashboard launches establish promotion readiness",
    "UI audits establish promotion readiness",
    "audit records establish promotion readiness",
    "unattended automation can accept a champion",
    "unattended automation may accept a champion",
    "captured stdout is promotion-selection truth",
    "the UI may hide blockers",
    "the UI can hide blockers",
]

FORBIDDEN_WORKFLOW_DRIFT = {
    "README.md": [
        "Configured default is 100 candidates",
        "--max-candidates 100",
        "--max-candidates 101",
        "single artifact-backed finalist",
        "One selected eligible finalist",
        "TS2 finalist stress",
        "completes green",
    ],
    "docs/discovery_operations.md": [
        "Default discovery budget is 100 candidates",
        "--max-candidates 100",
        "--max-candidates 101",
        "One selected eligible finalist",
        "TS2 finalist stress",
    ],
    ".cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md": [
        ("If every step in the resolved sequence exits zero in a single attempt, go to Step 6."),
        "When the full sequence exits zero in one attempt, report to the user:",
    ],
    ".claude/commands/run-discovery-workflow-and-repair-errors.md": [
        "completes green",
    ],
    ".claude/commands/run-discovery-workflow-and-resolve-errors.md": [
        "completes green",
    ],
}

FORBIDDEN_AGENT_RUNTIME_AUTHORITY = {
    "docs/agent_governance.md": [
        "to probe the configured NAT model profiles",
        "For OpenCode path checks",
        "NeMo Agent Toolkit may orchestrate",
        "legacy production paths",
        "forthcoming",
    ],
    "docs/agent_roles_and_routing.md": [
        "Agent workflows must run through NeMo Agent Toolkit",
        "Use NeMo Agent Toolkit as the required orchestration layer",
        "OpenCode is the configured coding boundary",
        "NAT may plan candidates",
        "legacy compatibility runtime",
    ],
    "docs/multi-agent-architecture.md": [
        "## Target NAT Architecture",
        "NAT is the mandatory offline orchestration layer",
        "NAT dependency is required for discovery agent commands",
        "NAT/OpenCode boundaries, and fail-closed rules",
        "legacy production path remains NAT",
    ],
    "docs/discovery_operations.md": [
        "NAT/OpenCode-backed cards fail closed before spawn",
        "before launching any live NAT/OpenCode generation",
        "For NAT/OpenCode-backed evidence",
        "does not invoke NAT/OpenCode",
    ],
    "README.md": [
        "Run NAT-orchestrated multi-agent policy discovery",
        "NeMo Agent Toolkit (NAT) is the required orchestration layer",
        "NAT technical architecture appendix",
        "used by the planned candidate harness",
        "NAT remains the legacy compatibility runtime",
        "OpenCode-authored code",
    ],
    "docs/README.md": [
        "and NAT/OpenCode boundaries",
        "NAT technical architecture appendix",
    ],
}

CONTRACT_PREFLIGHT_TARGETS = [
    "README.md",
    "docs/discovery_operations.md",
    "docs/algorithmic-discovery/discovery-subsystem.md",
    ".cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md",
]

CONTRACT_PREFLIGHT_TOKENS = [
    "discover-contract-check",
    "offline",
    "diagnostic",
    "does not replace",
]

CONTRACT_DIAGNOSTIC_FIELD_TOKENS = [
    "code",
    "severity",
    "classification_impact",
    "missing_or_invalid_field",
    "producer",
    "consumer",
    "owning_contract",
    "path_or_command",
    "redacted_remediation_hint",
]

PREFLIGHT_REPORT_PATH = "artifacts/discovery/contract_checks/ts1_contract_preflight.json"
PREFLIGHT_COMMAND_TOKEN = "uv run inventory-lab discover-contract-check"
LONG_DISCOVERY_COMMAND_TOKENS = [
    "uv run inventory-lab discover-review",
    "uv run inventory-lab discover-evaluate",
    "uv run inventory-lab discover-baseline",
    "uv run inventory-lab discover-suggest",
    "uv run inventory-lab discover-plan-candidates",
    "uv run inventory-lab discover-implement-candidate",
    "uv run inventory-lab discover-trainable-checkpoint",
    "uv run inventory-lab discover-run",
    "uv run inventory-lab discover-ts2-pass-through",
    "uv run inventory-lab discover-promote",
    "uv run inventory-lab discover-final-report",
]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _iter_text_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return [
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix in {".md", ".py", ".yaml", ".yml", ".txt"}
    ]


def _readme_runnable_workflow_block() -> str:
    readme = _read_text(ROOT / "README.md")
    section = readme.split("### Runnable discovery workflow", maxsplit=1)[1]
    section = section.split("### Trainable checkpoint tier", maxsplit=1)[0]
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
        raise ValueError("runnable workflow ended during a line continuation")
    return commands


def main() -> int:
    failures: list[str] = []

    for relative in REQUIRED_PATHS:
        path = ROOT / relative
        if not path.exists():
            failures.append(f"missing required path: {relative}")

    for relative, tokens in REQUIRED_TOKENS.items():
        path = ROOT / relative
        if not path.exists():
            continue
        text = _read_text(path)
        for token in tokens:
            if token not in text:
                failures.append(f"{relative} is missing required token: {token}")

    for relative in NO_RETIRED_TOKEN_TARGETS:
        path = ROOT / relative
        if not path.exists():
            continue
        for text_file in _iter_text_files(path):
            if text_file.relative_to(ROOT).as_posix() in ALLOWED_RETIRED_TOKEN_FILES:
                continue
            text = _read_text(text_file)
            for token in RETIRED_TOKENS:
                if token in text:
                    failures.append(
                        f"{text_file.relative_to(ROOT)} contains retired "
                        f"implementation token: {token}"
                    )

    for relative in DOC_AUTHORITY_TARGETS:
        path = ROOT / relative
        if not path.exists():
            continue
        text = _read_text(path)
        lowered = text.lower()
        for claim in FORBIDDEN_DOC_CLAIMS:
            if claim.lower() in lowered:
                failures.append(f"{relative} contains forbidden UI authority claim: {claim}")

    for relative, tokens in FORBIDDEN_WORKFLOW_DRIFT.items():
        path = ROOT / relative
        if not path.exists():
            continue
        text = _read_text(path)
        for token in tokens:
            if token in text:
                failures.append(f"{relative} contains retired workflow contract token: {token}")

    for relative, tokens in FORBIDDEN_AGENT_RUNTIME_AUTHORITY.items():
        path = ROOT / relative
        if not path.exists():
            continue
        text = _read_text(path)
        for token in tokens:
            if token in text:
                failures.append(f"{relative} contains stale agent-runtime authority: {token}")

    for relative in CONTRACT_PREFLIGHT_TARGETS:
        path = ROOT / relative
        if not path.exists():
            continue
        text = _read_text(path)
        for token in CONTRACT_PREFLIGHT_TOKENS:
            if token not in text:
                failures.append(
                    f"{relative} is missing discover-contract-check contract token: {token}"
                )

    for relative in (
        "README.md",
        "docs/discovery_operations.md",
        "docs/algorithmic-discovery/discovery-subsystem.md",
    ):
        path = ROOT / relative
        if not path.exists():
            continue
        text = _read_text(path)
        for token in CONTRACT_DIAGNOSTIC_FIELD_TOKENS:
            if token not in text:
                failures.append(f"{relative} is missing diagnostic schema field: {token}")

    try:
        commands = _logical_bash_commands(_readme_runnable_workflow_block())
    except (IndexError, ValueError) as exc:
        failures.append(f"README runnable workflow could not be parsed: {type(exc).__name__}")
    else:
        preflight_indexes = [
            index for index, command in enumerate(commands) if PREFLIGHT_COMMAND_TOKEN in command
        ]
        if not preflight_indexes:
            failures.append("README runnable workflow is missing discover-contract-check")
        else:
            preflight_index = preflight_indexes[0]
            preflight_command = commands[preflight_index]
            if "configs/discovery/baseline.yaml" not in preflight_command:
                failures.append("README discover-contract-check does not use baseline config")
            if PREFLIGHT_REPORT_PATH not in preflight_command:
                failures.append(
                    "README discover-contract-check is missing canonical JSON report path"
                )
            for token in LONG_DISCOVERY_COMMAND_TOKENS:
                long_indexes = [index for index, command in enumerate(commands) if token in command]
                if long_indexes and preflight_index > min(long_indexes):
                    failures.append(f"README discover-contract-check must appear before {token}")

    if failures:
        print("Discovery doc checks failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("Discovery doc checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
