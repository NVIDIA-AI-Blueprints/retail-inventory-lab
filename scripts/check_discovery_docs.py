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
REPAIR_ATTEMPT_REPORT_TOKEN = "artifacts/run_single_loop/repair_attempt_<n>.json"
TARGETED_REPRODUCTION_RESULT_TOKEN = "TARGETED_REPRODUCTION_RESULT"
# Docs drift checks should use TARGETED_WORKFLOW_VALIDATION_COMMAND above as
# the single source for the expanded targeted workflow command.

REQUIRED_PATHS = [
    "PLAN.md",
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
        "validator precision",
        "owning contract",
        "simulator, seed, redaction, GPU, and candidate-isolation boundaries",
        "allowed-case regression",
        "nearby forbidden-case regression",
    ],
    "docs/agent_roles_and_routing.md": [
        "configured agent runtime",
        "Deep Agents is the production runtime",
        "AgentTraceRecord",
        "web tools are not production discovery",
        "DeepAgentsCandidateHarness",
    ],
    "docs/multi-agent-architecture.md": [
        "Deep Agents is the production agent runtime",
        "Deep Agents Validation Appendix",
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
        "### TS1 Configured-NN Study",
        "### Trainable/Checkpoint Search",
        "### Final Report And Promotion Review Workflow",
        "ranking-eligible baseline evidence",
        "non-ranking wiring evidence",
        "configured completed NN candidates",
        "TS2 pass-through",
        "final findings report",
        "completed_no_winner",
        "`(s,S)` outperformance is a required reported metric",
        "unavailable one-candidate promotion-review selection is not a repairable command",
        REPAIR_ATTEMPT_REPORT_TOKEN,
        TARGETED_REPRODUCTION_RESULT_TOKEN,
        "durable JSON repair report is the authoritative",
        "chat-text machine-readable block is advisory",
        "bounded recovery request",
        "heartbeat/deadline",
        "The parent owns the full clean workflow",
        "nearby forbidden-case regression",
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
        "## Revised Configured-NN Study Contract",
        "Default TS1 evaluator budgets",
        "workflow.target_nn_candidates",
        "TS2 pass-through applies to every TS1-passing NN candidate",
        "final findings report",
        "completed_no_winner",
        "uv run python scripts/check_discovery_docs.py",
        "they journal NN candidate count",
        REPAIR_ATTEMPT_REPORT_TOKEN,
        "targeted reproductions",
        "parent owns the full clean `discover-workflow-once` rerun",
        "nearby forbidden-case regression",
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
        "Discovery config target and configured NN count",
        "Workflow success and preflight output path",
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
    ".cursor/skills/terminal-error-fix/SKILL.md": [
        "preflight_report_path",
        "preflight_diagnostics",
        "preflight_next_action",
        "repair_action=delegate_repair",
        "repair_report_path",
        TARGETED_REPRODUCTION_RESULT_TOKEN,
        "durable repair report JSON is the authoritative",
        "chat-text machine-readable block is advisory",
        "artifact_success_contract",
        "discover-contract-check",
        "delegate_repair",
        "clean_regenerate",
        "manual_review",
        "blocked_artifact_contract",
    ],
    ".cursor/skills/run-single-loop/SKILL.md": [
        "artifact success audit",
        "final_report/final_findings_report.json",
        "NNStudyProgress.target_satisfied",
        "repair_report_path",
        TARGETED_REPRODUCTION_RESULT_TOKEN,
        "Parse the durable\n   JSON repair report first",
        "chat-text machine-readable block as advisory",
        "one\n   bounded recovery",
        "validator precision",
        "nearby forbidden-case regression",
    ],
    "src/inventory_lab/cli.py": [
        '@app.command("discover-contract-check")',
        '@app.command("discover-workflow-once")',
        '@app.command("discover-until-winner")',
        "ContractCheckRunDirOpt",
        "ContractCheckOutputOpt",
        "ContractCheckFormatOpt",
        "report_to_human",
        "report_to_json",
    ],
    ".claude/commands/run-discovery-workflow-and-resolve-errors.md": [
        ".cursor/skills/run-single-loop/SKILL.md",
        "authoritative workflow body",
        "Do not duplicate the workflow here",
    ],
}

RETIRED_TOKENS = [
    "configs/evolution/",
    "src/inventory_lab/evolution/",
    "artifacts/evolution/",
    "evolve-evaluate",
]

NO_RETIRED_TOKEN_TARGETS = [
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
    "docs/discovery_operations.md": [
        "Default discovery budget is 100 candidates",
        "--max-candidates 100",
        "--max-candidates 101",
        "One selected eligible finalist",
        "TS2 finalist stress",
        "RERUN_RESULT",
    ],
    ".cursor/skills/run-single-loop/SKILL.md": [
        "RERUN_RESULT",
    ],
    ".cursor/skills/terminal-error-fix/SKILL.md": [
        "RERUN_RESULT",
    ],
    ".claude/commands/run-discovery-workflow-and-resolve-errors.md": [
        "completes green",
    ],
}

FORBIDDEN_AGENT_RUNTIME_AUTHORITY = {
    "docs/agent_governance.md": [
        "planned agent runtime",
        "forthcoming",
    ],
    "docs/agent_roles_and_routing.md": [
        "external candidate CLI is the configured coding boundary",
        "agent workflows may use a retired runtime",
    ],
    "docs/multi-agent-architecture.md": [
        "retired runtime dependency is required for discovery agent commands",
        "external candidate CLI remains the production path",
    ],
    "docs/discovery_operations.md": [
        "retired runtime cards fail closed before spawn",
        "before launching any retired runtime generation",
    ],
}

CONTRACT_PREFLIGHT_TARGETS = [
    "docs/discovery_operations.md",
    "docs/algorithmic-discovery/discovery-subsystem.md",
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


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _iter_text_files(path: Path) -> list[Path]:
    if path.is_file():
        if path.name == "README.md":
            return []
        return [path]
    return [
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file()
        and candidate.name != "README.md"
        and candidate.suffix in {".md", ".py", ".yaml", ".yml", ".txt"}
    ]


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

    if failures:
        print("Discovery doc checks failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("Discovery doc checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
