import re
import runpy
import shlex
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GOVERNANCE_DOC = REPO_ROOT / "docs" / "agent_governance.md"
IMPLEMENTATION_NOTES = REPO_ROOT / "implementation-notes.html"
README = REPO_ROOT / "README.md"
ROOT_STUBS = [REPO_ROOT / "CLAUDE.md", REPO_ROOT / "AGENTS.md"]
PREFLIGHT_REPORT_PATH = "artifacts/discovery/contract_checks/ts1_contract_preflight.json"
TARGETED_WORKFLOW_VALIDATION_COMMAND = (
    "uv run python -m pytest "
    "tests/regression/test_discovery_implement_candidate.py::"
    "test_fixture_opencode_neural_candidate_reaches_runtime_hot_path_gate "
    "tests/regression/test_discovery_implement_candidate.py::"
    "test_fixture_opencode_runtime_ratio_failure_writes_repair_context -q"
)


def _skill(name: str) -> Path:
    return REPO_ROOT / ".cursor" / "skills" / name / "SKILL.md"


WORKFLOW_SKILLS = {
    "start-phase": _skill("start-phase"),
    "finish-phase": _skill("finish-phase"),
    "verify-env": _skill("verify-env"),
    "code-review": _skill("code-review"),
    "code-fix": _skill("code-fix"),
    "terminal-error-fix": _skill("terminal-error-fix"),
    "run-discovery-workflow-and-repair-errors": _skill("run-discovery-workflow-and-repair-errors"),
}


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _doc_check_targeted_workflow_validation_command() -> str:
    namespace = runpy.run_path(str(REPO_ROOT / "scripts" / "check_discovery_docs.py"))
    command = namespace["TARGETED_WORKFLOW_VALIDATION_COMMAND"]
    assert isinstance(command, str)
    return command


def _line_count(path: Path) -> int:
    return len(_text(path).splitlines())


def _runnable_discovery_section() -> str:
    return (
        _text(README)
        .split("### Runnable discovery workflow", maxsplit=1)[1]
        .split(
            "### Trainable checkpoint tier",
            maxsplit=1,
        )[0]
    )


def _automated_repair_block() -> str:
    section = _runnable_discovery_section()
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

    assert not current, "automated repair block ended during a line continuation"
    return commands


def _shell_tokens(command: str) -> list[str]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars="|&;()<>")
    lexer.whitespace_split = True
    return list(lexer)


def _allowed_assignment(command: str) -> re.Match[str] | None:
    return re.fullmatch(
        r"(DISCOVERY_TASK_PACKET|DISCOVERY_FINALIST_CANDIDATE_REF|DISCOVERY_CANDIDATE_NODE_ID)=\$\((.+)\)",
        command,
    )


def test_root_agent_files_are_short_stubs() -> None:
    governance = _text(GOVERNANCE_DOC)
    assert "# Agent Governance" in governance
    assert "## What Must Always Be True" in governance
    assert "## Codex GPU Access Rules" in governance

    for stub in ROOT_STUBS:
        content = _text(stub)
        assert _line_count(stub) <= 25
        assert "docs/agent_governance.md" in content
        assert "Do not add shared governance content here" in content
        assert "## What Must Always Be True" not in content
        assert "## Canonical Architecture" not in content
        assert "## Environment Verification" not in content


def test_deep_agents_target_runtime_governance_is_explicit() -> None:
    governance = _text(GOVERNANCE_DOC)
    routing = _text(REPO_ROOT / "docs" / "agent_roles_and_routing.md")
    architecture = _text(REPO_ROOT / "docs" / "multi-agent-architecture.md")
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")
    readme = _text(README)

    for content in (governance, routing, architecture, readme):
        assert "Deep Agents is the approved migration target" in content
        assert "legacy" in content

    assert "configured agent runtime" in governance
    assert "deny-by-default" in governance
    assert "permissions cover only built-in filesystem tools" in governance
    assert "custom tool must enforce" in governance
    assert "Shell and MCP tools are not production discovery tools" in governance
    assert "scripts/smoke_deep_agents.py" in governance
    assert "Deep Agents candidate-harness smoke" in governance
    assert "forthcoming" in governance
    assert "legacy model-profile probe" in governance

    assert "runtime-neutral contracts" in routing
    assert "AgentTraceRecord" in routing
    assert "web tools are not production discovery" in routing
    assert "Legacy NAT Compatibility Architecture" in architecture
    assert "repo-owned custom tool" in architecture
    assert "configured-agent-runtime evidence" in operations
    assert "configured-agent-runtime policy discovery" in readme


def test_deep_agents_migration_guardrails_reject_stale_authority_wording() -> None:
    namespace = runpy.run_path(str(REPO_ROOT / "scripts" / "check_discovery_docs.py"))
    forbidden = namespace["FORBIDDEN_AGENT_RUNTIME_AUTHORITY"]
    assert isinstance(forbidden, dict)

    expected = {
        "docs/agent_governance.md": "to probe the configured NAT model profiles",
        "docs/agent_roles_and_routing.md": (
            "Agent workflows must run through NeMo Agent Toolkit"
        ),
        "docs/multi-agent-architecture.md": "NAT is the mandatory offline orchestration layer",
        "docs/discovery_operations.md": "NAT/OpenCode-backed cards fail closed before spawn",
        "README.md": "Run NAT-orchestrated multi-agent policy discovery",
        "docs/README.md": "NAT technical architecture appendix",
    }

    for relative, token in expected.items():
        assert token in forbidden[relative]
        assert token not in _text(REPO_ROOT / relative)


def test_claude_commands_delegate_to_shared_skills() -> None:
    for command_name, skill_path in WORKFLOW_SKILLS.items():
        command_path = REPO_ROOT / ".claude" / "commands" / f"{command_name}.md"
        command_text = _text(command_path)
        skill_reference = f".cursor/skills/{command_name}/SKILL.md"

        assert skill_path.exists()
        assert _line_count(command_path) <= 10
        assert skill_reference in command_text
        assert "authoritative workflow body" in command_text
        assert "Do not duplicate the workflow here" in command_text


def test_resolve_errors_command_alias_delegates_to_repair_skill() -> None:
    command_path = (
        REPO_ROOT / ".claude" / "commands" / "run-discovery-workflow-and-resolve-errors.md"
    )
    command_text = _text(command_path)

    assert _line_count(command_path) <= 10
    assert ".cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md" in command_text
    assert "authoritative workflow body" in command_text
    assert "final findings report contract" in command_text
    assert "Do not duplicate the workflow here" in command_text


def test_repo_skills_reference_canonical_governance() -> None:
    skill_paths = sorted((REPO_ROOT / ".cursor" / "skills").glob("*/SKILL.md"))
    assert skill_paths

    for skill_path in skill_paths:
        content = _text(skill_path)
        assert "CLAUDE.md" not in content
        assert "AGENTS.md" not in content
        assert "docs/agent_governance.md" in content


def test_readme_runnable_discovery_commands_avoid_placeholders() -> None:
    block = _automated_repair_block()

    assert "path/to/candidate.py" not in block
    assert "task_packet_id" not in block
    assert "candidate_node_id" not in block
    assert "checkpoint_backed_candidate_ref" not in block
    assert "<candidate_id>" not in block
    assert "$(ls" not in _text(README)
    assert "| head" not in _text(README)
    assert "builtin:no_order" in block
    assert "discover-contract-check" in block
    assert PREFLIGHT_REPORT_PATH in block
    assert "DISCOVERY_TASK_PACKET" in block
    assert "print(packets[0].name)" in block
    assert "DISCOVERY_FINALIST_CANDIDATE_REF" in block
    assert "--eligibility ts2-finalist" in block
    assert "--format candidate-ref" in block
    assert "DISCOVERY_CANDIDATE_NODE_ID" in block
    assert "--max-candidates 10" in block
    assert "--max-candidates 100" not in block
    assert "--max-candidates 101" not in block


def test_readme_contract_preflight_precedes_candidate_and_evaluator_work() -> None:
    commands = _logical_bash_commands(_automated_repair_block())
    preflight_index = next(
        index
        for index, command in enumerate(commands)
        if "uv run inventory-lab discover-contract-check" in command
    )
    preflight_command = commands[preflight_index]

    assert "configs/discovery/baseline.yaml" in preflight_command
    assert PREFLIGHT_REPORT_PATH in preflight_command

    for token in (
        "uv run inventory-lab discover-review",
        "uv run inventory-lab discover-evaluate",
        "uv run inventory-lab discover-baseline",
        "uv run inventory-lab discover-suggest",
        "uv run inventory-lab discover-plan-candidates",
        "uv run inventory-lab discover-implement-candidate",
        "uv run inventory-lab discover-trainable-checkpoint",
        "uv run inventory-lab discover-run",
        "uv run inventory-lab discover-ts2-pass-through",
        "uv run inventory-lab discover-final-report",
    ):
        first_index = next(index for index, command in enumerate(commands) if token in command)
        assert preflight_index < first_index


def test_readme_automated_repair_block_is_shell_safe() -> None:
    commands = _logical_bash_commands(_automated_repair_block())
    joined = "\n".join(commands)
    assignment_commands = {
        command.split("=", maxsplit=1)[0]
        for command in commands
        if _allowed_assignment(command) is not None
    }

    assert "artifacts/discovery/ts1_run/context/context_pack.json" in joined
    assert "artifacts/discovery/ts1_run/analysis_evidence/analysis_evidence_pack.json" in joined
    assert assignment_commands == {
        "DISCOVERY_TASK_PACKET",
        "DISCOVERY_FINALIST_CANDIDATE_REF",
        "DISCOVERY_CANDIDATE_NODE_ID",
    }

    forbidden_tokens = {"|", "||", "&&", ";", "<", ">", ">>"}
    for command in commands:
        assignment = _allowed_assignment(command)
        if "$(" in command:
            assert assignment is not None, command
        tokens = _shell_tokens(command if assignment is None else assignment.group(2))
        assert not (forbidden_tokens & set(tokens)), command


def test_run_discovery_repair_skill_resolves_all_executable_readme_steps() -> None:
    skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])

    assert "### Runnable discovery workflow" in skill
    assert "EVERY executable statement" in skill
    assert "Do not filter by command prefix" in skill
    assert "DISCOVERY_TASK_PACKET" in skill
    assert "context/context_pack.json" in skill
    assert "analysis_evidence/analysis_evidence_pack.json" in skill
    assert "Run one resolved step per Shell call" in skill
    assert "Do not chain README steps" in skill
    assert "discover-contract-check" in skill
    assert PREFLIGHT_REPORT_PATH in skill
    assert "substitute the literal captured value" in skill
    assert "discover-trainable-checkpoint" in skill
    assert "discover-ts2-pass-through" in skill
    assert "discover-final-report" in skill
    assert "optional promotion-path" in skill
    assert "recovery described in Step 3b" in skill


def test_discovery_workflow_docs_define_revised_10_nn_success_contract() -> None:
    readme = _text(README)
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")
    subsystem = _text(REPO_ROOT / "docs" / "algorithmic-discovery" / "discovery-subsystem.md")
    skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])

    for text in (readme, operations, subsystem, skill):
        assert "10" in text
        assert "TS2 pass-through" in text
        assert "final findings report" in text
        assert "completed_no_winner" in text
        assert "completed_no_ts1_passers" in text
        assert "completed_no_ts2_passers" in text

    assert "`(s,S)` outperformance is a reported" in readme
    assert "`(s,S)` outperformance is a required reported metric" in operations
    assert "TS1 workflow completion is independent of `(s,S)` outperformance" in subsystem
    assert 'Success is not "all README commands exited zero."' in skill
    assert "Do not launch `terminal-error-fix` for `completed_no_winner`" in skill
    assert "optional_promotion_path_unavailable" in skill
    assert "repair automation continues to" in readme
    assert "`discover-final-report`" in readme
    assert "### Live 10-NN Operator Expectations" in readme
    assert "OpenCode" in readme
    assert "final_report/final_findings_report.json" in readme
    assert "unavailable one-candidate promotion-review selection is not a repairable" in operations
    assert "### Live 10-NN Operator Expectations" in operations
    assert "blocked_environment" in operations
    assert "Do not lower production TS1, TS2, or promotion gates" in operations
    assert "One-candidate selector failures on optional promotion" in subsystem
    assert "### Operator Runbook Expectations" in subsystem
    assert "missing OpenCode" in subsystem

    forbidden = [
        "Configured default is 100 candidates",
        "Default discovery budget is 100 candidates",
        "--max-candidates 100",
        "--max-candidates 101",
        "TS2 finalist stress",
        "completes green",
    ]
    for token in forbidden:
        assert token not in readme
        assert token not in operations

    assert "When the full sequence exits zero in one attempt, report to the user:" not in skill


def test_discovery_contract_check_preflight_docs_are_consistent() -> None:
    readme = _text(README)
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")
    subsystem = _text(REPO_ROOT / "docs" / "algorithmic-discovery" / "discovery-subsystem.md")
    skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])

    for text in (readme, operations, subsystem, skill):
        assert "discover-contract-check" in text
        assert "offline" in text
        assert "diagnostic" in text
        assert "does not replace" in text

    for text in (readme, operations, subsystem):
        assert "--run-dir" in text
        assert "--output" in text
        assert "Exit" in text or "exit" in text
        assert "`0`" in text
        assert "`1`" in text
        assert "`2`" in text
        assert "`3`" in text
        assert "hidden seed" in text or "hidden-seed" in text
        assert "credential" in text

    assert "Default behavior is offline and cheap" in subsystem
    assert "stays static and offline" in operations
    assert "offline check of README workflow parsing" in readme
    assert "--format human|json" in readme
    assert "--format human|json" in operations
    assert "does not replace the README sequence" in skill
    assert PREFLIGHT_REPORT_PATH in readme
    assert PREFLIGHT_REPORT_PATH in operations
    assert PREFLIGHT_REPORT_PATH in subsystem
    assert "Passing preflight example" in operations
    assert "Warning preflight example" in operations
    assert "Hard-error preflight example" in operations
    assert "preflight_report_path" in skill
    assert "diagnostic_count" in skill
    assert "hard_error" in skill
    assert "next_action" in skill
    assert "Do not run candidate generation" in skill
    assert "diagnostics explain contract blockers" in skill


def test_discovery_contract_diagnostic_schema_and_owner_map_are_documented() -> None:
    subsystem = _text(REPO_ROOT / "docs" / "algorithmic-discovery" / "discovery-subsystem.md")

    for field in (
        "`code`",
        "`severity`",
        "`classification_impact`",
        "`missing_or_invalid_field`",
        "`producer`",
        "`consumer`",
        "`owning_contract`",
        "`path_or_command`",
        "`redacted_remediation_hint`",
    ):
        assert field in subsystem

    for surface in (
        "README runnable workflow command parsing",
        "Discovery config target and 10-NN count",
        "Prompt and task-packet expected outputs",
        "OpenCode required prompt and workspace outputs",
        "TS2 pass-through artifacts",
        "Final report blocked inputs",
        "Blocked classification diagnostics",
    ):
        assert surface in subsystem

    assert "src/inventory_lab/discovery/opencode_contract.py" in subsystem
    assert "src/inventory_lab/discovery/contract_check.py" in subsystem
    assert "src/inventory_lab/config/discovery.py" in subsystem
    assert "src/inventory_lab/discovery/analysis.py" in subsystem
    assert "without printing hidden seed IDs" in subsystem
    assert "credentials" in subsystem


def test_phase6_operator_runbook_documents_targeted_workflow_validation() -> None:
    readme = _text(README)
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")
    subsystem = _text(REPO_ROOT / "docs" / "algorithmic-discovery" / "discovery-subsystem.md")
    doc_check_command = _doc_check_targeted_workflow_validation_command()

    assert doc_check_command == TARGETED_WORKFLOW_VALIDATION_COMMAND

    for text in (readme, operations, subsystem):
        assert TARGETED_WORKFLOW_VALIDATION_COMMAND in text

    for text in (readme, operations, subsystem):
        normalized = " ".join(text.lower().split())
        assert "runtime_hot_path_gate.json" in text
        assert "evaluation_diagnosis.json" in text
        assert "repair_context" in text
        assert "candidate_to_baseline_ratio" in text
        assert "max_act_time_ratio" in text
        assert "gpu_synchronization_evidence" in text
        assert "candidate_source_path" in text
        assert "owning_contract" in text
        assert "ts1_neural_implementation_contract" in text
        assert "candidate_metadata_template" in text
        assert "OpenCodeRunRecord" in text
        assert "CandidateWorkspaceOutputSummary" in text
        assert "no-direct-skill-access boundary" in text
        assert "Forbidden non-fixes" in text or "forbidden non-fixes" in text
        assert "live nat/opencode generation" in normalized
        assert "TS2 stress" in text
        assert "promotion review" in text

    assert "Targeted generated-candidate workflow slice" in subsystem
    assert "Targeted Workflow Validation Slice" in subsystem


def test_discovery_repair_skills_share_structured_failure_context_contract() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])

    assert "CommandFailureContext" in run_skill
    assert "authoritative failure input" in run_skill
    assert "workflow_run_id" in run_skill
    assert "command_log_path" in run_skill
    assert "validation_budget: parent_workflow_single_failure" in run_skill
    assert "preflight_diagnostics" in run_skill
    assert "preflight_next_action" in run_skill
    assert (
        "Require it to rerun the failing command from `CommandFailureContext.command`" in run_skill
    )
    assert "`ROOT_CAUSE`, `FILES_CHANGED`, `REGRESSION`, `VALIDATION_COMMANDS`" in run_skill

    assert "CommandFailureContext" in fix_skill
    assert "Prefer `CommandFailureContext` when present" in fix_skill
    assert "Parent Workflow Mode" in fix_skill
    assert "command_log_path" in fix_skill
    assert "preflight_diagnostics" in fix_skill
    assert "preflight_next_action" in fix_skill
    assert "do not scan Cursor terminals" in fix_skill
    assert "ROOT_CAUSE:" in fix_skill
    assert "GIT_ACTIONS: none" in fix_skill


def test_discovery_repair_context_exposes_redacted_phase4_evidence() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")

    for content in (run_skill, fix_skill, operations):
        assert "repair_context" in content
        assert "candidate_latency_ms" in content
        assert "baseline_latency_ms" in content
        assert "candidate_to_baseline_ratio" in content
        assert "max_act_time_ratio" in content
        assert "gpu_synchronization_evidence" in content
        assert "candidate_source_path" in content
        assert "owning_contract" in content
        assert "hidden_seed_ids_absent" in content
        assert "generated_artifact_dumps_absent" in content

    assert "hidden_cpu_sync" in fix_skill
    assert "runtime_gpu_hot_path" in fix_skill
    assert "candidate-mechanism-reviewer" in fix_skill
    assert "discovery-evidence-curator" in fix_skill
    assert "terminal-error-fix` is the only top-level skill for the repair" in run_skill
    assert "second top-level skill" in run_skill
    assert "repo-local skill paths" in run_skill
    assert "OpenCode and NAT" in operations
    assert "receive only owned prompt" in operations
    assert "not route `.cursor/skills` paths" in operations


def test_discovery_repair_skills_have_long_running_journal_contract() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])

    assert "Long-Running Coordination Contract" in run_skill
    assert "workflow_journal_dir = artifacts/discovery/repair_workflows/" in run_skill
    assert "journal.jsonl" in run_skill
    assert "workflow_logs" in run_skill
    assert "Do not paste full command logs" in run_skill
    assert "preflight_completed" in run_skill
    assert "preflight_report_path" in run_skill
    assert "diagnostic_count" in run_skill
    assert "hard_error" in run_skill
    assert "next_action" in run_skill
    assert "`journal.jsonl`, re-run" in run_skill
    assert "Git is not the resume mechanism" in run_skill
    assert "poll that session until it" in run_skill
    assert "nn_candidate_count_observed" in run_skill
    assert "ts1_completion_observed" in run_skill
    assert "ts2_pass_through_completed" in run_skill
    assert "final_report_located" in run_skill
    assert "result_classified" in run_skill

    assert "validation_budget" in fix_skill
    assert "do not rerun the parent" in fix_skill
    assert "read only the" in fix_skill
    assert "tool/session limit" in fix_skill


def test_run_discovery_repair_skill_handles_optional_promotion_no_winner_path() -> None:
    skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])

    assert "optional one-candidate promotion selection failures" in skill
    assert "no eligible" in skill
    assert "TS2 finalist" in skill
    assert "no promotion-reviewed candidate" in skill
    assert "continue directly to the mandatory `discover-final-report` step" in skill
    assert "Do not apply this recovery to `DISCOVERY_TASK_PACKET`" in skill
    assert "hidden-seed or" in skill
    assert "credential redaction failures" in skill
    assert "If it is `winner_found`, `completed_no_winner`" in skill
    assert "go to Step 6" in skill


def test_run_discovery_repair_skill_bounds_sub_agent_usage() -> None:
    skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])

    assert "Use sub-agents only as isolated repair workers" in skill
    assert "For each failed command, launch exactly ONE foreground repair sub-agent" in skill
    assert "Do not launch parallel repair agents" in skill
    assert "terminal-error-fix` is the only top-level skill for the repair" in skill
    assert "must not ask a sub-agent to parse README" in skill
    assert "Parent review gate before restart" in skill
    assert "stop and ask the user before continuing" in skill.lower()


def test_run_discovery_repair_skill_restarts_for_stale_generated_artifacts() -> None:
    skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])

    assert "STALE_GENERATED_ARTIFACT: yes" in skill
    assert "generated before the repair" in skill
    assert "inside `CommandFailureContext.run_dir`" in skill
    assert "did not edit the reported generated artifact(s)" in skill
    assert "returns to Step 3a" in skill
    assert "do not classify it as stale for the same root" in skill
    assert "Do not patch the artifact in place" in skill


def test_run_discovery_repair_skill_uses_git_as_audit_boundary() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])

    assert "Git is an audit and ownership boundary" in run_skill
    assert "Default to **Audit Mode**" in run_skill
    assert "Do not commit, push, stash, reset, checkout, clean, or auto-revert" in run_skill
    assert "Optional Checkpoint Mode" in run_skill
    assert "Only use Checkpoint Mode when the user explicitly asks" in run_skill
    assert "Do not checkpoint directly on `main`" in run_skill
    assert "git diff --cached --name-only" in run_skill
    assert "git diff --check" in run_skill
    assert "git status --porcelain=v1 -uall" in run_skill
    assert "protected_initial_dirty_files" in run_skill
    assert "pre_repair_changed_files" in run_skill
    assert "Commit only files tied to the root cause" in run_skill
    assert "In Audit Mode, state that no commits were" in run_skill

    assert "protected_initial_dirty_files" in fix_skill
    assert "explain any such edit in the final report" in fix_skill


def test_discovery_contract_drift_rules_are_governed() -> None:
    governance = _text(GOVERNANCE_DOC)
    run_skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])

    assert "Cross-artifact contracts have one owner" in governance
    assert "producer and consumer artifacts agree" in governance
    assert "widen allowlists" in governance
    assert "Artifact and workflow contract drift audit" in fix_skill
    assert "task-packet" in fix_skill
    assert "allowed_output_paths" in fix_skill
    assert "Repair the contract at its source" in fix_skill
    assert "Add fail-closed validation on both sides" in fix_skill
    assert "widening allowlists" in fix_skill
    assert "producer and consumer" in run_skill
    assert "sides together" in run_skill
    assert "change prompt wording" in run_skill
    assert "without schema/harness validation" in run_skill


def test_implementation_notes_file_is_governed() -> None:
    governance = _text(GOVERNANCE_DOC)
    notes = _text(IMPLEMENTATION_NOTES)

    assert IMPLEMENTATION_NOTES.exists()
    assert "`implementation-notes.html` is updated" in governance
    assert "decisions or tradeoffs" in governance
    assert "extra notes apply" in governance
    assert "Never include secrets" in governance

    assert "<!doctype html>" in notes
    assert "<h1>Implementation Notes</h1>" in notes
    assert "entry-template" in notes
    assert "Do not include" in notes
    assert "2026-05-24 - Implementation notes governance" in notes
