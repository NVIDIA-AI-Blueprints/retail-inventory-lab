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
    "tests/regression/test_discovery_candidate_harness.py::"
    "test_deep_agents_neural_candidate_reaches_runtime_hot_path_gate -q"
)
REPAIR_ATTEMPT_REPORT_TOKEN = "artifacts/run_single_loop/repair_attempt_<n>.json"


def _skill(name: str) -> Path:
    return REPO_ROOT / ".cursor" / "skills" / name / "SKILL.md"


WORKFLOW_SKILLS = {
    "start-phase": _skill("start-phase"),
    "finish-phase": _skill("finish-phase"),
    "verify-env": _skill("verify-env"),
    "code-review": _skill("code-review"),
    "code-fix": _skill("code-fix"),
    "terminal-error-fix": _skill("terminal-error-fix"),
    "run-single-loop": _skill("run-single-loop"),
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
        assert "Deep Agents is the production" in content

    assert "configured agent runtime" in governance
    assert "deny-by-default" in governance
    assert "permissions cover only built-in filesystem tools" in governance
    assert "custom tool must enforce" in governance
    assert "Shell and MCP tools are not production discovery tools" in governance
    assert "scripts/smoke_deep_agents.py" in governance
    assert "scripts/run_live_deep_agents_candidate_harness_smoke.py" in governance

    assert "runtime-neutral candidate-harness contracts" in routing
    assert "AgentTraceRecord" in routing
    assert "web tools are not production discovery" in routing
    assert "Deep Agents Validation Appendix" in architecture
    assert "repo-owned custom tool" in architecture
    assert "configured-agent-runtime evidence" in operations
    assert "configured-agent-runtime policy discovery" in readme


def test_deep_agents_migration_guardrails_reject_stale_authority_wording() -> None:
    namespace = runpy.run_path(str(REPO_ROOT / "scripts" / "check_discovery_docs.py"))
    forbidden = namespace["FORBIDDEN_AGENT_RUNTIME_AUTHORITY"]
    assert isinstance(forbidden, dict)

    expected = {
        "docs/agent_governance.md": "planned agent runtime",
        "docs/agent_roles_and_routing.md": "agent workflows may use a retired runtime",
        "README.md": "used by the planned candidate harness",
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
    assert ".cursor/skills/run-single-loop/SKILL.md" in command_text
    assert "authoritative workflow body" in command_text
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
    assert "discover-workflow-once" in block
    assert "discover-until-winner" in block
    assert "configs/discovery/baseline.yaml" in block
    assert PREFLIGHT_REPORT_PATH in _text(README)
    assert "DISCOVERY_TASK_PACKET" not in block
    assert "DISCOVERY_FINALIST_CANDIDATE_REF" not in block
    assert "DISCOVERY_CANDIDATE_NODE_ID" not in block
    assert "--max-candidates 100" not in block
    assert "--max-candidates 101" not in block


def test_readme_contract_preflight_precedes_candidate_and_evaluator_work() -> None:
    commands = _logical_bash_commands(_automated_repair_block())
    assert any("uv run inventory-lab discover-workflow-once" in command for command in commands)
    assert any("uv run inventory-lab discover-until-winner" in command for command in commands)
    readme = _text(README)
    assert PREFLIGHT_REPORT_PATH in readme
    assert "before any candidate generation or evaluator work" in readme


def test_readme_automated_repair_block_is_shell_safe() -> None:
    commands = _logical_bash_commands(_automated_repair_block())
    joined = "\n".join(commands)
    assignment_commands = {
        command.split("=", maxsplit=1)[0]
        for command in commands
        if _allowed_assignment(command) is not None
    }

    assert "discover-workflow-once" in joined
    assert "discover-until-winner" in joined
    assert assignment_commands == set()

    forbidden_tokens = {"|", "||", "&&", ";", "<", ">", ">>"}
    for command in commands:
        assignment = _allowed_assignment(command)
        if "$(" in command:
            assert assignment is not None, command
        tokens = _shell_tokens(command if assignment is None else assignment.group(2))
        assert not (forbidden_tokens & set(tokens)), command


def test_discovery_workflow_docs_define_revised_10_nn_success_contract() -> None:
    readme = _text(README)
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")
    subsystem = _text(REPO_ROOT / "docs" / "algorithmic-discovery" / "discovery-subsystem.md")

    for text in (readme, operations, subsystem):
        assert "workflow.target_nn_candidates" in text
        assert "TS2 pass-through" in text
        assert "final findings report" in text
        assert "completed_no_winner" in text
        assert "completed_no_ts1_passers" in text
        assert "completed_no_ts2_passers" in text

    assert "`(s,S)` outperformance is a reported" in readme
    assert "`(s,S)` outperformance is a required reported metric" in operations
    assert "TS1 workflow completion is independent of `(s,S)` outperformance" in subsystem
    assert "repair automation continues to" in readme
    assert "`discover-final-report`" in readme
    assert "### Live Configured-NN Operator Expectations" in readme
    assert "Deep Agents" in readme
    assert "final_report/final_findings_report.json" in readme
    assert "unavailable one-candidate promotion-review selection is not a repairable" in operations
    assert "### Live Configured-NN Operator Expectations" in operations
    assert "blocked_environment" in operations
    assert "Do not lower production TS1, TS2, or promotion gates" in operations
    assert "One-candidate selector failures on optional promotion" in subsystem
    assert "### Operator Runbook Expectations" in subsystem
    assert "failed candidate-harness initialization" in subsystem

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


def test_discovery_contract_check_preflight_docs_are_consistent() -> None:
    readme = _text(README)
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")
    subsystem = _text(REPO_ROOT / "docs" / "algorithmic-discovery" / "discovery-subsystem.md")

    for text in (readme, operations, subsystem):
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
    assert PREFLIGHT_REPORT_PATH in readme
    assert PREFLIGHT_REPORT_PATH in operations
    assert PREFLIGHT_REPORT_PATH in subsystem
    assert "Passing preflight example" in operations
    assert "Warning preflight example" in operations
    assert "Hard-error preflight example" in operations


def test_discovery_contract_diagnostic_schema_and_owner_map_are_documented() -> None:
    subsystem = _text(REPO_ROOT / "docs" / "algorithmic-discovery" / "discovery-subsystem.md")

    for field in (
        "`code`",
        "`severity`",
        "`classification_impact`",
        "`repair_action`",
        "`missing_or_invalid_field`",
        "`producer`",
        "`consumer`",
        "`owning_contract`",
        "`path_or_command`",
        "`redacted_remediation_hint`",
    ):
        assert field in subsystem

    for action in (
        "`continue`",
        "`delegate_repair`",
        "`clean_regenerate`",
        "`blocked_environment`",
        "`manual_review`",
    ):
        assert action in subsystem

    assert "`next_action`" in subsystem
    assert "separate from `classification_impact`" in subsystem

    for surface in (
        "README runnable workflow command parsing",
        "Discovery config target and configured NN count",
        "Prompt and task-packet expected outputs",
        "Runtime-neutral candidate workspace outputs",
        "TS2 pass-through artifacts",
        "Final report blocked inputs",
        "Blocked classification diagnostics",
    ):
        assert surface in subsystem

    assert "src/inventory_lab/discovery/candidate_workspace_contract.py" in subsystem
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
        assert "candidate_harness_run_record" in text
        assert "candidate_workspace_summary" in text
        assert "no-direct-skill-access boundary" in text
        assert "Forbidden non-fixes" in text or "forbidden non-fixes" in text
        assert "live model generation" in normalized or "Deep Agents" in text
        assert "TS2 stress" in text
        assert "promotion review" in text

    assert "Targeted generated-candidate workflow slice" in subsystem
    assert "Targeted Workflow Validation Slice" in subsystem


def test_discovery_repair_skills_share_structured_failure_context_contract() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-single-loop"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])

    assert "CommandFailureContext" in run_skill
    assert "validation_budget: parent_workflow_single_failure" in run_skill
    assert "prior_repairs" in run_skill
    assert "repair_report_path" in run_skill
    assert "artifact success audit" in run_skill
    assert "final_report/final_findings_report.json" in run_skill
    assert "NNStudyProgress.target_satisfied" in run_skill

    assert "CommandFailureContext" in fix_skill
    assert "Prefer `CommandFailureContext` when present" in fix_skill
    assert "Parent Workflow Mode" in fix_skill
    assert "command_log_path" in fix_skill
    assert "preflight_diagnostics" in fix_skill
    assert "preflight_next_action" in fix_skill
    assert "repair_action=delegate_repair" in fix_skill
    assert "clean_regenerate" in fix_skill
    assert "manual_review" in fix_skill
    assert "artifact_success_contract" in fix_skill
    assert "do not scan Cursor terminals" in fix_skill
    assert "ROOT_CAUSE:" in fix_skill
    assert "GIT_ACTIONS: none" in fix_skill


def test_discovery_repair_context_exposes_redacted_phase4_evidence() -> None:
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")

    for content in (fix_skill, operations):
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
    assert "Deep Agents\nreceives only owned prompt" in operations
    assert "receives only owned prompt" in operations
    assert "not\nroute `.cursor/skills` paths" in operations


def test_discovery_repair_skills_have_long_running_journal_contract() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-single-loop"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])

    assert "## Long-Running Execution" in run_skill
    assert "durable, redacted journal" in run_skill
    assert "artifacts/run_single_loop/journal.json" in run_skill
    assert "context compaction" in run_skill
    assert "### Stagnation Guard" in run_skill
    assert "failure_signature" in run_skill
    assert "MAX_REPAIRS" in run_skill

    assert "validation_budget" in fix_skill
    assert "do not rerun the parent" in fix_skill
    assert "read only the" in fix_skill
    assert "tool/session limit" in fix_skill
    assert "artifacts/run_single_loop/repair_attempt_" in run_skill
    assert "durable repair report" in run_skill
    assert "heartbeat" in run_skill
    assert "deadline" in fix_skill
    normalized_fix_skill = " ".join(fix_skill.split())
    assert "parent owns the clean `discover-workflow-once` rerun" in normalized_fix_skill


def test_phase6_repair_workflow_contract_is_artifact_backed() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-single-loop"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])
    readme = _text(README)
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")
    subsystem = _text(REPO_ROOT / "docs" / "algorithmic-discovery" / "discovery-subsystem.md")
    normalized_run_skill = " ".join(run_skill.split())
    normalized_fix_skill = " ".join(fix_skill.split())

    for text in (run_skill, readme, operations, subsystem):
        assert "final_report/final_findings_report.json" in text
        assert "NNStudyProgress" in text
        assert "blocked_environment" in text
        assert "blocked_artifact_contract" in text

    for text in (readme, operations, subsystem):
        assert REPAIR_ATTEMPT_REPORT_TOKEN in text
        assert "before long validation starts" in text
        assert "heartbeat" in text
        assert "targeted" in text

    assert "CLI exit code `0` is not enough" in readme
    assert "Do not equate CLI exit code `0` or stdout with workflow success" in normalized_run_skill
    assert "The parent owns the full clean workflow" in operations

    assert "targeted reproduction" in fix_skill
    assert "do not run the full README sequence or full parent" in normalized_fix_skill


def test_phase6_validator_precision_fix_gate_is_narrow() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-single-loop"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])
    readme = _text(README)
    operations = _text(REPO_ROOT / "docs" / "discovery_operations.md")
    subsystem = _text(REPO_ROOT / "docs" / "algorithmic-discovery" / "discovery-subsystem.md")

    for text in (run_skill, fix_skill, readme, operations, subsystem):
        normalized = " ".join(text.split())
        assert "validator precision" in normalized
        assert "owning contract" in normalized
        assert "simulator, seed, redaction, GPU, and candidate-isolation boundaries" in normalized
        assert "allowed-case regression" in normalized
        assert "nearby forbidden-case regression" in normalized

    assert "broadly weaken\n   validators" in run_skill
    assert "broad validator\nweakening" in fix_skill


def test_run_single_loop_bounds_sub_agent_usage() -> None:
    skill = _text(WORKFLOW_SKILLS["run-single-loop"])

    assert "one foreground repair sub-agent per failed attempt" in skill
    assert "parallel repair agents" in skill
    assert "terminal-error-fix" in skill
    assert "Parent Review Gate" in skill
    assert "MAX_REPAIRS = 10" in skill


def test_run_single_loop_cleanup_never_deletes_durable_journal() -> None:
    skill = _text(WORKFLOW_SKILLS["run-single-loop"])

    # Cleanup is scoped to the generated run output only.
    assert "The generated artifact cleanup target is the configured workflow output" in skill
    assert "normally `artifacts/discovery/ts1_run`" in skill
    assert "`artifacts/discovery/repair_workflows/`" in skill
    assert "paths outside\nthe configured workflow output directory" in skill
    # The durable journal lives outside that target so repeated cleanup cannot
    # destroy long-running loop state across up to 10 passes.
    assert "artifacts/run_single_loop/journal.json" in skill
    assert "configured run-directory cleanup target" in skill


def test_run_single_loop_stops_early_on_stagnation() -> None:
    skill = _text(WORKFLOW_SKILLS["run-single-loop"])

    assert "### Stagnation Guard" in skill
    assert "failure_signature" in skill
    assert "Stop early and write `blockers.md`" in skill
    # Stagnation is a first-class blockers trigger, not only repair exhaustion.
    assert "the Stagnation Guard fires" in skill


def test_run_single_loop_keeps_sub_agent_validation_cheap_across_passes() -> None:
    skill = _text(WORKFLOW_SKILLS["run-single-loop"])

    # Each of up to 10 sub-agents must be told to scope validation, otherwise a
    # long loop multiplies full-suite runs.
    assert "validation_budget: parent_workflow_single_failure" in skill
    # Prior attempts must be forwarded so a sub-agent does not re-try a known
    # dead-end fix and burn repair budget.
    assert "prior_repairs" in skill


def test_terminal_error_fix_uses_git_as_audit_boundary() -> None:
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])

    assert "protected_initial_dirty_files" in fix_skill
    assert "explain any such edit in the final report" in fix_skill


def test_discovery_contract_drift_rules_are_governed() -> None:
    governance = _text(GOVERNANCE_DOC)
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
