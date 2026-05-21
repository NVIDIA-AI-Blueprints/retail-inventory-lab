from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GOVERNANCE_DOC = REPO_ROOT / "docs" / "agent_governance.md"
README = REPO_ROOT / "README.md"
ROOT_STUBS = [REPO_ROOT / "CLAUDE.md", REPO_ROOT / "AGENTS.md"]


def _skill(name: str) -> Path:
    return REPO_ROOT / ".cursor" / "skills" / name / "SKILL.md"


WORKFLOW_SKILLS = {
    "start-phase": _skill("start-phase"),
    "finish-phase": _skill("finish-phase"),
    "verify-env": _skill("verify-env"),
    "code-review": _skill("code-review"),
    "code-fix": _skill("code-fix"),
    "terminal-error-fix": _skill("terminal-error-fix"),
    "run-discovery-workflow-and-repair-errors": _skill(
        "run-discovery-workflow-and-repair-errors"
    ),
}


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _line_count(path: Path) -> int:
    return len(_text(path).splitlines())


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


def test_repo_skills_reference_canonical_governance() -> None:
    skill_paths = sorted((REPO_ROOT / ".cursor" / "skills").glob("*/SKILL.md"))
    assert skill_paths

    for skill_path in skill_paths:
        content = _text(skill_path)
        assert "CLAUDE.md" not in content
        assert "AGENTS.md" not in content
        assert "docs/agent_governance.md" in content


def test_readme_runnable_discovery_commands_avoid_placeholders() -> None:
    content = _text(README)
    section = content.split("Runnable discovery commands:", maxsplit=1)[1].split(
        "Discovery outputs include:",
        maxsplit=1,
    )[0]

    assert "path/to/candidate.py" not in section
    assert "task_packet_id" not in section
    assert "candidate_node_id" not in section
    assert "builtin:no_order" in section
    assert "DISCOVERY_CANDIDATE_NODE_ID" in section


def test_run_discovery_repair_skill_resolves_all_executable_readme_steps() -> None:
    skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])

    assert "EVERY executable statement" in skill
    assert "Do not filter by command prefix" in skill
    assert "context/context_pack.json" in skill
    assert "analysis_evidence/analysis_evidence_pack.json" in skill
    assert "Run one resolved step per Shell call" in skill
    assert "Do not chain README steps" in skill
    assert "substitute the literal captured node ID" in skill


def test_discovery_repair_skills_share_structured_failure_context_contract() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])

    assert "CommandFailureContext" in run_skill
    assert "authoritative failure input" in run_skill
    assert (
        "Require it to rerun the failing command from `CommandFailureContext.command`"
        in run_skill
    )

    assert "CommandFailureContext" in fix_skill
    assert "Prefer `CommandFailureContext` when present" in fix_skill
    assert "do not scan Cursor terminals" in fix_skill


def test_run_discovery_repair_skill_bounds_sub_agent_usage() -> None:
    skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])

    assert "Use sub-agents only as isolated repair workers" in skill
    assert "For each failed command, launch exactly ONE foreground repair sub-agent" in skill
    assert "Do not launch parallel repair agents" in skill
    assert "terminal-error-fix` is the only top-level skill for the repair" in skill
    assert "must not ask a sub-agent to parse README" in skill
    assert "Parent review gate before restart" in skill
    assert "stop and ask the user before continuing" in skill.lower()


def test_run_discovery_repair_skill_uses_git_as_audit_boundary() -> None:
    run_skill = _text(WORKFLOW_SKILLS["run-discovery-workflow-and-repair-errors"])
    fix_skill = _text(WORKFLOW_SKILLS["terminal-error-fix"])

    assert "Git is an audit and ownership boundary" in run_skill
    assert "Default to **Audit Mode**" in run_skill
    assert "Do not commit, push, stash, reset, checkout, clean, or auto-revert" in run_skill
    assert "Optional Checkpoint Mode" in run_skill
    assert "Only use Checkpoint Mode when the user explicitly asks" in run_skill
    assert "git status --porcelain=v1 -uall" in run_skill
    assert "protected_initial_dirty_files" in run_skill
    assert "pre_repair_changed_files" in run_skill
    assert "Commit only files tied to the root cause" in run_skill
    assert "In Audit Mode, state that no commits were" in run_skill

    assert "protected_initial_dirty_files" in fix_skill
    assert "explain any such edit in the final report" in fix_skill
