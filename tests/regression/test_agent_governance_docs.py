from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GOVERNANCE_DOC = REPO_ROOT / "docs" / "agent_governance.md"
README = REPO_ROOT / "README.md"
ROOT_STUBS = [REPO_ROOT / "CLAUDE.md", REPO_ROOT / "AGENTS.md"]
WORKFLOW_SKILLS = {
    "start-phase": REPO_ROOT / ".cursor" / "skills" / "start-phase" / "SKILL.md",
    "finish-phase": REPO_ROOT / ".cursor" / "skills" / "finish-phase" / "SKILL.md",
    "verify-env": REPO_ROOT / ".cursor" / "skills" / "verify-env" / "SKILL.md",
    "code-review": REPO_ROOT / ".cursor" / "skills" / "code-review" / "SKILL.md",
    "code-fix": REPO_ROOT / ".cursor" / "skills" / "code-fix" / "SKILL.md",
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
