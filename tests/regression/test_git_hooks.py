import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMIT_MSG_HOOK = REPO_ROOT / ".githooks" / "commit-msg"


def _run_hook(commit_message: Path, agent: str | None, default_agent: str = "") -> None:
    env = os.environ.copy()
    if agent is None:
        env.pop("INVENTORY_LAB_AGENT", None)
    else:
        env["INVENTORY_LAB_AGENT"] = agent
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "inventory-lab.agent"
    env["GIT_CONFIG_VALUE_0"] = default_agent

    subprocess.run([str(COMMIT_MSG_HOOK), str(commit_message)], cwd=REPO_ROOT, env=env, check=True)


def test_commit_msg_hook_appends_claude_attribution_when_selected(tmp_path: Path) -> None:
    commit_message = tmp_path / "COMMIT_EDITMSG"
    commit_message.write_text("docs: update workflow\n", encoding="utf-8")

    _run_hook(commit_message, "claude")
    _run_hook(commit_message, "claude")

    content = commit_message.read_text(encoding="utf-8")
    assert content.count("Co-authored-by: Claude <claude@anthropic.com>") == 1
    assert "Co-authored-by: Codex <noreply@openai.com>" not in content


def test_commit_msg_hook_appends_codex_attribution_when_selected(tmp_path: Path) -> None:
    commit_message = tmp_path / "COMMIT_EDITMSG"
    commit_message.write_text("docs: update workflow\n", encoding="utf-8")

    _run_hook(commit_message, "codex")
    _run_hook(commit_message, "codex")

    content = commit_message.read_text(encoding="utf-8")
    assert "Co-authored-by: Claude <claude@anthropic.com>" not in content
    assert content.count("Co-authored-by: Codex <noreply@openai.com>") == 1


def test_commit_msg_hook_defaults_to_codex_when_agent_is_unset(tmp_path: Path) -> None:
    commit_message = tmp_path / "COMMIT_EDITMSG"
    commit_message.write_text("docs: update workflow\n", encoding="utf-8")

    _run_hook(commit_message, None)
    _run_hook(commit_message, None)

    content = commit_message.read_text(encoding="utf-8")
    assert "Co-authored-by: Claude <claude@anthropic.com>" not in content
    assert content.count("Co-authored-by: Codex <noreply@openai.com>") == 1


def test_commit_msg_hook_separates_default_trailer_from_subject(tmp_path: Path) -> None:
    commit_message = tmp_path / "COMMIT_EDITMSG"
    commit_message.write_text("Merge phase 4 launch preview\n", encoding="utf-8")

    _run_hook(commit_message, None)
    _run_hook(commit_message, None)

    content = commit_message.read_text(encoding="utf-8")
    assert content.startswith(
        "Merge phase 4 launch preview\n\n"
        "Co-authored-by: Codex <noreply@openai.com>\n"
    )
    assert "Merge phase 4 launch preview\nCo-authored-by:" not in content
    assert content.count("Co-authored-by: Codex <noreply@openai.com>") == 1


def test_commit_msg_hook_skips_attribution_when_agent_is_none(tmp_path: Path) -> None:
    commit_message = tmp_path / "COMMIT_EDITMSG"
    commit_message.write_text("docs: update workflow\n", encoding="utf-8")

    _run_hook(commit_message, "none")

    content = commit_message.read_text(encoding="utf-8")
    assert "Co-authored-by: Claude <claude@anthropic.com>" not in content
    assert "Co-authored-by: Codex <noreply@openai.com>" not in content


def test_commit_msg_hook_uses_git_config_default_when_env_unset(tmp_path: Path) -> None:
    commit_message = tmp_path / "COMMIT_EDITMSG"
    commit_message.write_text("docs: update workflow\n", encoding="utf-8")

    _run_hook(commit_message, None, default_agent="codex")
    _run_hook(commit_message, None, default_agent="codex")

    content = commit_message.read_text(encoding="utf-8")
    assert "Co-authored-by: Claude <claude@anthropic.com>" not in content
    assert content.count("Co-authored-by: Codex <noreply@openai.com>") == 1


def test_commit_msg_hook_env_overrides_git_config_default(tmp_path: Path) -> None:
    commit_message = tmp_path / "COMMIT_EDITMSG"
    commit_message.write_text("docs: update workflow\n", encoding="utf-8")

    _run_hook(commit_message, "claude", default_agent="codex")

    content = commit_message.read_text(encoding="utf-8")
    assert content.count("Co-authored-by: Claude <claude@anthropic.com>") == 1
    assert "Co-authored-by: Codex <noreply@openai.com>" not in content
