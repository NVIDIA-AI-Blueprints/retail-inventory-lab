import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMIT_MSG_HOOK = REPO_ROOT / ".githooks" / "commit-msg"


def _run_hook(commit_message: Path, agent: str | None) -> None:
    env = os.environ.copy()
    if agent is None:
        env.pop("INVENTORY_LAB_AGENT", None)
    else:
        env["INVENTORY_LAB_AGENT"] = agent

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


def test_commit_msg_hook_skips_attribution_when_agent_is_unset(tmp_path: Path) -> None:
    commit_message = tmp_path / "COMMIT_EDITMSG"
    commit_message.write_text("docs: update workflow\n", encoding="utf-8")

    _run_hook(commit_message, None)

    content = commit_message.read_text(encoding="utf-8")
    assert "Co-authored-by: Claude <claude@anthropic.com>" not in content
    assert "Co-authored-by: Codex <noreply@openai.com>" not in content
