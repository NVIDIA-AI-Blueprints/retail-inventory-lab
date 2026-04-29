import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMIT_MSG_HOOK = REPO_ROOT / ".githooks" / "commit-msg"


def test_commit_msg_hook_appends_configured_agent_attribution(tmp_path: Path) -> None:
    commit_message = tmp_path / "COMMIT_EDITMSG"
    commit_message.write_text("docs: update workflow\n", encoding="utf-8")

    subprocess.run([str(COMMIT_MSG_HOOK), str(commit_message)], cwd=REPO_ROOT, check=True)
    subprocess.run([str(COMMIT_MSG_HOOK), str(commit_message)], cwd=REPO_ROOT, check=True)

    content = commit_message.read_text(encoding="utf-8")
    assert content.count("Co-authored-by: Claude <claude@anthropic.com>") == 1
    assert content.count("Co-authored-by: Codex <noreply@openai.com>") == 1
