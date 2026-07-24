"""Tests for manager sandbox disk access policy construction."""

from __future__ import annotations

from pathlib import Path

import pytest

from inventory_agent.agent import disk_access_rules
from inventory_agent.config import SandboxConfig


def test_macos_runtime_includes_terminal_capabilities() -> None:
    """Interactive shells can read the host terminal capability database."""
    assert Path("/usr/share/terminfo") in disk_access_rules._MACOS_READ_ONLY_ROOTS


def _workspace_with_uv_environment(tmp_path: Path, home: str | Path) -> Path:
    """Create a workspace with uv environment metadata."""
    workspace = tmp_path / "workspace"
    virtual_env = workspace / ".venv"
    virtual_env.mkdir(parents=True)
    (virtual_env / "pyvenv.cfg").write_text(f"home = {home}\nversion_info = 3.11.14\n", encoding="utf-8")
    return workspace


def test_create_disk_access_rules_returns_complete_role_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rules include owned paths, exact Python and skills, and configured mounts."""
    base_python = tmp_path / "uv-python" / "bin"
    base_python.mkdir(parents=True)
    workspace = _workspace_with_uv_environment(tmp_path, base_python)
    agent_root = tmp_path / "agent-root"
    installed_skills = tmp_path / "installed-skills"
    sandbox_state = agent_root / "projects" / "project" / "sandbox"
    extra_read = tmp_path / "extra-read"
    extra_write = tmp_path / "extra-write"
    for path in (agent_root, installed_skills, extra_read, extra_write):
        path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(disk_access_rules, "_platform_runtime_roots", lambda: ())
    monkeypatch.setattr(disk_access_rules, "_user_git_config", lambda: None)
    monkeypatch.setattr(disk_access_rules, "_user_config_dir", lambda: None)

    rules = disk_access_rules.create_disk_access_rules(
        workspace,
        agent_root,
        installed_skills,
        sandbox_state,
        SandboxConfig(
            read_only_mounts=[extra_read],
            read_write_mounts=[extra_write],
        ),
    )

    assert rules.read_write == (
        workspace.resolve(),
        sandbox_state.resolve(),
        extra_write.resolve(),
    )
    assert rules.read_only == (
        agent_root.resolve(),
        installed_skills.resolve(),
        base_python.parent.resolve(),
        extra_read.resolve(),
    )
    assert rules.git_config is None
    assert rules.user_config is None


def test_create_disk_access_rules_keeps_workspace_paths_writable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Read-only candidates below the workspace cannot override workspace writes."""
    base_python = tmp_path / "uv-python" / "bin"
    base_python.mkdir(parents=True)
    workspace = _workspace_with_uv_environment(tmp_path, base_python)
    installed_skills = workspace / "installed-skills"
    installed_skills.mkdir()
    agent_root = tmp_path / "agent-root"
    agent_root.mkdir()
    monkeypatch.setattr(disk_access_rules, "_platform_runtime_roots", lambda: ())
    monkeypatch.setattr(disk_access_rules, "_user_git_config", lambda: None)
    monkeypatch.setattr(disk_access_rules, "_user_config_dir", lambda: None)

    rules = disk_access_rules.create_disk_access_rules(
        workspace,
        agent_root,
        installed_skills,
        agent_root / "sandbox",
        SandboxConfig(),
    )

    assert installed_skills.resolve() not in rules.read_only
    assert workspace.resolve() in rules.read_write


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        ("version_info = 3.11.14\n", "has no home value"),
        ("home = relative/python/bin\n", "home must be absolute"),
    ],
)
def test_create_disk_access_rules_rejects_invalid_uv_home(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    contents: str,
    error: str,
) -> None:
    """Rules reject missing or ambiguous uv base Python metadata."""
    workspace = tmp_path / "workspace"
    virtual_env = workspace / ".venv"
    virtual_env.mkdir(parents=True)
    (virtual_env / "pyvenv.cfg").write_text(contents, encoding="utf-8")
    agent_root = tmp_path / "agent-root"
    installed_skills = tmp_path / "installed-skills"
    agent_root.mkdir()
    installed_skills.mkdir()
    monkeypatch.setattr(disk_access_rules, "_platform_runtime_roots", lambda: ())
    monkeypatch.setattr(disk_access_rules, "_user_git_config", lambda: None)
    monkeypatch.setattr(disk_access_rules, "_user_config_dir", lambda: None)

    with pytest.raises(RuntimeError, match=error):
        disk_access_rules.create_disk_access_rules(
            workspace,
            agent_root,
            installed_skills,
            agent_root / "sandbox",
            SandboxConfig(),
        )


def test_create_disk_access_rules_mounts_user_git_config_read_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rules expose the user's global Git configuration without write access."""
    base_python = tmp_path / "uv-python" / "bin"
    base_python.mkdir(parents=True)
    workspace = _workspace_with_uv_environment(tmp_path, base_python)
    agent_root = tmp_path / "agent-root"
    installed_skills = tmp_path / "installed-skills"
    git_config = tmp_path / "home" / ".gitconfig"
    for path in (agent_root, installed_skills, git_config.parent):
        path.mkdir()
    git_config.write_text("[user]\nname = Test User\n", encoding="utf-8")
    monkeypatch.setattr(disk_access_rules, "_platform_runtime_roots", lambda: ())
    monkeypatch.setattr(disk_access_rules, "_user_git_config", lambda: git_config.resolve())
    monkeypatch.setattr(disk_access_rules, "_user_config_dir", lambda: None)

    rules = disk_access_rules.create_disk_access_rules(
        workspace,
        agent_root,
        installed_skills,
        agent_root / "sandbox",
        SandboxConfig(),
    )

    assert rules.git_config == git_config.resolve()
    assert git_config.resolve() in rules.read_only
    assert git_config.resolve() not in rules.read_write


def test_create_disk_access_rules_mounts_user_config_directory_read_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rules expose the user's XDG configuration with write access."""
    base_python = tmp_path / "uv-python" / "bin"
    base_python.mkdir(parents=True)
    workspace = _workspace_with_uv_environment(tmp_path, base_python)
    agent_root = tmp_path / "agent-root"
    installed_skills = tmp_path / "installed-skills"
    user_config = tmp_path / "home" / ".config"
    for path in (agent_root, installed_skills, user_config):
        path.mkdir(parents=True)
    monkeypatch.setattr(disk_access_rules, "_platform_runtime_roots", lambda: ())
    monkeypatch.setattr(disk_access_rules, "_user_git_config", lambda: None)
    monkeypatch.setattr(disk_access_rules, "_user_config_dir", lambda: user_config.resolve())

    rules = disk_access_rules.create_disk_access_rules(
        workspace,
        agent_root,
        installed_skills,
        agent_root / "sandbox",
        SandboxConfig(),
    )

    assert rules.user_config == user_config.resolve()
    assert user_config.resolve() not in rules.read_only
    assert user_config.resolve() in rules.read_write
