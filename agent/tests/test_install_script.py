"""Tests for the curl-safe assistant installer."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

_INSTALL_SCRIPT = Path(__file__).parents[2] / "install.sh"


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _base_env(tmp_path: Path) -> tuple[Path, dict[str, str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    uv_calls = tmp_path / "uv-calls"
    env = dict(os.environ)
    env.update(
        {
            "HOME": str(home_dir),
            "INVENTORY_AGENT_PACKAGE": "inventory-agent==1.2.3",
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "TOOL_BIN": str(bin_dir),
            "UV_CALLS": str(uv_calls),
        }
    )
    _write_executable(bin_dir / "git", "#!/usr/bin/env bash\nexit 0\n")
    _write_executable(bin_dir / "npx", "#!/usr/bin/env bash\nexit 0\n")
    _write_executable(
        bin_dir / "docker",
        '#!/usr/bin/env bash\n[[ "$*" == "compose version" || "$*" == "info" ]]\n',
    )
    return bin_dir, env, uv_calls


def test_fails_before_installation_when_git_is_missing(tmp_path: Path) -> None:
    """The GitHub package source requires Git before uv bootstrap begins."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    (bin_dir / "git").unlink()
    env["PATH"] = str(bin_dir)

    result = subprocess.run(
        ["/bin/bash", str(_INSTALL_SCRIPT)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode != 0
    assert "ERROR: git is required" in result.stderr
    assert not uv_calls.exists()


def test_fails_before_installation_when_npx_is_missing(tmp_path: Path) -> None:
    """The default Codex developer backend requires npx."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    (bin_dir / "npx").unlink()
    env["PATH"] = str(bin_dir)

    result = subprocess.run(
        ["/bin/bash", str(_INSTALL_SCRIPT)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode != 0
    assert "ERROR: npx is required" in result.stderr
    assert "install Node.js and npm" in result.stderr
    assert not uv_calls.exists()


def _fake_uv(path: Path) -> None:
    _write_executable(
        path,
        """#!/usr/bin/env bash
printf '%s\n' "$*" >> "$UV_CALLS"
if [[ "$*" == "tool dir --bin" ]]; then
    printf '%s\n' "$TOOL_BIN"
fi
""",
    )


def test_installer_has_valid_bash_syntax() -> None:
    """The public installer remains valid Bash."""
    result = subprocess.run(["bash", "-n", str(_INSTALL_SCRIPT)], capture_output=True, check=False, text=True)

    assert result.returncode == 0, result.stderr


def test_fails_before_installation_when_compose_is_unavailable(tmp_path: Path) -> None:
    """A Docker installation without Compose cannot support the default backends."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    _fake_uv(bin_dir / "uv")
    _write_executable(bin_dir / "docker", "#!/usr/bin/env bash\nexit 1\n")

    result = subprocess.run(
        ["bash", str(_INSTALL_SCRIPT)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode != 0
    assert "ERROR: Docker Compose v2 is required" in result.stderr
    assert not uv_calls.exists()


def test_defaults_to_the_github_agent_package(tmp_path: Path) -> None:
    """Until publication, installation targets the agent package on GitHub main."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    env.pop("INVENTORY_AGENT_PACKAGE")
    _fake_uv(bin_dir / "uv")

    result = subprocess.run(
        ["bash", str(_INSTALL_SCRIPT)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    expected_source = (
        "git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git@main#subdirectory=agent"
    )
    assert f"tool install --force {expected_source}" in uv_calls.read_text(encoding="utf-8")


def test_detects_docker_compose(tmp_path: Path) -> None:
    """A configured Docker daemon and Compose plugin satisfy the prerequisite."""
    bin_dir, env, _uv_calls = _base_env(tmp_path)
    _fake_uv(bin_dir / "uv")
    _write_executable(
        bin_dir / "docker",
        """#!/usr/bin/env bash
[[ "$*" == "compose version" || "$*" == "info" ]]
""",
    )

    result = subprocess.run(
        ["bash", str(_INSTALL_SCRIPT)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Docker and Compose detected" in result.stdout
    assert "WARNING" not in result.stderr


def test_fails_before_installation_when_docker_is_missing(tmp_path: Path) -> None:
    """Docker must be installed separately before Inventory Agent."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    (bin_dir / "docker").unlink()
    _fake_uv(bin_dir / "uv")
    env["PATH"] = str(bin_dir)

    result = subprocess.run(
        ["/bin/bash", str(_INSTALL_SCRIPT)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode != 0
    assert "ERROR: Docker is required; install and configure Docker first" in result.stderr
    assert not uv_calls.exists()


def test_fails_when_current_user_cannot_access_docker(tmp_path: Path) -> None:
    """The installer does not alter permissions when Docker access fails."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    _fake_uv(bin_dir / "uv")
    _write_executable(
        bin_dir / "docker",
        """#!/usr/bin/env bash
[[ "$*" == "compose version" ]]
""",
    )

    result = subprocess.run(
        ["bash", str(_INSTALL_SCRIPT)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode != 0
    assert "ERROR: Docker is not configured for the current user" in result.stderr
    assert not uv_calls.exists()


def test_installs_uv_when_it_is_missing(tmp_path: Path) -> None:
    """The installer can bootstrap uv and use it without restarting the shell."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    fake_uv_source = tmp_path / "fake-uv"
    _fake_uv(fake_uv_source)
    fake_installer = tmp_path / "uv-installer.sh"
    fake_installer.write_text(
        'printf "installing to %s\\n" "$UV_INSTALL_DIR"\n'
        'mkdir -p "$UV_INSTALL_DIR"\n'
        'cp "$FAKE_UV_SOURCE" "$UV_INSTALL_DIR/uv"\n'
        'chmod +x "$UV_INSTALL_DIR/uv"\n',
        encoding="utf-8",
    )
    env["FAKE_INSTALLER"] = str(fake_installer)
    env["FAKE_UV_SOURCE"] = str(fake_uv_source)
    _write_executable(bin_dir / "curl", "#!/usr/bin/env bash\ncat \"$FAKE_INSTALLER\"\n")

    result = subprocess.run(
        ["bash", str(_INSTALL_SCRIPT)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert f"installing to {env['HOME']}/.local/bin" in result.stderr
    assert "uv was not found; installing it" in result.stderr
    assert "tool install --force inventory-agent==1.2.3" in uv_calls.read_text(encoding="utf-8")
