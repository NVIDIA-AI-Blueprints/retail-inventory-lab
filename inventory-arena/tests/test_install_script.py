# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the curl-safe assistant installer."""

from __future__ import annotations

import os
import pty
import select
import signal
import subprocess
import time
from pathlib import Path

import pytest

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
    for name in ("NVM_DIR", "UV_INSTALL_DIR", "XDG_BIN_HOME", "BASH_ENV"):
        env.pop(name, None)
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
    return bin_dir, env, uv_calls


def _run_with_terminal(env: dict[str, str], answer: str) -> tuple[int, str]:
    """Answer through a terminal while the installer itself arrives through a pipe."""
    pid, terminal = pty.fork()
    if pid == 0:
        os.execve(
            "/bin/bash",
            ["bash", "-c", 'cat "$INSTALL_SCRIPT" | /bin/bash'],
            {**env, "INSTALL_SCRIPT": str(_INSTALL_SCRIPT)},
        )

    # Bound the interaction so a broken prompt cannot hang the test suite.
    output = b""
    answered = False
    deadline = time.monotonic() + 10
    try:
        while time.monotonic() < deadline:
            if select.select([terminal], [], [], 0.1)[0]:
                try:
                    chunk = os.read(terminal, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                output += chunk
                if b"[y/N]" in output and not answered:
                    os.write(terminal, answer.encode())
                    answered = True
        else:
            os.kill(pid, signal.SIGKILL)
            raise AssertionError("Installer did not finish within 10 seconds")
    finally:
        os.close(terminal)
        _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status), output.decode()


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
        start_new_session=True,
    )

    assert result.returncode != 0
    assert "ERROR: git is required" in result.stderr
    assert not uv_calls.exists()


@pytest.mark.parametrize("missing", ["uv", "npx"])
def test_missing_prerequisite_without_terminal_fails(tmp_path: Path, missing: str) -> None:
    """Unattended runs cannot implicitly approve either prerequisite download."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    if missing == "npx":
        (bin_dir / "npx").unlink()
    env["PATH"] = str(bin_dir)

    result = subprocess.run(
        ["/bin/bash", str(_INSTALL_SCRIPT)],
        capture_output=True,
        check=False,
        env=env,
        text=True,
        start_new_session=True,
    )

    assert result.returncode != 0
    assert "confirmation requires a terminal" in result.stderr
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
    expected_source = "git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git@main#subdirectory=inventory-arena"
    assert f"tool install --force {expected_source}" in uv_calls.read_text(encoding="utf-8")
    assert "next: inventory-arena edit config" in result.stdout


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
    _write_executable(bin_dir / "curl", '#!/usr/bin/env bash\ncat "$FAKE_INSTALLER"\n')

    status, output = _run_with_terminal(env, "y\n")

    assert status == 0, output
    assert f"installing to {env['HOME']}/.local/bin" in output
    assert "uv was not found; installing it" in output
    assert "tool install --force inventory-agent==1.2.3" in uv_calls.read_text(encoding="utf-8")


@pytest.mark.parametrize("missing", ["uv", "npx"])
@pytest.mark.parametrize("answer", ["n\n", "\n"])
def test_declining_prerequisite_does_not_download(tmp_path: Path, missing: str, answer: str) -> None:
    """Both prompts default to no and stop before executing any installer."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    if missing == "npx":
        (bin_dir / "npx").unlink()
        _fake_uv(bin_dir / "uv")
    downloads = tmp_path / "downloads"
    env["DOWNLOADS"] = str(downloads)
    _write_executable(bin_dir / "curl", '#!/bin/bash\nprintf download > "$DOWNLOADS"\n')
    status, output = _run_with_terminal(env, answer)
    assert status != 0
    assert "installation cancelled" in output
    assert not downloads.exists()
    assert not uv_calls.exists()


def test_installs_npx_after_confirmation(tmp_path: Path) -> None:
    """Bootstrap nvm and make the installed npx available without a shell restart."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    (bin_dir / "npx").unlink()
    _fake_uv(bin_dir / "uv")
    fake_nvm = tmp_path / "nvm.sh"
    fake_nvm.write_text('nvm() {\n  printf "%s\\n" "$*" > "$NVM_CALLS"\n  cp "$FAKE_NPX" "$TOOL_BIN/npx"\n}\n')
    fake_npx = tmp_path / "npx"
    _write_executable(fake_npx, "#!/bin/bash\nexit 0\n")
    env.update({"FAKE_NVM": str(fake_nvm), "FAKE_NPX": str(fake_npx), "NVM_CALLS": str(tmp_path / "nvm-calls")})
    _write_executable(
        bin_dir / "curl",
        '#!/bin/bash\ncat <<\'INSTALLER\'\nmkdir -p "$NVM_DIR"\ncp "$FAKE_NVM" "$NVM_DIR/nvm.sh"\nINSTALLER\n',
    )
    status, output = _run_with_terminal(env, "yes\n")
    assert status == 0, output
    assert "npx is missing" in output
    assert (tmp_path / "nvm-calls").read_text().strip() == "install --lts"
    assert "tool install --force inventory-agent==1.2.3" in uv_calls.read_text()
