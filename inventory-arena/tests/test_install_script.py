# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the curl-safe assistant installer."""

from __future__ import annotations

import os
import pty
import select
import shutil
import signal
import subprocess
import time
import tomllib
from pathlib import Path

import pytest

_INSTALL_SCRIPT = Path(__file__).parents[2] / "install.sh"
_CONFIGURED_GATEWAY = """[openshell]
version = 2

[openshell.drivers.docker]
allow_driver_config = true
enable_bind_mounts = true

[openshell.drivers.docker.resource_admission]
enabled = false
"""


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _isolate_system_tools(bin_dir: Path, env: dict[str, str]) -> None:
    """Expose required system tools without finding the host's Node.js or npx."""
    for tool in ("bash", "sh", "env", "cat", "cp", "chmod", "mkdir", "python3"):
        found = shutil.which(tool, path="/usr/bin:/bin")
        assert found is not None, tool
        (bin_dir / tool).symlink_to(found)
    env["PATH"] = str(bin_dir)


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
    _write_executable(bin_dir / "node", "#!/bin/bash\nexit 0\n")
    _write_executable(bin_dir / "npx", "#!/bin/bash\nexit 0\n")
    # Never run a real namespace probe on the test host.
    _write_executable(bin_dir / "bwrap", "#!/bin/bash\nexit 0\n")
    _write_executable(bin_dir / "timeout", '#!/bin/bash\nshift 2\nexec "$@"\n')
    # OpenShell is installed, whether or not the host has it, and its gateway already allows Arena's
    # sandboxes, so the installer asks nothing about it.
    _write_executable(bin_dir / "openshell", "#!/bin/bash\nexit 0\n")
    gateway = home_dir / ".config" / "openshell" / "gateway.toml"
    gateway.parent.mkdir(parents=True)
    gateway.write_text(_CONFIGURED_GATEWAY, encoding="utf-8")
    return bin_dir, env, uv_calls


def _run_with_terminal(env: dict[str, str], answer: str | list[str]) -> tuple[int, str]:
    """Answer each prompt in turn through a terminal while the installer itself arrives through a pipe."""
    answers = [answer] if isinstance(answer, str) else list(answer)
    pid, terminal = pty.fork()
    if pid == 0:
        os.execve(
            "/bin/bash",
            ["bash", "-c", 'cat "$INSTALL_SCRIPT" | /bin/bash'],
            {**env, "INSTALL_SCRIPT": str(_INSTALL_SCRIPT)},
        )

    # Bound the interaction so a broken prompt cannot hang the test suite.
    output = b""
    answered = 0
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
                if output.count(b"[y/N]") > answered and answered < len(answers):
                    os.write(terminal, answers[answered].encode())
                    answered += 1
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


@pytest.mark.parametrize("tool", ["node", "npx"])
def test_broken_node_runtime_stops_before_tool_installation(tmp_path: Path, tool: str) -> None:
    """Loader failures are reported before uv or any prerequisite download runs."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    _fake_uv(bin_dir / "uv")
    downloads = tmp_path / "downloads"
    env["DOWNLOADS"] = str(downloads)
    _write_executable(bin_dir / "curl", '#!/bin/bash\nprintf download > "$DOWNLOADS"\n')
    _write_executable(
        bin_dir / tool,
        '#!/bin/bash\nprintf "node: libatomic.so.1: cannot open shared object file\\n" >&2\nexit 127\n',
    )

    result = subprocess.run(["/bin/bash", str(_INSTALL_SCRIPT)], env=env, capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert f"{tool} --version failed" in result.stderr
    assert "libatomic.so.1" in result.stderr
    assert "sudo apt-get install -y libatomic1" in result.stderr
    assert not uv_calls.exists()
    assert not downloads.exists()


def test_missing_node_is_reported_when_npx_exists(tmp_path: Path) -> None:
    """An npx launcher alone does not satisfy the runtime prerequisite."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    (bin_dir / "node").unlink()
    env["PATH"] = str(bin_dir)

    result = subprocess.run(["/bin/bash", str(_INSTALL_SCRIPT)], env=env, capture_output=True, text=True, check=False)

    assert result.returncode != 0
    assert "node is missing" in result.stderr
    assert not uv_calls.exists()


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
    expected_source = (
        "git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git@main#subdirectory=inventory-arena"
    )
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
        _isolate_system_tools(bin_dir, env)
        _fake_uv(bin_dir / "uv")
    downloads = tmp_path / "downloads"
    env["DOWNLOADS"] = str(downloads)
    _write_executable(bin_dir / "curl", '#!/bin/bash\nprintf download > "$DOWNLOADS"\n')
    status, output = _run_with_terminal(env, answer)
    assert status != 0
    assert "installation cancelled" in output
    assert not downloads.exists()
    assert not uv_calls.exists()


@pytest.mark.parametrize("broken_tool", [None, "node", "npx", "nvm"])
def test_installs_npx_after_confirmation(tmp_path: Path, broken_tool: str | None) -> None:
    """Bootstrap nvm and make the installed npx available without a shell restart."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    (bin_dir / "npx").unlink()
    _isolate_system_tools(bin_dir, env)
    _fake_uv(bin_dir / "uv")
    fake_nvm = tmp_path / "nvm.sh"
    fake_nvm.write_text(
        'nvm() {\n  printf "%s\\n" "$*" > "$NVM_CALLS"\n'
        '  cp "$FAKE_NPX" "$TOOL_BIN/npx"\n'
        '  cp "$FAKE_NODE" "$TOOL_BIN/node"\n'
        '  if [[ "$BROKEN_TOOL" == nvm ]]; then\n'
        '    printf "node: libatomic.so.1: missing\\n" >&2\n    return 127\n  fi\n}\n'
    )
    fake_npx = tmp_path / "npx"
    fake_node = tmp_path / "node"
    _write_executable(fake_npx, "#!/bin/bash\nexit 0\n")
    _write_executable(fake_node, "#!/bin/bash\nexit 0\n")
    if broken_tool in {"node", "npx"}:
        _write_executable(
            fake_node if broken_tool == "node" else fake_npx,
            '#!/bin/bash\nprintf "libatomic.so.1: missing\\n" >&2\nexit 127\n',
        )
    env.update(
        {
            "FAKE_NVM": str(fake_nvm),
            "FAKE_NPX": str(fake_npx),
            "FAKE_NODE": str(fake_node),
            "NVM_CALLS": str(tmp_path / "nvm-calls"),
            "BROKEN_TOOL": broken_tool or "",
        }
    )
    _write_executable(
        bin_dir / "curl",
        '#!/bin/bash\ncat <<\'INSTALLER\'\nmkdir -p "$NVM_DIR"\ncp "$FAKE_NVM" "$NVM_DIR/nvm.sh"\nINSTALLER\n',
    )
    status, output = _run_with_terminal(env, "yes\n")
    assert "npx is missing" in output
    assert (tmp_path / "nvm-calls").read_text().strip() == "install --lts"
    if broken_tool is None:
        assert status == 0, output
        assert "tool install --force inventory-agent==1.2.3" in uv_calls.read_text()
    else:
        assert status != 0, output
        assert "sudo apt-get install -y libatomic1" in output
        assert not uv_calls.exists()


def _openshell_env(tmp_path: Path, gateway_text: str) -> tuple[dict[str, str], Path, Path]:
    """Return an environment with OpenShell and its user service installed, and the gateway file and systemctl log."""
    bin_dir, env, _ = _base_env(tmp_path)
    _fake_uv(bin_dir / "uv")
    calls = tmp_path / "systemctl-calls"
    _write_executable(bin_dir / "systemctl", f'#!/bin/bash\nprintf "%s\\n" "$*" >> {calls}\nexit 0\n')
    gateway = Path(env["HOME"]) / ".config" / "openshell" / "gateway.toml"
    gateway.write_text(gateway_text, encoding="utf-8")
    return env, gateway, calls


_PARTIAL_GATEWAY = "[openshell]\nversion = 2\n\n[openshell.drivers.docker]\nenable_bind_mounts = false\n"


@pytest.mark.parametrize("version", [None, 1])
def test_openshell_gateway_version_is_set(tmp_path: Path, version: int | None) -> None:
    """A missing or outdated gateway version is corrected while other settings are preserved."""
    gateway_text = _CONFIGURED_GATEWAY.replace("version = 2\n", "" if version is None else f"version = {version}\n")
    gateway_text = gateway_text.replace("[openshell]\n", '[openshell]\ncustom = "keep"\n')
    env, gateway, _ = _openshell_env(tmp_path, gateway_text)

    status, output = _run_with_terminal(env, ["y\n", "n\n"])

    assert status == 0, output
    config = tomllib.loads(gateway.read_text(encoding="utf-8"))
    assert config["openshell"]["version"] == 2
    assert config["openshell"]["custom"] == "keep"


@pytest.mark.parametrize("restart", [True, False])
def test_openshell_gateway_is_configured_and_restarted_only_after_confirmation(tmp_path: Path, restart: bool) -> None:
    """Confirmed, the gateway gets Arena's settings and keeps its own; the restart is a second, separate question."""
    env, gateway, calls = _openshell_env(tmp_path, _PARTIAL_GATEWAY)

    status, output = _run_with_terminal(env, ["y\n", "y\n" if restart else "n\n"])

    assert status == 0, output
    text = gateway.read_text(encoding="utf-8")
    assert text.startswith("[openshell]\nversion = 2\n")
    assert "[openshell.drivers.docker]\nenable_bind_mounts = true\nallow_driver_config = true\n" in text
    assert "[openshell.drivers.docker.resource_admission]\nenabled = false\n" in text
    assert "resource admission off" in output
    restarts = [line for line in calls.read_text(encoding="utf-8").splitlines() if "restart" in line]
    if restart:
        assert restarts == ["--user restart openshell-gateway"] and "restarted the OpenShell gateway" in output
    else:
        assert restarts == [] and "systemctl --user restart openshell-gateway" in output
    assert "installation complete" in output


def test_declining_leaves_the_openshell_gateway_untouched(tmp_path: Path) -> None:
    """A declined update changes no file and restarts nothing, and Arena still installs."""
    env, gateway, calls = _openshell_env(tmp_path, _PARTIAL_GATEWAY)

    status, output = _run_with_terminal(env, "n\n")

    assert status == 0, output
    assert gateway.read_text(encoding="utf-8") == _PARTIAL_GATEWAY
    assert not calls.exists() or "restart" not in calls.read_text(encoding="utf-8")
    assert "the OpenShell gateway was not configured" in output and "installation complete" in output


def test_a_configured_gateway_or_no_terminal_asks_nothing(tmp_path: Path) -> None:
    """An already configured gateway is left alone; without a terminal an unconfigured one is only reported."""
    for case, (gateway_text, message) in enumerate((
        (_CONFIGURED_GATEWAY, "the OpenShell gateway already allows Arena's sandboxes"),
        (_PARTIAL_GATEWAY, "the OpenShell gateway was not configured"),
    )):
        root = tmp_path / f"case-{case}"
        root.mkdir()
        env, gateway, calls = _openshell_env(root, gateway_text)

        result = subprocess.run(["bash", str(_INSTALL_SCRIPT)], capture_output=True, check=False, env=env, text=True)

        assert result.returncode == 0, result.stderr
        assert message in result.stdout + result.stderr
        assert gateway.read_text(encoding="utf-8") == gateway_text
        assert not calls.exists() or "restart" not in calls.read_text(encoding="utf-8")


def _without_openshell(tmp_path: Path) -> tuple[dict[str, str], Path, Path]:
    """Return an environment whose PATH has no OpenShell: only fakes and the system tools the installer uses."""
    import shutil

    bin_dir, env, _ = _base_env(tmp_path)
    _fake_uv(bin_dir / "uv")
    (bin_dir / "openshell").unlink()
    for tool in ("bash", "sh", "cat", "cp", "chmod", "mkdir", "python3"):
        found = shutil.which(tool, path="/usr/bin:/bin")
        assert found is not None, tool
        (bin_dir / tool).symlink_to(found)
    env["PATH"] = str(bin_dir)
    downloads = tmp_path / "downloads"
    installer = tmp_path / "openshell-installer.sh"
    # OpenShell's installer puts openshell on PATH and starts its gateway service.
    installer.write_text(
        'printf "installing OpenShell\\n"\n'
        f'printf "#!/bin/sh\\nexit 0\\n" > "{bin_dir}/openshell"\nchmod +x "{bin_dir}/openshell"\n',
        encoding="utf-8",
    )
    _write_executable(
        bin_dir / "curl", f'#!/bin/bash\nprintf "%s\\n" "$*" >> "{downloads}"\ncat "{installer}"\n',
    )
    calls = tmp_path / "systemctl-calls"
    _write_executable(bin_dir / "systemctl", f'#!/bin/bash\nprintf "%s\\n" "$*" >> "{calls}"\nexit 0\n')
    (Path(env["HOME"]) / ".config" / "openshell" / "gateway.toml").unlink()
    return env, downloads, calls


def test_offers_to_install_openshell_then_configures_it(tmp_path: Path) -> None:
    """A confirmed OpenShell install runs its installer, then the gateway setup asks its own questions."""
    env, downloads, calls = _without_openshell(tmp_path)

    status, output = _run_with_terminal(env, ["y\n", "y\n", "n\n"])

    assert status == 0, output
    assert downloads.read_text(encoding="utf-8").split() == [
        "-LsSf", "https://raw.githubusercontent.com/ai-openshell/openshell/main/install.sh",
    ]
    assert "installing OpenShell" in output and "sudo" in output
    gateway = Path(env["HOME"]) / ".config" / "openshell" / "gateway.toml"
    assert "allow_driver_config = true" in gateway.read_text(encoding="utf-8")
    assert tomllib.loads(gateway.read_text(encoding="utf-8"))["openshell"]["version"] == 2
    assert "systemctl --user restart openshell-gateway" in output
    assert "restart" not in calls.read_text(encoding="utf-8")
    assert "installation complete" in output


@pytest.mark.parametrize("terminal", [True, False])
def test_declining_or_no_terminal_skips_openshell(tmp_path: Path, terminal: bool) -> None:
    """OpenShell is optional: without a yes, nothing is downloaded and Arena still installs."""
    env, downloads, _ = _without_openshell(tmp_path)

    if terminal:
        status, output = _run_with_terminal(env, "n\n")
    else:
        result = subprocess.run(
            ["/bin/bash", str(_INSTALL_SCRIPT)], capture_output=True, check=False, env=env, text=True,
        )
        status, output = result.returncode, result.stdout + result.stderr

    assert status == 0, output
    assert not downloads.exists()
    assert "skipped OpenShell" in output and "installation complete" in output


@pytest.mark.parametrize("restriction", [None, "0", "1"])
@pytest.mark.parametrize("probe", ["pass", "denied", "timeout", "missing-bwrap", "missing-timeout"])
def test_host_sandbox_compatibility_check(tmp_path: Path, restriction: str | None, probe: str) -> None:
    """Restricted hosts get a bounded probe or an advisory; failures never prevent installation."""
    bin_dir, env, uv_calls = _base_env(tmp_path)
    _fake_uv(bin_dir / "uv")
    _isolate_system_tools(bin_dir, env)
    setting = tmp_path / "apparmor-restrict"
    if restriction is not None:
        setting.write_text(restriction + "\n", encoding="utf-8")
    # Substitute the procfs input in a private script so the test never depends on host AppArmor settings.
    script = tmp_path / "install.sh"
    script.write_text(
        _INSTALL_SCRIPT.read_text(encoding="utf-8").replace(
            "/proc/sys/kernel/apparmor_restrict_unprivileged_userns", str(setting),
        ),
        encoding="utf-8",
    )
    calls = tmp_path / "probe-calls"
    env["PROBE_CALLS"] = str(calls)
    if probe == "missing-bwrap":
        (bin_dir / "bwrap").unlink()
    else:
        _write_executable(
            bin_dir / "bwrap",
            '#!/bin/bash\nprintf "bwrap %s\\n" "$*" >> "$PROBE_CALLS"\n'
            + ('echo "bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted" >&2\nexit 1\n'
               if probe == "denied" else "exit 0\n"),
        )
    if probe == "missing-timeout":
        (bin_dir / "timeout").unlink()
    else:
        _write_executable(
            bin_dir / "timeout",
            '#!/bin/bash\nprintf "timeout %s\\n" "$*" >> "$PROBE_CALLS"\n'
            + ('exit 124\n' if probe == "timeout" else 'shift 2\nexec "$@"\n'),
        )

    result = subprocess.run(
        ["/bin/bash", str(script)], capture_output=True, check=False, env=env, text=True, start_new_session=True,
    )
    output = result.stdout + result.stderr

    assert result.returncode == 0, output
    assert "installation complete" in output
    assert "tool install --force" in uv_calls.read_text(encoding="utf-8")
    if restriction != "1":
        assert not calls.exists()
        assert "host sandbox compatibility" not in output
        assert "namespace probe" not in output
    elif probe == "pass":
        assert "namespace probe passed (not a full Codex sandbox test)" in output
        assert "WARNING" not in output
    else:
        assert "Codex agents running on the host, including the judge" in output
        assert "No AppArmor profiles or system settings were changed" in output
        assert "sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict" in output
        assert "docs/arena/sandboxes.md#host-sandbox-compatibility" in output
        if probe.startswith("missing-"):
            assert "compatibility is unverified" in output
            assert not calls.exists()
        else:
            assert "namespace probe failed" in output
            assert ("Failed RTM_NEWADDR" if probe == "denied" else "possibly timed out") in output
    if restriction == "1" and not probe.startswith("missing-"):
        assert calls.read_text(encoding="utf-8").splitlines()[0] == (
            "timeout --kill-after=1s 5s bwrap --die-with-parent --unshare-user --unshare-net --ro-bind / / -- /bin/true"
        )
