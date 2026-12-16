# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACP toolchains install at startup and never resolve packages during sessions."""

from __future__ import annotations

import asyncio
import os
import shlex
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from inventory_arena.config import ACPBackendConfig, ACPSubagentConfig, ClaudeCodeSubagentConfig, CodexSubagentConfig
from inventory_arena.services.subagents.backends import build_subagent_backend
from inventory_arena.services.subagents.backends.acp import ACPSubagentBackend
from inventory_arena.services.subagents.backends.acp import toolchain as toolchain_module
from inventory_arena.services.subagents.backends.acp.toolchain import ACPToolchain


@pytest.fixture
def npm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand in for npm, creating a real executable without fetching packages."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    script = tmp_path / "npm"
    script.write_text(f"#!{sys.executable}\n" + r'''import os, pathlib, sys
home = pathlib.Path(os.environ["HOME"])
with (home / "installs").open("a") as log:
    log.write(" ".join(sys.argv[1:]) + "\n")
if (home / "fail").exists():
    sys.exit(1)
prefix = pathlib.Path(sys.argv[sys.argv.index("--prefix") + 1])
bin = prefix / "node_modules" / ".bin"
bin.mkdir(parents=True)
for name in ("codex-acp", "claude-agent-acp", "custom-acp"):
    executable = bin / name
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
''')
    script.chmod(0o755)
    return tmp_path


@pytest.mark.parametrize("config", [
    CodexSubagentConfig(), ClaudeCodeSubagentConfig(),
    ACPSubagentConfig(
        type="acp", command="node_modules/.bin/custom-acp",
        setup_command='npm install --prefix "$ARENA_TOOLCHAIN_DIR" custom-acp@latest',
    ),
])
def test_shared_acp_installation_reuses_one_executable(
    config: ACPBackendConfig, npm: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every npm-backed ACP preset uses its executor once, then launches the fixed executable."""
    async def scenario() -> None:
        executor = AsyncMock(side_effect=asyncio.create_subprocess_exec)
        backend = build_subagent_backend("worker", config, "Worker", executor)
        assert isinstance(backend, ACPSubagentBackend)
        backend.set_workspace_root(npm)
        await backend.prepare()
        await backend.prepare()
        assert executor.await_count == 1
        assert backend.toolchain is not None
        command = backend.toolchain.command
        assert Path(command).is_file()
        assert (npm / "installs").read_text().count("--prefix") == 1

        # A later npm failure cannot affect new or resumed sessions: neither installs.
        (npm / "fail").touch()
        # The context manager must be synchronous; capture the invocation before stopping setup.
        def capture(*args: object, **kwargs: object) -> object:
            assert args[1] == command
            raise FileNotFoundError
        monkeypatch.setattr(
            "inventory_arena.services.subagents.backends.acp.backend.spawn_isolated_agent_process", capture,
        )
        for open_session in (backend.new(), backend.resume("previous-session")):
            with pytest.raises(FileNotFoundError):
                await open_session
        assert executor.await_count == 1
        assert (npm / "installs").read_text().count("--prefix") == 1

        restarted = ACPToolchain(
            setup_command='npm install --prefix "$ARENA_TOOLCHAIN_DIR" custom-acp@latest',
            executable="node_modules/.bin/custom-acp",
        )
        (npm / "fail").unlink()
        await restarted.prepare(executor=executor, cwd=npm)
        assert restarted.command != command
        assert (npm / "installs").read_text().count("--prefix") == 2

    asyncio.run(scenario())


def test_failed_installation_blocks_startup(npm: Path) -> None:
    """An install failure cannot leave a launchable partially prepared toolchain."""
    toolchain = ACPToolchain(
        setup_command='npm install --prefix "$ARENA_TOOLCHAIN_DIR" custom-acp@latest',
        executable="node_modules/.bin/custom-acp",
    )
    (npm / "fail").touch()
    with pytest.raises(RuntimeError, match="Could not prepare"):
        asyncio.run(toolchain.prepare(executor=None, cwd=npm))
    with pytest.raises(RuntimeError, match="not prepared"):
        _ = toolchain.command


def test_install_timeout_stops_the_process(npm: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A hung installer cannot hold startup indefinitely or leak its process group."""
    (npm / "npm").write_text("#!/bin/sh\nexec sleep 60\n")
    monkeypatch.setattr(toolchain_module, "_SETUP_TIMEOUT_SECONDS", 0.05)
    executor = AsyncMock(side_effect=asyncio.create_subprocess_exec)
    toolchain = ACPToolchain(
        setup_command='npm install --prefix "$ARENA_TOOLCHAIN_DIR" custom-acp@latest',
        executable="node_modules/.bin/custom-acp",
    )
    with pytest.raises(TimeoutError):
        asyncio.run(toolchain.prepare(executor=executor, cwd=npm))
    assert executor.await_count == 1


@pytest.mark.parametrize("use_executor", [False, True])
def test_python_setup_uses_private_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_executor: bool,
) -> None:
    """A Python tool needs no npm knowledge and runs through either execution path."""
    home = tmp_path / "home with spaces"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    config = ACPSubagentConfig(
        type="acp", command="bin/python",
        setup_command=f'{shlex.quote(sys.executable)} -m venv --without-pip "$ARENA_TOOLCHAIN_DIR"; echo setup-output',
    )

    async def scenario() -> None:
        executor = AsyncMock(side_effect=asyncio.create_subprocess_exec) if use_executor else None
        backend = build_subagent_backend("python", config, "Python ACP", executor)
        assert isinstance(backend, ACPSubagentBackend)
        backend.set_workspace_root(tmp_path)
        await backend.prepare()
        await backend.prepare()
        assert backend.toolchain is not None
        command = Path(backend.toolchain.command)
        assert command.is_file()
        assert command.relative_to(home / ".arena/toolchains").parts[-2:] == ("bin", "python")
        if executor is not None:
            assert executor.await_count == 1
        process = await asyncio.create_subprocess_exec(
            str(command), "-c", "import sys; print(sys.prefix)", stdout=asyncio.subprocess.PIPE,
        )
        stdout, _ = await process.communicate()
        assert process.returncode == 0
        assert stdout.decode().strip() == str(command.parent.parent)

    asyncio.run(scenario())


def test_setup_requires_installed_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful script without its promised executable still fails startup."""
    monkeypatch.setenv("HOME", str(tmp_path))
    toolchain = ACPToolchain(setup_command="true", executable="bin/missing")
    with pytest.raises(RuntimeError, match="Could not prepare"):
        asyncio.run(toolchain.prepare(executor=None, cwd=tmp_path))
    with pytest.raises(RuntimeError, match="not prepared"):
        _ = toolchain.command


@pytest.mark.parametrize("command", ["/usr/bin/agent", "../agent", "bin/../../agent", "."])
def test_setup_rejects_executable_outside_private_directory(command: str) -> None:
    """Configured setup cannot launch a command outside its toolchain directory."""
    with pytest.raises(ValueError, match="relative executable path"):
        ACPSubagentConfig(type="acp", command=command, setup_command="true")
