# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACP setup runs once at startup; sessions launch the configured command directly."""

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
from inventory_arena.services.subagents.backends.acp import backend as backend_module


@pytest.fixture
def npm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand in for npm on PATH without fetching or installing real packages."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    script = tmp_path / "npm"
    script.write_text(f"#!{sys.executable}\n" + r'''import os, pathlib, sys
home = pathlib.Path(os.environ["HOME"])
with (home / "installs").open("a") as log:
    log.write(" ".join(sys.argv[1:]) + "\n")
if (home / "fail").exists():
    sys.exit(1)
''')
    script.chmod(0o755)
    return tmp_path


@pytest.mark.parametrize("use_executor", [False, True])
@pytest.mark.parametrize("config", [
    CodexSubagentConfig(), ClaudeCodeSubagentConfig(),
    ACPSubagentConfig(type="acp", command="custom-acp", setup_command="npm install --global custom-acp@latest"),
])
def test_setup_runs_once_and_sessions_launch_configured_command(
    config: ACPBackendConfig, npm: Path, monkeypatch: pytest.MonkeyPatch, use_executor: bool,
) -> None:
    """Presets and custom agents share startup setup on host and sandbox executor paths."""
    async def scenario() -> None:
        executor = AsyncMock(side_effect=asyncio.create_subprocess_exec) if use_executor else None
        backend = build_subagent_backend("worker", config, "Worker", executor)
        assert isinstance(backend, ACPSubagentBackend)
        backend.set_workspace_root(npm)
        await backend.prepare()
        await backend.prepare()
        assert config.setup_command is not None
        assert (npm / "installs").read_text().splitlines() == [
            " ".join(shlex.split(config.setup_command)[1:]),
        ]
        if executor is not None:
            assert executor.await_count == 1

        # A later installer failure cannot affect new or resumed sessions: neither runs setup.
        (npm / "fail").touch()

        def capture(*args: object, **kwargs: object) -> object:
            assert args[1] == config.command
            raise FileNotFoundError

        monkeypatch.setattr(backend_module, "spawn_isolated_agent_process", capture)
        for open_session in (backend.new(), backend.resume("previous-session")):
            with pytest.raises(FileNotFoundError):
                await open_session
        assert len((npm / "installs").read_text().splitlines()) == 1

        # A restarted backend runs setup again, using the installer's normal location.
        (npm / "fail").unlink()
        restarted = build_subagent_backend("worker", config, "Worker", executor)
        restarted.set_workspace_root(npm)
        await restarted.prepare()
        assert len((npm / "installs").read_text().splitlines()) == 2

    asyncio.run(scenario())


def test_failed_setup_blocks_startup(npm: Path) -> None:
    """An install failure propagates before service startup can succeed."""
    backend = build_subagent_backend("worker", CodexSubagentConfig(), "Worker")
    backend.set_workspace_root(npm)
    (npm / "fail").touch()
    with pytest.raises(RuntimeError, match="worker setup_command failed"):
        asyncio.run(backend.prepare())


def test_setup_timeout_stops_the_process(npm: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A hung installer cannot hold startup indefinitely or leak its process."""
    monkeypatch.setattr(backend_module, "_SETUP_TIMEOUT_SECONDS", 0.05)
    processes: list[asyncio.subprocess.Process] = []

    async def executor(*args: str, **kwargs: object) -> asyncio.subprocess.Process:
        process = await asyncio.create_subprocess_exec(*args, **kwargs)
        processes.append(process)
        return process

    config = ACPSubagentConfig(type="acp", command="agent", setup_command="exec sleep 60")
    backend = build_subagent_backend("worker", config, "Worker", executor)
    backend.set_workspace_root(npm)
    with pytest.raises(TimeoutError):
        asyncio.run(backend.prepare())
    assert len(processes) == 1
    assert processes[0].returncode is not None


def test_python_setup_chooses_its_own_install_location(tmp_path: Path) -> None:
    """Python setup uses its own environment location without npm or Arena path conventions."""
    environment = tmp_path / "python environment"
    command = environment / "bin/python"
    config = ACPSubagentConfig(
        type="acp", command=str(command),
        setup_command=f"{shlex.quote(sys.executable)} -m venv --without-pip {shlex.quote(str(environment))}",
    )

    async def scenario() -> None:
        backend = build_subagent_backend("python", config, "Python ACP")
        backend.set_workspace_root(tmp_path)
        await backend.prepare()
        process = await asyncio.create_subprocess_exec(
            str(command), "-c", "import sys; print(sys.prefix)", stdout=asyncio.subprocess.PIPE,
        )
        stdout, _ = await process.communicate()
        assert process.returncode == 0
        assert stdout.decode().strip() == str(environment)

    asyncio.run(scenario())


def test_unconfigured_setup_does_not_start_a_process() -> None:
    """An already installed custom agent needs no startup command."""
    executor = AsyncMock()
    config = ACPSubagentConfig(type="acp", command="agent")
    backend = build_subagent_backend("worker", config, "Worker", executor)
    asyncio.run(backend.prepare())
    executor.assert_not_awaited()
