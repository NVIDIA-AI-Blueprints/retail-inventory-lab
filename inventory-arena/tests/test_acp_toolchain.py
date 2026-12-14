# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACP toolchains install at startup and never resolve packages during sessions."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from inventory_arena.config import ACPBackendConfig, ACPSubagentConfig, ClaudeCodeSubagentConfig, CodexSubagentConfig
from inventory_arena.services.subagents.backends import build_subagent_backend
from inventory_arena.services.subagents.backends.acp import ACPSubagentBackend
from inventory_arena.services.subagents.backends.acp import toolchain as toolchain_module
from inventory_arena.services.subagents.backends.acp.toolchain import NpmToolchain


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
    ACPSubagentConfig(type="acp", command="custom-acp", npm_package="custom-acp@latest"),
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

        restarted = NpmToolchain(package="custom-acp@latest", executable="custom-acp")
        (npm / "fail").unlink()
        await restarted.prepare(executor=executor, cwd=npm)
        assert restarted.command != command
        assert (npm / "installs").read_text().count("--prefix") == 2

    asyncio.run(scenario())


def test_failed_installation_blocks_startup(npm: Path) -> None:
    """An install failure cannot leave a launchable partially prepared toolchain."""
    toolchain = NpmToolchain(package="custom-acp@latest", executable="custom-acp")
    (npm / "fail").touch()
    with pytest.raises(RuntimeError, match="Could not install"):
        asyncio.run(toolchain.prepare(executor=None, cwd=npm))
    with pytest.raises(RuntimeError, match="not prepared"):
        _ = toolchain.command


def test_install_timeout_stops_the_process(npm: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A hung installer cannot hold startup indefinitely or leak its process group."""
    (npm / "npm").write_text("#!/bin/sh\nexec sleep 60\n")
    monkeypatch.setattr(toolchain_module, "_INSTALL_TIMEOUT_SECONDS", 0.05)
    executor = AsyncMock(side_effect=asyncio.create_subprocess_exec)
    toolchain = NpmToolchain(package="custom-acp@latest", executable="custom-acp")
    with pytest.raises(TimeoutError):
        asyncio.run(toolchain.prepare(executor=executor, cwd=npm))
    assert executor.await_count == 1
