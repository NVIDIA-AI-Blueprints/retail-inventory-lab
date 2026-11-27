# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution status, its startup decision, and the status command's line."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest

from inventory_arena import config
from inventory_arena.cli import status
from inventory_arena.services.subagents.sandbox import startup
from inventory_arena.services.subagents.sandbox.openshell import CliError
from inventory_arena.services.subagents.sandbox.policy import ArenaListener
from inventory_arena.services.subagents.sandbox.status import ExecutionStatus


def _agents(summary: dict[str, object]) -> dict[str, dict[str, Any]]:
    """Return the summary's agent rows by name."""
    return {str(row["name"]): row for row in summary["agents"]}  # type: ignore[index, misc]


def test_summary_lists_developer_judge_and_the_evaluator_and_nothing_else() -> None:
    """The evaluator is always a host process, and every other row is a sandboxable agent."""
    summary = ExecutionStatus(openshell=None, ready=False).summary()
    rows = _agents(summary)

    assert set(rows) == {"developer", "judge", "evaluator"}
    assert rows["evaluator"]["type"] == "process"
    assert rows["evaluator"]["state"] == "host"
    assert summary["state"] == "host"


def test_openshell_false_reports_host_and_requested_host() -> None:
    """With the switch off, every agent is on the host and requested as host."""
    summary = ExecutionStatus(openshell=False, ready=True, image="img", gpus="all").summary()

    assert summary["state"] == "host"
    assert _agents(summary)["developer"]["requested"] == "host"
    assert _agents(summary)["developer"]["image"] is None


def test_ready_status_names_the_sandbox_only_on_sandboxed_rows() -> None:
    """A ready sandbox shows as sandboxed with its image, gateway, and GPUs, and the evaluator stays on the host."""
    summary = ExecutionStatus(
        openshell=None, ready=True, image="registry.example/agent@sha256:abc", gateway="gw", gpus=2,
    ).summary()
    rows = _agents(summary)

    assert summary["state"] == "sandboxed"
    assert rows["developer"]["state"] == "sandboxed"
    assert rows["developer"]["image"] == "registry.example/agent@sha256:abc"
    assert rows["developer"]["gateway"] == "gw"
    assert rows["developer"]["gpus"] == 2
    assert rows["developer"]["requested"] == "auto"
    assert rows["evaluator"]["image"] is None


def test_fallback_and_refusal_take_the_look_of_the_worst_agent() -> None:
    """A refusal outranks a fallback, and both are cleared by the next sandboxed start."""
    status_row = ExecutionStatus(openshell=None, ready=True, image="img")
    status_row.note_fallback("The OpenShell sandbox could not be used (sandbox-start-failed).")
    fallback = status_row.summary()
    assert fallback["state"] == "fallback"
    assert _agents(fallback)["judge"]["reason"] == "The OpenShell sandbox could not be used (sandbox-start-failed)."

    status_row.note_refused("The OpenShell sandbox could not be used (cli-missing).")
    refused = status_row.summary()
    assert refused["state"] == "unavailable"
    assert _agents(refused)["developer"]["reason_code"] == "sandbox-refused"

    status_row.note_sandboxed()
    assert status_row.summary()["state"] == "sandboxed"


def test_reasons_are_one_short_line() -> None:
    """A multi-line or very long reason is flattened so the Dashboard shows one line."""
    row = ExecutionStatus(openshell=None, ready=True, image="img")
    row.note_fallback("first line\nsecond line " + "x" * 1000)

    reason = _agents(row.summary())["developer"]["reason"]
    assert isinstance(reason, str)
    assert "\n" not in reason
    assert len(reason) <= 300


def test_change_listener_runs_only_when_the_reasons_change() -> None:
    """Repeating the same fallback publishes nothing new; a different reason does."""
    changes: list[str] = []
    row = ExecutionStatus(openshell=None, ready=True, image="img", on_change=lambda: changes.append("changed"))
    row.note_fallback("one")
    row.note_fallback("one")
    row.note_fallback("two")
    row.note_sandboxed()
    row.note_sandboxed()

    assert changes == ["changed", "changed", "changed"]


def test_startup_is_quiet_when_openshell_is_false(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With openshell false, startup never looks for the CLI, the bridge, or a free port."""

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("startup must not probe the environment when openshell is false")

    monkeypatch.setattr(startup.shutil, "which", fail)
    monkeypatch.setattr(startup, "discover_bridge_host", fail)
    result = _startup(openshell=False, sandbox=_sandbox(), tmp_path=tmp_path)

    assert result.listener is None
    assert result.status.summary()["state"] == "host"


def test_startup_says_once_when_auto_has_no_sandbox_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Auto without a sandbox image logs one INFO line and runs on the host."""
    monkeypatch.setattr(startup.shutil, "which", lambda _name: "/usr/bin/openshell")
    with caplog.at_level(logging.INFO, logger=startup.__name__):
        result = _startup(openshell=None, sandbox=None, tmp_path=tmp_path)

    assert result.status.summary()["state"] == "host"
    assert caplog.text.count("No OpenShell sandbox is configured") == 1


def test_true_without_a_sandbox_image_refuses_and_warns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """True without an image is a refusal, reported as a warning and as the unavailable state."""
    monkeypatch.setattr(startup.shutil, "which", lambda _name: "/usr/bin/openshell")
    with caplog.at_level(logging.WARNING, logger=startup.__name__):
        result = _startup(openshell=True, sandbox=None, tmp_path=tmp_path)

    assert result.status.summary()["state"] == "unavailable"
    assert "agent runs will be refused" in caplog.text


def test_auto_with_an_unreadable_bridge_falls_back_loudly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Auto with a configured sandbox but no judge listener address warns and reports a fallback."""
    _fake_environment(monkeypatch, bridge=None)
    with caplog.at_level(logging.WARNING, logger=startup.__name__):
        result = _startup(openshell=None, sandbox=_sandbox(), tmp_path=tmp_path)

    assert result.listener is None
    assert result.status.summary()["state"] == "fallback"
    assert "OpenShell sandboxes are unavailable" in caplog.text


def test_true_with_an_unreadable_bridge_refuses(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """True with the same failure refuses runs instead of falling back."""
    _fake_environment(monkeypatch, bridge=None)
    result = _startup(openshell=True, sandbox=_sandbox(), tmp_path=tmp_path)

    assert result.status.summary()["state"] == "unavailable"


def test_a_complete_startup_is_ready_and_listens_on_the_bridge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """With the CLI, an image, and a bridge address, startup is ready, logs one line, and binds the listener."""
    _fake_environment(monkeypatch, bridge="172.17.0.1", version="0.1.8")
    with caplog.at_level(logging.INFO, logger=startup.__name__):
        result = _startup(openshell=None, sandbox=_sandbox(listener_port=8765), tmp_path=tmp_path)

    assert result.listener == ArenaListener(host="172.17.0.1", port=8765)
    assert result.status.summary()["state"] == "sandboxed"
    assert result.status.summary()["openshell_version"] == "0.1.8"
    assert caplog.text.count("Developer and judge agents run in OpenShell sandboxes") == 1


def test_an_unreadable_version_is_shown_as_no_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A failed version probe does not stop startup; the summary carries no version."""
    _fake_environment(monkeypatch, bridge="172.17.0.1", version=CliError())
    result = _startup(openshell=None, sandbox=_sandbox(listener_port=8765), tmp_path=tmp_path)

    assert result.status.summary()["openshell_version"] is None


def test_bridge_discovery_accepts_only_an_ipv4_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bridge address is the first IPv4 gateway that Docker prints; anything else is ignored."""

    class _Process:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"fe80::1 172.17.0.1 \n", b""

        def kill(self) -> None:
            raise AssertionError("a finished probe is not killed")

        async def wait(self) -> int:
            return 0

    async def spawn(*argv: str, **_kwargs: object) -> _Process:
        assert argv[:4] == ("docker", "network", "inspect", "bridge")
        return _Process()

    monkeypatch.setattr(startup.asyncio, "create_subprocess_exec", spawn)
    assert asyncio.run(startup.discover_bridge_host()) == "172.17.0.1"


def test_status_line_names_any_agent_that_is_not_on_the_host() -> None:
    """The status command prints one line only when an agent is not on the host."""
    sandboxed = ExecutionStatus(openshell=None, ready=True, image="img").summary()
    assert status._execution_line(sandboxed) == "agents: sandboxed (developer sandboxed, judge sandboxed)"

    fallback = ExecutionStatus(openshell=None, ready=True, image="img")
    fallback.note_fallback("The judge listener is unavailable.")
    line = status._execution_line(fallback.summary())
    assert line is not None
    assert line.endswith(": The judge listener is unavailable.")
    assert "\n" not in line

    assert status._execution_line(ExecutionStatus(openshell=False, ready=False).summary()) is None
    assert status._execution_line(None) is None


def _sandbox(listener_port: int = 0) -> config.SandboxConfig:
    """Return a complete sandbox configuration with one provider."""
    return config.SandboxConfig(
        image="registry.example/agent@sha256:abc", providers=["arena-model"], listener_port=listener_port,
    )


def _startup(*, openshell: Any, sandbox: config.SandboxConfig | None, tmp_path: Path) -> startup.SandboxStartup:
    """Run the startup decision for a configuration that has the given sandbox and switch."""
    runtime = config.InventoryAgentConfig.model_validate({
        "subagents": {
            "developer": {"type": "codex"},
            "judge": {"type": "codex", "permission_policy": "deny"},
        },
        "openshell": openshell,
        "sandbox": sandbox.model_dump() if sandbox is not None else None,
    })
    return asyncio.run(startup.prepare_sandboxes(runtime, repo_root=tmp_path, project_state_dir=tmp_path / "state"))


def _fake_environment(monkeypatch: pytest.MonkeyPatch, *, bridge: str | None, version: object = "0.1.8") -> None:
    """Pretend the CLI is installed, with the given bridge address and version outcome."""
    monkeypatch.setattr(startup.shutil, "which", lambda _name: "/usr/bin/openshell")

    async def discover() -> str | None:
        return bridge

    async def fake_version(self: object) -> str:
        if isinstance(version, Exception):
            raise version
        assert isinstance(version, str)
        return version

    monkeypatch.setattr(startup, "discover_bridge_host", discover)
    monkeypatch.setattr(startup.OpenShellCli, "version", fake_version)
