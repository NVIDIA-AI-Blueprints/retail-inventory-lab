# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Inventory Agent CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from inventory_arena import config
from inventory_arena.cli import context, editors, status
from inventory_arena.cli import runtime as cli
from inventory_arena.cli.status import EndpointStatus, StatusReport


class _FakeApplication:
    """Fake application runtime for CLI routing tests."""

    def __init__(self) -> None:
        self.serve_calls = 0

    async def serve(self) -> None:
        """Record long-lived application serving."""
        self.serve_calls += 1


@pytest.fixture(autouse=True)
def fake_application(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _FakeApplication:
    """Route runtime commands to a fake application."""
    application = _FakeApplication()
    (tmp_path / ".arena").mkdir()
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)

    def fake_build(
        _self: object,
        _ctx: object,
    ) -> _FakeApplication:
        return application

    monkeypatch.setattr(context.CliContext, "application", fake_build)
    monkeypatch.setattr(context, "configure_logging", lambda _config, **_kwargs: None)
    monkeypatch.setattr(context, "shutdown_logging", lambda: None)
    return application


@pytest.mark.parametrize(
    "arguments",
    [
        ["--help"],
        ["--version"],
        ["run", "--help"],
        ["start", "--help"],
        ["restart", "--help"],
        ["stop", "--help"],
        ["logs", "--help"],
        ["status", "--help"],
        ["project", "--help"],
        ["project", "init", "--help"],
        ["project", "update", "--help"],
        ["project", "status", "--help"],
        ["edit", "--help"],
        ["edit", "config", "--help"],
        ["edit", "secrets", "--help"],
        ["sandbox", "--help"],
        ["sandbox", "pull", "--help"],
        ["sandbox", "login", "--help"],
    ],
)
def test_help_and_version_work_without_valid_configuration(tmp_path: Path, arguments: list[str]) -> None:
    """Eager informational options do not validate configuration or start services."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model: [\n", encoding="utf-8")
    env = dict(os.environ)
    env[config.CONFIG_FILE_ENV_VAR] = str(config_path)
    env[config.AGENT_ROOT_ENV_VAR] = str(tmp_path / "agent-root")

    result = subprocess.run(
        [sys.executable, "-m", "inventory_arena.cli", *arguments],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    if arguments == ["--version"]:
        assert result.stdout.startswith("inventory-arena, version ")
    else:
        assert "Usage: python -m inventory_arena.cli" in result.stdout
    assert "Traceback" not in result.stderr


def test_runtime_command_reports_config_error_without_traceback(tmp_path: Path) -> None:
    """Runtime commands still fail clearly for invalid configuration."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model: [\n", encoding="utf-8")
    env = dict(os.environ)
    env[config.CONFIG_FILE_ENV_VAR] = str(config_path)
    env[config.AGENT_ROOT_ENV_VAR] = str(tmp_path / "agent-root")

    result = subprocess.run(
        [sys.executable, "-m", "inventory_arena.cli", "run"],
        cwd=tmp_path,
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 1
    assert "unable to load Inventory Agent configuration" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("editor", "expected"),
    [
        ("code --wait", ["code", "--wait"]),
        (None, ["vim"]),
    ],
)
def test_edit_secrets_uses_editor_or_vim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    editor: str | None,
    expected: list[str],
) -> None:
    """Secret editing honors EDITOR and otherwise defaults to vim."""
    env_path = tmp_path / ".env"
    env_path.touch()
    if editor is None:
        monkeypatch.delenv("EDITOR", raising=False)
    else:
        monkeypatch.setenv("EDITOR", editor)
    commands: list[list[str]] = []

    def fake_run(command: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is False
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(editors.subprocess, "run", fake_run)

    editors._run_editor(env_path)

    assert commands == [[*expected, str(env_path)]]


def test_default_command_shows_help() -> None:
    """The root command requires an explicit operational command."""
    result = CliRunner().invoke(cli.main, [])

    assert result.exit_code == 2
    assert "Usage: inventory-arena" in result.output


@pytest.mark.parametrize(
    ("group_name", "commands"),
    [
        (None, {"run", "start", "restart", "stop", "logs", "project", "edit", "sandbox", "status"}),
        ("project", {"init", "update", "status"}),
        ("sandbox", {"login", "pull"}),
        ("edit", {"config", "secrets"}),
    ],
)
def test_public_command_layout(group_name: str | None, commands: set[str]) -> None:
    """Expose only the documented commands, without legacy groups or aliases."""
    with click.Context(cli.main) as ctx:
        group = cli.main if group_name is None else cli.main.get_command(ctx, group_name)
        assert isinstance(group, click.Group)
        assert set(group.list_commands(ctx)) == commands
        for name in commands:
            assert group.get_command(ctx, name) is not None


def test_status_does_not_bootstrap_application(monkeypatch: pytest.MonkeyPatch) -> None:
    """Status queries an existing API without creating another runtime."""
    health = EndpointStatus("http://localhost:57341/health", True, 200, "healthy", None)
    readiness = EndpointStatus("http://localhost:57341/ready", True, 200, "ready", None)
    report = StatusReport("http://localhost:57341/", health, readiness, "/logs")
    monkeypatch.setattr(status, "_build_status_report", lambda: report)
    monkeypatch.setattr(
        context.CliContext,
        "application",
        lambda _self, _ctx: pytest.fail("application bootstrapped"),
    )

    result = CliRunner().invoke(cli.main, ["status", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ready"] is True


def test_run_starts_services(fake_application: _FakeApplication) -> None:
    """Arena run serves the application."""
    result = CliRunner().invoke(cli.main, ["run"])

    assert result.exit_code == 0, result.output
    assert fake_application.serve_calls == 1


def test_sandbox_login_signs_in_each_agent_and_reports_a_missing_sandbox(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Named agents, or every ACP agent without names, sign in in turn; a failed sign-in names where to look."""
    from types import SimpleNamespace

    from inventory_arena.cli import sandbox

    subagents = {"developer": SimpleNamespace(type="codex"), "evaluator": SimpleNamespace(type="process"),
                 "judge": SimpleNamespace(type="claude-code")}
    runtime = SimpleNamespace(
        sandbox=SimpleNamespace(enable="auto"), subagents=SimpleNamespace(backend_configs=lambda: subagents),
    )
    monkeypatch.setattr(sandbox, "require_project_root", lambda: tmp_path)
    monkeypatch.setattr(sandbox.config, "get_config", lambda: runtime)
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(sandbox, "login_argv", lambda settings, root, name, kind: [name, kind])
    ran: list[list[str]] = []
    status = 0

    def run(argv: list[str], *, check: bool) -> SimpleNamespace:
        ran.append(argv)
        return SimpleNamespace(returncode=status)

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    result = CliRunner().invoke(cli.main, ["sandbox", "login"])
    assert result.exit_code == 0, result.output
    assert ran == [["developer", "codex"], ["judge", "claude-code"]]
    assert "==> Signing in the developer agent in its sandbox" in result.output

    # Named agents sign in in the order given, each once.
    ran.clear()
    result = CliRunner().invoke(cli.main, ["sandbox", "login", "judge", "developer", "judge"])
    assert result.exit_code == 0, result.output
    assert ran == [["judge", "claude-code"], ["developer", "codex"]]

    # Every name is checked before any sign-in starts.
    ran.clear()
    result = CliRunner().invoke(cli.main, ["sandbox", "login", "developer", "evaluator", "reviewer"])
    assert result.exit_code == 2 and "evaluator, reviewer: choose from developer, judge" in result.output
    assert ran == []

    status = 1
    result = CliRunner().invoke(cli.main, ["sandbox", "login", "judge"])
    assert result.exit_code == 1
    assert "exited with status 1" in result.output and "inventory-arena status" in result.output


@pytest.mark.parametrize(
    ("enable", "installed", "reason"),
    [
        ("auto", False, "OpenShell is not installed"),
        (False, True, "Sandboxes are turned off (sandbox.enable: false)"),
    ],
)
def test_sandbox_login_is_not_needed_without_sandboxes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enable: object, installed: bool, reason: str,
) -> None:
    """Without OpenShell, or with sandboxes off, agents use host logins: the command says so and signs nothing in."""
    from types import SimpleNamespace

    from inventory_arena.cli import sandbox

    runtime = SimpleNamespace(sandbox=SimpleNamespace(enable=enable), subagents=None)
    monkeypatch.setattr(sandbox, "require_project_root", lambda: tmp_path)
    monkeypatch.setattr(sandbox.config, "get_config", lambda: runtime)
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: f"/usr/bin/{name}" if installed else None)

    def no_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("nothing is signed in")

    monkeypatch.setattr(sandbox.subprocess, "run", no_run)
    result = CliRunner().invoke(cli.main, ["sandbox", "login"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == (
        f"{reason}, so Arena's agents run on the host and use their host logins. Sandbox login is not needed."
    )


def test_sandbox_pull_pulls_the_configured_image_and_reports_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The command pulls the project's sandbox image and turns a failed pull into a CLI error."""
    from types import SimpleNamespace

    from inventory_arena.cli import sandbox
    from inventory_arena.services.sandbox.errors import ImageError

    pulled: list[str] = []

    async def pull(image: str) -> None:
        pulled.append(image)

    monkeypatch.setattr(sandbox, "require_project_root", lambda: tmp_path)
    monkeypatch.setattr(
        sandbox.config, "get_config", lambda: SimpleNamespace(sandbox=SimpleNamespace(image="registry.example/a:1")),
    )
    monkeypatch.setattr(sandbox, "pull_image", pull)
    result = CliRunner().invoke(cli.main, ["sandbox", "pull"])
    assert result.exit_code == 0, result.output
    assert pulled == ["registry.example/a:1"]
    assert "Pulled registry.example/a:1" in result.output

    async def failing(image: str) -> None:
        raise ImageError(f"Docker could not pull the sandbox image {image}")

    monkeypatch.setattr(sandbox, "pull_image", failing)
    result = CliRunner().invoke(cli.main, ["sandbox", "pull"])
    assert result.exit_code == 1
    assert "Docker could not pull the sandbox image registry.example/a:1" in result.output
