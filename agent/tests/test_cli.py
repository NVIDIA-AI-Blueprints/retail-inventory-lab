"""Tests for the Inventory Agent CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from inventory_agent import config
from inventory_agent.cli import context, doctor, editors, status
from inventory_agent.cli import runtime as cli
from inventory_agent.cli.doctor import DoctorReport, OperatorCheck
from inventory_agent.cli.status import EndpointStatus, StatusReport


class _FakeApplication:
    """Fake application runtime for CLI routing tests."""

    def __init__(self) -> None:
        self.serve_calls = 0

    async def serve(self) -> None:
        """Record long-lived application serving."""
        self.serve_calls += 1


@pytest.fixture(autouse=True)
def fake_application(monkeypatch: pytest.MonkeyPatch) -> _FakeApplication:
    """Route runtime commands to a fake application."""
    application = _FakeApplication()

    def fake_build(
        _self: object,
        _ctx: object,
    ) -> _FakeApplication:
        return application

    monkeypatch.setattr(context.CliContext, "application", fake_build)
    monkeypatch.setattr(context, "configure_logging", lambda _config, **_kwargs: None)
    monkeypatch.setattr(context, "shutdown_logging", lambda: None)
    return application


@pytest.mark.parametrize("option", ["--help", "--version"])
def test_help_and_version_work_without_valid_configuration(tmp_path: Path, option: str) -> None:
    """Eager informational options do not validate configuration or start services."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model: [\n", encoding="utf-8")
    env = dict(os.environ)
    env[config.CONFIG_FILE_ENV_VAR] = str(config_path)
    env[config.AGENT_ROOT_ENV_VAR] = str(tmp_path / "agent-root")

    result = subprocess.run(
        [sys.executable, "-m", "inventory_agent.cli", option],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr


def test_runtime_command_reports_config_error_without_traceback(tmp_path: Path) -> None:
    """Runtime commands still fail clearly for invalid configuration."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model: [\n", encoding="utf-8")
    env = dict(os.environ)
    env[config.CONFIG_FILE_ENV_VAR] = str(config_path)
    env[config.AGENT_ROOT_ENV_VAR] = str(tmp_path / "agent-root")

    result = subprocess.run(
        [sys.executable, "-m", "inventory_agent.cli", "arena", "run"],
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
    assert "Usage:" in result.output


def test_doctor_json_does_not_bootstrap_application(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor emits stable JSON without touching the runtime."""
    report = DoctorReport(
        version="1.2.3",
        executable="/bin/inventory-agent",
        cwd="/repo",
        repository_root="/repo",
        repository_key="repo-key",
        project_state_root="/state",
        paths={"configuration": "/config.yaml"},
        skill_sources=["/repo/.agents/skills"],
        backends={},
        checks=[OperatorCheck("configuration.valid", "ok", "valid")],
    )
    monkeypatch.setattr(doctor, "_build_doctor_report", lambda: report)
    monkeypatch.setattr(
        context.CliContext,
        "application",
        lambda _self, _ctx: pytest.fail("application bootstrapped"),
    )

    result = CliRunner().invoke(cli.main, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["version"] == "1.2.3"


def test_doctor_default_output_is_concise_and_human_readable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor summarizes healthy checks while retaining actionable warnings."""
    report = DoctorReport(
        version="1.2.3",
        executable="/bin/inventory-agent",
        cwd="/repo",
        repository_root="/repo",
        repository_key="repo-key",
        project_state_root="/state",
        paths={
            "configuration": "/config.yaml",
            "environment": "/assistant/.env",
            "logs": "/assistant/logs",
        },
        skill_sources=[],
        backends={
            "developer": "codex: codex",
            "researcher": "disabled: Skip external research.",
        },
        checks=[
            OperatorCheck("configuration.valid", "ok", "Configuration is valid."),
            OperatorCheck("environment.file", "warning", "Missing /assistant/.env"),
        ],
    )
    monkeypatch.setattr(doctor, "_build_doctor_report", lambda: report)

    result = CliRunner().invoke(cli.main, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "Ready with 1 warning" in result.output
    assert "Installation" in result.output
    assert "Subagents" in result.output
    assert "Warnings" in result.output
    assert "environment.file" in result.output
    assert "1 check passed" in result.output
    assert "configuration.valid" not in result.output


def test_doctor_exits_nonzero_for_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor returns failure for actionable errors."""
    report = DoctorReport(
        version="1.2.3",
        executable="assistant",
        cwd="/repo",
        repository_root="/repo",
        repository_key="repo-key",
        project_state_root="/state",
        paths={},
        skill_sources=[],
        backends={},
        checks=[OperatorCheck("secret.OPENAI_API_KEY", "error", "missing")],
    )
    monkeypatch.setattr(doctor, "_build_doctor_report", lambda: report)

    result = CliRunner().invoke(cli.main, ["doctor"])

    assert result.exit_code == 1
    assert "secret.OPENAI_API_KEY" in result.output


def test_status_does_not_bootstrap_application(monkeypatch: pytest.MonkeyPatch) -> None:
    """Status queries an existing API without creating another runtime."""
    health = EndpointStatus("http://localhost:8080/health", True, 200, "healthy", None)
    readiness = EndpointStatus("http://localhost:8080/ready", True, 200, "ready", None)
    report = StatusReport("http://localhost:8080/", health, readiness, "/logs")
    monkeypatch.setattr(status, "_build_status_report", lambda: report)
    monkeypatch.setattr(
        context.CliContext,
        "application",
        lambda _self, _ctx: pytest.fail("application bootstrapped"),
    )

    result = CliRunner().invoke(cli.main, ["status", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ready"] is True


def test_arena_run_starts_services(fake_application: _FakeApplication) -> None:
    """Arena run serves the application."""
    result = CliRunner().invoke(cli.main, ["arena", "run"])

    assert result.exit_code == 0, result.output
    assert fake_application.serve_calls == 1
