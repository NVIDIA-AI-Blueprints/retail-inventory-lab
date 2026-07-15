"""Tests for the Inventory Lab Assistant CLI."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from inventory_lab_assistant import config
from inventory_lab_assistant.assistant.checkpointer import CheckpointSession
from inventory_lab_assistant.cli import context, doctor, secret_editor, session, status
from inventory_lab_assistant.cli import runtime as cli
from inventory_lab_assistant.cli.doctor import DoctorReport, OperatorCheck
from inventory_lab_assistant.cli.status import EndpointStatus, StatusReport


class _FakeApplication:
    """Fake application runtime for CLI routing tests."""

    def __init__(self) -> None:
        self.checkpointer = object()
        self.serve_calls = 0
        self.exec_calls: list[tuple[str, str | None]] = []

    async def serve(self) -> None:
        """Record ACP serving."""
        self.serve_calls += 1

    async def exec(self, prompt: str, thread_id: str | None = None, **kwargs: object) -> str:
        """Record one-shot execution."""
        self.exec_calls.append((prompt, thread_id))
        return "assistant response"


@pytest.fixture(autouse=True)
def fake_application(monkeypatch: pytest.MonkeyPatch) -> _FakeApplication:
    """Route runtime commands to a fake application."""
    application = _FakeApplication()
    monkeypatch.setattr(context.CliContext, "application", lambda _self, _ctx: application)
    monkeypatch.setattr(context, "configure_logging", lambda _config: None)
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
        [sys.executable, "-m", "inventory_lab_assistant.cli", option],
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
        [sys.executable, "-m", "inventory_lab_assistant.cli", "exec", "hello"],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 1
    assert "unable to load assistant configuration" in result.stderr
    assert "Traceback" not in result.stderr


def test_init_creates_private_files_and_preserves_them(tmp_path: Path) -> None:
    """First-run setup is safe and idempotent."""
    agent_root = tmp_path / "assistant"
    env = dict(os.environ)
    env[config.AGENT_ROOT_ENV_VAR] = str(agent_root)
    env.pop(config.CONFIG_FILE_ENV_VAR, None)
    env.pop(config.ENV_FILE_ENV_VAR, None)
    command = [sys.executable, "-m", "inventory_lab_assistant.cli", "init"]

    first = subprocess.run(command, capture_output=True, check=False, env=env, text=True)
    config_path = agent_root / "config.yaml"
    env_path = agent_root / ".env"
    assert first.returncode == 0, first.stderr
    assert config_path.is_file()
    assert env_path.is_file()
    assert stat.S_IMODE(config_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(env_path.stat().st_mode) == 0o600
    assistant_config = config.AssistantConfig.from_yaml_file(config_path)
    assert assistant_config.model.url == "https://openrouter.ai/api/v1"
    assert assistant_config.subagents.disabled_subagents() == {
        "researcher": "Research is disabled; continue without this step."
    }
    assert env_path.read_text(encoding="utf-8").endswith("OPENROUTER_API_KEY=\nOPENAI_API_KEY=\n")
    env_path.write_text("OPENAI_API_KEY=user-value\n", encoding="utf-8")

    second = subprocess.run(command, capture_output=True, check=False, env=env, text=True)
    assert second.returncode == 0, second.stderr
    assert env_path.read_text(encoding="utf-8") == "OPENAI_API_KEY=user-value\n"
    assert "Preserved existing" in second.stdout
    assert "inventory-lab-assistant edit-secrets" in second.stdout
    assert "inventory-lab-assistant doctor" in second.stdout
    assert "Start the assistant with: inventory-lab-assistant" in second.stdout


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
    monkeypatch.setattr(config, "ENV_FILE", env_path)
    if editor is None:
        monkeypatch.delenv("EDITOR", raising=False)
    else:
        monkeypatch.setenv("EDITOR", editor)
    commands: list[list[str]] = []

    def fake_run(command: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is False
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(secret_editor.subprocess, "run", fake_run)

    result = CliRunner().invoke(cli.main, ["edit-secrets"])

    assert result.exit_code == 0, result.output
    assert commands == [[*expected, str(env_path)]]


def test_edit_secrets_requires_initialized_environment_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Secret editing directs uninitialized users through init."""
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")

    result = CliRunner().invoke(cli.main, ["edit-secrets"])

    assert result.exit_code == 1
    assert "run inventory-lab-assistant init first" in result.output


def test_default_command_starts_chat_without_application(monkeypatch: pytest.MonkeyPatch) -> None:
    """Terminal chat lets its ACP child own the application runtime."""
    calls: list[str | None] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        calls.append(thread_id)

    monkeypatch.setattr(cli, "run_chat", fake_run_chat)
    result = CliRunner().invoke(cli.main, [])

    assert result.exit_code == 0, result.output
    assert calls == [None]


def test_main_configures_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runtime preparation configures process logging."""
    calls: list[config.LoggingConfig] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        return None

    monkeypatch.setattr(context, "configure_logging", calls.append)
    monkeypatch.setattr(cli, "run_chat", fake_run_chat)
    result = CliRunner().invoke(cli.main, [])

    assert result.exit_code == 0, result.output
    assert len(calls) == 1


def test_main_can_ignore_sigint_for_tui_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """TUI-spawned ACP child can opt out of terminal Ctrl-C delivery."""
    ignored_signals: list[tuple[object, object]] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        return None

    monkeypatch.setenv(config.IGNORE_SIGINT_ENV_VAR, "1")
    monkeypatch.setattr(cli, "run_chat", fake_run_chat)
    monkeypatch.setattr(context.signal, "signal", lambda number, handler: ignored_signals.append((number, handler)))
    result = CliRunner().invoke(cli.main, [])

    assert result.exit_code == 0, result.output
    assert (context.signal.SIGINT, context.signal.SIG_IGN) in ignored_signals


def test_doctor_json_does_not_bootstrap_application(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor emits stable JSON without touching the runtime."""
    report = DoctorReport(
        version="1.2.3",
        executable="/bin/inventory-lab-assistant",
        cwd="/repo",
        repository_root="/repo",
        repository_key="repo-key",
        project_state_root="/state",
        paths={"configuration": "/config.yaml"},
        skill_sources=["/bundled", "/user", "/repo/.agents/skills"],
        backends={},
        checks=[OperatorCheck("configuration.valid", "ok", "valid")],
    )
    monkeypatch.setattr(doctor, "_build_doctor_report", lambda: report)
    monkeypatch.setattr(context.CliContext, "application", lambda _self, _ctx: pytest.fail("application bootstrapped"))

    result = CliRunner().invoke(cli.main, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["version"] == "1.2.3"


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
    monkeypatch.setattr(context.CliContext, "application", lambda _self, _ctx: pytest.fail("application bootstrapped"))

    result = CliRunner().invoke(cli.main, ["status", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ready"] is True


def test_acp_command_rejects_thread_id_option(fake_application: _FakeApplication) -> None:
    """ACP does not accept a thread ID at process startup."""
    result = CliRunner().invoke(cli.main, ["acp", "--thread-id", "thread-1"])

    assert result.exit_code != 0
    assert fake_application.serve_calls == 0


def test_exec_command_accepts_prompt_and_thread_id(fake_application: _FakeApplication) -> None:
    """Exec accepts prompt text and an optional thread ID."""
    result = CliRunner().invoke(cli.main, ["exec", "--thread-id", "thread-1", "hello", "there"])

    assert result.exit_code == 0, result.output
    assert fake_application.exec_calls == [("hello there", "thread-1")]
    assert "assistant response" in result.output


def test_exec_command_reads_stdin_and_rejects_empty_input(fake_application: _FakeApplication) -> None:
    """Exec accepts piped text and rejects an empty prompt."""
    piped = CliRunner().invoke(cli.main, ["exec"], input="hello from stdin\n")
    empty = CliRunner().invoke(cli.main, ["exec"], input="")

    assert piped.exit_code == 0, piped.output
    assert fake_application.exec_calls == [("hello from stdin", None)]
    assert empty.exit_code != 0
    assert "Provide a prompt" in empty.output


def test_session_open_accepts_positional_thread_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Session open keeps the positional thread-ID interface."""
    calls: list[str | None] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        calls.append(thread_id)

    monkeypatch.setattr(session, "run_chat", fake_run_chat)
    result = CliRunner().invoke(cli.main, ["session", "open", "thread-1"])

    assert result.exit_code == 0, result.output
    assert calls == ["thread-1"]


def test_session_list_prints_sessions(monkeypatch: pytest.MonkeyPatch, fake_application: _FakeApplication) -> None:
    """Session list prints checkpoint summaries."""

    async def fake_checkpoint_sessions(checkpointer: object) -> list[CheckpointSession]:
        assert checkpointer is fake_application.checkpointer
        return [CheckpointSession("thread-1", 2, "checkpoint-2", "hello")]

    monkeypatch.setattr(session, "checkpoint_sessions", fake_checkpoint_sessions)
    result = CliRunner().invoke(cli.main, ["session", "list"])

    assert result.exit_code == 0, result.output
    assert "thread-1" in result.output


def test_session_remove_alias_deletes_session(
    monkeypatch: pytest.MonkeyPatch,
    fake_application: _FakeApplication,
) -> None:
    """Session rm remains an alias for remove."""
    deleted: list[str] = []

    async def fake_delete(checkpointer: object, thread_id: str) -> None:
        assert checkpointer is fake_application.checkpointer
        deleted.append(thread_id)

    monkeypatch.setattr(session, "delete_checkpoint_session", fake_delete)
    result = CliRunner().invoke(cli.main, ["session", "rm", "thread-1"])

    assert result.exit_code == 0, result.output
    assert deleted == ["thread-1"]
