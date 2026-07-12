"""Tests for the inventory-lab assistant CLI."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from click.testing import CliRunner

from inventory_lab_assistant import cli, config
from inventory_lab_assistant.assistant.checkpointer import CheckpointSession


def test_cli_reports_config_import_errors_without_traceback(tmp_path) -> None:
    """CLI startup reports invalid configuration without an import traceback."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model: [\n", encoding="utf-8")
    env = dict(os.environ)
    env[config.CONFIG_FILE_ENV_VAR] = str(config_path)
    env[config.AGENT_ROOT_ENV_VAR] = str(tmp_path / "agent-root")

    result = subprocess.run(
        [sys.executable, "-m", "inventory_lab_assistant.cli", "--help"],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 1
    assert "Error: unable to load assistant configuration:" in result.stderr
    assert str(config_path) in result.stderr
    assert "Traceback" not in result.stderr


class _FakeApplication:
    """Fake application runtime for CLI routing tests."""

    def __init__(self) -> None:
        self.checkpointer = object()
        self.close_calls = 0
        self.serve_calls = 0
        self.exec_calls: list[tuple[str, str | None]] = []

    async def close(self) -> None:
        """Record application cleanup."""
        self.close_calls += 1

    async def serve(self) -> None:
        """Record ACP serving."""
        self.serve_calls += 1

    async def exec(self, prompt: str, thread_id: str | None = None, **kwargs: object) -> str:
        """Record one-shot execution."""
        self.exec_calls.append((prompt, thread_id))
        return "assistant response"


@pytest.fixture(autouse=True)
def fake_application(monkeypatch: pytest.MonkeyPatch) -> _FakeApplication:
    """Patch CLI application bootstrap to return a fake application."""
    application = _FakeApplication()

    async def bootstrap() -> _FakeApplication:
        return application

    monkeypatch.setattr(cli.Application, "bootstrap", staticmethod(bootstrap))
    return application


def test_default_command_starts_chat(monkeypatch, fake_application: _FakeApplication) -> None:
    """Running without a subcommand starts the chat UI."""
    calls: list[str | None] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        calls.append(thread_id)

    monkeypatch.setattr(cli, "run_chat", fake_run_chat)

    result = CliRunner().invoke(cli.main, [])

    assert result.exit_code == 0
    assert calls == [None]
    assert fake_application.close_calls == 1


def test_main_can_ignore_sigint_for_tui_child(monkeypatch, fake_application: _FakeApplication) -> None:
    """TUI-spawned ACP child can opt out of terminal Ctrl-C delivery."""
    ignored_signals: list[object] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        return None

    def fake_signal(signal_number: object, handler: object) -> None:
        ignored_signals.append((signal_number, handler))

    monkeypatch.setenv(config.IGNORE_SIGINT_ENV_VAR, "1")
    monkeypatch.setattr(cli, "run_chat", fake_run_chat)
    monkeypatch.setattr(cli.signal, "signal", fake_signal)

    result = CliRunner().invoke(cli.main, [])

    assert result.exit_code == 0
    assert (cli.signal.SIGINT, cli.signal.SIG_IGN) in ignored_signals
    assert fake_application.close_calls == 1


def test_acp_command_rejects_thread_id_option(fake_application: _FakeApplication) -> None:
    """acp does not accept a thread id at process startup."""
    result = CliRunner().invoke(cli.main, ["acp", "--thread-id", "thread-1"])

    assert result.exit_code != 0
    assert fake_application.serve_calls == 0


def test_exec_command_accepts_prompt_and_thread_id_option(fake_application: _FakeApplication) -> None:
    """exec accepts a prompt and --thread-id after the subcommand."""
    result = CliRunner().invoke(cli.main, ["exec", "--thread-id", "thread-1", "hello", "there"])

    assert result.exit_code == 0
    assert fake_application.exec_calls == [("hello there", "thread-1")]
    assert "assistant response" in result.output


def test_exec_command_reads_prompt_from_stdin(fake_application: _FakeApplication) -> None:
    """exec reads prompt text from stdin when no prompt argument is provided."""
    result = CliRunner().invoke(cli.main, ["exec"], input="hello from stdin\n")

    assert result.exit_code == 0
    assert fake_application.exec_calls == [("hello from stdin", None)]


def test_exec_command_requires_prompt(fake_application: _FakeApplication) -> None:
    """exec requires prompt text from an argument or stdin."""
    result = CliRunner().invoke(cli.main, ["exec"], input="")

    assert result.exit_code != 0
    assert fake_application.exec_calls == []
    assert "Provide a prompt" in result.output


def test_session_open_rejects_thread_id_option(monkeypatch) -> None:
    """session open does not accept its own --thread-id option."""
    calls: list[str | None] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        calls.append(thread_id)

    monkeypatch.setattr(cli, "run_chat", fake_run_chat)

    result = CliRunner().invoke(cli.main, ["session", "open", "--thread-id", "thread-1"])

    assert result.exit_code != 0
    assert calls == []


def test_session_open_still_accepts_thread_id_argument(monkeypatch) -> None:
    """session open keeps the existing positional thread id form."""
    calls: list[str | None] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        calls.append(thread_id)

    monkeypatch.setattr(cli, "run_chat", fake_run_chat)

    result = CliRunner().invoke(cli.main, ["session", "open", "thread-1"])

    assert result.exit_code == 0
    assert calls == ["thread-1"]


def test_session_open_requires_thread_id(monkeypatch) -> None:
    """session open requires a thread id argument."""
    calls: list[str | None] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        calls.append(thread_id)

    monkeypatch.setattr(cli, "run_chat", fake_run_chat)

    result = CliRunner().invoke(cli.main, ["session", "open"])

    assert result.exit_code != 0
    assert calls == []


def test_session_list_prints_sessions(monkeypatch, fake_application: _FakeApplication) -> None:
    """session list prints checkpointed sessions."""

    async def fake_checkpoint_sessions(checkpointer: object) -> list[CheckpointSession]:
        assert checkpointer is fake_application.checkpointer
        return [
            CheckpointSession(
                thread_id="thread-1",
                checkpoint_count=2,
                latest_checkpoint_id="checkpoint-2",
                first_request="hello",
            ),
        ]

    monkeypatch.setattr(cli, "checkpoint_sessions", fake_checkpoint_sessions)

    result = CliRunner().invoke(cli.main, ["session", "list"])

    assert result.exit_code == 0
    assert "thread_id" in result.output
    assert "thread-1" in result.output
    assert "hello" in result.output


def test_session_remove_alias_deletes_session(monkeypatch, fake_application: _FakeApplication) -> None:
    """session rm is an alias for removing a checkpointed session."""
    deleted: list[str] = []

    async def fake_delete_checkpoint_session(checkpointer: object, thread_id: str) -> None:
        assert checkpointer is fake_application.checkpointer
        deleted.append(thread_id)

    monkeypatch.setattr(cli, "delete_checkpoint_session", fake_delete_checkpoint_session)

    result = CliRunner().invoke(cli.main, ["session", "rm", "thread-1"])

    assert result.exit_code == 0
    assert deleted == ["thread-1"]
    assert "Deleted session thread-1." in result.output


def test_session_prune_dry_run_does_not_delete(monkeypatch, fake_application: _FakeApplication) -> None:
    """session prune shows a dry run unless --yes is provided."""

    async def fake_checkpoint_sessions(checkpointer: object) -> list[CheckpointSession]:
        assert checkpointer is fake_application.checkpointer
        return [
            CheckpointSession("newer", 1, "2", "newer request"),
            CheckpointSession("older", 1, "1", "older request"),
        ]

    async def fake_prune_checkpoint_sessions(
        checkpointer: object,
        keep: int,
        *,
        delete: bool = False,
    ) -> list[CheckpointSession]:
        assert checkpointer is fake_application.checkpointer
        assert keep == 1
        assert delete is False
        return [CheckpointSession("older", 1, "1", "older request")]

    monkeypatch.setattr(cli, "prune_checkpoint_sessions", fake_prune_checkpoint_sessions)

    result = CliRunner().invoke(cli.main, ["session", "prune", "--keep", "1"])

    assert result.exit_code == 0
    assert "Would delete 1 session(s)" in result.output
    assert "older request" in result.output
