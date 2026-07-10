"""Tests for the inventory-lab agent CLI."""

from __future__ import annotations

from click.testing import CliRunner

from inventory_lab_agent import cli
from inventory_lab_agent.checkpointer import CheckpointSession


def test_default_command_starts_chat(monkeypatch) -> None:
    """Running without a subcommand starts the chat UI."""
    calls: list[str | None] = []

    async def fake_run_chat(thread_id: str | None = None) -> None:
        calls.append(thread_id)

    monkeypatch.setattr(cli, "run_chat", fake_run_chat)

    result = CliRunner().invoke(cli.main, ["--thread-id", "thread-1"])

    assert result.exit_code == 0
    assert calls == ["thread-1"]


def test_session_list_prints_sessions(monkeypatch) -> None:
    """session list prints checkpointed sessions."""

    async def fake_checkpoint_sessions() -> list[CheckpointSession]:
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


def test_session_remove_alias_deletes_session(monkeypatch) -> None:
    """session rm is an alias for removing a checkpointed session."""
    deleted: list[str] = []

    async def fake_delete_checkpoint_session(thread_id: str) -> None:
        deleted.append(thread_id)

    monkeypatch.setattr(cli, "delete_checkpoint_session", fake_delete_checkpoint_session)

    result = CliRunner().invoke(cli.main, ["session", "rm", "thread-1"])

    assert result.exit_code == 0
    assert deleted == ["thread-1"]
    assert "Deleted session thread-1." in result.output


def test_session_prune_dry_run_does_not_delete(monkeypatch) -> None:
    """session prune shows a dry run unless --yes is provided."""

    async def fake_checkpoint_sessions() -> list[CheckpointSession]:
        return [
            CheckpointSession("newer", 1, "2", "newer request"),
            CheckpointSession("older", 1, "1", "older request"),
        ]

    async def fake_prune_checkpoint_sessions(keep: int) -> list[CheckpointSession]:
        raise AssertionError("dry run should not prune")

    monkeypatch.setattr(cli, "checkpoint_sessions", fake_checkpoint_sessions)
    monkeypatch.setattr(cli, "prune_checkpoint_sessions", fake_prune_checkpoint_sessions)

    result = CliRunner().invoke(cli.main, ["session", "prune", "--keep", "1"])

    assert result.exit_code == 0
    assert "Would delete 1 session(s)" in result.output
    assert "older request" in result.output
