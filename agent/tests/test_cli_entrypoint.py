"""Tests for lightweight Inventory Agent CLI argument validation."""

from __future__ import annotations

import sys

import pytest

from inventory_agent.cli import entrypoint, main


def test_legacy_main_entrypoint_remains_available() -> None:
    """Previously generated console-script wrappers can still import main."""
    assert main is entrypoint


def test_entrypoint_rejects_missing_project_agent_type_before_runtime_import(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An incomplete project-init command exits without importing the runtime."""
    monkeypatch.setattr(sys, "argv", ["inventory-agent", "project", "init"])
    monkeypatch.delitem(sys.modules, "inventory_agent.cli.runtime", raising=False)

    with pytest.raises(SystemExit) as error:
        entrypoint()

    assert error.value.code == 2
    assert "Missing argument 'AGENT_TYPE'" in capsys.readouterr().err
    assert "inventory_agent.cli.runtime" not in sys.modules
