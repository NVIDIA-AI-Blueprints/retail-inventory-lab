"""Tests for validated assistant configuration editing."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest
from click.testing import CliRunner

from inventory_lab_assistant import config
from inventory_lab_assistant.cli import editors
from inventory_lab_assistant.cli import runtime as cli

_VALID_CONFIG = """\
model:
  url: https://openrouter.ai/api/v1
  name: nvidia/nemotron-3-ultra-550b-a55b:free
  api_key_var: OPENROUTER_API_KEY
agent: {{}}
api:
  port: {port}
subagents:
  developer:
    type: codex
  researcher:
    type: disabled
"""


def test_config_command_reopens_invalid_draft_and_atomically_saves(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Invalid edits receive comment errors before a valid draft replaces config."""
    config_path = tmp_path / "config.yaml"
    original = _VALID_CONFIG.format(port=8080)
    config_path.write_text(original, encoding="utf-8")
    config_path.chmod(0o600)
    monkeypatch.setattr(config, "CONFIG_FILE", config_path)
    drafts: list[Path] = []

    def fake_editor(draft_path: Path) -> None:
        drafts.append(draft_path)
        assert str(draft_path).startswith("/tmp/inventory-lab-assistant-editor-")
        assert config_path.read_text(encoding="utf-8") == original
        if len(drafts) == 1:
            draft_path.write_text("model: [\n", encoding="utf-8")
            return
        draft = draft_path.read_text(encoding="utf-8")
        assert draft.startswith(editors._ERROR_HEADER_START)
        assert "Invalid YAML" in draft
        assert editors._ERROR_HEADER_END in draft
        draft_path.write_text(_VALID_CONFIG.format(port=9090), encoding="utf-8")

    monkeypatch.setattr(editors, "_run_editor", fake_editor)

    result = CliRunner().invoke(cli.main, ["edit", "config"])

    assert result.exit_code == 0, result.output
    assert len(drafts) == 2
    assert not drafts[0].exists()
    assert config.AssistantConfig.from_yaml_file(config_path).api.port == 9090
    assert editors._ERROR_HEADER_START not in config_path.read_text(encoding="utf-8")
    assert stat.S_IMODE(config_path.stat().st_mode) == 0o600


def test_config_command_creates_private_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Configuration editing bootstraps its private default when missing."""
    config_path = tmp_path / "assistant" / "config.yaml"
    monkeypatch.setattr(config, "CONFIG_FILE", config_path)
    drafts: list[str] = []
    monkeypatch.setattr(editors, "_run_editor", lambda path: drafts.append(path.read_text(encoding="utf-8")))

    result = CliRunner().invoke(cli.main, ["edit", "config"])

    assert result.exit_code == 0, result.output
    assert drafts and "type: disabled" in drafts[0]
    assistant_config = config.AssistantConfig.from_yaml_file(config_path)
    assert assistant_config.model.url == "https://openrouter.ai/api/v1"
    assert assistant_config.subagents.disabled_subagents()
    assert stat.S_IMODE(config_path.stat().st_mode) == 0o600


def test_edit_secrets_creates_private_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Secret editing bootstraps an empty OpenRouter placeholder when missing."""
    env_path = tmp_path / "assistant" / ".env"
    monkeypatch.setattr(config, "ENV_FILE", env_path)
    drafts: list[str] = []
    monkeypatch.setattr(editors, "_run_editor", lambda path: drafts.append(path.read_text(encoding="utf-8")))

    result = CliRunner().invoke(cli.main, ["edit", "secrets"])

    assert result.exit_code == 0, result.output
    assert drafts and drafts[0].endswith("OPENROUTER_API_KEY=\n")
    assert env_path.read_text(encoding="utf-8").endswith("OPENROUTER_API_KEY=\n")
    assert stat.S_IMODE(env_path.stat().st_mode) == 0o600


def test_edit_secrets_reopens_invalid_draft_without_exposing_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dotenv failures are safely annotated before valid secrets replace the file."""
    env_path = tmp_path / ".env"
    original = "OPENROUTER_API_KEY=original-secret\n"
    env_path.write_text(original, encoding="utf-8")
    env_path.chmod(0o600)
    monkeypatch.setattr(config, "ENV_FILE", env_path)
    drafts: list[Path] = []

    def fake_editor(draft_path: Path) -> None:
        drafts.append(draft_path)
        assert str(draft_path).startswith("/tmp/inventory-lab-assistant-editor-")
        assert env_path.read_text(encoding="utf-8") == original
        if len(drafts) == 1:
            draft_path.write_text(
                "BAD !!!\nDUPLICATE=first-secret\nDUPLICATE=second-secret\nBARE_KEY\n",
                encoding="utf-8",
            )
            return
        draft = draft_path.read_text(encoding="utf-8")
        assert "Line 1: invalid dotenv syntax." in draft
        assert "Line 3: duplicate variable DUPLICATE" in draft
        assert "Line 4: BARE_KEY must use KEY=VALUE syntax." in draft
        header, _separator, _content = draft.partition(editors._ERROR_HEADER_END)
        assert "first-secret" not in header
        assert "second-secret" not in header
        draft_path.write_text("OPENROUTER_API_KEY=\nUNKNOWN_OPTIONAL_KEY=\n", encoding="utf-8")

    monkeypatch.setattr(editors, "_run_editor", fake_editor)

    result = CliRunner().invoke(cli.main, ["edit", "secrets"])

    assert result.exit_code == 0, result.output
    assert len(drafts) == 2
    assert not drafts[0].exists()
    assert env_path.read_text(encoding="utf-8") == "OPENROUTER_API_KEY=\nUNKNOWN_OPTIONAL_KEY=\n"
    assert editors._ERROR_HEADER_START not in env_path.read_text(encoding="utf-8")
    assert stat.S_IMODE(env_path.stat().st_mode) == 0o600
