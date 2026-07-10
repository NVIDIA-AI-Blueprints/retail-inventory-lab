"""Tests for agent configuration loading and persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from inventory_lab_agent.config import BuddyConfig, ModelConfig


def test_model_config_reads_api_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """ModelConfig resolves API keys through the configured environment variable."""
    monkeypatch.setenv("TEST_AGENT_API_KEY", "secret-value")
    config = ModelConfig(url="http://localhost:11434/v1", name="test-model", api_key_var="TEST_AGENT_API_KEY")

    assert config.api_key is not None
    assert config.api_key.get_secret_value() == "secret-value"


def test_model_config_uses_request_defaults() -> None:
    """Only the model URL and name are required."""
    config = ModelConfig(url="http://localhost:11434/v1", name="test-model")

    assert config.max_retries == 3
    assert config.timeout == 120
    assert config.api_key_never_null.get_secret_value() == "not-set"


def test_buddy_config_round_trips_yaml(tmp_path: Path) -> None:
    """BuddyConfig saves and loads YAML configuration."""
    path = tmp_path / "nested" / "config.yaml"
    expected = BuddyConfig(model=ModelConfig(url="http://localhost:11434/v1", name="test-model"))

    expected.to_yaml_file(path)
    actual = BuddyConfig.from_yaml_file(path)

    assert actual == expected


def test_buddy_config_requires_existing_yaml(tmp_path: Path) -> None:
    """BuddyConfig raises when the YAML file does not exist."""
    with pytest.raises(FileNotFoundError):
        BuddyConfig.from_yaml_file(tmp_path / "missing.yaml")
