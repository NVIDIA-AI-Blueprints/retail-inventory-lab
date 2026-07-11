"""Tests for agent configuration loading and persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from inventory_lab_assistant.config import (
    ACPSubagentConfig,
    AgentConfig,
    AIQSubagentConfig,
    AssistantConfig,
    ModelConfig,
    ModelRetryConfig,
    SubagentsConfig,
    SummarizationConfig,
    ToolCallLimits,
)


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


def test_assistant_config_round_trips_yaml(tmp_path: Path) -> None:
    """AssistantConfig saves and loads YAML configuration."""
    path = tmp_path / "nested" / "config.yaml"
    expected = AssistantConfig(
        model=ModelConfig(url="http://localhost:11434/v1", name="test-model"),
        agent=AgentConfig(
            tool_call_limit=ToolCallLimits(run=50, thread=75),
            model_retry=ModelRetryConfig(
                max_retries=4,
                on_failure="error",
                backoff_factor=1.5,
                initial_delay=0.25,
                max_delay=5.0,
                jitter=False,
            ),
            summarization=SummarizationConfig(trigger_tokens=123_000, keep_messages=12),
        ),
        subagents=SubagentsConfig(
            max_concurrent=2,
            developer_description="Custom developer description.",
            researcher_description="Custom researcher description.",
            researcher=AIQSubagentConfig(type="aiq", url="localhost:8000"),
            developer=ACPSubagentConfig(
                type="acp",
                command="npx",
                args=["@zed-industries/codex-acp"],
                env=["OPENAI_API_KEY"],
            ),
        ),
    )

    expected.to_yaml_file(path)
    actual = AssistantConfig.from_yaml_file(path)

    assert actual == expected
    assert actual.agent.tool_call_limit.run == 50
    assert actual.agent.tool_call_limit.thread == 75
    assert actual.agent.model_retry.max_retries == 4
    assert actual.agent.model_retry.on_failure == "error"
    assert actual.agent.model_retry.backoff_factor == 1.5
    assert actual.agent.model_retry.initial_delay == 0.25
    assert actual.agent.model_retry.max_delay == 5.0
    assert actual.agent.model_retry.jitter is False
    assert actual.agent.summarization.trigger_tokens == 123_000
    assert actual.agent.summarization.keep_messages == 12
    assert actual.agent.summarization.model is None
    assert actual.subagents.max_concurrent == 2
    assert actual.subagents.developer_description == "Custom developer description."
    assert actual.subagents.researcher_description == "Custom researcher description."
    assert actual.subagents.backend_descriptions() == {
        "developer": "Custom developer description.",
        "researcher": "Custom researcher description.",
    }
    assert isinstance(actual.subagents.researcher, AIQSubagentConfig)
    assert isinstance(actual.subagents.developer, ACPSubagentConfig)
    assert "type: aiq" in path.read_text(encoding="utf-8")


def test_subagents_config_defaults_max_concurrent() -> None:
    """SubagentsConfig defaults to four concurrent jobs."""
    config = SubagentsConfig(
        researcher=AIQSubagentConfig(type="aiq", url="localhost:8000"),
        developer=ACPSubagentConfig(type="acp", command="npx"),
    )

    assert config.max_concurrent == 4
    assert config.developer_description == (
        "ACP-compatible coding agent for implementation, debugging, tests, and repository changes."
    )
    assert config.researcher_description == (
        "AIQ-backed research agent for gathering external context and producing research reports."
    )
    assert config.backend_configs() == {
        "developer": config.developer,
        "researcher": config.researcher,
    }


def test_assistant_config_defaults_tool_call_limit() -> None:
    """AgentConfig defaults manager middleware settings."""
    config = AgentConfig()

    assert config.tool_call_limit.run == 100
    assert config.tool_call_limit.thread == 100
    assert config.model_retry.max_retries == 2
    assert config.model_retry.on_failure == "continue"
    assert config.model_retry.backoff_factor == 2.0
    assert config.model_retry.initial_delay == 1.0
    assert config.model_retry.max_delay == 60.0
    assert config.model_retry.jitter is True
    assert config.summarization.model is None
    assert config.summarization.trigger_tokens == 750_000
    assert config.summarization.keep_messages == 15


def test_summarization_config_accepts_model_override() -> None:
    """SummarizationConfig can use a dedicated model."""
    config = SummarizationConfig(
        model=ModelConfig(url="http://localhost:11434/v1", name="summary-model"),
        trigger_tokens=20_000,
        keep_messages=10,
    )

    assert config.model is not None
    assert config.model.name == "summary-model"
    assert config.trigger_tokens == 20_000
    assert config.keep_messages == 10


def test_assistant_config_requires_subagents() -> None:
    """AssistantConfig requires both configured assistant subagents."""
    with pytest.raises(ValidationError, match="subagents"):
        AssistantConfig(model=ModelConfig(url="http://localhost:11434/v1", name="test-model"))


def test_subagents_config_validates_max_concurrent() -> None:
    """SubagentsConfig requires at least one active subagent slot."""
    with pytest.raises(ValidationError, match="max_concurrent"):
        AssistantConfig.model_validate(
            {
                "model": {"url": "http://localhost:11434/v1", "name": "test-model"},
                "subagents": {
                    "max_concurrent": 0,
                    "researcher": {"type": "aiq", "url": "localhost:8000"},
                    "developer": {"type": "acp", "command": "npx"},
                },
            }
        )


def test_subagent_config_requires_backend_fields() -> None:
    """Subagent specs require the field needed by their backend type."""
    with pytest.raises(ValidationError, match="url"):
        AssistantConfig.model_validate(
            {
                "model": {"url": "http://localhost:11434/v1", "name": "test-model"},
                "subagents": {
                    "researcher": {"type": "aiq"},
                    "developer": {"type": "acp", "command": "npx"},
                },
            }
        )

    with pytest.raises(ValidationError, match="command"):
        AssistantConfig.model_validate(
            {
                "model": {"url": "http://localhost:11434/v1", "name": "test-model"},
                "subagents": {
                    "researcher": {"type": "aiq", "url": "localhost:8000"},
                    "developer": {"type": "acp"},
                },
            }
        )


def test_assistant_config_requires_existing_yaml(tmp_path: Path) -> None:
    """AssistantConfig raises when the YAML file does not exist."""
    with pytest.raises(FileNotFoundError):
        AssistantConfig.from_yaml_file(tmp_path / "missing.yaml")
