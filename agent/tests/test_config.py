"""Tests for agent configuration loading and persistence."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from inventory_lab_assistant import config as assistant_config
from inventory_lab_assistant.config import (
    ACPSubagentConfig,
    AgentConfig,
    AIQSubagentConfig,
    APIConfig,
    AssistantConfig,
    AssistantConfigError,
    ClaudeCodeSubagentConfig,
    CodexSubagentConfig,
    DisabledSubagentConfig,
    LoggingConfig,
    ModelConfig,
    SubagentsConfig,
    SummarizationConfig,
)


def test_repository_state_defaults_to_user_project_root() -> None:
    """Repository-specific state stays in the user's keyed project directory."""
    expected_root = assistant_config.AGENT_ROOT / "projects" / assistant_config.REPO_KEY

    assert expected_root == assistant_config.PROJECT_STATE_ROOT
    assert expected_root / "checkpoints.db" == assistant_config.CHECKPOINTS_DB
    assert expected_root / "chat_history" == assistant_config.CHAT_HISTORY
    assert expected_root / "experiments" == assistant_config.EXPERIMENT_STORE
    assert expected_root / "experiment-workspaces" == assistant_config.EXPERIMENT_WORKSPACE_ROOT
    assert assistant_config.EXPERIMENT_STORE not in assistant_config.EXPERIMENT_WORKSPACE_ROOT.parents
    assert expected_root / "subagents" == assistant_config.SUBAGENT_STORE
    assert assistant_config.LOG_DIR == assistant_config.AGENT_ROOT / "logs"
    assert assistant_config.repository_state_root(assistant_config.REPO_ROOT) == expected_root


def test_get_path_exports_selected_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Path selection writes the usable value back to the process environment."""
    env_var = "TEST_AGENT_CONFIG_PATH"
    monkeypatch.delenv(env_var, raising=False)

    default_path = assistant_config._get_path("config.yaml", env_var, root=tmp_path / "default")

    assert default_path == tmp_path / "default" / "config.yaml"
    assert os.environ[env_var] == str(default_path)

    override_path = tmp_path / "override" / "assistant.yaml"
    monkeypatch.setenv(env_var, str(override_path))

    selected_path = assistant_config._get_path("ignored.yaml", env_var, root=tmp_path / "ignored")

    assert selected_path == override_path
    assert os.environ[env_var] == str(override_path)
    assert override_path.parent.is_dir()


def test_find_repo_root_uses_nearest_git_directory(tmp_path: Path) -> None:
    """Repository discovery works from a nested project directory."""
    repo_root = tmp_path / "repo"
    nested = repo_root / "agent" / "src"
    nested.mkdir(parents=True)
    (repo_root / ".git").touch()

    assert assistant_config._find_repo_root(nested) == repo_root


def test_repo_key_is_readable_and_path_specific(tmp_path: Path) -> None:
    """Repository keys combine a readable name with a stable path digest."""
    first = tmp_path / "Inventory Lab"
    second = tmp_path / "other" / "Inventory Lab"

    assert assistant_config._repo_key(first).startswith("Inventory-Lab-")
    assert assistant_config._repo_key(first) == assistant_config._repo_key(first)
    assert assistant_config._repo_key(first) != assistant_config._repo_key(second)


def test_api_config_uses_local_defaults() -> None:
    """APIConfig defaults to a local development server."""
    config = APIConfig()

    assert config.host == "127.0.0.1"
    assert config.port == 8080


def test_logging_config_has_bounded_defaults() -> None:
    """File logging is bounded without requiring explicit configuration."""
    config = LoggingConfig()

    assert config.max_bytes == 10 * 1024 * 1024
    assert config.backup_count == 5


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
    assert config.empty_response_retries == 5
    assert config.timeout == 120
    assert config.api_key_never_null.get_secret_value() == "not-set"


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
    assert isinstance(config.developer, ACPSubagentConfig)
    assert config.developer.model is None
    assert config.developer.model_config_id == "model"
    assert config.developer.resumable is True
    assert config.backend_configs() == {
        "developer": config.developer,
        "researcher": config.researcher,
    }


def test_subagents_config_defaults_researcher_to_disabled() -> None:
    """Research is opt-in while the developer backend remains required."""
    config = SubagentsConfig(developer=ACPSubagentConfig(type="acp", command="npx"))

    assert isinstance(config.researcher, DisabledSubagentConfig)
    assert config.backend_configs() == {"developer": config.developer}
    assert config.backend_descriptions() == {"developer": config.developer_description}
    assert config.disabled_subagents() == {
        "researcher": "Research is disabled; continue without this step."
    }


def test_subagents_config_accepts_custom_disabled_research_guidance() -> None:
    """A disabled researcher can provide manager-facing continuation guidance."""
    config = SubagentsConfig.model_validate(
        {
            "developer": {"type": "codex"},
            "researcher": {"type": "disabled", "message": "Skip external research."},
        }
    )

    assert config.disabled_subagents() == {"researcher": "Skip external research."}


def test_subagents_config_rejects_disabled_developer() -> None:
    """The developer role cannot use the disabled backend marker."""
    with pytest.raises(ValidationError, match="developer"):
        SubagentsConfig.model_validate({"developer": {"type": "disabled"}})


def test_codex_subagent_config_provides_acp_defaults() -> None:
    """Codex configuration provides an opinionated ACP adapter preset."""
    config = CodexSubagentConfig(model="gpt-5.4")

    assert config.type == "codex"
    assert config.command == "npx"
    assert config.args == ["@zed-industries/codex-acp@0.16.0"]
    assert config.env == ["OPENAI_API_KEY"]
    assert config.model == "gpt-5.4"
    assert config.model_config_id == "model"
    assert config.resumable is True


def test_claude_code_subagent_config_provides_acp_defaults() -> None:
    """Claude Code configuration provides an opinionated ACP adapter preset."""
    config = ClaudeCodeSubagentConfig(model="claude-opus-4-6")

    assert config.type == "claude-code"
    assert config.command == "npx"
    assert config.args == ["@agentclientprotocol/claude-agent-acp"]
    assert config.env == ["ANTHROPIC_API_KEY"]
    assert config.model == "claude-opus-4-6"
    assert config.model_config_id == "model"
    assert config.resumable is True


def test_acp_subagent_config_can_disable_thread_resume() -> None:
    """ACP configurations may explicitly disable thread resumption."""
    config = ACPSubagentConfig(type="acp", command="custom-acp", resumable=False)

    assert config.resumable is False


def test_opinionated_subagent_config_has_static_thread_resume() -> None:
    """Opinionated ACP configurations expose fixed thread-resume support."""
    config = CodexSubagentConfig()

    assert config.resumable is True
    assert "resumable" not in CodexSubagentConfig.model_fields
    assert "resumable" not in config.model_dump()
    with pytest.raises(ValidationError, match="resumable"):
        CodexSubagentConfig(resumable=False)


@pytest.mark.parametrize(
    ("config_type", "override"),
    [
        (CodexSubagentConfig, {"command": "codex-acp"}),
        (CodexSubagentConfig, {"args": ["other-adapter"]}),
        (ClaudeCodeSubagentConfig, {"env": ["OTHER_API_KEY"]}),
        (ClaudeCodeSubagentConfig, {"model_config_id": "other-model"}),
    ],
)
def test_opinionated_subagent_config_rejects_default_overrides(
    config_type: type[CodexSubagentConfig] | type[ClaudeCodeSubagentConfig],
    override: dict[str, str | list[str]],
) -> None:
    """Opinionated ACP presets reject overridden launch settings."""
    with pytest.raises(ValidationError, match="opinionated subagent settings cannot be overridden"):
        config_type(**override)


def test_assistant_config_parses_codex_subagent_type(tmp_path: Path) -> None:
    """Assistant configuration recognizes the built-in Codex discriminator."""
    path = tmp_path / "config.yaml"
    path.write_text(
        """
model:
  url: http://localhost:11434/v1
  name: test-model
agent: {}
subagents:
  researcher:
    type: aiq
    url: http://localhost:8000
  developer:
    type: codex
    model: gpt-5.4
""".lstrip(),
        encoding="utf-8",
    )

    config = AssistantConfig.from_yaml_file(path)

    assert isinstance(config.subagents.developer, CodexSubagentConfig)
    assert config.subagents.developer.model == "gpt-5.4"


def test_assistant_config_parses_claude_code_subagent_type(tmp_path: Path) -> None:
    """Assistant configuration recognizes the built-in Claude Code discriminator."""
    path = tmp_path / "config.yaml"
    path.write_text(
        """
model:
  url: http://localhost:11434/v1
  name: test-model
agent: {}
subagents:
  researcher:
    type: aiq
    url: http://localhost:8000
  developer:
    type: claude-code
    model: claude-opus-4-6
""".lstrip(),
        encoding="utf-8",
    )

    config = AssistantConfig.from_yaml_file(path)

    assert isinstance(config.subagents.developer, ClaudeCodeSubagentConfig)
    assert config.subagents.developer.model == "claude-opus-4-6"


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
    """AssistantConfig requires the subagent section and developer backend."""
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


def test_assistant_config_reports_malformed_yaml_with_path(tmp_path: Path) -> None:
    """AssistantConfig identifies malformed YAML and its source file."""
    path = tmp_path / "config.yaml"
    path.write_text("model: [\n", encoding="utf-8")

    with pytest.raises(AssistantConfigError, match=f"Invalid YAML in assistant config file {path}"):
        AssistantConfig.from_yaml_file(path)


def test_assistant_config_reports_schema_errors_with_path(tmp_path: Path) -> None:
    """AssistantConfig identifies schema failures and their source file."""
    path = tmp_path / "config.yaml"
    path.write_text("model: {}\n", encoding="utf-8")

    with pytest.raises(AssistantConfigError, match=f"Invalid assistant config file {path}"):
        AssistantConfig.from_yaml_file(path)


def test_assistant_config_reports_read_errors_with_path(tmp_path: Path) -> None:
    """AssistantConfig identifies files that cannot be read."""
    path = tmp_path / "config.yaml"
    path.mkdir()

    with pytest.raises(AssistantConfigError, match=f"Unable to read assistant config file {path}"):
        AssistantConfig.from_yaml_file(path)


@pytest.mark.parametrize("experiments, expected", [
    ({}, "mean_total_cost"),
    ({"metric_catalog": {}}, "mean_total_cost"),
    ({"metric_catalog": {"metrics": []}}, None),
    ({"metric_catalog": {"metrics": [{"key": "reward", "label": "Reward", "format": "number",
      "direction": "maximize", "display_order": 0, "leaderboard_priority": 1}]}}, "reward"),
])
def test_config_loads_metric_catalog(tmp_path: Path, experiments, expected) -> None:
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"model": {"url": "http://localhost", "name": "test"},
                                   "agent": {}, "subagents": {"developer": {"type": "codex"}},
                                   "experiments": experiments}))
    metrics = AssistantConfig.from_yaml_file(path).experiments.metric_catalog.metrics
    assert (metrics[0].key if metrics else None) == expected


def test_config_rejects_invalid_metric_catalog_on_load(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("model: {url: 'http://localhost', name: test}\nagent: {}\n"
                    "subagents: {developer: {type: codex}}\nexperiments:\n  metric_catalog:\n"
                    "    metrics:\n      - {key: reward, label: Reward, format: number, "
                    "direction: maximize, display_order: 0}\n")
    with pytest.raises(AssistantConfigError, match="priority-1"):
        AssistantConfig.from_yaml_file(path)
