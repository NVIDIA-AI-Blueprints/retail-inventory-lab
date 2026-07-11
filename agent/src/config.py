"""Load and persist configuration for Inventory Lab Assistant."""

from __future__ import annotations

import os
from importlib.resources import as_file, files
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr

AGENTS_MD_DEFAULT = "AGENTS.md"
AGENTS_MD_ENV_VAR = "AGENT_AGENTS_MD"
AGENT_ROOT_DEFAULT = "~/.inventory-lab-assistant"
AGENT_ROOT_ENV_VAR = "AGENT_ROOT"
CHECKPOINTS_DB_DEFAULT = "checkpoints.db"
CHECKPOINTS_DB_ENV_VAR = "AGENT_CHECKPOINTS_DB"
CHAT_HISTORY_DEFAULT = "chat_history"
CHAT_HISTORY_ENV_VAR = "AGENT_CHAT_HISTORY"
CONFIG_FILE_DEFAULT = "config.yaml"
CONFIG_FILE_ENV_VAR = "AGENT_CONFIG"
ENV_FILE_DEFAULT = ".env"
ENV_FILE_ENV_VAR = "AGENT_ENV_FILE"
IGNORE_SIGINT_ENV_VAR = "AGENT_IGNORE_SIGINT"
SKILLS_DEFAULT = "skills"
SKILLS_ENV_VAR = "AGENT_SKILLS"
SUBAGENT_STORE_DEFAULT = "subagents"
SUBAGENT_STORE_ENV_VAR = "AGENT_SUBAGENT_STORE"

_PathKind = Literal["file", "dir"]
DEVELOPER_SUBAGENT_DESCRIPTION = (
    "ACP-compatible coding agent for implementation, debugging, tests, and repository changes."
)
RESEARCHER_SUBAGENT_DESCRIPTION = (
    "AIQ-backed research agent for gathering external context and producing research reports."
)


class ModelConfig(BaseModel):
    """OpenAI-compatible model settings for Inventory Lab Assistant."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(
        min_length=1,
        description="Base URL for the OpenAI-compatible chat completion API.",
    )
    name: str = Field(
        min_length=1,
        description="Model identifier to pass to the chat completion API.",
    )
    api_key_var: str | None = Field(
        default=None,
        min_length=1,
        description="Optional environment variable name containing the model API key.",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="Maximum number of model request retries.",
    )
    timeout: float = Field(
        default=120,
        gt=0,
        description="Model request timeout in seconds.",
    )

    @property
    def api_key(self) -> SecretStr | None:
        """Return the configured API key from the process environment."""
        if self.api_key_var is None:
            return None
        env_value = os.environ.get(self.api_key_var)
        return SecretStr(env_value) if env_value else None

    @property
    def api_key_never_null(self) -> SecretStr:
        """Return the configured API key from the process environment."""
        return self.api_key or SecretStr("not-set")


class AIQSubagentConfig(BaseModel):
    """Configuration for an AIQ-backed managed subagent."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["aiq"] = Field(
        description="Subagent backend type.",
    )
    url: str = Field(
        min_length=1,
        description="Base URL for AIQ-backed subagents.",
    )


class ACPSubagentConfig(BaseModel):
    """Configuration for an ACP-backed managed subagent."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["acp"] = Field(
        description="Subagent backend type.",
    )
    command: str = Field(
        min_length=1,
        description="Command used to launch the ACP subagent.",
    )
    args: list[str] = Field(
        default_factory=list,
        description="Command arguments for the ACP subagent.",
    )
    env: list[str] = Field(
        default_factory=list,
        description="Environment variable names to pass through.",
    )


class ToolCallLimits(BaseModel):
    """Tool-call count limits for managed subagent jobs."""

    model_config = ConfigDict(extra="forbid")

    run: int = Field(
        default=100,
        ge=1,
        description="Maximum tool calls allowed for one subagent run.",
    )
    thread: int = Field(
        default=100,
        ge=1,
        description="Maximum tool calls allowed for one subagent thread.",
    )


SubagentConfig: TypeAlias = Annotated[AIQSubagentConfig | ACPSubagentConfig, Field(discriminator="type")]


class SubagentsConfig(BaseModel):
    """Configuration for managed assistant subagents."""

    model_config = ConfigDict(extra="forbid")

    max_concurrent: int = Field(
        default=4,
        ge=1,
        description="Maximum number of subagent jobs that may run at the same time.",
    )
    developer_description: str = Field(
        default=DEVELOPER_SUBAGENT_DESCRIPTION,
        min_length=1,
        description="Description shown to the manager agent for the developer subagent.",
    )
    researcher_description: str = Field(
        default=RESEARCHER_SUBAGENT_DESCRIPTION,
        min_length=1,
        description="Description shown to the manager agent for the researcher subagent.",
    )

    developer: SubagentConfig = Field(
        description="Backend configuration for the developer subagent.",
    )
    researcher: SubagentConfig = Field(
        description="Backend configuration for the researcher subagent.",
    )

    def backend_configs(self) -> dict[str, SubagentConfig]:
        """Return backend configs keyed by stable subagent name."""
        return {
            "developer": self.developer,
            "researcher": self.researcher,
        }

    def backend_descriptions(self) -> dict[str, str]:
        """Return backend descriptions keyed by stable subagent name."""
        return {
            "developer": self.developer_description,
            "researcher": self.researcher_description,
        }


class SummarizationConfig(BaseModel):
    """Conversation summarization settings for the manager agent loop."""

    model_config = ConfigDict(extra="forbid")

    model: ModelConfig | None = Field(
        default=None,
        description="Optional model settings for summarization. Defaults to the main assistant model.",
    )
    trigger_tokens: int = Field(
        default=750_000,
        ge=1,
        description="Approximate token count that triggers conversation summarization.",
    )
    keep_messages: int = Field(
        default=15,
        ge=1,
        description="Number of recent messages to keep after summarization.",
    )


class ModelRetryConfig(BaseModel):
    """Model retry settings for the manager agent loop."""

    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(
        default=2,
        ge=0,
        description="Maximum model call retry attempts after the initial request.",
    )
    on_failure: Literal["continue", "error"] = Field(
        default="continue",
        description="How to handle model failures after retries are exhausted.",
    )
    backoff_factor: float = Field(
        default=2.0,
        gt=0,
        description="Exponential backoff multiplier between retry attempts.",
    )
    initial_delay: float = Field(
        default=1.0,
        ge=0,
        description="Initial retry delay in seconds.",
    )
    max_delay: float = Field(
        default=60.0,
        ge=0,
        description="Maximum retry delay in seconds.",
    )
    jitter: bool = Field(
        default=True,
        description="Whether to add jitter to model retry delays.",
    )


class AgentConfig(BaseModel):
    """Configuration for the manager agent loop."""

    model_config = ConfigDict(extra="forbid")

    tool_call_limit: ToolCallLimits = Field(
        default_factory=ToolCallLimits,
        description="Tool-call limits for the manager agent loop.",
    )

    model_retry: ModelRetryConfig = Field(default_factory=ModelRetryConfig)
    summarization: SummarizationConfig = Field(default_factory=SummarizationConfig)


class AssistantConfig(BaseModel):
    """Top-level assistant configuration."""

    model_config = ConfigDict(extra="forbid")

    model: ModelConfig
    agent: AgentConfig
    subagents: SubagentsConfig

    @classmethod
    def from_yaml_file(cls, path: Path) -> AssistantConfig:
        """Load values from a yaml file."""
        path = path.expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Assistant config file does not exist: {path}")

        with path.open(encoding="utf-8") as file:
            data: Any = yaml.safe_load(file)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"Assistant config must be a YAML mapping: {path}")
        return cls.model_validate(data)

    def to_yaml_file(self, path: Path) -> None:
        """Save values to a yaml file."""
        path = path.expanduser()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                self.model_dump(mode="json"),
                file,
                sort_keys=False,
            )


# Determine the proper assistant root
AGENT_ROOT = Path(os.environ.get(AGENT_ROOT_ENV_VAR, AGENT_ROOT_DEFAULT)).expanduser()
AGENT_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)


# Calculate paths to locations in root
def _get_path(default_name: str, env_var: str, kind: _PathKind = "file") -> Path:
    """Return a configured path under the assistant root."""
    path = Path(os.environ.get(env_var, str(AGENT_ROOT / default_name))).expanduser()
    parent = path if kind == "dir" else path.parent
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


AGENTS_MD = _get_path(AGENTS_MD_DEFAULT, AGENTS_MD_ENV_VAR, kind="file")
ENV_FILE = _get_path(ENV_FILE_DEFAULT, ENV_FILE_ENV_VAR, kind="file")
CONFIG_FILE = _get_path(CONFIG_FILE_DEFAULT, CONFIG_FILE_ENV_VAR, kind="file")
CHECKPOINTS_DB = _get_path(CHECKPOINTS_DB_DEFAULT, CHECKPOINTS_DB_ENV_VAR, kind="file")
CHAT_HISTORY = _get_path(CHAT_HISTORY_DEFAULT, CHAT_HISTORY_ENV_VAR, kind="file")
SKILLS = _get_path(SKILLS_DEFAULT, SKILLS_ENV_VAR, kind="dir")
SUBAGENT_STORE = _get_path(SUBAGENT_STORE_DEFAULT, SUBAGENT_STORE_ENV_VAR, kind="dir")

# Load Configuration
CONFIG = AssistantConfig.from_yaml_file(CONFIG_FILE)


# Find Bundled Assets
def _bundled_skills_dir() -> Path:
    """Return the filesystem path to bundled agent skills."""
    skills = files("inventory_lab_assistant").joinpath("skills")
    with as_file(skills) as path:
        return path


BUNDLED_SKILLS = _bundled_skills_dir()
