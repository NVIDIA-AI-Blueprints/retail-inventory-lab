"""Load and persist configuration for Inventory Agent."""

from __future__ import annotations

import os
import re
from hashlib import sha256
from importlib.resources import as_file, files
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self, TypeAlias, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    DirectoryPath,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

AGENTS_MD_DEFAULT = "AGENTS.md"
AGENTS_MD_ENV_VAR = "AGENT_AGENTS_MD"
AGENT_ROOT_DEFAULT = "~/.inventory-agent"
AGENT_ROOT_ENV_VAR = "AGENT_ROOT"
CHECKPOINTS_DB_DEFAULT = "checkpoints.db"
JUDGE_CHECKPOINTS_DB_DEFAULT = "judge_checkpoints.db"
CHAT_HISTORY_DEFAULT = "chat_history"
CONFIG_FILE_DEFAULT = "config.yaml"
CONFIG_FILE_ENV_VAR = "AGENT_CONFIG"
ENV_FILE_DEFAULT = ".env"
ENV_FILE_ENV_VAR = "AGENT_ENV_FILE"
EXPERIMENT_STORE_DEFAULT = "experiments"
EXPERIMENT_STORE_ENV_VAR = "AGENT_EXPERIMENT_STORE"
IGNORE_SIGINT_ENV_VAR = "AGENT_IGNORE_SIGINT"
LOG_DIR_DEFAULT = "logs"
LOG_DIR_ENV_VAR = "AGENT_LOGS"
JUDGE_INBOX_STORE_DEFAULT = "judge_inbox"
JUDGE_INBOX_STORE_ENV_VAR = "AGENT_JUDGE_INBOX_STORE"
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


class AssistantConfigError(ValueError):
    """Raised when an assistant configuration file cannot be loaded or validated."""


class ModelConfig(BaseModel):
    """OpenAI-compatible model settings for Inventory Agent."""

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
    temperature: float = Field(
        default=0,
        ge=0,
        le=2,
        description="Sampling temperature passed to the model API.",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="Maximum number of model request retries.",
    )
    empty_response_retries: int = Field(
        default=5,
        ge=0,
        description="Maximum retries after the model returns no assistant text or tool calls.",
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


class SubagentConfigBase(BaseModel):
    """Shared configuration options for managed subagents."""

    model_config = ConfigDict(extra="forbid")

    response_cache: Path | None = Field(
        default=None,
        description="Directory where completed responses are cached; relative paths use the assistant workspace.",
    )


class AIQSubagentConfig(SubagentConfigBase):
    """Configuration for an AIQ-backed managed subagent."""

    model_config = ConfigDict(extra="forbid")

    response_cache: Path | None = Field(
        default=Path("reports"),
        description="Shared project directory where completed AIQ research reports are stored.",
    )

    type: Literal["aiq"] = Field(
        description="Subagent backend type.",
    )
    url: str = Field(
        min_length=1,
        description="Base URL for AIQ-backed subagents.",
    )


class DisabledSubagentConfig(BaseModel):
    """Configuration for an intentionally disabled subagent role."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["disabled"] = Field(
        default="disabled",
        description="Mark the researcher role as intentionally disabled.",
    )
    message: str = Field(
        default="Research is disabled; continue without this step.",
        min_length=1,
        description="Manager-facing guidance returned when research is requested.",
    )


class ACPBaseSubagentConfig(SubagentConfigBase):
    """Shared configuration for ACP-backed managed subagents."""

    model_config = ConfigDict(extra="forbid")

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
    model: str | None = Field(
        default=None,
        min_length=1,
        description="Model value selected for each ACP session when configured.",
    )
    model_config_id: str = Field(
        default="model",
        min_length=1,
        description="ACP session configuration option ID used to select the model.",
    )
    session_mode: str | None = Field(
        default=None,
        min_length=1,
        description="Agent-advertised ACP session mode selected for each session when configured.",
    )
    permission_policy: Literal["allow_once", "deny"] = Field(
        default="allow_once",
        description="Headless response to ACP permission requests from the subagent.",
    )


class OpinionatedSubagentConfigMixin:
    """Prevent opinionated subagent launch settings from overriding their defaults."""

    _opinionated_fields: ClassVar[tuple[str, ...]] = (
        "command",
        "args",
        "env",
        "model_config_id",
        "session_mode",
    )

    @model_validator(mode="after")
    def _validate_opinionated_defaults(self) -> Self:
        model_fields = cast(type[BaseModel], type(self)).model_fields
        overridden = [
            name
            for name in self._opinionated_fields
            if getattr(self, name) != model_fields[name].get_default(call_default_factory=True)
        ]
        if overridden:
            fields = ", ".join(overridden)
            raise ValueError(f"opinionated subagent settings cannot be overridden: {fields}")
        return self


class ACPSubagentConfig(ACPBaseSubagentConfig):
    """Configuration for a custom ACP-backed managed subagent."""

    resumable: bool = Field(
        default=True,
        description="Whether existing ACP threads may be resumed for follow-up turns.",
    )
    type: Literal["acp"] = Field(
        description="Subagent backend type.",
    )


class CodexSubagentConfig(OpinionatedSubagentConfigMixin, ACPBaseSubagentConfig):
    """Opinionated ACP configuration for Codex."""

    resumable: ClassVar[bool] = True
    type: Literal["codex"] = Field(
        default="codex",
        description="Built-in Codex subagent type.",
    )
    command: str = Field(
        default="npx",
        min_length=1,
        description="Command used to launch the Codex ACP adapter.",
    )
    args: list[str] = Field(
        default_factory=lambda: [
            "@zed-industries/codex-acp@0.16.0",
            "--config",
            'approvals_reviewer="auto_review"',
        ],
        description="Command arguments for the Codex ACP adapter.",
    )
    env: list[str] = Field(
        default_factory=lambda: ["OPENAI_API_KEY"],
        description="Environment variable names passed to Codex ACP.",
    )
    model_config_id: str = Field(
        default="model",
        min_length=1,
        description="ACP session configuration option ID used to select the Codex model.",
    )
    session_mode: str = Field(
        default="auto",
        min_length=1,
        description="Fixed Codex ACP session mode.",
    )
    permission_policy: Literal["allow_once", "deny"] = Field(
        default="deny",
        description="Headless response to ACP permission requests from Codex.",
    )


class ClaudeCodeSubagentConfig(OpinionatedSubagentConfigMixin, ACPBaseSubagentConfig):
    """Opinionated ACP configuration for Claude Code."""

    resumable: ClassVar[bool] = True
    type: Literal["claude-code"] = Field(
        default="claude-code",
        description="Built-in Claude Code subagent type.",
    )
    command: str = Field(
        default="npx",
        min_length=1,
        description="Command used to launch the Claude Agent ACP adapter.",
    )
    args: list[str] = Field(
        default_factory=lambda: ["@agentclientprotocol/claude-agent-acp"],
        description="Command arguments for the Claude Agent ACP adapter.",
    )
    env: list[str] = Field(
        default_factory=lambda: ["ANTHROPIC_API_KEY"],
        description="Environment variable names passed to Claude Agent ACP.",
    )
    model_config_id: str = Field(
        default="model",
        min_length=1,
        description="ACP session configuration option ID used to select the Claude model.",
    )
    session_mode: str = Field(
        default="auto",
        min_length=1,
        description="Fixed Claude Agent ACP session mode.",
    )
    permission_policy: Literal["allow_once", "deny"] = Field(
        default="deny",
        description="Headless response to ACP permission requests from Claude Code.",
    )


ACPBackendConfig: TypeAlias = ACPSubagentConfig | CodexSubagentConfig | ClaudeCodeSubagentConfig


SubagentConfig: TypeAlias = Annotated[
    AIQSubagentConfig | ACPSubagentConfig | CodexSubagentConfig | ClaudeCodeSubagentConfig,
    Field(discriminator="type"),
]
ResearcherSubagentConfig: TypeAlias = Annotated[
    AIQSubagentConfig
    | ACPSubagentConfig
    | CodexSubagentConfig
    | ClaudeCodeSubagentConfig
    | DisabledSubagentConfig,
    Field(discriminator="type"),
]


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
    researcher: ResearcherSubagentConfig = Field(
        default_factory=DisabledSubagentConfig,
        description="Backend configuration for the researcher subagent, or an explicit disabled marker.",
    )

    def backend_configs(self) -> dict[str, SubagentConfig]:
        """Return backend configs keyed by stable subagent name."""
        configs: dict[str, SubagentConfig] = {"developer": self.developer}
        if not isinstance(self.researcher, DisabledSubagentConfig):
            configs["researcher"] = self.researcher
        return configs

    def backend_descriptions(self) -> dict[str, str]:
        """Return backend descriptions keyed by stable subagent name."""
        descriptions = {"developer": self.developer_description}
        if not isinstance(self.researcher, DisabledSubagentConfig):
            descriptions["researcher"] = self.researcher_description
        return descriptions

    def disabled_subagents(self) -> dict[str, str]:
        """Return intentionally disabled role names and manager guidance."""
        if isinstance(self.researcher, DisabledSubagentConfig):
            return {"researcher": self.researcher.message}
        return {}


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


class SandboxConfig(BaseModel):
    """Additional host paths mounted into the manager sandbox."""

    model_config = ConfigDict(extra="forbid")

    read_only_mounts: list[DirectoryPath] = Field(
        default_factory=list,
        description="Additional host directories available read-only inside the manager sandbox.",
    )
    read_write_mounts: list[DirectoryPath] = Field(
        default_factory=list,
        description="Additional host directories available read/write inside the manager sandbox.",
    )

    @field_validator("read_only_mounts", "read_write_mounts", mode="before")
    @classmethod
    def _expand_mount_paths(cls, mounts: object) -> object:
        """Expand user-home prefixes before validating mount directories."""
        if not isinstance(mounts, (list, tuple)):
            return mounts
        return [Path(mount).expanduser() if isinstance(mount, (str, Path)) else mount for mount in mounts]


class AgentConfig(BaseModel):
    """Configuration for the manager agent loop."""

    model_config = ConfigDict(extra="forbid")

    tool_call_limit: int = Field(
        default=100,
        ge=1,
        description="Maximum tool calls allowed for one manager agent run.",
    )
    judge_max_concurrent: int = Field(
        default=4,
        ge=1,
        description="Maximum number of judge decisions that may run concurrently across experiments.",
    )

    model_retry: ModelRetryConfig = Field(default_factory=ModelRetryConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    summarization: SummarizationConfig = Field(default_factory=SummarizationConfig)


class APIConfig(BaseModel):
    """HTTP API service configuration."""

    model_config = ConfigDict(extra="forbid")

    host: str = Field(
        default="127.0.0.1",
        min_length=1,
        description="Host interface used by the Inventory Agent API server.",
    )
    port: int = Field(
        default=8080,
        ge=1,
        le=65535,
        description="TCP port used by the Inventory Agent API server.",
    )
    mcp_enabled: bool = Field(
        default=True,
        description="Expose manager-facing tools over Streamable HTTP.",
    )
    mcp_path: str = Field(
        default="/mcp",
        description="Absolute non-root mount path for the FastMCP endpoint.",
    )

    @field_validator("mcp_path")
    @classmethod
    def _validate_mcp_path(cls, value: str) -> str:
        """Keep MCP separate from API, health, event, and dashboard routes."""
        if not value.startswith("/") or value == "/" or value.endswith("/"):
            raise ValueError("MCP path must be absolute, non-root, and have no trailing slash.")
        reserved = ("/api", "/events", "/health", "/ready")
        if any(value == path or value.startswith(f"{path}/") for path in reserved):
            raise ValueError("MCP path collides with an existing API route.")
        return value


class LoggingConfig(BaseModel):
    """Bounded file logging settings."""

    model_config = ConfigDict(extra="forbid")

    max_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=1024,
        description="Maximum size of each active log file before rotation.",
    )
    backup_count: int = Field(
        default=5,
        ge=1,
        description="Number of rotated files retained for each log.",
    )


class AssistantConfig(BaseModel):
    """Top-level assistant configuration."""

    model_config = ConfigDict(extra="forbid")

    model: ModelConfig
    judge_model: ModelConfig | None = Field(
        default=None,
        description="Optional judge model settings. Defaults to the main assistant model.",
    )
    agent: AgentConfig
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    subagents: SubagentsConfig

    @classmethod
    def from_yaml_file(cls, path: Path) -> AssistantConfig:
        """Load values from a yaml file."""
        path = path.expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Assistant config file does not exist: {path}")

        try:
            with path.open(encoding="utf-8") as file:
                data: Any = yaml.safe_load(file)
        except OSError as exc:
            raise AssistantConfigError(f"Unable to read assistant config file {path}: {exc}") from exc
        except yaml.YAMLError as exc:
            raise AssistantConfigError(f"Invalid YAML in assistant config file {path}: {exc}") from exc
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise AssistantConfigError(f"Assistant config must be a YAML mapping: {path}")
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise AssistantConfigError(f"Invalid assistant config file {path}:\n{exc}") from exc


# Determine the global assistant root and repository-specific state root
AGENT_ROOT = Path(os.environ.get(AGENT_ROOT_ENV_VAR, AGENT_ROOT_DEFAULT)).expanduser()
AGENT_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)


def _find_repo_root(start: Path) -> Path:
    """Return the nearest Git repository root, or the starting directory."""
    resolved = start.expanduser().resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            return candidate
    return resolved


REPO_ROOT = _find_repo_root(Path.cwd())


def _repo_key(repo_root: Path) -> str:
    """Return a readable, deterministic key for a repository path."""
    resolved = repo_root.expanduser().resolve()
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved.name).strip("-") or "repository"
    digest = sha256(os.fsencode(resolved)).hexdigest()[:16]
    return f"{name}-{digest}"


REPO_KEY = _repo_key(REPO_ROOT)
PROJECT_STATE_ROOT = AGENT_ROOT / "projects" / REPO_KEY
PROJECT_STATE_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)


# Calculate paths to locations in their owning roots
def _get_path(
    default_name: str,
    env_var: str,
    kind: _PathKind = "file",
    *,
    root: Path = AGENT_ROOT,
) -> Path:
    """Return a configured path under its default root."""
    # recall path from either default or env var override
    path = Path(os.environ.get(env_var, str(root / default_name))).expanduser()

    # ensure parent directories exist
    parent = path if kind == "dir" else path.parent
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    # update the env var for consistency and return
    os.environ[env_var] = str(path)
    return path


AGENTS_MD = _get_path(AGENTS_MD_DEFAULT, AGENTS_MD_ENV_VAR, kind="file")
ENV_FILE = _get_path(ENV_FILE_DEFAULT, ENV_FILE_ENV_VAR, kind="file")
CONFIG_FILE = _get_path(CONFIG_FILE_DEFAULT, CONFIG_FILE_ENV_VAR, kind="file")
CHECKPOINTS_DB = PROJECT_STATE_ROOT / CHECKPOINTS_DB_DEFAULT
JUDGE_CHECKPOINTS_DB = PROJECT_STATE_ROOT / JUDGE_CHECKPOINTS_DB_DEFAULT
CHAT_HISTORY = PROJECT_STATE_ROOT / CHAT_HISTORY_DEFAULT
SKILLS = _get_path(SKILLS_DEFAULT, SKILLS_ENV_VAR, kind="dir")
SUBAGENT_STORE = _get_path(SUBAGENT_STORE_DEFAULT, SUBAGENT_STORE_ENV_VAR, kind="dir", root=PROJECT_STATE_ROOT)
EXPERIMENT_STORE = _get_path(EXPERIMENT_STORE_DEFAULT, EXPERIMENT_STORE_ENV_VAR, kind="dir", root=PROJECT_STATE_ROOT)
JUDGE_INBOX_STORE = _get_path(
    JUDGE_INBOX_STORE_DEFAULT,
    JUDGE_INBOX_STORE_ENV_VAR,
    kind="dir",
    root=PROJECT_STATE_ROOT,
)
LOG_DIR = _get_path(LOG_DIR_DEFAULT, LOG_DIR_ENV_VAR, kind="dir")

_CONFIG: AssistantConfig | None = None


def load_config(path: Path | None = None) -> AssistantConfig:
    """Load and cache the runtime configuration on demand."""
    global _CONFIG
    _CONFIG = AssistantConfig.from_yaml_file(CONFIG_FILE if path is None else path)
    return _CONFIG


def get_config() -> AssistantConfig:
    """Return the cached runtime configuration, loading it when necessary."""
    return _CONFIG if _CONFIG is not None else load_config()


# Find Bundled Assets
def _bundled_skills_dir() -> Path:
    """Return the filesystem path to bundled agent skills."""
    skills = files("inventory_agent").joinpath("skills")
    with as_file(skills) as path:
        return path


BUNDLED_SKILLS = _bundled_skills_dir()
