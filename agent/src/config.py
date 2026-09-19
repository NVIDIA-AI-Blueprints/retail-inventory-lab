"""Load and persist configuration for Inventory Agent."""

from __future__ import annotations

import os
import re
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self, TypeAlias

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

AGENT_ROOT_DEFAULT = "~/.inventory-agent"
AGENT_ROOT_ENV_VAR = "AGENT_ROOT"
ARENA_PID_DEFAULT = "arena.pid"
CONFIG_FILE_DEFAULT = "config.yaml"
CONFIG_FILE_ENV_VAR = "AGENT_CONFIG"
ENV_FILE_DEFAULT = ".env"
ENV_FILE_ENV_VAR = "AGENT_ENV_FILE"
EXPERIMENT_STORE_DEFAULT = "experiments"
EXPERIMENT_STORE_ENV_VAR = "AGENT_EXPERIMENT_STORE"
LOG_DIR_DEFAULT = "logs"
LOG_DIR_ENV_VAR = "AGENT_LOGS"
JUDGE_INBOX_STORE_DEFAULT = "judge_inbox"
JUDGE_INBOX_STORE_ENV_VAR = "AGENT_JUDGE_INBOX_STORE"
SUBAGENT_STORE_DEFAULT = "subagents"
SUBAGENT_STORE_ENV_VAR = "AGENT_SUBAGENT_STORE"

_PathKind = Literal["file", "dir"]
DEVELOPER_SUBAGENT_DESCRIPTION = (
    "ACP-compatible coding agent for implementation, debugging, tests, and repository changes."
)
RESEARCHER_SUBAGENT_DESCRIPTION = (
    "AIQ-backed research agent for gathering external context and producing research reports."
)


class InventoryAgentConfigError(ValueError):
    """Raised when Inventory Agent configuration cannot be loaded or validated."""


MetricDirection = Literal["minimize", "maximize", "none"]
MetricFormat = Literal["number", "percentage"]


class MetricDefinition(BaseModel):
    """Numeric metric metadata; percentages are expressed in percentage points."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str
    description: str | None = None
    unit: str | None = None
    format: MetricFormat
    minimum: float | None = Field(default=None, strict=True, allow_inf_nan=False)
    maximum: float | None = Field(default=None, strict=True, allow_inf_nan=False)
    direction: MetricDirection
    display_order: int = Field(ge=0, strict=True)
    leaderboard_priority: int | None = Field(default=None, gt=0, strict=True)

    @field_validator("label", "description", "unit")
    @classmethod
    def _nonblank_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("metric text must be nonblank")
        return value

    @model_validator(mode="after")
    def _consistent_definition(self) -> Self:
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum cannot exceed maximum")
        if self.direction == "none" and self.leaderboard_priority is not None:
            raise ValueError("direction none cannot have a leaderboard priority")
        if self.format == "percentage":
            if self.minimum is None or self.maximum is None or self.minimum < 0 or self.maximum > 100:
                raise ValueError("percentage metrics require bounds within [0, 100]")
            if self.unit is not None:
                raise ValueError("percentage metrics cannot specify a unit")
        return self


def default_inventory_lab_metrics() -> list[MetricDefinition]:
    """Return independent Inventory Lab defaults for an omitted catalog."""
    return [
        MetricDefinition(
            key="mean_total_cost",
            label="Mean total cost",
            format="number",
            minimum=0,
            direction="minimize",
            display_order=0,
            leaderboard_priority=1,
        ),
        MetricDefinition(
            key="mean_fill_rate_percentage",
            label="Mean fill rate percentage",
            format="percentage",
            minimum=0,
            maximum=100,
            direction="maximize",
            display_order=1,
            leaderboard_priority=2,
        ),
        MetricDefinition(
            key="mean_service_level_percentage",
            label="Mean service level percentage",
            format="percentage",
            minimum=0,
            maximum=100,
            direction="maximize",
            display_order=2,
            leaderboard_priority=3,
        ),
        MetricDefinition(
            key="total_cost_std",
            label="Total cost std",
            format="number",
            minimum=0,
            direction="minimize",
            display_order=3,
        ),
        MetricDefinition(
            key="cvar_95_total_cost",
            label="CVaR 95 total cost",
            format="number",
            minimum=0,
            direction="minimize",
            display_order=4,
        ),
    ]


class MetricCatalog(BaseModel):
    """Ordered metric configuration with one primary metric unless empty."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    metrics: list[MetricDefinition] = Field(default_factory=default_inventory_lab_metrics)

    @model_validator(mode="after")
    def _unique_catalog(self) -> Self:
        for field in ("key", "display_order", "leaderboard_priority"):
            values = [getattr(metric, field) for metric in self.metrics if getattr(metric, field) is not None]
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate metric {field}")
        if self.metrics and sum(metric.leaderboard_priority == 1 for metric in self.metrics) != 1:
            raise ValueError("a nonempty catalog requires exactly one priority-1 primary metric")
        return self


class ModelConfig(BaseModel):
    """OpenAI-compatible model settings for Inventory Agent."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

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

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    response_cache: Path | None = Field(
        default=None,
        description="Directory where completed responses are cached; relative paths use the project workspace.",
    )


class AIQSubagentConfig(SubagentConfigBase):
    """Configuration for an AIQ-backed managed subagent."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    response_cache: Path | None = Field(
        default=Path("research"),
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

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    type: Literal["disabled"] = Field(
        default="disabled",
        description="Mark the researcher role as intentionally disabled.",
    )
    message: str = Field(
        default="Research is disabled; continue without this step.",
        min_length=1,
        description="Workflow guidance returned when research is requested.",
    )


class ACPBaseSubagentConfig(SubagentConfigBase):
    """Shared configuration for ACP-backed managed subagents."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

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
    permission_policy: Literal["ask", "allow_once", "deny"] = Field(
        default="allow_once",
        description="Response policy for ACP permission requests from the subagent.",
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
        model = self
        assert isinstance(model, BaseModel), "Opinionated MixIn only applies to BaseModel."

        model_fields = type(model).model_fields
        overridden = [
            name
            for name in self._opinionated_fields
            if getattr(self, name) != model_fields[name].get_default(call_default_factory=True)
        ]
        if overridden:
            # Render the effective preset as a valid custom ACP block so the error is actionable.
            fields = ", ".join(overridden)
            effective_values = model.model_dump(exclude_none=True)
            custom_config = {
                "type": "acp",
                **{
                    name: value
                    for name, value in effective_values.items()  # pyright: ignore[reportAny]
                    if name != "type"
                },
            }
            custom_yaml = yaml.safe_dump(custom_config, sort_keys=False).rstrip()
            preset_type = effective_values["type"]  # pyright: ignore[reportAny]
            raise ValueError(
                f"the {preset_type!r} subagent preset does not allow overriding: {fields}. "
                f"To customize these settings, replace that subagent block with:\n\n{custom_yaml}"
            )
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
        default_factory=lambda: ["-y", "@agentclientprotocol/codex-acp@latest"],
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
    session_mode: str | None = Field(
        default="agent",
        min_length=1,
        description="Fixed Codex ACP session mode.",
    )
    permission_policy: Literal["ask", "allow_once", "deny"] = Field(
        default="ask",
        description="Route Codex ACP permission requests to the Dashboard.",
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
        default_factory=lambda: ["-y", "@agentclientprotocol/claude-agent-acp@latest"],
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
    session_mode: str | None = Field(
        default="auto",
        min_length=1,
        description="Fixed Claude Agent ACP session mode.",
    )
    permission_policy: Literal["ask", "allow_once", "deny"] = Field(
        default="ask",
        description="Route Claude Code ACP permission requests to the Dashboard.",
    )


ACPBackendConfig: TypeAlias = ACPSubagentConfig | CodexSubagentConfig | ClaudeCodeSubagentConfig


SubagentConfig: TypeAlias = Annotated[
    AIQSubagentConfig | ACPSubagentConfig | CodexSubagentConfig | ClaudeCodeSubagentConfig,
    Field(discriminator="type"),
]
ResearcherSubagentConfig: TypeAlias = Annotated[
    AIQSubagentConfig | ACPSubagentConfig | CodexSubagentConfig | ClaudeCodeSubagentConfig | DisabledSubagentConfig,
    Field(discriminator="type"),
]


class SubagentsConfig(BaseModel):
    """Configuration for Arena-managed subagents."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    max_concurrent: int = Field(
        default=4,
        ge=1,
        description="Maximum number of subagent jobs that may run at the same time.",
    )
    developer_description: str = Field(
        default=DEVELOPER_SUBAGENT_DESCRIPTION,
        min_length=1,
        description="Description exposed for the developer subagent.",
    )
    researcher_description: str = Field(
        default=RESEARCHER_SUBAGENT_DESCRIPTION,
        min_length=1,
        description="Description exposed for the researcher subagent.",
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
        """Return intentionally disabled role names and workflow guidance."""
        if isinstance(self.researcher, DisabledSubagentConfig):
            return {"researcher": self.researcher.message}
        return {}


class JudgeConfig(BaseModel):
    """Configuration for the internal experiment judge."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    model: ModelConfig = Field(
        description="OpenAI-compatible model used for judge evaluations.",
    )
    tool_call_limit: int = Field(
        default=100,
        ge=1,
        description="Maximum tool calls allowed for one judge evaluation.",
    )
    max_concurrent: int = Field(
        default=4,
        ge=1,
        description="Maximum number of judge evaluations that may run concurrently across experiments.",
    )


class APIConfig(BaseModel):
    """HTTP API service configuration."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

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


class LoggingConfig(BaseModel):
    """Bounded file logging settings."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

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


class ExperimentConfig(BaseModel):
    """Experiment service metric configuration, fixed for its lifetime."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    metric_catalog: MetricCatalog = Field(default_factory=MetricCatalog)


class InventoryAgentConfig(BaseModel):
    """Top-level Inventory Agent configuration."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    judge: JudgeConfig
    experiments: ExperimentConfig = Field(default_factory=ExperimentConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    subagents: SubagentsConfig

    @classmethod
    def from_yaml_file(cls, path: Path) -> InventoryAgentConfig:
        """Load values from a YAML file."""
        path = path.expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Inventory Agent config file does not exist: {path}")

        try:
            with path.open(encoding="utf-8") as file:
                data: Any = yaml.safe_load(file)  # pyright: ignore[reportAny, reportExplicitAny]
        except OSError as exc:
            raise InventoryAgentConfigError(f"Unable to read Inventory Agent config file {path}: {exc}") from exc
        except yaml.YAMLError as exc:
            raise InventoryAgentConfigError(f"Invalid YAML in Inventory Agent config file {path}: {exc}") from exc
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise InventoryAgentConfigError(f"Inventory Agent config must be a YAML mapping: {path}")
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise InventoryAgentConfigError(f"Invalid Inventory Agent config file {path}:\n{exc}") from exc


# Determine the global application root and repository-specific state root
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
ARENA_PID = PROJECT_STATE_ROOT / ARENA_PID_DEFAULT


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


ENV_FILE = _get_path(ENV_FILE_DEFAULT, ENV_FILE_ENV_VAR, kind="file")
CONFIG_FILE = _get_path(CONFIG_FILE_DEFAULT, CONFIG_FILE_ENV_VAR, kind="file")
SUBAGENT_STORE = _get_path(SUBAGENT_STORE_DEFAULT, SUBAGENT_STORE_ENV_VAR, kind="dir", root=PROJECT_STATE_ROOT)
EXPERIMENT_STORE = _get_path(EXPERIMENT_STORE_DEFAULT, EXPERIMENT_STORE_ENV_VAR, kind="dir", root=PROJECT_STATE_ROOT)
JUDGE_INBOX_STORE = _get_path(
    JUDGE_INBOX_STORE_DEFAULT,
    JUDGE_INBOX_STORE_ENV_VAR,
    kind="dir",
    root=PROJECT_STATE_ROOT,
)
LOG_DIR = _get_path(LOG_DIR_DEFAULT, LOG_DIR_ENV_VAR, kind="dir")

_CONFIG: InventoryAgentConfig | None = None


def load_config(path: Path | None = None) -> InventoryAgentConfig:
    """Load and cache the runtime configuration on demand."""
    global _CONFIG
    _CONFIG = InventoryAgentConfig.from_yaml_file(  # pyright: ignore[reportConstantRedefinition]
        CONFIG_FILE if path is None else path
    )
    return _CONFIG


def get_config() -> InventoryAgentConfig:
    """Return the cached runtime configuration, loading it when necessary."""
    return _CONFIG if _CONFIG is not None else load_config()
