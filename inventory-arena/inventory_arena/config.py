# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and persist configuration for Inventory Agent."""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, ClassVar, Literal, Self, TypeAlias

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    field_validator,
    model_validator,
)

from .helpers import resolve_project_path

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
SUBAGENT_STORE_DEFAULT = "subagents"
SUBAGENT_STORE_ENV_VAR = "AGENT_SUBAGENT_STORE"

_PathKind = Literal["file", "dir"]
SUBAGENT_DESCRIPTIONS = {
    "developer": "ACP-compatible coding agent for implementation, debugging, tests, and repository changes.",
    "evaluator": "Runs the project's configured evaluation command as a managed process.",
    "judge": "Read-only ACP agent that reviews evaluated experiments and moves them to their next stage.",
}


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

    def validate_reported(self, reported: Mapping[str, float]) -> dict[str, float]:
        """Return the catalog's metrics from a reported result, checking each one's bounds."""
        missing = [metric.key for metric in self.metrics if metric.key not in reported]
        if missing:
            raise ValueError(f"missing configured metrics: {', '.join(missing)}")
        for metric in self.metrics:
            value = reported[metric.key]
            if metric.minimum is not None and value < metric.minimum:
                raise ValueError(f"metric {metric.key} must be >= {metric.minimum:g}")
            if metric.maximum is not None and value > metric.maximum:
                raise ValueError(f"metric {metric.key} must be <= {metric.maximum:g}")
        return {metric.key: reported[metric.key] for metric in self.metrics}


class ACPBaseSubagentConfig(BaseModel):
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
    read_only_mode: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Agent-advertised ACP session mode for stages that require a read-only session, such as Judge. "
            "Without one, those stages run in session_mode."
        ),
    )
    permission_policy: Literal["ask", "allow_once", "deny"] = Field(
        default="allow_once",
        description="Response policy for ACP permission requests from the subagent.",
    )
    container_path: str | None = Field(
        default=None,
        description=(
            "Absolute directory inside an OpenShell sandbox where the adapter keeps its session state. "
            "Required to run this subagent in a sandbox; host runs do not use it."
        ),
    )

    @field_validator("container_path")
    @classmethod
    def _valid_container_path(cls, value: str | None) -> str | None:
        """Require an absolute POSIX path without parent-directory segments."""
        if value is None:
            return None
        if not value.startswith("/") or "\0" in value:
            raise ValueError("container_path must be an absolute POSIX path")
        if ".." in PurePosixPath(value).parts:
            raise ValueError("container_path must not contain '..' segments")
        return value


class OpinionatedSubagentConfigMixin:
    """Prevent opinionated subagent launch settings from overriding their defaults."""

    _opinionated_fields: ClassVar[tuple[str, ...]] = (
        "command",
        "args",
        "env",
        "model_config_id",
        "session_mode",
        "read_only_mode",
        "container_path",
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
    read_only_mode: str | None = Field(
        default="read-only",
        min_length=1,
        description="Fixed Codex ACP session mode for read-only stages.",
    )
    permission_policy: Literal["ask", "allow_once", "deny"] = Field(
        default="ask",
        description="Route Codex ACP permission requests to the Dashboard.",
    )
    container_path: str | None = Field(
        default="/arena/state/codex",
        description="Fixed directory inside an OpenShell sandbox where Codex ACP keeps its state.",
    )
    state_env_var: ClassVar[str] = "CODEX_HOME"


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
    read_only_mode: str | None = Field(
        default="plan",
        min_length=1,
        description="Fixed Claude Agent ACP session mode for read-only stages.",
    )
    permission_policy: Literal["ask", "allow_once", "deny"] = Field(
        default="ask",
        description="Route Claude Code ACP permission requests to the Dashboard.",
    )
    container_path: str | None = Field(
        default="/arena/state/claude",
        description="Fixed directory inside an OpenShell sandbox where Claude Agent ACP keeps its state.",
    )
    state_env_var: ClassVar[str] = "CLAUDE_CONFIG_DIR"


class EvaluationConfig(BaseModel):
    """Run the project's evaluation command as a managed process.

    The process type is reserved for ``subagents.evaluator``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    type: Literal["process"] = Field(default="process", description="Managed process backend type.")
    runner: list[str] = Field(default_factory=lambda: ["bash", "evaluation/run.sh"], min_length=1)

    @field_validator("runner")
    @classmethod
    def _valid_runner(cls, arguments: list[str]) -> list[str]:
        """Require explicit arguments suitable for process execution."""
        if any(not argument.strip() or "\0" in argument for argument in arguments):
            raise ValueError("evaluation runner arguments must be nonblank and contain no NUL characters")
        return arguments


ACPBackendConfig: TypeAlias = ACPSubagentConfig | CodexSubagentConfig | ClaudeCodeSubagentConfig
AgentSubagentConfig: TypeAlias = Annotated[ACPBackendConfig, Field(discriminator="type")]
SubagentConfig: TypeAlias = ACPBackendConfig | EvaluationConfig


def default_judge_config() -> CodexSubagentConfig:
    """Return the Codex judge used when none is configured.

    The Judge stage itself requires a read-only, isolated session with Arena's
    judge endpoint. Nobody watches a review to answer permission requests, so
    the default declines them.
    """
    return CodexSubagentConfig(permission_policy="deny")


class SubagentsConfig(BaseModel):
    """The subagent that runs each agent stage.

    Only ``evaluator`` runs the evaluation process; ``developer`` and ``judge``
    are ACP agents.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    max_concurrent: int = Field(
        default=4,
        ge=1,
        description="Maximum number of subagent runs, across all stages, that may run at the same time.",
    )
    developer: AgentSubagentConfig = Field(description="ACP agent that runs the Develop stage.")
    evaluator: EvaluationConfig = Field(
        default_factory=EvaluationConfig,
        description="Evaluation process that runs the Evaluate stage.",
    )
    judge: AgentSubagentConfig = Field(
        default_factory=default_judge_config,
        description="ACP agent that runs the Judge stage.",
    )

    def backend_configs(self) -> dict[str, SubagentConfig]:
        """Return backend configs keyed by stable subagent name."""
        return {"developer": self.developer, "evaluator": self.evaluator, "judge": self.judge}

    def backend_descriptions(self) -> dict[str, str]:
        """Return backend descriptions keyed by stable subagent name."""
        return dict(SUBAGENT_DESCRIPTIONS)


_SINGLE_TOKEN = re.compile(r"\S+")


class SandboxConfig(BaseModel):
    """OpenShell sandbox settings shared by every sandboxed agent run.

    Field shapes are checked here; whether a sandbox is complete enough to use
    is decided per run, because it depends on the subagents and the environment.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    image: str | None = Field(
        default=None,
        description="Agent image reference the sandbox runs; required to sandbox agents.",
    )
    providers: list[str] = Field(
        default_factory=list,
        description="OpenShell provider names attached to the sandbox, for model access.",
    )
    gpus: Literal["all", "none"] | Annotated[int, Field(strict=True, ge=1, le=64)] = Field(
        default="all",
        description="GPUs exposed to the sandbox: all, none, or a count from 1 to 64.",
    )
    gateway: str | None = Field(
        default=None,
        description="OpenShell gateway name; omitted uses the gateway the CLI selects.",
    )
    listener_host: str = Field(
        default="auto",
        description="Address the judge's MCP listener binds: auto, or an IPv4 address of this host.",
    )
    listener_port: int = Field(
        default=0,
        ge=0,
        le=65535,
        strict=True,
        description="Port of the judge's MCP listener; 0 selects a free port at each start.",
    )

    @field_validator("image", "gateway")
    @classmethod
    def _single_token(cls, value: str | None) -> str | None:
        """Require a nonblank name or reference with no embedded whitespace."""
        if value is not None and not _SINGLE_TOKEN.fullmatch(value):
            raise ValueError("must be a nonblank value without whitespace")
        return value

    @field_validator("providers")
    @classmethod
    def _provider_names(cls, names: list[str]) -> list[str]:
        """Require each provider name to be nonblank without whitespace."""
        for name in names:
            if not _SINGLE_TOKEN.fullmatch(name):
                raise ValueError("provider names must be nonblank without whitespace")
        return names

    @field_validator("listener_host")
    @classmethod
    def _listener_host(cls, value: str) -> str:
        """Accept ``auto`` or an IPv4 address literal."""
        if value == "auto":
            return value
        try:
            ipaddress.IPv4Address(value)
        except ValueError as exc:
            raise ValueError("listener_host must be 'auto' or an IPv4 address") from exc
        return value


class APIConfig(BaseModel):
    """HTTP API service configuration."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    host: str = Field(
        default="127.0.0.1",
        min_length=1,
        description="Host interface used by the Inventory Agent API server.",
    )
    port: int = Field(
        default=57341,
        ge=1,
        le=65535,
        description="TCP port used by the Inventory Agent API server.",
    )

    def local_url(self, path: str = "") -> str:
        """Return the URL that local clients use to reach this API.

        A wildcard bind is reached through the loopback address of its family; an
        IPv6 wildcard listens on IPv6 only.
        """
        host = {"0.0.0.0": "127.0.0.1", "::": "::1", "[::]": "::1"}.get(self.host, self.host)
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self.port}{path}"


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

    experiments: ExperimentConfig = Field(default_factory=ExperimentConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    subagents: SubagentsConfig
    openshell: StrictBool | Literal["auto"] | None = Field(
        default=None,
        description="Run developer and judge agents in OpenShell: auto (also when omitted), true, or false.",
    )
    sandbox: SandboxConfig | None = Field(
        default=None,
        description="OpenShell sandbox settings; required for agents to run in a sandbox.",
    )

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


def _find_project_root(start: Path) -> Path | None:
    """Return the nearest ancestor containing an Arena state directory."""
    resolved = start.expanduser().resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".arena").is_dir():
            return candidate
    return None


# Global commands still need configuration paths outside initialized projects.
# Project operations validate this provisional root before accessing state.
REPO_ROOT = _find_project_root(Path.cwd()) or Path.cwd().resolve()


def require_project_root() -> Path:
    """Require an initialized Arena project before accessing its state."""
    if not (REPO_ROOT / ".arena").is_dir():
        raise InventoryAgentConfigError(
            "No Arena project found. Run `inventory-arena project init AGENT_TYPE PATH` "
            "or change into a project containing .arena/."
        )
    return REPO_ROOT


def project_digest(repo_root: Path) -> str:
    """Return the 16-hex digest that identifies a repository path, independent of its name."""
    resolved = repo_root.expanduser().resolve()
    return sha256(os.fsencode(resolved)).hexdigest()[:16]


def _repo_key(repo_root: Path) -> str:
    """Return a readable, deterministic key for a repository path."""
    resolved = repo_root.expanduser().resolve()
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved.name).strip("-") or "repository"
    return f"{name}-{project_digest(resolved)}"


REPO_KEY = _repo_key(REPO_ROOT)
PROJECT_STATE_ROOT = REPO_ROOT / ".arena"
ARENA_PID = AGENT_ROOT / "projects" / REPO_KEY / ARENA_PID_DEFAULT


# Calculate paths to locations in their owning roots
def _get_path(
    default_name: str,
    env_var: str,
    kind: _PathKind = "file",
    *,
    root: Path = AGENT_ROOT,
    create: bool = True,
) -> Path:
    """Return a configured path under its default root."""
    # recall path from either default or env var override
    path = Path(os.environ.get(env_var, str(root / default_name))).expanduser()
    if root == PROJECT_STATE_ROOT:
        if not path.is_absolute():
            path = REPO_ROOT / path
        # Confine default stores while retaining explicit operator overrides.
        path = (
            resolve_project_path(REPO_ROOT, path)
            if path.is_relative_to(PROJECT_STATE_ROOT)
            else path.resolve()
        )

    # ensure parent directories exist
    parent = path if kind == "dir" else path.parent
    if create:
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    # update the env var for consistency and return
    os.environ[env_var] = str(path)
    return path


ENV_FILE = _get_path(ENV_FILE_DEFAULT, ENV_FILE_ENV_VAR, kind="file")
CONFIG_FILE = _get_path(CONFIG_FILE_DEFAULT, CONFIG_FILE_ENV_VAR, kind="file")
SUBAGENT_STORE = _get_path(
    SUBAGENT_STORE_DEFAULT, SUBAGENT_STORE_ENV_VAR, kind="dir", root=PROJECT_STATE_ROOT, create=False
)
EXPERIMENT_STORE = _get_path(
    EXPERIMENT_STORE_DEFAULT, EXPERIMENT_STORE_ENV_VAR, kind="dir", root=PROJECT_STATE_ROOT, create=False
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
