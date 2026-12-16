# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and persist configuration for Inventory Agent."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, ClassVar, Final, Literal, Self, TypeAlias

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
        description="ACP executable; relative to ARENA_TOOLCHAIN_DIR when setup_command is configured.",
    )
    setup_command: str | None = Field(
        default=None,
        min_length=1,
        description="Shell command run once at startup with a fresh ARENA_TOOLCHAIN_DIR for installed tools.",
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
    sandbox_mode: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Agent-advertised ACP session mode for every session, read-only ones included, while the agent runs in "
            "an OpenShell sandbox, which then contains it instead of the agent's own sandbox. Without one, sandboxed "
            "sessions use session_mode and read_only_mode."
        ),
    )
    permission_policy: Literal["ask", "allow_once", "deny"] = Field(
        default="allow_once",
        description="Response policy for ACP permission requests from the subagent.",
    )
    model_hosts: list[str] = Field(
        default_factory=list,
        description=(
            "Endpoints the subagent may reach from an OpenShell sandbox, in addition to its preset's model service: "
            "a hostname for HTTPS, or OpenShell's host:port[:access[:protocol[:enforcement]]]."
        ),
    )

    @model_validator(mode="after")
    def _validate_setup_executable(self) -> Self:
        if self.setup_command is not None:
            path = Path(self.command)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError("command must be a relative executable path within ARENA_TOOLCHAIN_DIR")
        return self

    @field_validator("model_hosts")
    @classmethod
    def _model_hosts(cls, specs: list[str]) -> list[str]:
        return _endpoint_specs(specs)


class OpinionatedSubagentConfigMixin:
    """Prevent opinionated subagent launch settings from overriding their defaults."""

    _opinionated_fields: ClassVar[tuple[str, ...]] = (
        "command",
        "setup_command",
        "args",
        "env",
        "model_config_id",
        "session_mode",
        "read_only_mode",
        "sandbox_mode",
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
    setup_command: str | None = (
        'npm install --prefix "$ARENA_TOOLCHAIN_DIR" --no-save --package-lock=false '
        '--no-audit --no-fund --prefer-online -- "@agentclientprotocol/codex-acp@latest"'
    )
    type: Literal["codex"] = Field(
        default="codex",
        description="Built-in Codex subagent type.",
    )
    command: str = Field(
        default="node_modules/.bin/codex-acp",
        min_length=1,
        description="Command used to launch the Codex ACP adapter.",
    )
    args: list[str] = Field(
        default_factory=list,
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
    sandbox_mode: str | None = Field(
        default="agent-full-access",
        min_length=1,
        description=(
            "Fixed Codex ACP session mode in an OpenShell sandbox: Codex's own command sandbox needs user "
            "namespaces, which a sandbox does not allow."
        ),
    )
    permission_policy: Literal["ask", "allow_once", "deny"] = Field(
        default="ask",
        description="Route Codex ACP permission requests to the Dashboard.",
    )


class ClaudeCodeSubagentConfig(OpinionatedSubagentConfigMixin, ACPBaseSubagentConfig):
    """Opinionated ACP configuration for Claude Code."""

    resumable: ClassVar[bool] = True
    setup_command: str | None = (
        'npm install --prefix "$ARENA_TOOLCHAIN_DIR" --no-save --package-lock=false '
        '--no-audit --no-fund --prefer-online -- "@agentclientprotocol/claude-agent-acp@latest"'
    )
    type: Literal["claude-code"] = Field(
        default="claude-code",
        description="Built-in Claude Code subagent type.",
    )
    command: str = Field(
        default="node_modules/.bin/claude-agent-acp",
        min_length=1,
        description="Command used to launch the Claude Agent ACP adapter.",
    )
    args: list[str] = Field(
        default_factory=list,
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
    sandbox_mode: str | None = Field(
        default="bypassPermissions",
        min_length=1,
        description="Fixed Claude Agent ACP session mode in an OpenShell sandbox, which contains the agent.",
    )
    permission_policy: Literal["ask", "allow_once", "deny"] = Field(
        default="ask",
        description="Route Claude Code ACP permission requests to the Dashboard.",
    )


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


# OpenShell's community base image: Node with npx, uv, git, and the Codex and Claude Code CLIs.
DEFAULT_SANDBOX_IMAGE: Final = "ghcr.io/nvidia/openshell-community/sandboxes/base:latest"
# OpenShell names gateways and providers with these characters; anything else cannot be one.
_OPENSHELL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
# A hostname or IPv4 address, whose labels may hold OpenShell's * wildcards.
_LABEL = r"[A-Za-z0-9*]([A-Za-z0-9*-]{0,61}[A-Za-z0-9*])?"
_HOSTNAME = re.compile(rf"(?=.{{1,253}}$)({_LABEL}\.)*{_LABEL}")
# The values OpenShell's --add-endpoint accepts in each optional field.
_ENDPOINT_FIELDS: Final = (
    ("access", ("read-only", "read-write", "full")),
    ("protocol", ("rest", "websocket", "graphql", "mcp", "json-rpc", "tcp")),
    ("enforcement", ("enforce", "audit")),
)


def sandbox_endpoint(spec: str) -> dict[str, str | int]:
    """Return the OpenShell policy endpoint for a ``hosts`` or ``model_hosts`` entry.

    A bare hostname allows HTTPS requests, as the presets' model services do. Otherwise the entry
    uses OpenShell's ``openshell policy update --add-endpoint`` format,
    ``host:port[:access[:protocol[:enforcement]]]``, where an empty or omitted field keeps
    OpenShell's default; without a protocol, OpenShell relays the connection uninspected.
    """
    host, *fields = spec.split(":")
    if _HOSTNAME.fullmatch(host) is None:
        raise ValueError(f"{spec!r} does not start with a hostname")
    if not fields:
        return {"host": host, "port": 443, "protocol": "rest", "access": "read-write", "enforcement": "enforce"}
    if len(fields) > 4:
        raise ValueError(f"{spec!r} has endpoint options, which Arena does not accept")
    port, *rest = fields
    if not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError(f"{spec!r} needs a port from 1 to 65535")
    endpoint: dict[str, str | int] = {"host": host, "port": int(port)}
    for (key, allowed), value in zip(_ENDPOINT_FIELDS, rest, strict=False):
        if value and value not in allowed:
            raise ValueError(f"{spec!r} has {key} {value!r}; use one of {', '.join(allowed)}")
        if value:
            endpoint[key] = value
    return endpoint


def _endpoint_specs(specs: list[str]) -> list[str]:
    """Require endpoint entries that ``sandbox_endpoint`` accepts, each listed once."""
    for spec in specs:
        sandbox_endpoint(spec)
    if len(set(specs)) != len(specs):
        raise ValueError("hosts must not repeat an entry")
    return specs


class SandboxConfig(BaseModel):
    """Settings for the OpenShell sandboxes that developer and judge agents run in.

    Every field has a default, so a configuration needs no ``sandbox`` section:
    sandboxes are then used when OpenShell is installed, with OpenShell's community
    base image, no providers, and every GPU.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    enable: StrictBool | Literal["auto"] = Field(
        default="auto",
        description=(
            "Run developer and judge agents in OpenShell sandboxes: auto uses them when the openshell CLI is "
            "installed, true requires them, and false never uses them."
        ),
    )
    image: str = Field(
        default=DEFAULT_SANDBOX_IMAGE,
        description="Image the sandboxes run, which needs Node with npx.",
    )
    providers: list[str] = Field(
        default_factory=list,
        description="OpenShell providers attached to each sandbox, which supply model credentials.",
    )
    gpus: Literal["all", "none"] | Annotated[int, Field(strict=True, ge=1, le=64)] = Field(
        default="all",
        description="GPUs exposed to each sandbox: all, none, or a count from 1 to 64.",
    )
    gateway: str | None = Field(
        default=None,
        description="OpenShell gateway name; omitted uses the gateway the CLI selects.",
    )
    hosts: list[str] = Field(
        default_factory=list,
        description=(
            "Endpoints every sandbox may reach, in addition to its agent's model service: a hostname for HTTPS, "
            "or OpenShell's host:port[:access[:protocol[:enforcement]]]."
        ),
    )

    @field_validator("hosts")
    @classmethod
    def _hosts(cls, specs: list[str]) -> list[str]:
        return _endpoint_specs(specs)

    @field_validator("image")
    @classmethod
    def _single_argument(cls, value: str) -> str:
        """Require an image reference that is one command-line argument and not an option."""
        if (not value or value.startswith("-") or any(char.isspace() for char in value)):
            raise ValueError("image must be one image reference without whitespace")
        return value

    @field_validator("gateway")
    @classmethod
    def _gateway_name(cls, value: str | None) -> str | None:
        """Require an OpenShell gateway name."""
        if value is not None and _OPENSHELL_NAME.fullmatch(value) is None:
            raise ValueError("gateway must be an OpenShell gateway name")
        return value

    @field_validator("providers")
    @classmethod
    def _provider_names(cls, names: list[str]) -> list[str]:
        """Require OpenShell provider names, each listed once."""
        for name in names:
            if _OPENSHELL_NAME.fullmatch(name) is None:
                raise ValueError(f"{name!r} is not an OpenShell provider name")
        if len(set(names)) != len(names):
            raise ValueError("providers must not repeat a name")
        return names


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
    sandbox: SandboxConfig = Field(
        default_factory=SandboxConfig,
        description="OpenShell sandbox settings; every field has a default.",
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
