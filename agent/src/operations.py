"""Configuration initialization and read-only operator diagnostics."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen

from dotenv import load_dotenv

from . import config
from .version import package_version

_HTTP_TIMEOUT_SECONDS = 2.0
_INITIAL_CONFIG = """\
model:
  url: https://api.openai.com/v1
  name: gpt-5
  api_key_var: OPENAI_API_KEY
agent: {}
api:
  host: 127.0.0.1
  port: 8080
subagents:
  developer:
    type: codex
  researcher:
    type: aiq
    url: http://localhost:8000
"""
_INITIAL_ENV = """\
# Add secret values yourself. Inventory Lab Assistant never writes or displays them.
OPENAI_API_KEY=
"""

Severity = Literal["ok", "warning", "error"]


@dataclass(frozen=True)
class OperatorCheck:
    """One stable operator readiness check."""

    name: str
    severity: Severity
    message: str


@dataclass(frozen=True)
class DoctorReport:
    """Safe configuration and environment diagnostic report."""

    version: str
    executable: str
    cwd: str
    repository_root: str
    repository_key: str
    project_state_root: str
    paths: dict[str, str]
    skill_sources: list[str]
    backends: dict[str, str]
    checks: list[OperatorCheck]

    @property
    def has_errors(self) -> bool:
        """Return whether any diagnostic check failed."""
        return any(check.severity == "error" for check in self.checks)

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-safe representation."""
        return {
            **asdict(self),
            "has_errors": self.has_errors,
        }


@dataclass(frozen=True)
class EndpointStatus:
    """One assistant API endpoint result."""

    url: str
    reachable: bool
    status_code: int | None
    service_status: str | None
    error: str | None


@dataclass(frozen=True)
class StatusReport:
    """Read-only status for an existing assistant API process."""

    dashboard_url: str
    health: EndpointStatus
    readiness: EndpointStatus
    log_directory: str

    @property
    def healthy(self) -> bool:
        """Return whether the health endpoint reports healthy."""
        return self.health.status_code == 200 and self.health.service_status == "healthy"

    @property
    def ready(self) -> bool:
        """Return whether the readiness endpoint reports ready."""
        return self.readiness.status_code == 200 and self.readiness.service_status == "ready"

    def to_dict(self) -> dict[str, object]:
        """Return a stable JSON-safe representation."""
        return {
            **asdict(self),
            "healthy": self.healthy,
            "ready": self.ready,
        }


def initialize_assistant() -> list[str]:
    """Create missing first-run configuration files without overwriting user data."""
    messages: list[str] = []
    config.AGENT_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if config.CONFIG_FILE.exists():
        messages.append(f"Preserved existing configuration: {config.CONFIG_FILE}")
    else:
        _write_private_file(config.CONFIG_FILE, _INITIAL_CONFIG)
        messages.append(f"Created configuration: {config.CONFIG_FILE}")
    if config.ENV_FILE.exists():
        messages.append(f"Preserved existing environment file: {config.ENV_FILE}")
    else:
        _write_private_file(config.ENV_FILE, _INITIAL_ENV)
        messages.append(f"Created secret placeholders: {config.ENV_FILE}")
    config.SKILLS.mkdir(mode=0o700, parents=True, exist_ok=True)
    messages.append(f"Add secret values yourself in: {config.ENV_FILE}")
    return messages


def build_doctor_report() -> DoctorReport:
    """Inspect configuration and runtime prerequisites without starting services."""
    checks: list[OperatorCheck] = []
    runtime_config: config.AssistantConfig | None = None
    if not config.CONFIG_FILE.exists():
        checks.append(OperatorCheck("configuration.file", "error", f"Missing {config.CONFIG_FILE}"))
    else:
        try:
            runtime_config = config.AssistantConfig.from_yaml_file(config.CONFIG_FILE)
        except (OSError, ValueError) as exc:
            checks.append(OperatorCheck("configuration.valid", "error", str(exc)))
        else:
            checks.append(OperatorCheck("configuration.valid", "ok", "Configuration is valid."))

    if config.ENV_FILE.exists():
        checks.append(OperatorCheck("environment.file", "ok", f"Using {config.ENV_FILE}"))
        load_dotenv(config.ENV_FILE, override=False)
    else:
        checks.append(OperatorCheck("environment.file", "warning", f"Missing {config.ENV_FILE}"))

    if runtime_config is not None:
        for variable in _secret_variables(runtime_config):
            state: Severity = "ok" if os.environ.get(variable) else "error"
            message = "set" if state == "ok" else "missing"
            checks.append(OperatorCheck(f"secret.{variable}", state, message))
        for command in _backend_commands(runtime_config):
            executable = shutil.which(command)
            state = "ok" if executable else "error"
            checks.append(OperatorCheck(f"executable.{command}", state, executable or "not found on PATH"))

    checks.extend(_path_override_checks())

    for label, path in _writable_directories().items():
        checks.append(_writable_check(label, path))
    for label, path in {
        "agent_root": config.AGENT_ROOT,
        "configuration": config.CONFIG_FILE,
        "environment": config.ENV_FILE,
    }.items():
        permission_check = _permission_check(label, path)
        if permission_check is not None:
            checks.append(permission_check)

    return DoctorReport(
        version=package_version(),
        executable=shutil.which("inventory-lab-assistant") or str(Path(sys.argv[0]).resolve()),
        cwd=str(Path.cwd().resolve()),
        repository_root=str(config.REPO_ROOT),
        repository_key=config.REPO_KEY,
        project_state_root=str(config.PROJECT_STATE_ROOT),
        paths={
            "agent_root": str(config.AGENT_ROOT),
            "configuration": str(config.CONFIG_FILE),
            "environment": str(config.ENV_FILE),
            "logs": str(config.LOG_DIR),
            "global_instructions": str(config.AGENTS_MD),
            "global_skills": str(config.SKILLS),
            "checkpoints": str(config.CHECKPOINTS_DB),
            "experiments": str(config.EXPERIMENT_STORE),
            "subagents": str(config.SUBAGENT_STORE),
        },
        skill_sources=[
            str(config.BUNDLED_SKILLS),
            str(config.SKILLS),
            str(config.REPO_ROOT / ".agents" / "skills"),
        ],
        backends=_backend_summaries(runtime_config),
        checks=checks,
    )


def build_status_report() -> StatusReport:
    """Query health and readiness without starting assistant services."""
    runtime_config = config.AssistantConfig.from_yaml_file(config.CONFIG_FILE)
    host = runtime_config.api.host
    browser_host = "127.0.0.1" if host in {"0.0.0.0", "::", "[::]"} else host
    if ":" in browser_host and not browser_host.startswith("["):
        browser_host = f"[{browser_host}]"
    base_url = f"http://{browser_host}:{runtime_config.api.port}"
    return StatusReport(
        dashboard_url=f"{base_url}/",
        health=_read_endpoint(f"{base_url}/health"),
        readiness=_read_endpoint(f"{base_url}/ready"),
        log_directory=str(config.LOG_DIR),
    )


def _write_private_file(path: Path, content: str) -> None:
    """Create one user-only file without replacing an existing path."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(content)
    path.chmod(0o600)


def _secret_variables(runtime_config: config.AssistantConfig) -> list[str]:
    """Return required secret variable names without reading their values."""
    variables: set[str] = set()
    if runtime_config.model.api_key_var:
        variables.add(runtime_config.model.api_key_var)
    summarization_model = runtime_config.agent.summarization.model
    if summarization_model is not None and summarization_model.api_key_var:
        variables.add(summarization_model.api_key_var)
    for backend in runtime_config.subagents.backend_configs().values():
        if isinstance(backend, config.ACPBaseSubagentConfig):
            variables.update(backend.env)
    return sorted(variables)


def _backend_commands(runtime_config: config.AssistantConfig) -> list[str]:
    """Return unique configured local backend executables."""
    return sorted(
        {
            backend.command
            for backend in runtime_config.subagents.backend_configs().values()
            if isinstance(backend, config.ACPBaseSubagentConfig)
        }
    )


def _backend_summaries(runtime_config: config.AssistantConfig | None) -> dict[str, str]:
    """Return configured backend locations without credentials or secret values."""
    if runtime_config is None:
        return {}
    summaries: dict[str, str] = {}
    for name, backend in runtime_config.subagents.backend_configs().items():
        if isinstance(backend, config.AIQSubagentConfig):
            summaries[name] = f"{backend.type}: {_safe_url(backend.url)}"
        elif isinstance(backend, config.ACPBaseSubagentConfig):
            summaries[name] = f"{backend.type}: {backend.command}"
    return summaries


def _safe_url(url: str) -> str:
    """Remove URL credentials and parameters while preserving its location."""
    if "://" not in url:
        return url.rsplit("@", 1)[-1].split("?", 1)[0].split("#", 1)[0]
    parsed = urlsplit(url)
    hostname = parsed.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    netloc = f"{hostname}:{port}" if port is not None else hostname
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _path_override_checks() -> list[OperatorCheck]:
    """Warn when file or directory paths differ from their scoped defaults."""
    defaults = {
        config.CONFIG_FILE_ENV_VAR: (config.CONFIG_FILE, config.AGENT_ROOT / config.CONFIG_FILE_DEFAULT),
        config.ENV_FILE_ENV_VAR: (config.ENV_FILE, config.AGENT_ROOT / config.ENV_FILE_DEFAULT),
        config.LOG_DIR_ENV_VAR: (config.LOG_DIR, config.AGENT_ROOT / config.LOG_DIR_DEFAULT),
        config.SKILLS_ENV_VAR: (config.SKILLS, config.AGENT_ROOT / config.SKILLS_DEFAULT),
        config.EXPERIMENT_STORE_ENV_VAR: (
            config.EXPERIMENT_STORE,
            config.PROJECT_STATE_ROOT / config.EXPERIMENT_STORE_DEFAULT,
        ),
        config.SUBAGENT_STORE_ENV_VAR: (
            config.SUBAGENT_STORE,
            config.PROJECT_STATE_ROOT / config.SUBAGENT_STORE_DEFAULT,
        ),
    }
    return [
        OperatorCheck(f"path_override.{variable}", "warning", f"Using {actual}")
        for variable, (actual, default) in defaults.items()
        if actual != default
    ]


def _writable_directories() -> dict[str, Path]:
    """Return directories that must be writable for normal operation."""
    return {
        "agent_root": config.AGENT_ROOT,
        "configuration_parent": config.CONFIG_FILE.parent,
        "logs": config.LOG_DIR,
        "project_state": config.PROJECT_STATE_ROOT,
    }


def _writable_check(label: str, path: Path) -> OperatorCheck:
    """Return a non-mutating writable-directory check."""
    candidate = path if path.exists() else path.parent
    writable = candidate.exists() and os.access(candidate, os.W_OK)
    return OperatorCheck(
        f"writable.{label}",
        "ok" if writable else "error",
        f"{candidate} is writable" if writable else f"{candidate} is not writable",
    )


def _permission_check(label: str, path: Path) -> OperatorCheck | None:
    """Warn when a sensitive path is accessible by group or other users."""
    if not path.exists():
        return None
    unsafe_bits = stat.S_IRWXG | stat.S_IRWXO
    safe = path.stat().st_mode & unsafe_bits == 0
    return OperatorCheck(
        f"permissions.{label}",
        "ok" if safe else "warning",
        f"{path} is private" if safe else f"{path} is accessible by group or other users",
    )


def _read_endpoint(url: str) -> EndpointStatus:
    """Read one JSON status endpoint with a bounded timeout."""
    try:
        with urlopen(url, timeout=_HTTP_TIMEOUT_SECONDS) as response:
            status_code = response.status
            payload = response.read().decode("utf-8")
    except HTTPError as exc:
        status_code = exc.code
        payload = exc.read().decode("utf-8", errors="replace")
    except (TimeoutError, URLError, OSError) as exc:
        return EndpointStatus(url, False, None, None, str(exc))

    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError:
        return EndpointStatus(url, True, status_code, None, "Response was not valid JSON.")
    service_status = decoded.get("status") if isinstance(decoded, dict) else None
    return EndpointStatus(
        url,
        True,
        status_code,
        service_status if isinstance(service_status, str) else None,
        None,
    )
