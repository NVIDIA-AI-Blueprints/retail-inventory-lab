"""Configuration and environment diagnostics for the assistant CLI."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import click
from dotenv import load_dotenv

from .. import config, package_version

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
        return {**asdict(self), "has_errors": self.has_errors}


@click.command("doctor")
@click.option("--json", "json_output", is_flag=True, help="Emit machine-readable JSON.")
def doctor_command(json_output: bool) -> None:
    """Check configuration and prerequisites without starting services."""
    report = _build_doctor_report()
    if json_output:
        click.echo(json.dumps(report.to_dict(), sort_keys=True))
    else:
        _render_doctor_report(report)
    if report.has_errors:
        raise click.exceptions.Exit(1)


def _render_doctor_report(report: DoctorReport) -> None:
    """Render a concise diagnostic report for a person."""
    errors = [check for check in report.checks if check.severity == "error"]
    warnings = [check for check in report.checks if check.severity == "warning"]
    passed = sum(check.severity == "ok" for check in report.checks)

    click.secho(f"Inventory Lab Assistant {report.version}", bold=True)
    if errors:
        click.secho(f"✗ Not ready — {_count(len(errors), 'error')}", fg="red", bold=True)
    elif warnings:
        click.secho(f"▲ Ready with {_count(len(warnings), 'warning')}", fg="yellow", bold=True)
    else:
        click.secho("✓ Ready", fg="green", bold=True)

    click.echo()
    click.secho("Installation", bold=True)
    _echo_field("Repository", report.repository_root)
    _echo_field("Config", report.paths.get("configuration", "Not configured"))
    _echo_field("Secrets", report.paths.get("environment", "Not configured"))
    _echo_field("Logs", report.paths.get("logs", "Not configured"))

    if report.backends:
        click.echo()
        click.secho("Subagents", bold=True)
        width = max(len(name) for name in report.backends)
        for name, backend in report.backends.items():
            click.echo(f"  {name:<{width}}  {backend}")

    if errors:
        _echo_issues("Errors", errors, "red")
    if warnings:
        _echo_issues("Warnings", warnings, "yellow")

    click.echo()
    click.echo(f"{_count(passed, 'check')} passed")


def _echo_field(label: str, value: str) -> None:
    """Render one aligned human-readable field."""
    click.echo(f"  {label:<10} {value}")


def _echo_issues(heading: str, checks: list[OperatorCheck], color: Literal["red", "yellow"]) -> None:
    """Render actionable diagnostic checks."""
    click.echo()
    click.secho(heading, fg=color, bold=True)
    for check in checks:
        click.secho(f"  {check.name}", fg=color)
        click.echo(f"    {check.message}")


def _count(count: int, singular: str) -> str:
    """Return a count with a correctly pluralized label."""
    suffix = "" if count == 1 else "s"
    return f"{count} {singular}{suffix}"


def _build_doctor_report() -> DoctorReport:
    """Inspect configuration and prerequisites without starting services."""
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
            checks.extend(
                OperatorCheck(f"subagent.{name}", "ok", f"Intentionally disabled: {message}")
                for name, message in runtime_config.subagents.disabled_subagents().items()
            )

    if config.ENV_FILE.exists():
        checks.append(OperatorCheck("environment.file", "ok", f"Using {config.ENV_FILE}"))
        load_dotenv(config.ENV_FILE, override=False)
    else:
        checks.append(OperatorCheck("environment.file", "warning", f"Missing {config.ENV_FILE}"))

    if runtime_config is not None:
        for variable in _secret_variables(runtime_config):
            state: Severity = "ok" if os.environ.get(variable) else "error"
            checks.append(OperatorCheck(f"secret.{variable}", state, "set" if state == "ok" else "missing"))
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


def _secret_variables(runtime_config: config.AssistantConfig) -> list[str]:
    """Return required model secret variable names without reading their values."""
    variables: set[str] = set()
    if runtime_config.model.api_key_var:
        variables.add(runtime_config.model.api_key_var)
    summarization_model = runtime_config.agent.summarization.model
    if summarization_model is not None and summarization_model.api_key_var:
        variables.add(summarization_model.api_key_var)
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
    """Return configured backend locations without credentials."""
    if runtime_config is None:
        return {}
    summaries: dict[str, str] = {}
    for name, backend in runtime_config.subagents.backend_configs().items():
        if isinstance(backend, config.AIQSubagentConfig):
            summaries[name] = f"{backend.type}: {_safe_url(backend.url)}"
        elif isinstance(backend, config.ACPBaseSubagentConfig):
            summaries[name] = f"{backend.type}: {backend.command}"
    summaries.update(
        {name: f"disabled: {message}" for name, message in runtime_config.subagents.disabled_subagents().items()}
    )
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
    """Warn when paths differ from their scoped defaults."""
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
    """Return directories required for normal operation."""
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
    """Warn when a sensitive path is accessible by other users."""
    if not path.exists():
        return None
    safe = path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO) == 0
    return OperatorCheck(
        f"permissions.{label}",
        "ok" if safe else "warning",
        f"{path} is private" if safe else f"{path} is accessible by group or other users",
    )
