# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only live-status command for Inventory Agent."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from http.client import HTTPResponse
from typing import cast
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import click

from .. import config
from .context import require_project_root

_HTTP_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True)
class EndpointStatus:
    """One Arena API endpoint result."""

    url: str
    reachable: bool
    status_code: int | None
    service_status: str | None
    error: str | None


@dataclass(frozen=True)
class StatusReport:
    """Read-only status for an existing Arena API process."""

    dashboard_url: str
    health: EndpointStatus
    readiness: EndpointStatus
    log_directory: str
    execution: dict[str, object] | None = None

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
        return {**asdict(self), "healthy": self.healthy, "ready": self.ready}


@click.command("status")
@click.option("--json", "json_output", is_flag=True, help="Emit machine-readable JSON.")
def status_command(json_output: bool) -> None:
    """Inspect the running API without starting services."""
    require_project_root()
    try:
        report = _build_status_report()
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"unable to load Inventory Agent configuration: {exc}") from exc
    if json_output:
        click.echo(json.dumps(report.to_dict(), sort_keys=True))
    else:
        click.echo(f"dashboard: {report.dashboard_url}")
        click.echo(f"health: {'healthy' if report.healthy else 'unhealthy'}")
        click.echo(f"ready: {'yes' if report.ready else 'no'}")
        execution_line = _execution_line(report.execution)
        if execution_line is not None:
            click.echo(execution_line)
        click.echo(f"logs: {report.log_directory}")
    if not report.healthy or not report.ready:
        raise click.exceptions.Exit(1)


def _build_status_report() -> StatusReport:
    """Query health and readiness without starting services."""
    runtime_config = config.InventoryAgentConfig.from_yaml_file(config.CONFIG_FILE)
    base_url = runtime_config.api.local_url()
    return StatusReport(
        dashboard_url=f"{base_url}/",
        health=_read_endpoint(f"{base_url}/health"),
        readiness=_read_endpoint(f"{base_url}/ready"),
        log_directory=str(config.LOG_DIR),
        execution=_read_execution(f"{base_url}/api/subagent-execution"),
    )


def _read_execution(url: str) -> dict[str, object] | None:
    """Return the execution summary, or None when the API is down or does not serve it."""
    try:
        with cast(HTTPResponse, urlopen(url, timeout=_HTTP_TIMEOUT_SECONDS)) as response:
            decoded: object = json.loads(response.read().decode("utf-8"))  # pyright: ignore[reportAny]
    except (HTTPError, TimeoutError, URLError, OSError, ValueError):
        return None
    return cast(dict[str, object], decoded) if isinstance(decoded, dict) else None


def _execution_line(summary: dict[str, object] | None) -> str | None:
    """Return one line naming where agents run, when any agent is not on the host; otherwise None."""
    if summary is None or not isinstance(summary.get("agents"), list):
        return None
    rows = [
        cast(dict[str, object], agent)
        for agent in cast(list[object], summary["agents"])
        if isinstance(agent, dict) and agent.get("type") == "acp" and agent.get("state") != "host"
    ]
    if not rows:
        return None
    names = ", ".join(f"{row.get('name')} {row.get('state')}" for row in rows)
    reason = next((str(row["reason"]) for row in rows if isinstance(row.get("reason"), str)), None)
    line = f"agents: {summary.get('state')} ({names})"
    return f"{line}: {reason}" if reason else line


def _read_endpoint(url: str) -> EndpointStatus:
    """Read one JSON status endpoint with a bounded timeout."""
    try:
        with cast(HTTPResponse, urlopen(url, timeout=_HTTP_TIMEOUT_SECONDS)) as response:
            status_code = response.status
            payload = response.read().decode("utf-8")
    except HTTPError as exc:
        status_code = exc.code
        payload = exc.read().decode("utf-8", errors="replace")
    except (TimeoutError, URLError, OSError) as exc:
        return EndpointStatus(url, False, None, None, str(exc))

    try:
        decoded: object = json.loads(payload)  # pyright: ignore[reportAny]
    except json.JSONDecodeError:
        return EndpointStatus(url, True, status_code, None, "Response was not valid JSON.")
    service_status = cast(dict[str, object], decoded).get("status") if isinstance(decoded, dict) else None
    return EndpointStatus(
        url,
        True,
        status_code,
        service_status if isinstance(service_status, str) else None,
        None,
    )
