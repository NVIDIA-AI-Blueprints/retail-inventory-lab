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

    @property
    def workers_ready(self) -> bool | None:
        """Return the reported worker readiness, if supplied by the API."""
        ready = self.execution.get("ready") if self.execution is not None else None
        return ready if isinstance(ready, bool) else None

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
    workers_ready = report.workers_ready
    if json_output:
        click.echo(json.dumps(report.to_dict(), sort_keys=True))
    else:
        click.echo(f"dashboard: {report.dashboard_url}")
        click.secho(f"health: {'healthy' if report.healthy else 'unhealthy'}", fg="green" if report.healthy else "red")
        click.secho(f"ready: {'yes' if report.ready else 'no'}", fg="green" if report.ready else "red")
        label, colour = {True: ("yes", "green"), False: ("no", "red"), None: ("unknown", "yellow")}[workers_ready]
        click.secho(f"workers ready: {label}", fg=colour)
        click.echo(_agents_line(report.execution))
        click.echo(f"logs: {report.log_directory}")
    if not report.healthy or not report.ready or workers_ready is False:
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
    """Return agent locations and readiness, if the API reports them."""
    try:
        with cast(HTTPResponse, urlopen(url, timeout=_HTTP_TIMEOUT_SECONDS)) as response:
            decoded: object = json.loads(response.read().decode("utf-8"))  # pyright: ignore[reportAny]
    except (HTTPError, TimeoutError, URLError, OSError, ValueError):
        return None
    return cast(dict[str, object], decoded) if isinstance(decoded, dict) else None


def _agents_line(summary: dict[str, object] | None) -> str:
    """Return the compact execution summary, colouring each agent's state."""
    agents = summary.get("agents") if summary is not None else None
    if not isinstance(agents, list):
        return "agents: unknown"
    rows = [cast(dict[str, object], row) for row in cast(list[object], agents) if isinstance(row, dict)]
    if not rows:
        return "agents: none"
    described = []
    for row in rows:
        state = row.get("state")
        unavailable = row.get("ready") is False
        placement = "sandbox unavailable" if state == "sandbox" and unavailable else state
        label = f"{row.get('name')} {placement}" + (f" ({row['reason']})" if row.get("reason") else "")
        colour = "red" if unavailable or state == "refused" else "green" if state == "sandbox" else "yellow"
        described.append(click.style(label, fg=colour))
    return f"agents: {', '.join(described)}"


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
