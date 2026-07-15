"""Read-only live-status command for Inventory Lab Assistant."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import click

from .. import config

_HTTP_TIMEOUT_SECONDS = 2.0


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
        return {**asdict(self), "healthy": self.healthy, "ready": self.ready}


@click.command("status")
@click.option("--json", "json_output", is_flag=True, help="Emit machine-readable JSON.")
def status_command(json_output: bool) -> None:
    """Inspect an existing assistant API without starting services."""
    try:
        report = _build_status_report()
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"unable to load assistant configuration: {exc}") from exc
    if json_output:
        click.echo(json.dumps(report.to_dict(), sort_keys=True))
    else:
        click.echo(f"dashboard: {report.dashboard_url}")
        click.echo(f"health: {'healthy' if report.healthy else 'unhealthy'}")
        click.echo(f"ready: {'yes' if report.ready else 'no'}")
        click.echo(f"logs: {report.log_directory}")
    if not report.healthy or not report.ready:
        raise click.exceptions.Exit(1)


def _build_status_report() -> StatusReport:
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
