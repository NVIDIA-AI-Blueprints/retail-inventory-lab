# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify CLI API health and readiness diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError

import pytest
from click.testing import CliRunner

from inventory_arena import config
from inventory_arena.cli import status


def test_status_shows_coloured_sandbox_health(monkeypatch: pytest.MonkeyPatch) -> None:
    """Status distinguishes worker degradation from API health and readiness."""
    health = status.EndpointStatus("/health", True, 200, "healthy", None)
    ready = status.EndpointStatus("/ready", True, 200, "ready", None)
    execution = {
        "agents": [
            {"name": "developer", "state": "sandbox", "ready": False, "reason": "OpenShell phase: Error"},
            {"name": "judge", "state": "sandbox", "ready": True},
            {"name": "other", "state": "host", "ready": True, "reason": "gateway unavailable"},
            {"name": "required", "state": "refused", "ready": False, "reason": "sandbox is stopped"},
        ],
        "ready": False,
    }
    monkeypatch.setattr(status, "require_project_root", lambda: None)
    report = status.StatusReport("/", health, ready, "/logs", execution)
    monkeypatch.setattr(status, "_build_status_report", lambda: report)
    result = CliRunner().invoke(status.status_command, [], color=True)
    assert result.exit_code == 1
    assert "\x1b[32mhealth: healthy" in result.output
    assert "\x1b[32mready: yes" in result.output
    assert "\x1b[31mworkers ready: no" in result.output
    assert "\x1b[31mdeveloper sandbox unavailable (OpenShell phase: Error)" in result.output
    assert "\x1b[32mjudge sandbox" in result.output
    assert "\x1b[33mother host (gateway unavailable)" in result.output
    assert "\x1b[31mrequired refused (sandbox is stopped)" in result.output

    result = CliRunner().invoke(status.status_command, ["--json"])
    payload = json.loads(result.output)
    assert result.exit_code == 1
    assert payload["healthy"] is True and payload["ready"] is True
    assert payload["execution"] == execution


def test_status_always_reports_agent_locations() -> None:
    """Host-only, empty, and unavailable execution summaries all produce an agents line."""
    import click

    assert click.unstyle(status._agents_line({"agents": [
        {"name": "developer", "state": "host", "reason": None},
        {"name": "judge", "state": "host", "reason": None},
    ]})) == "agents: developer host, judge host"
    assert status._agents_line({"agents": []}) == "agents: none"
    assert status._agents_line(None) == "agents: unknown"


class _FakeResponse:
    """Minimal urllib response for status tests."""

    def __init__(self, status: str) -> None:
        self.status = 200
        self._payload = json.dumps({"status": status}).encode()

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        """Return the encoded response body."""
        return self._payload


class _MalformedResponse(_FakeResponse):
    """Successful HTTP response with a non-JSON body."""

    def read(self) -> bytes:
        """Return malformed status content."""
        return b"not-json"


def _configure_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point operator paths at one isolated application root."""
    agent_root = tmp_path / "assistant"
    project_root = agent_root / "projects" / "repo-key"
    agent_root.mkdir()
    project_root.mkdir(parents=True)
    monkeypatch.setattr(config, "AGENT_ROOT", agent_root)
    monkeypatch.setattr(config, "CONFIG_FILE", agent_root / "config.yaml")
    monkeypatch.setattr(config, "ENV_FILE", agent_root / ".env")
    monkeypatch.setattr(config, "LOG_DIR", agent_root / "logs")
    monkeypatch.setattr(config, "PROJECT_STATE_ROOT", project_root)
    monkeypatch.setattr(config, "EXPERIMENT_STORE", project_root / "experiments")
    monkeypatch.setattr(config, "SUBAGENT_STORE", project_root / "subagents")


@pytest.mark.parametrize(
    ("host", "dashboard_url"),
    [("0.0.0.0", "http://127.0.0.1:9123/"), ('"::"', "http://[::1]:9123/")],
)
def test_status_uses_loopback_for_wildcard_bind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: str, dashboard_url: str,
) -> None:
    """Browser and status URLs never use a wildcard bind address."""
    _configure_paths(monkeypatch, tmp_path)
    config.CONFIG_FILE.write_text(
        f"""
api:
  host: {host}
  port: 9123
subagents:
  developer:
    type: codex
""".lstrip(),
        encoding="utf-8",
    )

    def fake_urlopen(url: str, timeout: float) -> _FakeResponse:
        assert timeout == status._HTTP_TIMEOUT_SECONDS
        return _FakeResponse("ready" if url.endswith("/ready") else "healthy")

    monkeypatch.setattr(status, "urlopen", fake_urlopen)
    report = status._build_status_report()

    assert report.dashboard_url == dashboard_url
    assert report.healthy is True
    assert report.ready is True


def test_status_distinguishes_unready_from_unreachable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Status preserves distinct API readiness and reachability states."""
    _configure_paths(monkeypatch, tmp_path)
    config.CONFIG_FILE.write_text(
        """
api:
  port: 9123
subagents:
  developer:
    type: codex
""".lstrip(),
        encoding="utf-8",
    )

    def fake_urlopen(url: str, timeout: float) -> _FakeResponse:
        if url.endswith("/health"):
            return _FakeResponse("healthy")
        raise URLError("offline")

    monkeypatch.setattr(status, "urlopen", fake_urlopen)
    report = status._build_status_report()

    assert report.healthy is True
    assert report.ready is False
    assert report.readiness.reachable is False


def test_status_rejects_malformed_http_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed endpoint bodies are reported without raising."""
    monkeypatch.setattr(status, "urlopen", lambda *_args, **_kwargs: _MalformedResponse("ignored"))

    result = status._read_endpoint("http://localhost/health")

    assert result.reachable is True
    assert result.service_status is None
    assert result.error == "Response was not valid JSON."
