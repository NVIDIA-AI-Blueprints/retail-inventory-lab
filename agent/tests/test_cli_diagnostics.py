"""Verify CLI doctor and status diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError

import pytest

from inventory_lab_assistant import config
from inventory_lab_assistant.cli import doctor, status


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
    """Point operator paths at one isolated assistant root."""
    agent_root = tmp_path / "assistant"
    project_root = agent_root / "projects" / "repo-key"
    agent_root.mkdir()
    project_root.mkdir(parents=True)
    monkeypatch.setattr(config, "AGENT_ROOT", agent_root)
    monkeypatch.setattr(config, "CONFIG_FILE", agent_root / "config.yaml")
    monkeypatch.setattr(config, "ENV_FILE", agent_root / ".env")
    monkeypatch.setattr(config, "LOG_DIR", agent_root / "logs")
    monkeypatch.setattr(config, "AGENTS_MD", agent_root / "AGENTS.md")
    monkeypatch.setattr(config, "SKILLS", agent_root / "skills")
    monkeypatch.setattr(config, "PROJECT_STATE_ROOT", project_root)
    monkeypatch.setattr(config, "CHECKPOINTS_DB", project_root / "checkpoints.db")
    monkeypatch.setattr(config, "EXPERIMENT_STORE", project_root / "experiments")
    monkeypatch.setattr(config, "SUBAGENT_STORE", project_root / "subagents")


def test_doctor_reports_secret_state_without_disclosing_value(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Doctor reports only whether required secrets are set."""
    _configure_paths(monkeypatch, tmp_path)
    config.CONFIG_FILE.write_text(
        """
model:
  url: https://example.test/v1
  name: model
  api_key_var: TEST_OPERATOR_SECRET
agent: {}
subagents:
  developer:
    type: acp
    command: fake-developer
  researcher:
    type: aiq
    url: http://localhost:8000
""".lstrip(),
        encoding="utf-8",
    )
    config.ENV_FILE.write_text("TEST_OPERATOR_SECRET=very-secret-value\n", encoding="utf-8")
    config.ENV_FILE.chmod(0o600)
    monkeypatch.delenv("TEST_OPERATOR_SECRET", raising=False)
    monkeypatch.setattr(doctor.shutil, "which", lambda command: f"/bin/{command}")

    report = doctor._build_doctor_report()
    serialized = json.dumps(report.to_dict())

    assert not report.has_errors
    assert "secret.TEST_OPERATOR_SECRET" in serialized
    assert "very-secret-value" not in serialized
    assert report.backends == {
        "developer": "acp: fake-developer",
        "researcher": "aiq: http://localhost:8000",
    }


def test_doctor_redacts_backend_url_credentials_and_parameters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Doctor exposes an AIQ location without URL-carried secrets."""
    _configure_paths(monkeypatch, tmp_path)
    config.CONFIG_FILE.write_text(
        """
model:
  url: https://example.test/v1
  name: model
agent: {}
subagents:
  developer:
    type: codex
  researcher:
    type: aiq
    url: https://user:password@example.test:8443/aiq?token=secret#fragment
""".lstrip(),
        encoding="utf-8",
    )

    report = doctor._build_doctor_report()

    assert report.backends["researcher"] == "aiq: https://example.test:8443/aiq"


def test_doctor_reports_invalid_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Invalid YAML is an actionable doctor error."""
    _configure_paths(monkeypatch, tmp_path)
    config.CONFIG_FILE.write_text("model: [\n", encoding="utf-8")

    report = doctor._build_doctor_report()

    assert report.has_errors
    assert any(check.name == "configuration.valid" for check in report.checks)


def test_doctor_reports_disabled_researcher_as_intentional(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Doctor distinguishes an optional disabled researcher from a failure."""
    _configure_paths(monkeypatch, tmp_path)
    config.CONFIG_FILE.write_text(
        """
model:
  url: https://example.test/v1
  name: model
agent: {}
subagents:
  developer:
    type: codex
  researcher:
    type: disabled
    message: Skip external research.
""".lstrip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(doctor.shutil, "which", lambda command: f"/bin/{command}")

    report = doctor._build_doctor_report()

    assert not report.has_errors
    assert not any(check.name == "secret.OPENAI_API_KEY" for check in report.checks)
    assert report.backends["researcher"] == "disabled: Skip external research."
    assert any(
        check.name == "subagent.researcher"
        and check.severity == "ok"
        and check.message == "Intentionally disabled: Skip external research."
        for check in report.checks
    )


def test_status_uses_localhost_for_wildcard_bind(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Browser and status URLs never use a wildcard bind address."""
    _configure_paths(monkeypatch, tmp_path)
    config.CONFIG_FILE.write_text(
        """
model:
  url: https://example.test/v1
  name: model
agent: {}
api:
  host: 0.0.0.0
  port: 9123
subagents:
  developer:
    type: codex
  researcher:
    type: aiq
    url: http://localhost:8000
""".lstrip(),
        encoding="utf-8",
    )

    def fake_urlopen(url: str, timeout: float) -> _FakeResponse:
        assert timeout == status._HTTP_TIMEOUT_SECONDS
        return _FakeResponse("ready" if url.endswith("/ready") else "healthy")

    monkeypatch.setattr(status, "urlopen", fake_urlopen)
    report = status._build_status_report()

    assert report.dashboard_url == "http://127.0.0.1:9123/"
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
model:
  url: https://example.test/v1
  name: model
agent: {}
api:
  port: 9123
subagents:
  developer:
    type: codex
  researcher:
    type: aiq
    url: http://localhost:8000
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
