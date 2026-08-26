"""Tests for the packaged AIQ lifecycle commands."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from inventory_agent import config
from inventory_agent.cli import aiq
from inventory_agent.cli.runtime import main

_VALID_CONFIG = """\
judge:
  model:
    url: https://openrouter.ai/api/v1
    name: test-model
    api_key_var: OPENROUTER_API_KEY
subagents:
  developer:
    type: codex
  researcher:
    type: disabled
"""


@pytest.fixture
def aiq_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Redirect AIQ commands to isolated configuration and deployment paths."""
    env_path = tmp_path / ".env"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(_VALID_CONFIG, encoding="utf-8")
    config_path.chmod(0o600)
    aiq_root = tmp_path / "aiq"
    monkeypatch.setattr(config, "ENV_FILE", env_path)
    monkeypatch.setattr(config, "CONFIG_FILE", config_path)
    monkeypatch.setattr(aiq, "_AIQ_ROOT", aiq_root)
    monkeypatch.setattr(aiq, "_COMPOSE_FILE", aiq_root / "compose.aiq.yaml")
    return env_path, config_path


def test_aiq_install_starts_profile_and_enables_researcher(
    aiq_paths: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install uses the private env file and enables only a healthy backend."""
    env_path, config_path = aiq_paths
    env_path.write_text("OPENROUTER_API_KEY=secret\nTAVILY_API_KEY=search-secret\n", encoding="utf-8")
    compose_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(aiq, "_require_docker_compose", lambda: None)
    monkeypatch.setattr(aiq, "_materialize_assets", lambda: None)
    monkeypatch.setattr(aiq, "_run_compose", lambda *args: compose_calls.append(args))

    result = CliRunner().invoke(main, ["aiq", "install"])

    assert result.exit_code == 0, result.output
    assert compose_calls == [
        ("pull",),
        ("up", "-d", "--wait", "--wait-timeout", str(aiq._AIQ_WAIT_TIMEOUT_SECONDS)),
    ]
    researcher = yaml.safe_load(config_path.read_text(encoding="utf-8"))["subagents"]["researcher"]
    assert researcher == {"type": "aiq", "url": "http://127.0.0.1:8000"}
    assert "Restart Inventory Agent" in result.output


def test_aiq_install_reports_missing_secrets_without_starting(
    aiq_paths: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install routes missing credential values through the secret editor."""
    env_path, _config_path = aiq_paths
    env_path.write_text("OPENROUTER_API_KEY=\nTAVILY_API_KEY=\n", encoding="utf-8")
    compose_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(aiq, "_require_docker_compose", lambda: None)
    monkeypatch.setattr(aiq, "_run_compose", lambda *args: compose_calls.append(args))

    result = CliRunner().invoke(main, ["aiq", "install"])

    assert result.exit_code == 1
    assert "inventory-agent edit secrets" in result.output
    assert compose_calls == []


def test_aiq_install_explains_missing_amd64_emulation_on_linux_arm(
    aiq_paths: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Linux ARM installation stops with the exact binfmt setup command."""
    env_path, _config_path = aiq_paths
    env_path.write_text("OPENROUTER_API_KEY=secret\nTAVILY_API_KEY=search-secret\n", encoding="utf-8")
    compose_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(aiq, "_require_docker_compose", lambda: None)
    monkeypatch.setattr(aiq, "_AMD64_BINFMT_PATH", tmp_path / "missing-qemu-x86_64")
    monkeypatch.setattr(aiq.platform, "system", lambda: "Linux")
    monkeypatch.setattr(aiq.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(aiq, "_run_compose", lambda *args: compose_calls.append(args))

    result = CliRunner().invoke(main, ["aiq", "install"])

    assert result.exit_code == 1
    assert aiq._AMD64_BINFMT_INSTALL_COMMAND in result.output
    assert "Then rerun inventory-agent aiq install" in result.output
    assert compose_calls == []


def test_aiq_install_accepts_registered_amd64_emulation_on_linux_arm(
    aiq_paths: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Linux ARM installation accepts an enabled fix-binary registration."""
    env_path, _config_path = aiq_paths
    env_path.write_text("OPENROUTER_API_KEY=secret\nTAVILY_API_KEY=search-secret\n", encoding="utf-8")
    registration = tmp_path / "qemu-x86_64"
    registration.write_text("enabled\ninterpreter /usr/libexec/qemu-x86_64\nflags: POCF\n", encoding="utf-8")
    monkeypatch.setattr(aiq, "_require_docker_compose", lambda: None)
    monkeypatch.setattr(aiq, "_AMD64_BINFMT_PATH", registration)
    monkeypatch.setattr(aiq.platform, "system", lambda: "Linux")
    monkeypatch.setattr(aiq.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(aiq, "_materialize_assets", lambda: None)
    monkeypatch.setattr(aiq, "_run_compose", lambda *_args: None)

    result = CliRunner().invoke(main, ["aiq", "install"])

    assert result.exit_code == 0, result.output


def test_aiq_restart_recreates_services_and_waits(
    aiq_paths: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restart recreates containers so updated environment values are loaded."""
    _env_path, _config_path = aiq_paths
    aiq._AIQ_ROOT.mkdir(parents=True)
    for name in aiq._AIQ_ASSET_NAMES:
        (aiq._AIQ_ROOT / name).touch()
    compose_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(aiq, "_require_docker_compose", lambda: None)
    monkeypatch.setattr(aiq, "_run_compose", lambda *args: compose_calls.append(args))

    result = CliRunner().invoke(main, ["aiq", "restart"])

    assert result.exit_code == 0, result.output
    assert compose_calls == [
        (
            "up",
            "-d",
            "--force-recreate",
            "--wait",
            "--wait-timeout",
            str(aiq._AIQ_WAIT_TIMEOUT_SECONDS),
        )
    ]
    assert "AIQ restarted" in result.output


def test_aiq_uninstall_removes_runtime_data_and_disables_researcher(
    aiq_paths: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmed uninstall removes managed state without deleting secrets."""
    env_path, config_path = aiq_paths
    secret_content = "OPENROUTER_API_KEY=secret\nTAVILY_API_KEY=search-secret\n"
    env_path.write_text(secret_content, encoding="utf-8")
    config_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config_data["subagents"]["researcher"] = {"type": "aiq", "url": "http://127.0.0.1:8000"}
    config_path.write_text(yaml.safe_dump(config_data, sort_keys=False), encoding="utf-8")
    compose_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(aiq, "_require_docker_compose", lambda: None)
    monkeypatch.setattr(aiq, "_run_compose", lambda *args: compose_calls.append(args))

    result = CliRunner().invoke(main, ["aiq", "uninstall"], input="y\n")

    assert result.exit_code == 0, result.output
    assert compose_calls == [("down", "--volumes", "--remove-orphans")]
    assert not aiq._AIQ_ROOT.exists()
    assert env_path.read_text(encoding="utf-8") == secret_content
    researcher = yaml.safe_load(config_path.read_text(encoding="utf-8"))["subagents"]["researcher"]
    assert researcher == {"type": "disabled"}
    assert "Secrets and shared Docker images were preserved" in result.output


def test_aiq_uninstall_rejection_preserves_deployment(
    aiq_paths: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejected uninstall does not modify Docker, files, or configuration."""
    env_path, config_path = aiq_paths
    env_path.write_text("OPENROUTER_API_KEY=secret\nTAVILY_API_KEY=search-secret\n", encoding="utf-8")
    original_config = config_path.read_text(encoding="utf-8")
    compose_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(aiq, "_require_docker_compose", lambda: None)
    monkeypatch.setattr(aiq, "_run_compose", lambda *args: compose_calls.append(args))

    result = CliRunner().invoke(main, ["aiq", "uninstall"], input="n\n")

    assert result.exit_code == 1
    assert compose_calls == []
    assert config_path.read_text(encoding="utf-8") == original_config


def test_aiq_assets_are_packaged_with_the_agent() -> None:
    """All files required by the managed Compose deployment ship in-package."""
    resource_root = aiq.files("inventory_agent").joinpath("aiq")

    assert {path.name for path in resource_root.iterdir()} >= set(aiq._AIQ_ASSET_NAMES)
    compose = yaml.safe_load(resource_root.joinpath("compose.aiq.yaml").read_text(encoding="utf-8"))
    assert compose["services"]["aiq-agent"]["platform"] == "linux/amd64"
    assert compose["services"]["aiq-agent"]["ports"] == ["127.0.0.1:${AIQ_PORT:-8000}:8000"]
