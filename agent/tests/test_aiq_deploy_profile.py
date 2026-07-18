"""Tests for Inventory Lab's AIQ deployment profile."""

from __future__ import annotations

from pathlib import Path

import yaml

_REPOSITORY_ROOT = Path(__file__).parents[2]
_COMPOSE_PATH = _REPOSITORY_ROOT / "agent" / "src" / "aiq" / "compose.aiq.yaml"
_CLI_REFERENCE_PATH = (
    _REPOSITORY_ROOT
    / "agent"
    / "src"
    / "skills"
    / "operate-inventory-agent"
    / "references"
    / "cli-and-operations.md"
)


def test_aiq_compose_defaults_to_openrouter_models_and_inherited_key() -> None:
    """The AIQ profile shares the assistant's OpenRouter defaults across roles."""
    compose = yaml.safe_load(_COMPOSE_PATH.read_text(encoding="utf-8"))
    environment = compose["services"]["aiq-agent"]["environment"]

    assert environment["AIQ_LLM_BASE_URL"] == "${AIQ_LLM_BASE_URL:-https://openrouter.ai/api/v1}"
    assert environment["AIQ_LLM_API_KEY"] == "${AIQ_LLM_API_KEY:-${OPENROUTER_API_KEY:-}}"
    assert environment["AIQ_INTENT_LLM_MODEL"].endswith("nvidia/nemotron-3-nano-30b-a3b:free}")
    assert environment["AIQ_RESEARCH_LLM_MODEL"].endswith("nvidia/nemotron-3-nano-30b-a3b:free}")
    assert environment["AIQ_SUMMARY_LLM_MODEL"].endswith("nvidia/nemotron-3-nano-30b-a3b:free}")
    assert environment["AIQ_DEEP_LLM_MODEL"].endswith("nvidia/nemotron-3-super-120b-a12b:free}")
    for role in ("INTENT", "RESEARCH", "DEEP", "SUMMARY"):
        assert environment[f"AIQ_{role}_LLM_API_KEY"].endswith("${OPENROUTER_API_KEY:-}}}")


def test_aiq_compose_uses_safe_runtime_identity_and_networking() -> None:
    """The AIQ profile uses Compose names and exposes its API only on loopback."""
    compose = yaml.safe_load(_COMPOSE_PATH.read_text(encoding="utf-8"))
    services = compose["services"]

    assert services["aiq-agent"]["platform"] == "linux/amd64"
    assert services["aiq-agent"]["ports"] == ["127.0.0.1:${AIQ_PORT:-8000}:8000"]
    assert services["aiq-agent"]["healthcheck"]["start_period"] == "180s"
    assert services["aiq-agent"]["healthcheck"]["retries"] == 12
    assert all("container_name" not in service for service in services.values())


def test_inventory_agent_skill_routes_aiq_install_through_safe_cli_paths() -> None:
    """The CLI skill routes AIQ setup and secrets through supported commands."""
    cli_reference = _CLI_REFERENCE_PATH.read_text(encoding="utf-8")

    assert "inventory-agent aiq install" in cli_reference
    assert "inventory-agent edit secrets" in cli_reference
    assert "restart Inventory Agent" in cli_reference
