"""Tests for Inventory Lab's AIQ deployment profile."""

from __future__ import annotations

from pathlib import Path

import yaml

_REPOSITORY_ROOT = Path(__file__).parents[2]
_COMPOSE_PATH = _REPOSITORY_ROOT / "deploy" / "docker" / "compose.aiq.yaml"
_OPINIONS_PATH = _REPOSITORY_ROOT / "agent" / "src" / "skills" / "aiq-deploy-opinions" / "SKILL.md"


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


def test_aiq_opinions_route_missing_openrouter_key_through_secret_editor() -> None:
    """The deployment skill keeps missing-key remediation in the safe CLI path."""
    opinions = _OPINIONS_PATH.read_text(encoding="utf-8")

    assert "inventory-lab-assistant edit secrets" in opinions
    assert "restart the assistant" in opinions
