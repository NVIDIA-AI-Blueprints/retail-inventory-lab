"""Smoke coverage for the TS1 configured-NN workflow contract."""

from __future__ import annotations

from pathlib import Path

from inventory_lab.discovery.evaluator import load_discovery_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_baseline_discovery_config_declares_configured_nn_target() -> None:
    config = load_discovery_config(REPO_ROOT / "configs" / "discovery" / "baseline.yaml")

    assert config.workflow.target_nn_candidates == 5
    assert "trainable_module" in config.candidate.implementation_mechanisms
    assert "trained_checkpoint" in config.candidate.implementation_mechanisms
    assert "action_scale_probe" in config.candidate.policy_search_representations
