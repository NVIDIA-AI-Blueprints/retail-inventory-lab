"""Phase 4 optional NAT config, trace, and fallback tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from inventory_lab.config.discovery import DiscoveryConfig
from inventory_lab.discovery.artifacts import (
    DiscoveryArtifactSeedLeakError,
    DiscoveryArtifactStore,
)
from inventory_lab.discovery.ideas import run_discover_suggest
from inventory_lab.discovery.models import NatTraceRecord
from inventory_lab.discovery.nat_runner import prepare_optional_nat_workflow
from inventory_lab.discovery.nat_tools import (
    create_nat_trace_record,
    load_nat_workflow_config,
    nat_trace_log_path,
    read_redacted_artifacts,
    validate_nat_permissions,
    write_nat_trace_record,
)
from inventory_lab.discovery.planning import run_discover_plan_candidates

REPO_ROOT = Path(__file__).resolve().parents[2]
NAT_CONFIG_DIR = REPO_ROOT / "configs" / "discovery" / "nat"
BASELINE_DISCOVERY_CONFIG = REPO_ROOT / "configs" / "discovery" / "baseline.yaml"


def test_nat_workflow_configs_validate_default_profiles_and_fallbacks() -> None:
    configs = {
        path.name: load_nat_workflow_config(path)
        for path in sorted(NAT_CONFIG_DIR.glob("*.yaml"))
    }

    assert set(configs) == {
        "analyze.yaml",
        "base_models.yaml",
        "discovery_loop.yaml",
        "plan_candidates.yaml",
        "promote.yaml",
        "suggest.yaml",
    }
    base = configs["base_models.yaml"]
    assert base.llms["super"].model_name == "nvidia/nvidia/nemotron-3-super-v3"
    assert base.llms["nano"].model_name == "nvidia/nvidia/Nemotron-3-Nano-30B-A3B"
    assert base.llms["chatgpt"].model_name == "openai/openai/gpt-5.5"
    for config in configs.values():
        assert config.phase == 4
        assert config.fallback == "local"
        assert config.telemetry_mode == "metadata_only"
        for profile in config.llms.values():
            assert profile.credential_env in {None, "inf_key"}
            assert "secret" not in json.dumps(profile.model_dump(mode="json"), sort_keys=True)


def test_nat_permission_validation_fails_closed() -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")

    validate_nat_permissions(config, ["read_artifacts", "write_ideas"])
    with pytest.raises(ValueError, match="missing required permission"):
        validate_nat_permissions(config, ["write_task_packets"])


def test_nat_trace_record_round_trips_and_seed_scan_fails_closed(tmp_path: Path) -> None:
    config = load_nat_workflow_config(NAT_CONFIG_DIR / "suggest.yaml")
    store = DiscoveryArtifactStore(tmp_path)
    trace = create_nat_trace_record(
        config,
        workflow_config_path=NAT_CONFIG_DIR / "suggest.yaml",
        agent_role="hypothesis_agent",
        input_artifact_ids=["baseline/baseline_evidence_pack.json"],
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        proposed_command_or_task="discover-suggest",
        status="planned",
        timestamp="2026-05-06T00:00:00+00:00",
    )

    path = write_nat_trace_record(store, config, trace, hidden_seed_ids=[999_991])
    loaded = store.read_jsonl(nat_trace_log_path(config), NatTraceRecord)

    assert path == store.path_for(nat_trace_log_path(config))
    assert [item.model_dump(mode="json") for item in loaded] == [
        trace.model_dump(mode="json")
    ]

    leaked = trace.model_copy(
        update={"proposed_command_or_task": "do not expose hidden seed 999991"}
    )
    with pytest.raises(DiscoveryArtifactSeedLeakError):
        write_nat_trace_record(store, config, leaked, hidden_seed_ids=[999_991])


def test_prepare_optional_nat_workflow_auto_falls_back_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("inventory_lab.discovery.nat_runner.nat_package_available", lambda: False)

    result = prepare_optional_nat_workflow(
        NAT_CONFIG_DIR / "suggest.yaml",
        run_dir=tmp_path,
        input_artifact_ids=["baseline/baseline_evidence_pack.json"],
        proposed_command_or_task="discover-suggest",
        output_artifact_ids=["ideas/index.jsonl", "nat_trace"],
        hidden_seed_ids=[999_991],
        requested_mode="auto",
        timestamp="2026-05-06T00:00:00+00:00",
    )

    payload = result.trace_path.read_text(encoding="utf-8")
    assert result.status == "fallback"
    assert result.fallback_used is True
    assert result.live_execution_attempted is False
    assert result.trace.status == "fallback"
    assert "999991" not in payload


def test_prepare_enabled_nat_without_live_package_records_failed_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("inventory_lab.discovery.nat_runner.nat_package_available", lambda: False)

    result = prepare_optional_nat_workflow(
        NAT_CONFIG_DIR / "suggest.yaml",
        run_dir=tmp_path,
        input_artifact_ids=["baseline/baseline_evidence_pack.json"],
        proposed_command_or_task="discover-suggest",
        requested_mode="enabled",
        timestamp="2026-05-06T00:00:00+00:00",
    )

    assert result.status == "failed"
    assert result.fallback_used is False
    assert result.trace.telemetry["nat_package_visible"] is False


def test_discover_suggest_and_plan_candidates_nat_auto_write_fallback_traces(
    tmp_path: Path,
) -> None:
    suggest = run_discover_suggest(
        BASELINE_DISCOVERY_CONFIG,
        output=tmp_path / "run",
        idea_budget=2,
        nat_mode="auto",
    )
    plan = run_discover_plan_candidates(
        BASELINE_DISCOVERY_CONFIG,
        run_dir=suggest.run_dir,
        idea_budget=2,
        candidate_budget=1,
        nat_mode="auto",
    )

    assert suggest.nat_result is not None
    assert suggest.nat_result.status == "fallback"
    assert suggest.nat_result.trace_path.name == "discovery_nat_suggest.jsonl"
    assert plan.nat_result is not None
    assert plan.nat_result.status == "fallback"
    assert plan.nat_result.trace_path.name == "discovery_nat_plan_candidates.jsonl"


def test_discovery_config_accepts_disabled_nat_and_rejects_forbidden_permission() -> None:
    raw = yaml.safe_load(BASELINE_DISCOVERY_CONFIG.read_text(encoding="utf-8"))
    config = DiscoveryConfig.model_validate(raw)

    assert config.nat is not None
    assert config.nat.mode == "disabled"
    assert config.nat.workflow_config == Path("configs/discovery/nat/discovery_loop.yaml")

    raw["nat"]["permissions"].append("change_simulator")
    with pytest.raises(ValueError, match="forbidden NAT permission"):
        DiscoveryConfig.model_validate(raw)


def test_read_redacted_artifacts_hides_hidden_seed_and_paths(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    hidden_path = "summaries/hidden_promotion_999991/summary.json"
    store.write_json(
        hidden_path,
        {
            "seed": 999_991,
            "path": "artifacts/discovery/run/hidden_promotion/999991.pt",
            "stress": "hidden_stress/scenario.yaml",
        },
    )

    summaries = read_redacted_artifacts(
        store,
        [hidden_path],
        hidden_seed_ids=[999_991],
    )
    rendered = json.dumps(summaries, sort_keys=True)

    assert summaries[0]["redacted"] is True
    assert "999991" not in rendered
    assert "hidden_promotion" not in rendered
    assert "hidden_stress" not in rendered
