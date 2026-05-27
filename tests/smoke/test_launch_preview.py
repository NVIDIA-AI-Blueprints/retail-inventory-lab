"""Preview-only config composer and launch command tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from inventory_lab.researcher_ui.artifact_browser import load_discovery_run
from inventory_lab.researcher_ui.launch_preview import (
    LaunchPreview,
    build_dashboard_preview,
    build_discover_evaluate_preview,
    build_discover_plan_candidates_preview_from_selection,
    build_discover_promote_preview,
    build_discover_run_preview,
    build_idea_selection_event,
    build_launch_audit_record,
    validate_discovery_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DISCOVERY_CONFIG = REPO_ROOT / "configs" / "discovery" / "baseline.yaml"
BASELINE_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "baseline_experiment.yaml"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_seed_bundle(path: Path, *, split: str, visible: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "name": f"{split}_preview",
                "split": split,
                "candidate_visible": visible,
                "common_random_numbers": True,
                "deterministic_stream_replay": True,
                "seed_ids": [101, 102],
                "num_envs": 4,
                "episode_horizon": 5,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _write_discovery_config(tmp_path: Path) -> Path:
    seed_root = tmp_path / "seeds"
    search = seed_root / "search.yaml"
    validation = seed_root / "validation.yaml"
    promotion = seed_root / "promotion.yaml"
    _write_seed_bundle(search, split="search", visible=True)
    _write_seed_bundle(validation, split="validation", visible=True)
    _write_seed_bundle(promotion, split="promotion", visible=False)

    config = {
        "name": "console_preview",
        "schema_version": 1,
        "artifact_root": str(tmp_path / "discovery"),
        "trusted_external_artifact_store": True,
        "target": {
            "scenario": "baseline_structure",
            "experiment": str(BASELINE_EXPERIMENT),
            "primary_metric": "mean_total_cost",
        },
        "candidate": {
            "family": "direct_policy",
            "representations": ["direct_policy"],
            "action_shape": "(B, 37)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config"],
        },
        "seeds": {
            "search": str(search),
            "validation": str(validation),
            "promotion": str(promotion),
            "common_random_numbers": True,
        },
        "gates": [
            {
                "name": "static_scan",
                "kind": "static_scan",
                "seed_split": "search",
                "budget": {"timeout_sec": 30, "memory_bytes": -1, "device": "cpu"},
            }
        ],
    }
    path = tmp_path / "discovery.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_discovery_config_preview_redacts_hidden_promotion_seed_details() -> None:
    preview = validate_discovery_config(DISCOVERY_CONFIG)

    assert preview.dry_run_status == "passed"
    rendered = json.dumps(preview.summary, sort_keys=True)
    assert "hidden_promotion_v1" not in rendered
    assert "seed_ids" in rendered
    assert "configs/discovery/seeds/search_v1.yaml" in rendered
    assert preview.snapshot_sha256 is not None


def test_discovery_config_preview_reports_missing_file(tmp_path: Path) -> None:
    preview = validate_discovery_config(tmp_path / "missing.yaml")

    assert preview.dry_run_status == "failed"
    assert any("does not exist" in issue.message for issue in preview.issues)


def test_discovery_config_preview_reports_schema_errors(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload["candidate"]["allowed_imports"] = ["torch", "requests"]
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    preview = validate_discovery_config(config_path)

    assert preview.dry_run_status == "failed"
    assert any("forbidden candidate import" in issue.message for issue in preview.issues)


def test_denied_launch_audit_record_does_not_start_execution() -> None:
    preview = LaunchPreview(
        command_kind="discover-run",
        label="Denied Discovery Launch",
        command_preview=("uv", "run", "inventory-lab", "discover-run", "config.yaml"),
        permission_state="denied",
        dry_run_status="passed",
        execution_status="not_started",
    )

    audit = build_launch_audit_record(
        preview,
        audit_id="ui_launch_denied_test",
        requested_at="2026-05-06T00:00:00+00:00",
        code_revision="test-sha",
    )

    assert audit["permission_state"] == "denied"
    assert audit["execution_status"] == "not_started"
    assert audit["started_at"] is None


def test_discover_run_preview_builds_preview_only_audit_record() -> None:
    preview = build_discover_run_preview(
        DISCOVERY_CONFIG,
        output="artifacts/discovery/console-preview",
        max_candidates=8,
        max_workers=2,
        automation_level="adaptive",
        wall_clock_budget_sec=60.0,
        gpu_hour_budget=2.5,
        batch_size=4,
        planning_interval=2,
        max_failure_rate=0.5,
        max_repeated_failures=3,
        max_no_improvement_batches=5,
        gate="ts1_search_ranking",
    )

    assert preview.dry_run_status == "passed"
    assert preview.permission_state == "preview_only"
    assert preview.execution_status == "not_started"
    assert preview.command_preview == (
        "uv",
        "run",
        "inventory-lab",
        "discover-run",
        str(DISCOVERY_CONFIG),
        "--output",
        "artifacts/discovery/console-preview",
        "--max-candidates",
        "8",
        "--max-workers",
        "2",
        "--automation-level",
        "adaptive",
        "--wall-clock-budget-sec",
        "60.0",
        "--gpu-hour-budget",
        "2.5",
        "--batch-size",
        "4",
        "--planning-interval",
        "2",
        "--max-failure-rate",
        "0.5",
        "--max-repeated-failures",
        "3",
        "--max-no-improvement-batches",
        "5",
        "--gate",
        "ts1_search_ranking",
    )

    audit = build_launch_audit_record(
        preview,
        audit_id="ui_launch_preview_test",
        requested_at="2026-05-06T00:00:00+00:00",
        code_revision="test-sha",
    )
    assert audit["permission_state"] == "preview_only"
    assert audit["dry_run_status"] == "passed"
    assert audit["execution_status"] == "not_started"
    assert audit["command_kind"] == "discover-run"
    assert audit["launch_kind"] == "batch"
    assert audit["interactive_allowed"] is False
    assert audit["persistent_output_required"] is True
    assert audit["replay_command"] == list(preview.replay_command)
    assert audit["redaction_applied"] is False
    assert audit["leak_scan_status"] == "not_required"
    assert audit["config_snapshot_sha256"] == preview.config_snapshot_sha256


def test_discover_run_preview_rejects_output_outside_artifact_root(tmp_path: Path) -> None:
    preview = build_discover_run_preview(
        DISCOVERY_CONFIG,
        output=tmp_path / "outside",
    )

    assert preview.dry_run_status == "failed"
    assert any("artifact_root" in issue.message for issue in preview.issues)


def test_discover_evaluate_preview_validates_candidate_reference() -> None:
    builtin_preview = build_discover_evaluate_preview(
        DISCOVERY_CONFIG,
        candidate="builtin:no_order",
        output="artifacts/discovery/console-preview/node_001",
    )
    missing_preview = build_discover_evaluate_preview(
        DISCOVERY_CONFIG,
        candidate="missing_candidate.py",
        output="artifacts/discovery/console-preview/node_002",
    )

    assert builtin_preview.dry_run_status == "passed"
    assert missing_preview.dry_run_status == "failed"
    assert any("Candidate path" in issue.message for issue in missing_preview.issues)


def test_plan_candidates_preview_uses_explicit_non_interactive_idea_selection(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "run-001"
    run_dir.mkdir(parents=True)
    selection = build_idea_selection_event(
        run_dir=run_dir,
        selected_idea_ids=["idea_a", "idea_b"],
        created_at="2026-05-23T00:00:00+00:00",
        selection_event_id="ui_idea_selection_smoke",
    )

    preview = build_discover_plan_candidates_preview_from_selection(
        config_path,
        selection_event=selection,
        candidate_budget=2,
    )

    assert selection.audit_payload()["selection_source"] == "explicit_ui"
    assert selection.audit_payload()["interactive"] is False
    assert "--interactive" not in preview.command_preview
    assert preview.command_preview.count("--idea-id") == 2
    assert preview.dry_run_status == "passed"


def test_dashboard_preview_validates_dashboard_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "eval_runs" / "experiment" / "20260506_120000"
    _write_json(run_dir / "summary.json", {"experiment_name": "experiment"})
    incomplete = build_dashboard_preview(run_dir)

    pd.DataFrame({"episode_id": [0], "total_cost": [1.0]}).to_parquet(
        run_dir / "episodes.parquet",
        index=False,
    )
    pd.DataFrame({"episode_id": [0], "node_idx": [0], "sku_idx": [0]}).to_parquet(
        run_dir / "node_sku_kpis.parquet",
        index=False,
    )
    complete = build_dashboard_preview(run_dir, port=8052)

    assert incomplete.dry_run_status == "failed"
    assert complete.dry_run_status == "passed"
    assert complete.command_preview[-2:] == ("--port", "8052")
    assert complete.launch_kind == "service"
    assert complete.output_root is None
    assert complete.expected_outputs == ()
    assert complete.service_endpoint == {
        "host": "127.0.0.1",
        "port": 8052,
        "url": "http://127.0.0.1:8052",
    }


def test_held_out_discover_run_preview_uses_promotion_redaction(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    output = tmp_path / "discovery" / "held-out"

    preview = build_discover_run_preview(
        config_path,
        output=output,
        gate="held_out_promotion",
        single_gate=True,
        promotion_redaction=True,
    )

    assert preview.dry_run_status == "passed"
    assert "held_out_promotion" in preview.command_preview
    assert "--single-gate" in preview.command_preview
    assert preview.redaction_summary["promotion_context"] is True
    assert preview.leak_scan_status == "passed"


def test_discover_promote_preview_checks_candidate_store(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "run-001"
    _write_json(
        run_dir / "candidate_store.json",
        [{"node_id": "node_repair", "status": "passed"}],
    )
    _write_json(
        run_dir / "run_summary.json",
        {"schema_version": 1, "discovery_config": str(config_path)},
    )

    preview = build_discover_promote_preview(run_dir, candidate_node_id="node_repair")
    missing = build_discover_promote_preview(run_dir, candidate_node_id="node_missing")

    assert preview.dry_run_status == "passed"
    assert preview.expected_outputs == ("champion_review.json", "champion_pr.md")
    assert missing.dry_run_status == "failed"
    assert any("candidate_store" in (issue.path or "") for issue in missing.issues)


def test_artifact_browser_attaches_discovery_launch_preview(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "run-001"
    _write_json(run_dir / "candidate_store.json", [])
    (run_dir / "journal.jsonl").write_text(
        json.dumps(
            {
                "event_type": "runner_started",
                "payload": {"discovery_config": str(config_path)},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    run = load_discovery_run(run_dir)

    previews_by_kind = {preview.command_kind: preview for preview in run.launch_previews}

    assert set(previews_by_kind) == {"discover-run", "discover-trainable-checkpoint"}
    assert previews_by_kind["discover-run"].dry_run_status == "passed"
    assert previews_by_kind["discover-trainable-checkpoint"].dry_run_status == "passed"
