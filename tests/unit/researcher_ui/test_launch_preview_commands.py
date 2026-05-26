"""Focused command-preview contract tests for the researcher UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest
import yaml

from inventory_lab.researcher_ui.launch_preview import (
    COMMAND_META,
    CommandKind,
    _launch_preview,
    build_dashboard_preview,
    build_discover_analyze_preview,
    build_discover_baseline_preview,
    build_discover_evaluate_preview,
    build_discover_human_decision_preview,
    build_discover_implement_candidate_preview,
    build_discover_plan_candidates_preview,
    build_discover_promote_preview,
    build_discover_review_preview,
    build_discover_run_preview,
    build_discover_select_candidate_preview,
    build_discover_suggest_preview,
    build_discover_trainable_checkpoint_preview,
    build_evaluate_preview,
    build_launch_audit_record,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "baseline_experiment.yaml"
DISCOVERY_CONFIG = REPO_ROOT / "configs" / "discovery" / "baseline.yaml"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_seed_bundle(path: Path, *, split: str, visible: bool, seed_ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "name": f"{split}_preview",
                "split": split,
                "candidate_visible": visible,
                "common_random_numbers": True,
                "deterministic_stream_replay": True,
                "seed_ids": seed_ids,
                "num_envs": 4,
                "episode_horizon": 5,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _write_discovery_config(tmp_path: Path) -> tuple[Path, Path]:
    artifact_root = tmp_path / "discovery"
    seed_root = tmp_path / "seeds"
    search = seed_root / "search.yaml"
    validation = seed_root / "validation.yaml"
    promotion = seed_root / "promotion.yaml"
    _write_seed_bundle(search, split="search", visible=True, seed_ids=[101, 102])
    _write_seed_bundle(validation, split="validation", visible=True, seed_ids=[201, 202])
    _write_seed_bundle(promotion, split="promotion", visible=False, seed_ids=[2101, 2202])

    config = {
        "name": "phase0_preview",
        "schema_version": 1,
        "artifact_root": str(artifact_root),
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
    return path, artifact_root


def _write_run_dir(root: Path, config_path: Path) -> Path:
    run_dir = root / "run-001"
    _write_json(
        run_dir / "candidate_store.json",
        [{"node_id": "node_repair", "status": "passed"}],
    )
    _write_json(
        run_dir / "run_summary.json",
        {"schema_version": 1, "discovery_config": str(config_path)},
    )
    _write_json(run_dir / "solution_database_index.json", {"schema_version": 1})
    (run_dir / "solution_database.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "solution_database.jsonl").write_text("", encoding="utf-8")
    _write_json(run_dir / "task_packets" / "task_001.json", {"schema_version": 1})
    return run_dir


def test_command_meta_covers_every_command_kind() -> None:
    assert set(COMMAND_META) == set(get_args(CommandKind))
    for kind, meta in COMMAND_META.items():
        assert meta.command_kind == kind
        assert meta.launch_kind in {"batch", "service", "resolver_only"}
        assert isinstance(meta.interactive_allowed, bool)
        assert isinstance(meta.persistent_output_required, bool)
        assert isinstance(meta.allow_blocked_supported, bool)
        assert meta.output_checks


def test_non_interactive_command_meta_rejects_rendered_interactive_flag() -> None:
    for kind, meta in COMMAND_META.items():
        if meta.interactive_allowed:
            continue
        output_root = (
            "artifacts/discovery/interactive-test" if meta.launch_kind == "batch" else None
        )
        service_endpoint = (
            {"host": "127.0.0.1", "port": 8050, "url": "http://127.0.0.1:8050"}
            if meta.launch_kind == "service"
            else None
        )
        preview = _launch_preview(
            command_kind=kind,
            label="Interactive Guard",
            command=["uv", "run", "inventory-lab", kind, "--interactive"],
            validation=None,
            issues=[],
            input_artifact_ids=[],
            output_root=output_root,
            expected_outputs=[],
            service_endpoint=service_endpoint,
        )
        assert preview.dry_run_status == "failed", kind
        assert any(issue.field == "interactive_allowed" for issue in preview.issues)


def test_all_command_builders_return_metadata_backed_previews(tmp_path: Path) -> None:
    config_path, artifact_root = _write_discovery_config(tmp_path)
    run_dir = _write_run_dir(artifact_root, config_path)
    eval_dir = tmp_path / "eval"
    _write_json(eval_dir / "summary.json", {"experiment_name": "eval"})
    (eval_dir / "episodes.parquet").touch()
    (eval_dir / "node_sku_kpis.parquet").touch()

    previews = [
        build_evaluate_preview(BASELINE_EXPERIMENT, output_dir=tmp_path / "eval_out"),
        build_dashboard_preview(eval_dir),
        build_discover_baseline_preview(config_path, output=artifact_root / "baseline_run"),
        build_discover_evaluate_preview(
            config_path,
            candidate="builtin:no_order",
            output=artifact_root / "eval_run",
        ),
        build_discover_review_preview(
            config_path,
            candidate="builtin:no_order",
            output=artifact_root / "reviews" / "review.json",
        ),
        build_discover_suggest_preview(config_path, output=artifact_root / "suggest_run"),
        build_discover_plan_candidates_preview(config_path, run_dir=run_dir, idea_ids=["idea_1"]),
        build_discover_implement_candidate_preview(
            config_path,
            run_dir=run_dir,
            task_packet="task_001",
        ),
        build_discover_trainable_checkpoint_preview(
            config_path,
            run_dir=artifact_root / "trainable_run",
            training_experiment=BASELINE_EXPERIMENT,
            stage="ts1_ranking_training",
        ),
        build_discover_run_preview(config_path, output=artifact_root / "runner_run"),
        build_discover_analyze_preview(run_dir, all_evaluated=True),
        build_discover_human_decision_preview(
            run_dir,
            candidate_node_id="node_repair",
            decision="rejected",
            reviewer="reviewer",
            rationale="Needs more promotion evidence.",
        ),
        build_discover_select_candidate_preview(run_dir),
        build_discover_promote_preview(run_dir, candidate_node_id="node_repair"),
    ]

    assert {preview.command_kind for preview in previews} == set(COMMAND_META)
    for preview in previews:
        assert preview.command_meta == COMMAND_META[preview.command_kind]
        if preview.launch_kind == "batch":
            assert preview.output_root
        if preview.launch_kind == "service":
            assert preview.service_endpoint is not None
        if preview.launch_kind == "resolver_only":
            assert preview.output_root is None
            assert preview.expected_outputs == ()


def test_discover_run_omits_optional_defaults() -> None:
    preview = build_discover_run_preview(
        DISCOVERY_CONFIG,
        output="artifacts/discovery/phase0-preview",
    )

    assert preview.dry_run_status == "passed"
    assert "--max-candidates" not in preview.command_preview
    assert "--max-workers" not in preview.command_preview
    assert "--resume" not in preview.command_preview


def test_evaluate_requires_explicit_output_dir() -> None:
    preview = build_evaluate_preview(BASELINE_EXPERIMENT)

    assert preview.dry_run_status == "failed"
    assert any(issue.field == "output_dir" for issue in preview.issues)


def test_discover_trainable_checkpoint_rejects_missing_training_experiment(
    tmp_path: Path,
) -> None:
    config_path, artifact_root = _write_discovery_config(tmp_path)

    preview = build_discover_trainable_checkpoint_preview(
        config_path,
        run_dir=artifact_root / "trainable_run",
        training_experiment=tmp_path / "missing_experiment.yaml",
        stage="ts1_ranking_training",
    )

    assert preview.dry_run_status == "failed"
    assert any(issue.field == "training_experiment" for issue in preview.issues)


def test_discover_promote_allow_blocked_and_auto_rejection(tmp_path: Path) -> None:
    config_path, artifact_root = _write_discovery_config(tmp_path)
    run_dir = _write_run_dir(artifact_root, config_path)

    preview = build_discover_promote_preview(
        run_dir,
        candidate_node_id="node_repair",
        allow_blocked=True,
    )
    audit = build_launch_audit_record(preview, code_revision="test-sha")
    auto = build_discover_promote_preview(run_dir, candidate_node_id="auto")

    assert preview.dry_run_status == "passed"
    assert "--allow-blocked" in preview.command_preview
    assert preview.allow_blocked is True
    assert audit["allow_blocked"] is True
    assert auto.dry_run_status == "failed"
    assert "auto" not in auto.command_preview
    assert "auto" not in auto.replay_command
    assert any("forbidden" in issue.message for issue in auto.issues)


def test_promotion_preview_uses_redacted_display_and_sealed_replay(tmp_path: Path) -> None:
    config_path, artifact_root = _write_discovery_config(tmp_path)
    run_dir = _write_run_dir(artifact_root, config_path)

    preview = build_discover_promote_preview(
        run_dir,
        candidate_node_id="node_repair",
        risks=["Inspect promotion seed 2101 only in sealed replay."],
    )
    audit = build_launch_audit_record(preview, code_revision="test-sha")

    assert preview.dry_run_status == "passed"
    assert preview.redaction_applied is True
    assert preview.leak_scan_status == "passed"
    assert "2101" not in " ".join(preview.command_preview)
    assert "2101" in " ".join(preview.replay_command)
    assert "2101" in " ".join(audit["replay_command"])
    assert "2101" not in " ".join(audit["command_preview"])


def test_promotion_preview_fails_closed_when_post_redaction_scan_finds_seed(
    tmp_path: Path,
) -> None:
    config_path, artifact_root = _write_discovery_config(tmp_path)
    run_dir = _write_run_dir(artifact_root, config_path)

    preview = build_discover_promote_preview(
        run_dir,
        candidate_node_id="node_repair",
        risks=["seed2101 bypasses the display redactor token pattern"],
    )

    assert preview.dry_run_status == "failed"
    assert preview.leak_scan_status == "failed"
    assert any(issue.field == "command_preview" for issue in preview.issues)


def test_promotion_preview_fails_closed_when_hidden_seed_lookup_unavailable(
    tmp_path: Path,
) -> None:
    config_path, artifact_root = _write_discovery_config(tmp_path)
    run_dir = _write_run_dir(artifact_root, config_path)
    (run_dir / "run_summary.json").unlink()

    preview = build_discover_promote_preview(
        run_dir,
        candidate_node_id="node_repair",
    )

    assert preview.dry_run_status == "failed"
    assert preview.leak_scan_status == "not_available"
    assert preview.redaction_summary["hidden_seed_lookup_available"] is False
    assert any(issue.field == "leak_scan_status" for issue in preview.issues)


@pytest.mark.parametrize(
    "builder_name",
    [
        "discover-baseline",
        "discover-review",
        "discover-suggest",
        "discover-plan-candidates",
        "discover-implement-candidate",
    ],
)
def test_new_discovery_builders_enforce_artifact_root(
    tmp_path: Path,
    builder_name: str,
) -> None:
    config_path, artifact_root = _write_discovery_config(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    run_dir = _write_run_dir(outside, config_path)

    if builder_name == "discover-baseline":
        preview = build_discover_baseline_preview(config_path, output=outside)
    elif builder_name == "discover-review":
        preview = build_discover_review_preview(
            config_path,
            candidate="builtin:no_order",
            output=outside / "review.json",
        )
    elif builder_name == "discover-suggest":
        preview = build_discover_suggest_preview(config_path, output=outside)
    elif builder_name == "discover-plan-candidates":
        preview = build_discover_plan_candidates_preview(config_path, run_dir=run_dir)
    else:
        preview = build_discover_implement_candidate_preview(
            config_path,
            run_dir=run_dir,
            task_packet="task_001",
        )

    assert artifact_root not in outside.parents
    assert preview.dry_run_status == "failed"
    assert any("artifact_root" in issue.message for issue in preview.issues)
