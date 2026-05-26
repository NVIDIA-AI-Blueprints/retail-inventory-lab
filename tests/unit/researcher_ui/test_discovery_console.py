"""Artifact-grounded Discovery Loop Console resolver tests."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import yaml

from inventory_lab.discovery.artifacts import DiscoveryArtifactStore
from inventory_lab.discovery.ideas import create_idea_record, write_idea_records
from inventory_lab.researcher_ui.discovery_console import (
    StepContext,
    build_discovery_console_step_launch_spec,
    build_smoke_and_ts1_step_launch_spec,
    full_console_blueprints,
    promotion_candidate_node_id_for_preview,
    resolve_step_readiness,
    smoke_and_ts1_console_blueprints,
    validate_command_outputs,
    validate_idea_selection_event,
    validate_output_check,
)
from inventory_lab.researcher_ui.launch_preview import (
    build_discover_plan_candidates_preview_from_selection,
    build_discover_promote_preview,
    build_idea_selection_event,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
TS1_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "ts1_experiment.yaml"
NOW = "2026-05-23T00:00:00+00:00"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_seed_bundle(path: Path, *, split: str, visible: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "name": f"{split}_unit",
                "split": split,
                "candidate_visible": visible,
                "common_random_numbers": True,
                "deterministic_stream_replay": True,
                "seed_ids": [101, 102] if visible else [999991, 999992],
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
        "name": "console_unit",
        "schema_version": 1,
        "artifact_root": str(tmp_path / "discovery"),
        "trusted_external_artifact_store": True,
        "target": {
            "scenario": "test_structure_1",
            "experiment": str(TS1_EXPERIMENT),
            "primary_metric": "mean_total_cost",
        },
        "candidate": {
            "family": "direct_policy",
            "representations": ["direct_policy"],
            "action_shape": "(B, 375)",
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
                "name": "ts1_search_ranking",
                "kind": "ts1_search_ranking",
                "seed_split": "search",
                "budget": {"timeout_sec": 30, "memory_bytes": -1, "device": "cpu"},
            }
        ],
    }
    path = tmp_path / "discovery.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _score_payload(
    *,
    candidate_id: str,
    gate_name: str,
    seed_split: str = "search",
    status: str = "passed",
    mean_total_cost: float = 8.0,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "candidate_id": candidate_id,
        "status": status,
        "primary_metric": "mean_total_cost",
        "metrics": {"mean_total_cost": mean_total_cost, "fill_rate": 0.94},
        "baseline_comparisons": [
            {
                "baseline_id": "ss_policy_ts1",
                "delta_mean_total_cost": -2.0,
                "percent_delta_mean_total_cost": -20.0,
                "common_random_numbers": True,
            },
            {
                "baseline_id": "trivial_no_order",
                "delta_mean_total_cost": -6.0,
                "percent_delta_mean_total_cost": -40.0,
                "common_random_numbers": True,
            },
        ],
        "seed_split": seed_split,
        "scenario": "test_structure_1",
        "failure_category": None,
        "failure_reason": None,
        "runtime_sec": 1.0,
        "peak_memory_bytes": 1024,
        "gates": [
            {
                "name": gate_name,
                "runtime_sec": 1.0,
                "peak_memory_bytes": 1024,
                "status": status,
                "details": {},
            }
        ],
        "hardware": {"device": "cpu"},
        "artifacts": {},
    }


def _baseline_pack_payload(*, gate_name: str = "ts1_search_ranking") -> dict[str, object]:
    return {
        "schema_version": 1,
        "baseline_pack_id": f"baseline_{gate_name}",
        "created_at": NOW,
        "objective": {"primary_metric": "mean_total_cost"},
        "constraints": {"source": "unit"},
        "purpose": "Seed-redacted test_structure_1 baseline evidence.",
        "gate_name": gate_name,
        "ranking_eligible": True,
        "candidate_context_role": "ts1_search_ranking_baseline_context",
        "scenario": "test_structure_1",
        "scenario_config_snapshot_path": "baseline/resolved_experiment_config.json",
        "baseline_policy_ref": "configs/policies/ss_policy_ts1.yaml",
        "baseline_policy_kind": "ss_policy",
        "allowed_mutation_surface": ["candidate_policy"],
        "evaluation_budget": {"gate_name": gate_name, "gate_kind": gate_name},
        "seed_split_summaries": {"search": {"candidate_visible": True}},
        "metrics": {"mean_total_cost": 10.0},
        "component_kpis": {"fill_rate": 0.9},
        "baseline_comparisons": [],
        "gate_results": [
            {
                "name": gate_name,
                "runtime_sec": 1.0,
                "peak_memory_bytes": 1024,
                "status": "passed",
                "details": {},
            }
        ],
        "hardware": {"device": "cpu"},
        "commands": [{"argv": ["inventory-lab", "discover-baseline"]}],
        "artifact_paths": {"score": "baseline/score.json"},
        "baseline_policy_hash": "baseline-hash",
        "resolved_config_hash": "resolved-hash",
        "score_hash": "score-hash",
        "pack_hash": "pack-hash",
        "trivial_baseline_comparisons": [],
        "known_limitations": [],
        "dashboard_links": [],
    }


def _write_ts1_baseline(run_dir: Path, *, gate_name: str = "ts1_search_ranking") -> None:
    _write_json(
        run_dir / "baseline" / "baseline_evidence_pack.json",
        _baseline_pack_payload(gate_name=gate_name),
    )
    _write_json(
        run_dir / "baseline" / "score.json",
        _score_payload(candidate_id="baseline", gate_name=gate_name),
    )
    _write_json(run_dir / "baseline" / "resolved_discovery_config.json", {"schema_version": 1})
    _write_json(run_dir / "baseline" / "resolved_experiment_config.json", {"schema_version": 1})


def _context(
    run_dir: Path,
    config_path: Path,
    *,
    env: dict[str, str] | None = None,
    candidate_node_id: str | None = None,
    expected_gate: str | None = None,
) -> StepContext:
    return StepContext(
        run_dir=run_dir,
        artifact_root=run_dir.parent,
        discovery_config_path=config_path,
        candidate_node_id=candidate_node_id,
        expected_gate=expected_gate,
        env=env if env is not None else {"inf_key": "unit-test"},
        executable_resolver=lambda executable: f"/usr/bin/{executable}",
    )


def _finding_codes(check: object) -> set[str]:
    return {finding.code for finding in check.findings}


def test_cli_created_ts1_baseline_unlocks_suggest_without_ui_audit(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "run-cli"
    _write_ts1_baseline(run_dir)

    readiness = resolve_step_readiness("ts1-suggest-ideas", _context(run_dir, config_path))
    baseline_check = next(
        check for check in readiness.input_checks if check.check_id == "ts1_baseline_pack"
    )

    assert baseline_check.status == "passed"
    assert readiness.launch_ready is True


def test_ui_audit_cannot_unlock_missing_artifacts(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "audit-only"
    _write_json(
        run_dir / "launch_audits" / "ui_launch_passed.json",
        {
            "command_kind": "discover-baseline",
            "dry_run_status": "passed",
            "execution_status": "passed",
            "permission_state": "approved",
        },
    )

    readiness = resolve_step_readiness("ts1-suggest-ideas", _context(run_dir, config_path))
    baseline_check = next(
        check for check in readiness.input_checks if check.check_id == "ts1_baseline_pack"
    )

    assert baseline_check.status == "failed"
    assert "artifact_missing" in _finding_codes(baseline_check)
    assert readiness.launch_ready is False


def test_wrong_gate_baseline_pack_blocks_downstream_readiness(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "wrong-gate"
    _write_ts1_baseline(run_dir, gate_name="ts1_validation_ranking")

    readiness = resolve_step_readiness("ts1-suggest-ideas", _context(run_dir, config_path))
    baseline_check = next(
        check for check in readiness.input_checks if check.check_id == "ts1_baseline_pack"
    )

    assert baseline_check.status == "failed"
    assert "baseline_pack_wrong_gate" in _finding_codes(baseline_check)
    assert readiness.launch_ready is False


def test_wrong_candidate_score_fails_typed_output_validator(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "wrong-candidate"
    _write_json(
        run_dir / "candidate_store.json",
        [
            {
                "node_id": "node_1",
                "status": "passed",
                "evaluator_candidate_id": "candidate_expected",
                "score_path": "evaluations/node_1/score.json",
            }
        ],
    )
    _write_json(
        run_dir / "evaluations" / "node_1" / "score.json",
        _score_payload(candidate_id="candidate_other", gate_name="ts1_search_ranking"),
    )

    check = validate_output_check(
        "discovery_score",
        _context(run_dir, config_path, candidate_node_id="node_1"),
        command_kind="discover-evaluate",
    )

    assert check.status == "failed"
    assert "score_wrong_candidate" in _finding_codes(check)


def test_stale_idea_index_fails_hash_validated_catalog_check(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "stale-ideas"
    _write_valid_ideas(run_dir, ["idea_a"])
    index_path = run_dir / "ideas" / "index.jsonl"
    entry = json.loads(index_path.read_text(encoding="utf-8").splitlines()[0])
    entry["full_record_hash"] = "0" * 64
    index_path.write_text(json.dumps(entry, sort_keys=True) + "\n", encoding="utf-8")

    check = validate_output_check(
        "idea_index",
        _context(run_dir, config_path),
        command_kind="discover-suggest",
    )

    assert check.status == "failed"
    assert "idea_catalog_invalid" in _finding_codes(check)


def test_explicit_idea_selection_preview_is_non_interactive(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "idea-selection"
    _write_valid_ideas(run_dir, ["idea_alpha", "idea_beta"])
    event = build_idea_selection_event(
        run_dir=run_dir,
        selected_idea_ids=["idea_alpha", "idea_beta"],
        created_at=NOW,
        selection_event_id="ui_idea_selection_unit",
    )

    check = validate_idea_selection_event(event, _context(run_dir, config_path))
    preview = build_discover_plan_candidates_preview_from_selection(
        config_path,
        selection_event=event,
        candidate_budget=2,
    )

    assert check.status == "passed"
    assert "--interactive" not in preview.command_preview
    assert preview.command_preview.count("--idea-id") == 2
    assert preview.dry_run_status == "passed"


def test_smoke_ts1_blueprints_are_limited_to_smoke_and_ts1_step_through() -> None:
    blueprints = smoke_and_ts1_console_blueprints()

    assert {blueprint.workflow for blueprint in blueprints} == {"smoke", "ts1_step_through"}
    assert "ts1-one-click-runner" not in {blueprint.step_id for blueprint in blueprints}
    assert "promotion-build-package" not in {blueprint.step_id for blueprint in blueprints}


def test_full_console_blueprints_include_runner_ts2_and_promotion_cards() -> None:
    blueprints = full_console_blueprints()
    step_ids = {blueprint.step_id for blueprint in blueprints}

    assert {
        "smoke",
        "ts1_step_through",
        "ts1_trainable_checkpoint",
        "one_click_runner",
        "ts2_stress",
        "promotion_review",
    } == {blueprint.workflow for blueprint in blueprints}
    assert "ts1-trainable-checkpoint" in step_ids
    assert "ts1-one-click-runner" in step_ids
    assert "ts2-stress-evaluate" in step_ids
    assert "promotion-build-package" in step_ids


def test_full_console_trainable_checkpoint_preview_is_stage_pinned(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "console-trainable"

    spec = build_discovery_console_step_launch_spec(
        "ts1-trainable-checkpoint",
        _context(run_dir, config_path),
        training_experiment=TS1_EXPERIMENT,
    )

    assert spec.preview.command_kind == "discover-trainable-checkpoint"
    assert spec.preview.command_preview[spec.preview.command_preview.index("--stage") + 1] == (
        "ts1_ranking_training"
    )
    assert spec.readiness.launch_ready is True


def test_trainable_checkpoint_command_outputs_validate_typed_artifacts(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "trainable-outputs"
    _write_trainable_checkpoint_outputs(run_dir)

    checks = validate_command_outputs(
        "discover-trainable-checkpoint",
        _context(
            run_dir,
            config_path,
            candidate_node_id="node_trainable",
            expected_gate="ts1_search_ranking",
        ),
    )

    assert {check.check_id for check in checks} == {
        "trainable_checkpoint_workflow",
        "checkpoint_candidate",
        "discovery_score",
        "candidate_record",
        "candidate_store",
        "candidate_evidence_pack",
        "experiment_tree",
    }
    assert all(check.status == "passed" for check in checks)


def test_discover_run_omits_config_defaults_until_overridden(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "console-runner"
    run_dir.mkdir(parents=True)

    default_spec = build_discovery_console_step_launch_spec(
        "ts1-one-click-runner",
        _context(run_dir, config_path),
    )
    override_spec = build_discovery_console_step_launch_spec(
        "ts1-one-click-runner",
        _context(run_dir, config_path),
        runner_gate="ts1_search_ranking",
        runner_single_gate=True,
        runner_resume=True,
        runner_max_workers=2,
        runner_max_candidates=3,
    )

    assert "--max-workers" not in default_spec.preview.command_preview
    assert "--max-candidates" not in default_spec.preview.command_preview
    assert "--resume" not in default_spec.preview.command_preview
    assert "--gate" not in default_spec.preview.command_preview
    assert "--max-workers" in override_spec.preview.command_preview
    assert "--max-candidates" in override_spec.preview.command_preview
    assert "--resume" in override_spec.preview.command_preview
    assert "--single-gate" in override_spec.preview.command_preview
    assert override_spec.preview.command_preview[-3:-1] == ("--gate", "ts1_search_ranking")


def test_ts2_stress_preview_is_pinned_to_single_gate(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "console-ts2"
    _write_json(
        run_dir / "candidate_store.json",
        [{"node_id": "node_ts2", "status": "passed", "candidate_ref": "builtin:no_order"}],
    )

    spec = build_discovery_console_step_launch_spec(
        "ts2-stress-evaluate",
        _context(run_dir, config_path, candidate_node_id="node_ts2"),
        candidate_node_id="node_ts2",
    )

    assert spec.preview.command_kind == "discover-evaluate"
    gate_index = spec.preview.command_preview.index("--gate")
    assert spec.preview.command_preview[gate_index + 1] == "ts2_scaled_stress"
    assert "--single-gate" in spec.preview.command_preview
    assert "builtin:no_order" in spec.preview.command_preview


def test_held_out_promotion_run_is_pinned_and_redacted(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "console-held-out"
    run_dir.mkdir(parents=True)

    spec = build_discovery_console_step_launch_spec(
        "promotion-held-out-run",
        _context(run_dir, config_path, candidate_node_id="node_promote"),
        candidate_node_id="node_promote",
    )

    assert spec.preview.command_kind == "discover-run"
    assert "--gate" in spec.preview.command_preview
    assert "held_out_promotion" in spec.preview.command_preview
    assert "--single-gate" in spec.preview.command_preview
    assert spec.preview.redaction_summary["promotion_context"] is True
    assert spec.preview.leak_scan_status == "passed"


def test_smoke_ts1_plan_candidates_spec_uses_explicit_noninteractive_selection(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "smoke-ts1-plan"
    _write_ts1_baseline(run_dir)
    _write_valid_ideas(run_dir, ["idea_alpha", "idea_beta"])

    spec = build_smoke_and_ts1_step_launch_spec(
        "ts1-plan-candidates",
        _context(run_dir, config_path),
        selected_idea_ids=("idea_alpha", "idea_beta"),
    )
    explicit_selection = next(
        check
        for check in spec.readiness.input_checks
        if check.check_id == "explicit_idea_selection"
    )

    assert spec.preview.dry_run_status == "passed"
    assert "--interactive" not in spec.preview.command_preview
    assert spec.preview.command_preview.count("--idea-id") == 2
    assert explicit_selection.status == "passed"
    assert spec.readiness.launch_ready is True
    assert spec.selection_events


def test_smoke_ts1_implement_candidate_requires_explicit_task_packet_selection(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "smoke-ts1-implement"
    run_dir.mkdir(parents=True)

    spec = build_smoke_and_ts1_step_launch_spec(
        "ts1-implement-candidate",
        _context(run_dir, config_path),
    )

    assert spec.preview.dry_run_status == "failed"
    assert any("task_packet" in issue.message for issue in spec.preview.issues)


def test_nat_opencode_preflight_blocks_missing_local_prerequisites(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "preflight"
    run_dir.mkdir(parents=True)

    readiness = resolve_step_readiness(
        "ts1-implement-candidate",
        StepContext(
            run_dir=run_dir,
            artifact_root=run_dir.parent,
            discovery_config_path=config_path,
            env={},
            executable_resolver=lambda _executable: None,
        ),
    )
    failed_preflights = {
        check.check_id: _finding_codes(check)
        for check in readiness.preflight_checks
        if check.status == "failed"
    }

    assert readiness.launch_ready is False
    assert "required_credentials_missing" in failed_preflights["required_credentials"]
    assert "inf_key_missing" in failed_preflights["required_inf_key"]
    assert "nat_runtime_missing" in failed_preflights["nat_runtime_available"]
    assert "opencode_binary_missing" in failed_preflights["opencode_binary_available"]


def test_promotion_selection_is_resolver_backed_and_never_auto(tmp_path: Path) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = _write_promotion_ready_run(tmp_path, config_path)

    selected = promotion_candidate_node_id_for_preview(_context(run_dir, config_path))
    assert selected == "node_promote"

    preview = build_discover_promote_preview(run_dir, candidate_node_id=selected)

    assert "auto" not in preview.command_preview
    assert preview.command_preview[4:6] == (str(run_dir), "node_promote")
    assert preview.dry_run_status == "passed"


def test_blocked_champion_review_surfaces_package_status_and_blockers(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "blocked-package"
    _write_json(
        run_dir / "node_blocked" / "champion_review.json",
        _blocked_champion_review_payload(run_dir),
    )

    check = validate_output_check(
        "champion_review",
        _context(run_dir, config_path, candidate_node_id="node_blocked"),
        command_kind="discover-promote",
    )

    assert check.status == "failed"
    assert check.metadata["package_status"] == "blocked"
    assert check.metadata["blocker_findings"] == [
        {
            "category": "missing_held_out_evidence",
            "message": "held-out promotion evidence is incomplete",
            "severity": "error",
        }
    ]
    assert "champion_review_blocked" in _finding_codes(check)
    assert "hidden_seed_leak" not in _finding_codes(check)


def test_champion_review_fails_when_hidden_seed_scan_is_unavailable(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "missing-hidden-seed-context"
    _write_json(
        run_dir / "node_blocked" / "champion_review.json",
        _blocked_champion_review_payload(run_dir),
    )

    check = validate_output_check(
        "champion_review",
        _context(
            run_dir,
            config_path.with_name("missing_discovery.yaml"),
            candidate_node_id="node_blocked",
        ),
        command_kind="discover-promote",
    )

    assert check.status == "failed"
    assert "hidden_seed_scan_unavailable" in _finding_codes(check)


def test_promotion_package_uses_resolver_candidate_and_allow_blocked(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = _write_promotion_ready_run(tmp_path, config_path)

    spec = build_discovery_console_step_launch_spec(
        "promotion-build-package",
        _context(run_dir, config_path),
    )

    assert spec.context.candidate_node_id == "node_promote"
    assert spec.preview.command_kind == "discover-promote"
    assert "auto" not in spec.preview.command_preview
    assert spec.preview.command_preview[4:6] == (str(run_dir), "node_promote")
    assert "--allow-blocked" in spec.preview.command_preview
    assert any(
        event.get("event_kind") == "ui_promotion_candidate_selection"
        and event.get("selected_ids") == ["node_promote"]
        for event in spec.selection_events
    )


def test_human_acceptance_requires_confirmation_and_audit_fields(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = _write_promotion_ready_run(tmp_path, config_path)

    blocked = build_discovery_console_step_launch_spec(
        "promotion-human-decision",
        _context(run_dir, config_path),
        human_decision="accepted",
        human_reviewer="reviewer@example.com",
        human_rationale="Held-out evidence reviewed.",
        human_accepted_confirmed=False,
    )
    confirmed = build_discovery_console_step_launch_spec(
        "promotion-human-decision",
        _context(run_dir, config_path),
        human_decision="accepted",
        human_reviewer="reviewer@example.com",
        human_rationale="Held-out evidence reviewed.",
        human_accepted_confirmed=True,
    )

    assert blocked.preview.dry_run_status == "failed"
    assert any("confirmation" in issue.message for issue in blocked.preview.issues)
    assert confirmed.preview.dry_run_status == "passed"
    audit_event = next(
        event
        for event in confirmed.selection_events
        if event.get("event_kind") == "ui_human_decision_confirmation"
    )
    assert audit_event["decision"] == "accepted"
    assert audit_event["reviewer"] == "reviewer@example.com"
    assert audit_event["rationale"] == "Held-out evidence reviewed."
    assert audit_event["accepted_confirmed"] is True


def _write_trainable_checkpoint_outputs(run_dir: Path) -> None:
    node_id = "node_trainable"
    candidate_id = "candidate_trainable"
    candidate_dir = run_dir / "candidates" / node_id
    workflow_dir = run_dir / "trainable_checkpoints" / node_id
    score_path = run_dir / "evaluations" / node_id / "score.json"
    candidate_record_path = run_dir / "evaluations" / node_id / "candidate_record.json"
    checkpoint_copy = candidate_dir / "checkpoint_candidate_artifacts" / "checkpoint_000001.pt"
    checkpoint_copy.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_copy.write_bytes(b"unit-checkpoint")
    checkpoint_hash = sha256(checkpoint_copy.read_bytes()).hexdigest()
    candidate_path = candidate_dir / "candidate.py"
    checkpoint_candidate_path = candidate_dir / "checkpoint_candidate.py"
    trainable_config_path = workflow_dir / "trainable_discovery_config.yaml"
    training_snapshot_path = candidate_dir / "training_experiment_snapshot.yaml"
    candidate_store_path = run_dir / "candidate_store.json"
    candidate_evidence_path = run_dir / "candidate_evidence" / "candidate_evidence_pack.json"
    experiment_tree_path = run_dir / "experiment_tree.json"
    automated_review_path = run_dir / "automated_review.json"

    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text(
        "CANDIDATE_METADATA = {}\nclass CandidatePolicy: ...\n",
        encoding="utf-8",
    )
    checkpoint_candidate_path.write_text(
        "\n".join(
            [
                "CANDIDATE_METADATA = {",
                "    'implementation_mechanism': 'trained_checkpoint',",
                "    'checkpoint_path': 'checkpoint_candidate_artifacts/checkpoint_000001.pt',",
                "}",
                "class CandidatePolicy:",
                "    pass",
                "def checkpoint_loader_reference(self, checkpoint_path):",
                "    return checkpoint_path",
                "",
            ]
        ),
        encoding="utf-8",
    )
    trainable_config_path.parent.mkdir(parents=True, exist_ok=True)
    trainable_config_path.write_text("name: trainable\n", encoding="utf-8")
    training_snapshot_path.write_text("name: training\n", encoding="utf-8")
    _write_json(
        score_path,
        _score_payload(candidate_id=candidate_id, gate_name="ts1_search_ranking"),
    )
    _write_json(
        candidate_record_path,
        {
            "schema_version": 1,
            "candidate_id": candidate_id,
            "family": "trainable_policy",
            "representation": "centralized_mlp",
            "policy_search_representation": "centralized_mlp",
            "action_format": "raw_representation",
            "implementation_mechanism": "trained_checkpoint",
            "hypothesis": "Checkpoint-backed TS1 trainable candidate.",
            "lineage": {
                "parent_ids": [],
                "mutation_kind": "trainable.ts1_ranking_training",
                "idea_ids": [],
            },
            "hashes": {
                "candidate_code": "hash-candidate",
                "candidate_config": "hash-config",
                "resolved_config": "hash-resolved",
            },
            "mdp_declaration": {
                "state_variables": {"reads": ["observation"], "changes": []},
                "decision_variables": {"emits": "(B, |F|)", "changes": []},
                "exogenous_information": {"reads": [], "changes": []},
                "transition_function": {"reads": "simulator outputs only", "changes": []},
                "objective_function": {"final_metric": "mean_total_cost", "changes": []},
            },
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config", "training_config"],
            "budgets": {"timeout_sec": 30, "memory_bytes": -1, "device": "cpu"},
            "expected_device": "cpu",
            "model_class": "inventory_lab.policies.mlp_policy.MLPPolicy",
            "training_config_snapshot": str(training_snapshot_path),
            "training_config_hash": "hash-training-config",
            "training_evidence_tier": "ts1_ranking_training",
            "training_ranking_eligible": True,
            "training_budget": {"evidence_tier": "ranking"},
            "selected_checkpoint_metric": {"name": "latest_env_steps", "value": 1},
            "checkpoint_path": str(checkpoint_copy),
            "checkpoint_hash": checkpoint_hash,
            "evaluation_score_path": str(score_path),
            "prompt_summary": "Seed-redacted checkpoint-backed trainable candidate.",
            "artifact_paths": {
                "training_stage": str(workflow_dir / "training_stage.json"),
                "training_curve": str(workflow_dir / "training_curve.json"),
            },
        },
    )
    _write_json(
        candidate_store_path,
        [
            {
                "node_id": node_id,
                "status": "passed",
                "evaluator_candidate_id": candidate_id,
                "score_path": f"evaluations/{node_id}/score.json",
                "candidate_record_path": f"evaluations/{node_id}/candidate_record.json",
                "candidate_ref": str(checkpoint_candidate_path),
            }
        ],
    )
    _write_json(
        candidate_evidence_path,
        {
            "schema_version": 1,
            "evidence_pack_id": "candidate_evidence_unit",
            "evidence_pack_hash": "hash-candidate-evidence",
            "created_at": NOW,
            "hash_basis": "canonical_json",
            "source_artifact_refs": [
                {
                    "artifact_id": f"evaluations/{node_id}/score.json",
                    "path": f"evaluations/{node_id}/score.json",
                    "kind": "score",
                    "hash": "hash-score",
                    "candidate_visible": True,
                    "hash_basis": "persisted_bytes",
                }
            ],
            "sections": [
                {
                    "section_id": "elites",
                    "section_type": "elites",
                    "entries": [{"candidate_id": candidate_id, "summary": "lower cost"}],
                    "inclusion_reason": "trainable checkpoint evidence",
                    "omitted_count": 0,
                    "source_score_hashes": {f"evaluations/{node_id}/score.json": "hash-score"},
                    "source_record_hashes": {
                        f"evaluations/{node_id}/candidate_record.json": "hash-record"
                    },
                }
            ],
            "budget_report": {
                "candidate_evidence_pack": {
                    "max_items": 4,
                    "max_chars_per_item": 512,
                    "max_total_chars": 2048,
                    "max_bytes": 4096,
                    "raw_source_count": 1,
                    "included_count": 1,
                    "omitted_count": 0,
                    "emitted_chars": 100,
                    "emitted_bytes": 120,
                    "truncation_reason": None,
                    "inclusion_reason": "bounded_candidate_evidence_pack",
                }
            },
            "redaction_audit": {
                "hidden_seed_ids_absent": True,
                "hidden_stress_paths_absent": True,
                "promotion_per_seed_traces_absent": True,
                "scanned_artifact_paths": [f"evaluations/{node_id}/score.json"],
            },
            "consumer_contract": {
                "allowed_consumers": [
                    "discover-plan-candidates",
                    "discover-run-resume-planning",
                    "discover-analyze",
                ],
                "fail_closed_requirements": [
                    "missing_evidence_pack",
                    "evidence_pack_hash_mismatch",
                    "failed_redaction_audit",
                ],
                "required_downstream_citation_fields": ["evidence_pack_hash"],
            },
        },
    )
    _write_json(
        experiment_tree_path,
        {
            "schema_version": 1,
            "nodes": [
                {
                    "schema_version": 1,
                    "node_id": "exp_node_trainable",
                    "node_type": "aggregation",
                    "status": "passed",
                    "candidate_node_id": node_id,
                    "evaluator_candidate_id": candidate_id,
                    "candidate_ref": str(checkpoint_candidate_path),
                    "hypothesis": "Checkpoint-backed TS1 trainable candidate.",
                    "gate_name": "ts1_search_ranking",
                    "seed_split": "search",
                    "scenario": "test_structure_1",
                    "metrics": {"mean_total_cost": 8.0},
                    "artifact_paths": {"score": f"evaluations/{node_id}/score.json"},
                    "runtime_sec": 1.0,
                    "peak_memory_bytes": 1024,
                }
            ],
        },
    )
    _write_json(automated_review_path, {"schema_version": 1, "status": "needs_human_review"})
    _write_json(workflow_dir / "training_stage.json", {"selected_checkpoint_hash": checkpoint_hash})
    _write_json(workflow_dir / "training_curve.json", {"points": []})
    _write_json(
        workflow_dir / "workflow.json",
        {
            "schema_version": 1,
            "workflow": "trainable_checkpoint",
            "created_at": NOW,
            "stage": "trainable.ts1_ranking_training",
            "stage_config": {"evidence_tier": "ranking", "ranking_eligible": True},
            "gate_name": "ts1_search_ranking",
            "gate_execution_mode": "single_gate",
            "representation": "centralized_mlp",
            "source_discovery_config_path": "discovery.yaml",
            "trainable_discovery_config_path": str(trainable_config_path),
            "training_experiment_source": str(TS1_EXPERIMENT),
            "training_experiment_snapshot": str(training_snapshot_path),
            "candidate_node_id": node_id,
            "candidate_status": "passed",
            "candidate_ref": str(candidate_path),
            "candidate_path": str(candidate_path),
            "checkpoint_candidate_path": str(checkpoint_candidate_path),
            "score_path": str(score_path),
            "candidate_record_path": str(candidate_record_path),
            "candidate_store_path": str(candidate_store_path),
            "candidate_evidence_pack_path": str(candidate_evidence_path),
            "experiment_tree_path": str(experiment_tree_path),
            "automated_review_path": str(automated_review_path),
            "selected_checkpoint_path": str(checkpoint_copy),
            "selected_checkpoint_hash": checkpoint_hash,
            "training_config_hash": "hash-training-config",
            "selected_checkpoint_metric": {"name": "latest_env_steps", "value": 1},
            "ranking_eligible": True,
            "mdp_contract": {
                "simulator_semantics_changed": False,
                "final_metric": "mean_total_cost",
                "candidate_family": "trainable_policy",
            },
        },
    )


def _write_valid_ideas(run_dir: Path, idea_ids: list[str]) -> None:
    ideas = [
        create_idea_record(
            source="unit",
            mechanism=f"Mechanism for {idea_id}",
            expected_kpi_impact={"mean_total_cost": -1.0},
            novelty_diversity_tag=idea_id,
            risk="low",
            mutation_surface=["candidate_policy"],
            evaluation_cost_estimate={"relative": "low"},
            prior_evidence_artifact_ids=["baseline/baseline_evidence_pack.json"],
            idea_id=idea_id,
            created_at=NOW,
        )
        for idea_id in idea_ids
    ]
    write_idea_records(DiscoveryArtifactStore(run_dir), ideas)


def _write_promotion_ready_run(tmp_path: Path, config_path: Path) -> Path:
    run_dir = tmp_path / "discovery" / "promotion-ready"
    _write_json(run_dir / "run_summary.json", {"discovery_config": str(config_path)})
    _write_json(
        run_dir / "candidate_store.json",
        [
            {
                "node_id": "node_promote",
                "status": "passed",
                "evaluator_candidate_id": "candidate_promote",
                "score_path": "evaluations/node_promote/score.json",
                "candidate_record_path": "evaluations/node_promote/candidate_record.json",
                "primary_metric": 8.0,
            }
        ],
    )
    _write_json(
        run_dir / "evaluations" / "node_promote" / "score.json",
        _score_payload(
            candidate_id="candidate_promote",
            gate_name="held_out_promotion",
            seed_split="promotion",
        ),
    )
    baseline_comparisons = [
        {
            "baseline_id": "ss_policy_ts1",
            "delta_mean_total_cost": -2.0,
            "percent_delta_mean_total_cost": -20.0,
            "common_random_numbers": True,
        },
        {
            "baseline_id": "trivial_no_order",
            "delta_mean_total_cost": -6.0,
            "percent_delta_mean_total_cost": -40.0,
            "common_random_numbers": True,
        },
    ]
    _write_json(
        run_dir / "experiment_tree.json",
        {
            "schema_version": 1,
            "nodes": [
                {
                    "schema_version": 1,
                    "node_id": "exp_aggregation_node_promote",
                    "node_type": "aggregation",
                    "status": "passed",
                    "candidate_node_id": "node_promote",
                    "evaluator_candidate_id": "candidate_promote",
                    "hypothesis": "promotion-ready candidate",
                    "command": "inventory-lab discover-run config.yaml",
                    "gate_name": "held_out_promotion",
                    "seed_split": "promotion",
                    "scenario": "test_structure_1",
                    "metrics": {"mean_total_cost": 8.0, "fill_rate": 0.94},
                    "baseline_comparisons": baseline_comparisons,
                    "kpi_guardrails": {"fill_rate": {"status": "preserved"}},
                    "artifact_paths": {"score": "evaluations/node_promote/score.json"},
                    "runtime_sec": 1.0,
                    "peak_memory_bytes": 1024,
                }
            ],
        },
    )
    _write_json(
        run_dir / "analysis" / "node_promote" / "analysis_report.json",
        _analysis_report_payload(baseline_comparisons),
    )
    _write_jsonl(run_dir / "solution_database.jsonl", [_solution_record_payload()])
    return run_dir


def _analysis_report_payload(baseline_comparisons: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "analysis_report_id": "analysis_node_promote",
        "created_at": NOW,
        "candidate_id": "node_promote",
        "hypothesis": "promotion-ready candidate",
        "implementation_summary": "No simulator semantic changes.",
        "mdp_effects_declaration": {"declared_changes": []},
        "baseline_comparison": {
            "status": "present",
            "better_than_baseline": True,
            "configured_baseline_comparisons": [baseline_comparisons[0]],
            "trivial_policy_comparisons": [baseline_comparisons[1]],
        },
        "kpi_movement": {
            "metrics": {"fill_rate": 0.94},
            "primary_metric_value": 8.0,
        },
        "statistical_reproducibility_notes": "CRN promotion evidence present.",
        "guardrail_status": "passed",
        "runtime_memory": {"runtime_sec": 1.0, "peak_memory_bytes": 1024},
        "failure_modes": [],
        "scientific_diagnosis": {"summary": "lower cost with preserved service"},
        "mechanism_plausibility": "plausible",
        "candidate_status": "promotion_candidate",
        "credible_scientific_improvement": True,
        "artifact_citations": ["experiment_tree.json", "evaluations/node_promote/score.json"],
        "analysis_hash": "analysis-hash",
        "input_score_hashes": {"node_promote": "score-hash"},
        "input_review_hash": "review-hash",
        "candidate_record_hash": "candidate-record-hash",
    }


def _solution_record_payload() -> dict[str, object]:
    return {
        "schema_version": 1,
        "solution_record_id": "solution_node_promote",
        "candidate_id": "node_promote",
        "candidate_status": "promotion_candidate",
        "family": "direct_policy",
        "representation": "direct_policy",
        "hypothesis": "promotion-ready candidate",
        "idea_ids": ["idea_alpha"],
        "lineage": {"parent_ids": []},
        "prompt_ids": ["prompt_1"],
        "task_packet_id": "task_1",
        "review_record_ids": ["review_1"],
        "evaluation_gate_result_ids": ["held_out_promotion"],
        "analysis_report_ids": ["analysis_node_promote"],
        "code_config_hashes": {"candidate_code": "code-hash"},
        "artifact_paths": {"score": "evaluations/node_promote/score.json"},
        "seed_redacted_summary": {"hidden_promotion_seed_ids_visible": False},
        "diagnosis_summary": {"summary": "promotion-ready"},
        "created_at": NOW,
        "updated_at": NOW,
        "record_hash": "solution-hash",
    }


def _blocked_champion_review_payload(run_dir: Path) -> dict[str, object]:
    blocker = {
        "severity": "error",
        "category": "missing_held_out_evidence",
        "message": "held-out promotion evidence is incomplete",
    }
    return {
        "schema_version": 1,
        "promotion_contract_version": "promotion_artifact_contract.v1",
        "producer_state_hash": "a" * 64,
        "status": "blocked",
        "deterministic_status": "blocked",
        "gate_execution_status": "failed",
        "promotion_criteria_status": "blocked",
        "approval_status": "not_approved",
        "human_review_required": True,
        "human_decision_required": True,
        "approval_authority": "explicit_human_decision_only",
        "automation_approval_allowed": False,
        "candidate_node_id": "node_blocked",
        "evaluator_candidate_id": "candidate_blocked",
        "run_dir": str(run_dir),
        "output_dir": str(run_dir / "node_blocked"),
        "algorithm_summary": {"family": "direct_policy", "hypothesis": "blocked"},
        "mdp_effects": {"declared_changes": []},
        "seed_policy": {
            "promotion_seed_ids_hidden": True,
            "promotion_seed_ids_redacted_from_package": True,
        },
        "kpi_decomposition": {"mean_total_cost": 12.0},
        "baseline_comparisons": [],
        "runtime_memory": {"runtime_sec": 1.0, "peak_memory_bytes": 1024},
        "evidence": [
            {
                "node_id": "exp_blocked",
                "node_type": "aggregation",
                "status": "blocked",
                "gate_name": "held_out_promotion",
                "seed_split": "promotion",
                "scenario": "test_structure_1",
                "metrics": {"mean_total_cost": 12.0},
                "baseline_comparisons": [],
            }
        ],
        "validation_commands": [
            "uv run python -m pytest tests/unit/researcher_ui/test_discovery_console.py -q"
        ],
        "failure_modes": ["held-out promotion evidence missing"],
        "risks": ["Human review cannot approve until blockers are resolved."],
        "promotion_findings": [blocker],
        "blocker_findings": [blocker],
        "selector_preflight": {"status": "blocked"},
        "automated_review": {"status": "blocked", "findings": [blocker]},
        "source_artifacts": {"score": "evaluations/node_blocked/score.json"},
        "source_artifact_refs": [
            {
                "kind": "score",
                "path": "evaluations/node_blocked/score.json",
                "hash": "b" * 64,
                "candidate_visible": False,
            }
        ],
        "source_score_paths": ["evaluations/node_blocked/score.json"],
    }
