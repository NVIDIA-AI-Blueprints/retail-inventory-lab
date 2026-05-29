"""Persistent researcher UI step runner tests."""

from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path

from inventory_lab.researcher_ui.artifact_browser import load_discovery_run, ops_throughput_view
from inventory_lab.researcher_ui.discovery_console import (
    PreflightCheck,
    StepReadiness,
    blueprint_by_id,
)
from inventory_lab.researcher_ui.launch_preview import LaunchPreview, command_meta_for
from inventory_lab.researcher_ui.step_runner import (
    StepRunner,
    build_selection_event,
    probe_runner_freshness,
)


def _preview(
    command_kind: str,
    output_root: Path,
    argv: list[str],
    *,
    allow_blocked: bool = False,
    command_preview: list[str] | None = None,
) -> LaunchPreview:
    meta = command_meta_for(command_kind)  # type: ignore[arg-type]
    return LaunchPreview(
        command_kind=command_kind,  # type: ignore[arg-type]
        label=f"Unit {command_kind}",
        command_preview=tuple(command_preview or argv),
        replay_command=tuple(argv),
        command_meta=meta,
        launch_kind="batch",
        persistent_output_required=True,
        permission_state="approved",
        dry_run_status="passed",
        output_root=str(output_root),
        expected_outputs=meta.output_checks,
        allow_blocked=allow_blocked,
        leak_scan_status="not_required",
    )


def _service_preview(
    port: int,
    argv: list[str],
    *,
    input_artifact_ids: tuple[str, ...] = (),
) -> LaunchPreview:
    meta = command_meta_for("dashboard")
    endpoint = {"host": "127.0.0.1", "port": port, "url": f"http://127.0.0.1:{port}"}
    return LaunchPreview(
        command_kind="dashboard",
        label="Unit dashboard",
        command_preview=tuple(argv),
        replay_command=tuple(argv),
        command_meta=meta,
        launch_kind="service",
        persistent_output_required=False,
        permission_state="approved",
        dry_run_status="passed",
        output_root=None,
        expected_outputs=(),
        service_endpoint=endpoint,
        input_artifact_ids=input_artifact_ids,
        leak_scan_status="not_required",
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _evaluate_script(*, exit_code: int = 0, write_outputs: bool = True) -> str:
    lines = [
        "import json, sys",
        "from pathlib import Path",
        "root = Path(sys.argv[1])",
        "state = Path(sys.argv[2]) if len(sys.argv) > 2 else None",
        "if state is not None and not state.exists(): raise SystemExit(17)",
        "if state is not None and root.exists(): raise SystemExit(18)",
        "root.mkdir(parents=True, exist_ok=True)",
        "print('runner stdout ready', flush=True)",
    ]
    if write_outputs:
        lines.extend(
            [
                "summary = {'experiment_name': 'unit'}",
                "(root / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')",
                "(root / 'episodes.parquet').write_text('episodes', encoding='utf-8')",
                "(root / 'node_sku_kpis.parquet').write_text('kpis', encoding='utf-8')",
                "manifest = {'schema_version': 1}",
                "(root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')",
                "journal = {'event_type': 'done', 'payload': {'node_id': 'node_1'}}",
                "journal_path = root / 'journal.jsonl'",
                "journal_path.write_text(json.dumps(journal) + '\\n', encoding='utf-8')",
            ]
        )
    lines.append(f"raise SystemExit({exit_code})")
    return "\n".join(lines)


def _wait_for_terminal(handle, *, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    state = handle.state
    while time.monotonic() < deadline:
        state = handle.poll()
        if state.is_terminal:
            return state
        time.sleep(0.05)
    raise AssertionError(f"launch did not finish: {state.to_payload()}")


def _promotion_ready_readiness() -> StepReadiness:
    return StepReadiness(
        blueprint=blueprint_by_id("promotion-build-package"),
        launch_ready=True,
        step_complete=False,
        preflight_checks=(
            PreflightCheck(
                check_id="required_credentials",
                label="unit preflight",
                status="passed",
            ),
        ),
    )


def test_success_launch_has_pre_spawn_reservation_and_intended_root_link(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "smoke-run"
    launch_id = "ui_launch_pre_spawn"
    latest = artifact_root / "ui_launches" / launch_id / "latest_state.json"
    argv = [sys.executable, "-c", _evaluate_script(), str(output_root), str(latest)]
    runner = StepRunner(artifact_root, journal_staleness_sec=0)

    handle = runner.launch(_preview("evaluate", output_root, argv), launch_id=launch_id)
    state = _wait_for_terminal(handle)

    assert state.reservation_status == "passed"
    assert state.execution_status == "passed"
    assert Path(state.intended_output_root) == output_root
    assert Path(state.produced_output_root or "") == output_root
    assert latest.exists()
    assert output_root.exists()
    assert "runner stdout ready" in state.stdout_tail
    assert any(change["path"] == "summary.json" for change in state.artifact_changes)
    assert state.journal_offsets[str(output_root / "journal.jsonl")]["offset"] > 0


def test_exit_zero_with_missing_typed_outputs_fails(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "missing-outputs"
    argv = [sys.executable, "-c", _evaluate_script(write_outputs=False), str(output_root)]
    runner = StepRunner(artifact_root, journal_staleness_sec=0)

    state = _wait_for_terminal(runner.launch(_preview("evaluate", output_root, argv)))

    assert state.returncode == 0
    assert state.execution_status == "failed"
    assert state.validator_status == "failed"
    assert any(check["status"] == "failed" for check in state.output_checks)


def test_nonzero_exit_fails_even_with_outputs(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "failed-exit"
    argv = [sys.executable, "-c", _evaluate_script(exit_code=3), str(output_root)]
    runner = StepRunner(artifact_root, journal_staleness_sec=0)

    state = _wait_for_terminal(runner.launch(_preview("evaluate", output_root, argv)))

    assert state.returncode == 3
    assert state.execution_status == "failed"


def test_running_launch_can_be_reattached_without_original_handle(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "reattach-run"
    script = (
        "import sys, time; from pathlib import Path; "
        "root=Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True); "
        "print('reattach line', flush=True); time.sleep(10)"
    )
    runner = StepRunner(artifact_root, journal_staleness_sec=0)
    handle = runner.launch(
        _preview("evaluate", output_root, [sys.executable, "-c", script, str(output_root)]),
        launch_id="ui_launch_reattach",
    )
    time.sleep(0.2)

    reattached = StepRunner(artifact_root, journal_staleness_sec=0).reattach("ui_launch_reattach")
    reattached_state = reattached.state
    cancelled = handle.cancel()

    assert reattached_state.reservation_status == "running"
    assert reattached_state.pid is not None
    assert cancelled.execution_status == "cancelled"


def test_long_running_output_is_tailed_and_cancel_records_cancelled(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "cancel-run"
    script = (
        "import sys, time; from pathlib import Path; "
        "root=Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True); "
        "print('tail before cancel', flush=True); time.sleep(10)"
    )
    runner = StepRunner(artifact_root, journal_staleness_sec=0, cancel_grace_sec=0.1)
    handle = runner.launch(
        _preview("evaluate", output_root, [sys.executable, "-c", script, str(output_root)])
    )
    time.sleep(0.2)
    running = handle.poll()

    assert "tail before cancel" in running.stdout_tail

    cancelled = handle.cancel()
    assert cancelled.reservation_status == "cancelled"
    assert cancelled.execution_status == "cancelled"


def test_dashboard_service_launch_records_health_endpoint_and_stop_state(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts" / "evaluation"
    port = _free_port()
    argv = [
        sys.executable,
        "-m",
        "http.server",
        str(port),
        "--bind",
        "127.0.0.1",
        "--directory",
        str(tmp_path),
    ]
    runner = StepRunner(artifact_root, journal_staleness_sec=0, cancel_grace_sec=0.1)

    handle = runner.launch_service(
        _service_preview(port, argv),
        launch_id="ui_launch_dashboard_service",
    )
    running = handle.state

    assert running.launch_kind == "service"
    assert running.service_endpoint == {
        "host": "127.0.0.1",
        "port": port,
        "url": f"http://127.0.0.1:{port}",
    }
    assert running.service_health["status"] == "healthy"
    assert running.produced_output_root is None
    assert running.to_payload()["output_root"] is None
    assert running.to_payload()["expected_outputs"] == []

    stopped = runner.stop_service(running.launch_id, handle=handle)
    assert stopped.reservation_status == "cancelled"
    assert stopped.execution_status == "cancelled"
    assert stopped.service_stop_state == "stopped"
    assert stopped.service_health["status"] == "stopped"


def test_axis1_blocks_second_ui_launch_before_popen(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "same-target"
    marker = tmp_path / "should_not_spawn"
    runner = StepRunner(artifact_root, journal_staleness_sec=0)
    first = runner.reserve_launch(
        _preview(
            "evaluate",
            output_root,
            [sys.executable, "-c", "raise SystemExit(0)", str(output_root)],
        ),
        launch_id="ui_launch_first",
    )
    second_script = f"from pathlib import Path; Path({str(marker)!r}).write_text('spawned')"

    second = runner.launch(
        _preview(
            "evaluate",
            output_root,
            [sys.executable, "-c", second_script, str(output_root)],
        ),
        launch_id="ui_launch_second",
    ).state

    assert first.reservation_status == "reserved"
    assert second.execution_status == "failed"
    assert second.blocked_reason is not None
    assert second.blocked_reason["axis"] == "axis1"
    assert not marker.exists()


def test_spawn_failure_records_failed_state_and_releases_axis1_lock(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "spawn-failed"
    missing_executable = tmp_path / "missing-tool"
    preview = _preview(
        "evaluate",
        output_root,
        [str(missing_executable), str(output_root)],
    )
    runner = StepRunner(artifact_root, journal_staleness_sec=0)

    failed = runner.launch(preview, launch_id="ui_launch_spawn_failed").state
    next_state = runner.reserve_launch(
        _preview(
            "evaluate",
            output_root,
            [sys.executable, "-c", "raise SystemExit(0)", str(output_root)],
        ),
        launch_id="ui_launch_after_spawn_failed",
    )

    assert failed.reservation_status == "failed"
    assert failed.execution_status == "failed"
    assert failed.blocked_reason is not None
    assert failed.blocked_reason["code"] == "spawn_failed"
    assert failed.pid is None
    assert next_state.reservation_status == "reserved"


def test_abandoned_reservation_releases_axis1_lock(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "abandon-target"
    preview = _preview(
        "evaluate",
        output_root,
        [sys.executable, "-c", "raise SystemExit(0)", str(output_root)],
    )
    runner = StepRunner(artifact_root, stale_reservation_after_sec=0, journal_staleness_sec=0)
    runner.reserve_launch(preview, launch_id="ui_launch_stuck")

    abandoned = runner.reattach("ui_launch_stuck").state
    next_state = runner.reserve_launch(preview, launch_id="ui_launch_after_abandon")

    assert abandoned.reservation_status == "abandoned"
    assert abandoned.execution_status == "abandoned"
    assert next_state.reservation_status == "reserved"


def test_axis2_blocks_active_cli_pid_sentinel_before_popen(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "cli-active"
    output_root.mkdir(parents=True)
    (output_root / "runner.pid").write_text(str(os_getpid()), encoding="utf-8")
    marker = tmp_path / "axis2_spawned"
    script = f"from pathlib import Path; Path({str(marker)!r}).write_text('spawned')"
    runner = StepRunner(artifact_root, journal_staleness_sec=0)

    state = runner.launch(
        _preview("evaluate", output_root, [sys.executable, "-c", script, str(output_root)])
    ).state

    assert state.execution_status == "failed"
    assert state.blocked_reason is not None
    assert state.blocked_reason["axis"] == "axis2"
    assert state.blocked_reason["code"] == "active_pid_file"
    assert not marker.exists()


def test_agent_runtime_launch_blocks_without_launch_context(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "agent-runtime-block"
    marker = tmp_path / "agent_runtime_spawned"
    script = f"from pathlib import Path; Path({str(marker)!r}).write_text('spawned')"
    runner = StepRunner(artifact_root, journal_staleness_sec=0)

    state = runner.launch(
        _preview("discover-run", output_root, [sys.executable, "-c", script, str(output_root)])
    ).state

    assert state.execution_status == "failed"
    assert state.blocked_reason is not None
    assert state.blocked_reason["axis"] == "launch_readiness"
    assert not marker.exists()


def test_discover_promote_auto_blocks_before_spawn(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "promote-auto"
    marker = tmp_path / "auto_spawned"
    script = f"from pathlib import Path; Path({str(marker)!r}).write_text('spawned')"
    argv = [
        sys.executable,
        "-c",
        script,
        str(output_root),
        "discover-promote",
        str(artifact_root / "run"),
        "auto",
    ]
    readiness = _promotion_ready_readiness()

    state = (
        StepRunner(artifact_root, journal_staleness_sec=0)
        .launch(
            _preview("discover-promote", output_root, argv),
            readiness=readiness,
        )
        .state
    )

    assert state.execution_status == "failed"
    assert state.blocked_reason is not None
    assert state.blocked_reason["code"] == "promotion_auto_forbidden"
    assert not marker.exists()


def test_selection_events_are_hash_addressed_in_reservation_log(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "selection-run"
    source = output_root / "ideas" / "index.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text('{"idea_id": "idea_a"}\n', encoding="utf-8")
    event = build_selection_event(
        event_kind="ui_idea_selection",
        selected_ids=["idea_a"],
        source_artifact_paths=[source],
    )
    promotion_event = build_selection_event(
        event_kind="ui_promotion_candidate_selection",
        selected_ids=["node_promote"],
        source_artifact_paths=[source],
    )
    runner = StepRunner(artifact_root, journal_staleness_sec=0)

    state = runner.reserve_launch(
        _preview(
            "evaluate",
            output_root,
            [sys.executable, "-c", "raise SystemExit(0)", str(output_root)],
        ),
        launch_id="ui_launch_selection",
        selection_events=[event, promotion_event],
    )

    rows = [
        json.loads(line)
        for line in (Path(state.reservation_dir) / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    selection = next(row for row in rows if row["event_type"] == "ui_idea_selection")
    ref = selection["payload"]["source_artifact_refs"][0]

    assert selection["payload"]["selected_ids"] == ["idea_a"]
    assert ref["path"] == str(source)
    assert ref["sha256"] is not None
    promotion_selection = next(
        row for row in rows if row["event_type"] == "ui_promotion_candidate_selection"
    )
    assert promotion_selection["payload"]["selected_ids"] == ["node_promote"]


def test_journal_rewind_marks_launch_failed_and_blocks_future_launches(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "journal-run"
    script = "; ".join(
        [
            "import json, sys, time",
            "from pathlib import Path",
            "root=Path(sys.argv[1])",
            "root.mkdir(parents=True, exist_ok=True)",
            "journal={'event_type':'start','payload':{}}",
            "(root/'journal.jsonl').write_text(json.dumps(journal)+'\\n', encoding='utf-8')",
            "time.sleep(10)",
        ]
    )
    runner = StepRunner(artifact_root, journal_staleness_sec=0, cancel_grace_sec=0.1)
    handle = runner.launch(
        _preview("evaluate", output_root, [sys.executable, "-c", script, str(output_root)]),
        launch_id="ui_launch_journal",
    )
    time.sleep(0.2)
    running = handle.poll()
    assert running.journal_offsets[str(output_root / "journal.jsonl")]["offset"] > 0

    (output_root / "journal.jsonl").write_text("", encoding="utf-8")
    failed = handle.poll()
    block = probe_runner_freshness(
        artifact_root,
        output_root,
        journal_staleness_sec=0,
    )

    assert failed.execution_status == "failed"
    assert failed.journal_error is not None
    assert block is not None
    assert block["code"] == "journal_rewind_detected"


def test_browser_reads_new_latest_state_and_legacy_launch_audits(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    run_dir = artifact_root / "browser-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run_summary.json").write_text(
        json.dumps({"run_dir": str(run_dir)}), encoding="utf-8"
    )
    audit_dir = run_dir / "launch_audits"
    audit_dir.mkdir()
    (audit_dir / "ui_launch_legacy.json").write_text(
        json.dumps(
            {
                "audit_id": "ui_launch_legacy",
                "command_kind": "discover-run",
                "command_preview": ["uv", "run", "inventory-lab", "discover-run"],
                "permission_state": "approved",
                "dry_run_status": "passed",
                "execution_status": "passed",
                "output_root": str(run_dir),
            }
        ),
        encoding="utf-8",
    )
    StepRunner(artifact_root, journal_staleness_sec=0).reserve_launch(
        _preview(
            "evaluate",
            run_dir,
            [sys.executable, "-c", "raise SystemExit(0)", str(run_dir)],
        ),
        launch_id="ui_launch_latest",
    )

    run = load_discovery_run(run_dir)
    view = ops_throughput_view(run)
    assert view is not None
    audit_ids = {record.audit_id for record in view.launch_records}

    assert {"ui_launch_legacy", "ui_launch_latest"} <= audit_ids


def test_browser_service_launch_records_use_endpoint_not_output_checklist(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    run_dir = artifact_root / "service-record-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run_summary.json").write_text(
        json.dumps({"run_dir": str(run_dir)}), encoding="utf-8"
    )
    port = _free_port()

    StepRunner(artifact_root, journal_staleness_sec=0).reserve_launch(
        _service_preview(
            port,
            [sys.executable, "-m", "http.server", str(port)],
            input_artifact_ids=(str(run_dir),),
        ),
        launch_id="ui_launch_dashboard_record",
    )

    view = ops_throughput_view(load_discovery_run(run_dir))
    assert view is not None
    record = next(
        record for record in view.launch_records if record.audit_id == "ui_launch_dashboard_record"
    )
    assert record.launch_kind == "service"
    assert record.output_root is None
    assert record.expected_outputs == ()
    assert record.service_endpoint == {
        "host": "127.0.0.1",
        "port": port,
        "url": f"http://127.0.0.1:{port}",
    }


def test_promotion_aware_preview_and_stdout_are_redacted(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "redaction-run"
    script = (
        "import sys; from pathlib import Path; "
        "Path(sys.argv[1]).mkdir(parents=True, exist_ok=True); "
        "print('hidden_promotion seed 2101', flush=True)"
    )
    argv = [sys.executable, "-c", script, str(output_root)]
    runner = StepRunner(artifact_root, journal_staleness_sec=0)

    state = _wait_for_terminal(
        runner.launch(
            _preview(
                "discover-human-decision",
                output_root,
                argv,
                command_preview=["inventory-lab", "discover-human-decision", "2101"],
            )
        )
    )

    assert "2101" not in " ".join(state.command_preview)
    assert "2101" not in state.stdout_tail
    assert "<hidden" in state.stdout_tail


def test_allow_blocked_promote_package_status_blocks_successful_exit(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts" / "discovery"
    output_root = artifact_root / "node_blocked"
    review_payload = _blocked_champion_review_payload(tmp_path / "source-run", output_root)
    script = (
        "import json, sys; from pathlib import Path; "
        "root=Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True); "
        "payload=json.loads(sys.argv[2]); "
        "(root/'champion_review.json').write_text(json.dumps(payload), encoding='utf-8'); "
        "(root/'champion_pr.md').write_text('blocked package', encoding='utf-8')"
    )
    argv = [
        sys.executable,
        "-c",
        script,
        str(output_root),
        json.dumps(review_payload),
        "discover-promote",
        str(artifact_root / "source-run"),
        "node_blocked",
    ]
    readiness = _promotion_ready_readiness()

    state = _wait_for_terminal(
        StepRunner(artifact_root, journal_staleness_sec=0).launch(
            _preview("discover-promote", output_root, argv, allow_blocked=True),
            readiness=readiness,
        )
    )

    assert state.returncode == 0
    assert state.execution_status == "failed"
    assert state.blocker_findings == (
        {
            "category": "missing_held_out_evidence",
            "message": "held-out promotion evidence is incomplete",
            "severity": "error",
        },
    )


def os_getpid() -> int:
    """Return current PID through a tiny helper to keep tests import-local."""
    import os

    return os.getpid()


def _blocked_champion_review_payload(run_dir: Path, output_dir: Path) -> dict[str, object]:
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
        "output_dir": str(output_dir),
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
            "uv run python -m pytest tests/unit/researcher_ui/test_step_runner.py -q"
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
