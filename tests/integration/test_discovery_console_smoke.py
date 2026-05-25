"""Integration smoke coverage for console previews through the durable runner."""

from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

from inventory_lab.researcher_ui.discovery_console import (
    StepContext,
    build_discovery_console_step_launch_spec,
)
from inventory_lab.researcher_ui.step_runner import StepRunner

REPO_ROOT = Path(__file__).resolve().parents[2]
TS1_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "ts1_experiment.yaml"


def _write_seed_bundle(path: Path, *, split: str, visible: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "name": f"{split}_integration",
                "split": split,
                "candidate_visible": visible,
                "common_random_numbers": True,
                "deterministic_stream_replay": True,
                "seed_ids": [101] if visible else [999991],
                "num_envs": 1,
                "episode_horizon": 2,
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
        "name": "console_integration_smoke",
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
                "name": "baseline_smoke",
                "kind": "baseline_smoke",
                "seed_split": "search",
                "budget": {"timeout_sec": 30, "memory_bytes": -1, "device": "cpu"},
            }
        ],
    }
    path = tmp_path / "discovery.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _wait_for_terminal(handle, *, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    state = handle.state
    while time.monotonic() < deadline:
        state = handle.poll()
        if state.is_terminal:
            return state
        time.sleep(0.1)
    raise AssertionError(f"launch did not finish: {state.to_payload()}")


def test_smoke_review_and_baseline_evaluate_run_through_console_runner(
    tmp_path: Path,
) -> None:
    config_path = _write_discovery_config(tmp_path)
    run_dir = tmp_path / "discovery" / "console-smoke"
    run_dir.mkdir(parents=True)
    context = StepContext(
        run_dir=run_dir,
        artifact_root=run_dir.parent,
        discovery_config_path=config_path,
        env={},
        executable_resolver=lambda _executable: None,
    )
    runner = StepRunner(run_dir.parent, journal_staleness_sec=0)

    review_spec = build_discovery_console_step_launch_spec("smoke-review-builtin", context)
    review = _wait_for_terminal(
        runner.launch(
            review_spec.preview,
            context=review_spec.context,
            readiness=review_spec.readiness,
        )
    )

    assert review.execution_status == "passed"
    assert any(check["check_id"] == "review_record" for check in review.output_checks)

    evaluate_spec = build_discovery_console_step_launch_spec(
        "smoke-evaluate-baseline-gate",
        context,
    )
    evaluate = _wait_for_terminal(
        runner.launch(
            evaluate_spec.preview,
            context=evaluate_spec.context,
            readiness=evaluate_spec.readiness,
        )
    )

    assert evaluate.execution_status == "passed"
    score_path = run_dir / "evaluations" / "builtin_no_order" / "score.json"
    score = json.loads(score_path.read_text(encoding="utf-8"))
    assert score["status"] == "passed"
    assert any(gate["name"] == "baseline_smoke" for gate in score["gates"])
