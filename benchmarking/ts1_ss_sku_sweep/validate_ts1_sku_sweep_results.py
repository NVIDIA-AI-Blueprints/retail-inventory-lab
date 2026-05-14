"""Validate completed TS1 SKU sweep benchmark artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sku-counts", type=int, nargs="+", required=True)
    parser.add_argument("--episode-counts", type=int, nargs="+", required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    result = validate_results(
        run_dir=args.run_dir,
        sku_counts=args.sku_counts,
        episode_counts=args.episode_counts,
        require_complete=args.require_complete,
        command=sys.argv if argv is None else [sys.argv[0], *argv],
    )
    _write_json(args.output, result)
    return 0 if result["passed"] else 1


def validate_results(
    *,
    run_dir: Path,
    sku_counts: list[int],
    episode_counts: list[int],
    require_complete: bool,
    command: list[str],
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    results_dir = run_dir / "results"
    diagnostics_dir = results_dir / "diagnostics" / "cpu_num_envs_128"
    paths = {
        "summary_csv": results_dir / "summary.csv",
        "summary_json": results_dir / "summary.json",
        "timing_rows": results_dir / "timing_rows.jsonl",
        "rank_timing_rows": results_dir / "rank_timing_rows.jsonl",
        "cpu_tuning": results_dir / "cpu_tuning_preflight.json",
        "generated_validation": results_dir / "generated_validation.json",
        "semantic_smoke": results_dir / "semantic_smoke.json",
        "distributed_semantic_smoke": results_dir / "distributed_semantic_smoke.json",
        "manifest": run_dir / "manifest.json",
        "benchmark_log": run_dir / "logs" / "benchmark.log",
        "timing_environment": run_dir / "logs" / "timing_environment.txt",
        "gpu_environment": run_dir / "logs" / "gpu_environment.csv",
        "gpu_process_snapshot": run_dir / "logs" / "gpu_process_snapshot.txt",
        "diagnostic_summary": diagnostics_dir / "summary.json",
        "diagnostic_timing_rows": diagnostics_dir / "timing_rows.jsonl",
        "diagnostic_rank_rows": diagnostics_dir / "rank_timing_rows.jsonl",
    }
    summary_rows = _read_csv(paths["summary_csv"])
    summary_json = _read_json(paths["summary_json"], default=[])
    timing_rows = _read_jsonl(paths["timing_rows"])
    rank_rows = _read_jsonl(paths["rank_timing_rows"])
    cpu_tuning = _read_json(paths["cpu_tuning"], default={})
    generated_validation = _read_json(paths["generated_validation"], default={})
    semantic_smoke = _read_json(paths["semantic_smoke"], default={})
    distributed_smoke = _read_json(paths["distributed_semantic_smoke"], default={})
    manifest = _read_json(paths["manifest"], default={})
    log_events = _read_jsonl(paths["benchmark_log"])

    checks: list[dict[str, Any]] = []
    expected_workloads = {(sku, episodes) for sku in sku_counts for episodes in episode_counts}
    checks.append(_check("required_files_exist", _required_files_exist(paths), _missing(paths)))
    checks.append(
        _check(
            "summary_has_9_rows", len(summary_rows) == len(expected_workloads), len(summary_rows)
        )
    )
    checks.append(
        _check(
            "summary_json_matches_csv_count",
            len(summary_json) == len(summary_rows),
            len(summary_json),
        )
    )
    checks.extend(_summary_checks(summary_rows, expected_workloads, require_complete))
    checks.extend(
        _timing_row_checks(timing_rows, rank_rows, sku_counts, episode_counts, require_complete)
    )
    checks.extend(
        _gate_artifact_checks(cpu_tuning, generated_validation, semantic_smoke, distributed_smoke)
    )
    checks.extend(_cpu_selection_checks(timing_rows, cpu_tuning, sku_counts))
    checks.extend(_gpu_contract_checks(timing_rows, sku_counts, episode_counts))
    checks.append(
        _check(
            "diagnostic_cpu_num_envs_128_present",
            paths["diagnostic_summary"].exists(),
            str(diagnostics_dir),
        )
    )
    checks.append(_check("benchmark_log_has_events", bool(log_events), len(log_events)))
    checks.append(
        _check(
            "final_commands_do_not_use_skip_existing",
            not _commands_include(log_events, "--skip-existing"),
            [
                event.get("command")
                for event in log_events
                if "--skip-existing" in event.get("command", [])
            ],
        )
    )
    checks.append(
        _check("manifest_has_hardware_metadata", bool(manifest.get("hardware_metadata")), None)
    )
    checks.append(
        _check(
            "manifest_has_result_hashes",
            bool(manifest.get("result_file_hashes")),
            manifest.get("result_file_hashes"),
        )
    )

    artifact_hashes = {
        name: _sha256_file(path) for name, path in paths.items() if path.exists() and path.is_file()
    }
    passed = all(check["passed"] for check in checks)
    return {
        "schema_version": "1",
        "benchmark": "ts1_ss_sku_sweep",
        "command": command,
        "run_dir": str(run_dir),
        "require_complete": require_complete,
        "sku_counts": sku_counts,
        "episode_counts": episode_counts,
        "passed": passed,
        "checks": checks,
        "artifact_hashes": artifact_hashes,
    }


def _summary_checks(
    summary_rows: list[dict[str, str]],
    expected_workloads: set[tuple[int, int]],
    require_complete: bool,
) -> list[dict[str, Any]]:
    observed_workloads = {(int(row["sku_count"]), int(row["num_episodes"])) for row in summary_rows}
    checks = [
        _check(
            "summary_workloads_match_expected",
            observed_workloads == expected_workloads,
            sorted(observed_workloads),
        )
    ]
    if require_complete:
        checks.append(
            _check(
                "summary_rows_complete",
                all(row.get("status") == "complete" for row in summary_rows),
                [row.get("status") for row in summary_rows],
            )
        )
        checks.append(
            _check(
                "summary_repeat_counts_complete",
                all(
                    int(row.get("cpu_successful_repeats") or 0) == 10
                    and int(row.get("gpu_successful_repeats") or 0) == 10
                    and int(row.get("failure_count") or 0) == 0
                    for row in summary_rows
                ),
                summary_rows,
            )
        )
    return checks


def _timing_row_checks(
    timing_rows: list[dict[str, Any]],
    rank_rows: list[dict[str, Any]],
    sku_counts: list[int],
    episode_counts: list[int],
    require_complete: bool,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    cpu_success = _timed_success(timing_rows, "cpu_single_process")
    gpu_success = _timed_success(timing_rows, "gpu_8x_concurrent")
    gpu_rank_success = _timed_success(rank_rows, "gpu_8x_concurrent")
    if require_complete:
        checks.append(_check("cpu_timed_success_rows", len(cpu_success) == 90, len(cpu_success)))
        checks.append(_check("gpu_timed_success_rows", len(gpu_success) == 90, len(gpu_success)))
        checks.append(
            _check(
                "gpu_rank_timed_success_rows", len(gpu_rank_success) == 720, len(gpu_rank_success)
            )
        )
    for row in cpu_success + gpu_success:
        checks.append(
            _check(
                f"result_num_episodes_{row['execution_mode']}_{row['sku_count']}_{row['num_episodes']}_{row['repeat']}",
                int(row.get("result_num_episodes") or 0) == int(row["num_episodes"]),
                row.get("result_num_episodes"),
            )
        )
    expected = {(sku, episodes) for sku in sku_counts for episodes in episode_counts}
    observed = {(int(row["sku_count"]), int(row["num_episodes"])) for row in gpu_success}
    checks.append(
        _check("gpu_timing_workloads_present", expected.issubset(observed), sorted(observed))
    )
    return checks


def _gate_artifact_checks(
    cpu_tuning: dict[str, Any],
    generated_validation: dict[str, Any],
    semantic_smoke: dict[str, Any],
    distributed_smoke: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        _check(
            "cpu_tuning_passed", cpu_tuning.get("passed") is True, cpu_tuning.get("failure_reason")
        ),
        _check("generated_validation_passed", generated_validation.get("passed") is True, None),
        _check("semantic_smoke_passed", semantic_smoke.get("passed") is True, None),
        _check("distributed_semantic_smoke_passed", distributed_smoke.get("passed") is True, None),
    ]


def _cpu_selection_checks(
    timing_rows: list[dict[str, Any]],
    cpu_tuning: dict[str, Any],
    sku_counts: list[int],
) -> list[dict[str, Any]]:
    checks = []
    selections = cpu_tuning.get("selected_configurations", {})
    checks.append(
        _check(
            "cpu_tuning_selection_per_sku",
            set(selections) == {str(sku) for sku in sku_counts},
            selections,
        )
    )
    for sku_count in sku_counts:
        selection = selections.get(str(sku_count), {})
        selected_envs = int(selection.get("num_envs") or -1)
        selected_thread_env = selection.get("thread_env", {})
        rows = [
            row
            for row in _timed_success(timing_rows, "cpu_single_process")
            if int(row["sku_count"]) == sku_count
        ]
        checks.append(
            _check(
                f"cpu_num_envs_match_selection_k{sku_count:03d}",
                bool(rows) and all(int(row.get("num_envs") or -1) == selected_envs for row in rows),
                {"selected": selected_envs, "rows": [row.get("num_envs") for row in rows]},
            )
        )
        checks.append(
            _check(
                f"cpu_thread_env_match_selection_k{sku_count:03d}",
                bool(rows)
                and all(_row_thread_env_matches(row, selected_thread_env) for row in rows),
                {
                    "selected": selected_thread_env,
                    "rows": [row.get("cpu_thread_env") for row in rows[:3]],
                },
            )
        )
    return checks


def _gpu_contract_checks(
    timing_rows: list[dict[str, Any]],
    sku_counts: list[int],
    episode_counts: list[int],
) -> list[dict[str, Any]]:
    expected_global = {1000: 1024, 5000: 5120, 10000: 10240}
    checks = []
    for episode_count in episode_counts:
        rows = [
            row
            for row in _timed_success(timing_rows, "gpu_8x_concurrent")
            if int(row["num_episodes"]) == episode_count
        ]
        expected = expected_global.get(episode_count)
        checks.append(
            _check(
                f"gpu_global_num_envs_{episode_count}",
                bool(rows)
                and all(int(row.get("global_num_envs") or -1) == expected for row in rows),
                [row.get("global_num_envs") for row in rows[: len(sku_counts)]],
            )
        )
        checks.append(
            _check(
                f"gpu_world_size_{episode_count}",
                bool(rows) and all(int(row.get("world_size") or -1) == 8 for row in rows),
                [row.get("world_size") for row in rows[: len(sku_counts)]],
            )
        )
        checks.append(
            _check(
                f"gpu_per_rank_num_envs_{episode_count}",
                bool(rows)
                and all(
                    int(row.get("per_rank_num_envs") or -1) == (expected or 0) // 8 for row in rows
                ),
                [row.get("per_rank_num_envs") for row in rows[: len(sku_counts)]],
            )
        )
    return checks


def _row_thread_env_matches(row: dict[str, Any], selected: dict[str, str]) -> bool:
    observed = row.get("cpu_thread_env") or {}
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if str(observed.get(name)) != str(selected.get(name)):
            return False
    return True


def _timed_success(rows: list[dict[str, Any]], execution_mode: str) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("phase") == "timed"
        and row.get("status") == "success"
        and row.get("execution_mode") == execution_mode
    ]


def _required_files_exist(paths: dict[str, Path]) -> bool:
    return all(path.exists() for path in paths.values())


def _missing(paths: dict[str, Path]) -> list[str]:
    return [name for name, path in paths.items() if not path.exists()]


def _commands_include(events: list[dict[str, Any]], token: str) -> bool:
    for event in events:
        command = event.get("command")
        if isinstance(command, list) and token in command:
            return True
    return False


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_json(path: Path, *, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open() as handle:
        return json.load(handle)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check(name: str, passed: bool, observed: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "observed": observed}


if __name__ == "__main__":
    raise SystemExit(main())
