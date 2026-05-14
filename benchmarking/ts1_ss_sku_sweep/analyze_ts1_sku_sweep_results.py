"""Generate TS1 SKU sweep benchmark review markdown and figures."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--timing-rows", type=Path, required=True)
    parser.add_argument("--rank-timing-rows", type=Path, required=True)
    parser.add_argument("--semantic-smoke", type=Path, required=True)
    parser.add_argument("--distributed-semantic-smoke", type=Path, required=True)
    parser.add_argument("--cpu-tuning", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args(argv)

    result = analyze_results(args)
    return 0 if result["passed"] else 1


def analyze_results(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir.resolve()
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = _read_csv(args.summary)
    timing_rows = _read_jsonl(args.timing_rows)
    rank_rows = _read_jsonl(args.rank_timing_rows)
    semantic = _read_json(args.semantic_smoke)
    distributed = _read_json(args.distributed_semantic_smoke)
    cpu_tuning = _read_json(args.cpu_tuning)
    validation = _read_json(args.validation)
    workload_stats = _workload_stats(summary_rows, timing_rows, args.bootstrap_samples)
    diagnostic_stats = _diagnostic_fixed_cpu_stats(args.run_dir, workload_stats)

    _plot_ratio_curve(workload_stats, figures_dir / "throughput_ratio_curve.png")
    _plot_median_seconds(workload_stats, figures_dir / "median_seconds.png")
    _plot_heatmap(
        workload_stats,
        "throughput_ratio",
        "Tuned CPU vs 8-GPU Throughput Ratio",
        figures_dir / "throughput_ratio_heatmap.png",
    )
    _plot_heatmap(
        workload_stats,
        "gpu_memory_gib",
        "GPU Peak Memory Max (GiB)",
        figures_dir / "gpu_memory_heatmap.png",
    )
    review_path = output_dir / "results_review.md"
    _write_review(
        review_path,
        run_dir=args.run_dir.resolve(),
        workload_stats=workload_stats,
        diagnostic_stats=diagnostic_stats,
        rank_rows=rank_rows,
        semantic=semantic,
        distributed=distributed,
        cpu_tuning=cpu_tuning,
        validation=validation,
    )
    return {
        "passed": validation.get("passed") is True,
        "review": str(review_path),
        "figures": {
            "throughput_ratio_curve": str(figures_dir / "throughput_ratio_curve.png"),
            "median_seconds": str(figures_dir / "median_seconds.png"),
            "throughput_ratio_heatmap": str(figures_dir / "throughput_ratio_heatmap.png"),
            "gpu_memory_heatmap": str(figures_dir / "gpu_memory_heatmap.png"),
        },
    }


def _workload_stats(
    summary_rows: list[dict[str, str]],
    timing_rows: list[dict[str, Any]],
    bootstrap_samples: int,
) -> list[dict[str, Any]]:
    stats = []
    for summary in summary_rows:
        sku_count = int(summary["sku_count"])
        episode_count = int(summary["num_episodes"])
        cpu_rows = _timed_rows(timing_rows, "cpu_single_process", sku_count, episode_count)
        gpu_rows = _timed_rows(timing_rows, "gpu_8x_concurrent", sku_count, episode_count)
        cpu_seconds = [float(row["wall_clock_seconds"]) for row in cpu_rows]
        gpu_seconds = [float(row["wall_clock_seconds"]) for row in gpu_rows]
        ratio = _safe_ratio(_median(cpu_seconds), _median(gpu_seconds))
        ci_low, ci_high = _bootstrap_ratio_ci(cpu_seconds, gpu_seconds, bootstrap_samples)
        gpu_memory = _max_optional(
            float(row["gpu_peak_memory_bytes"]) / 1024**3
            for row in gpu_rows
            if row.get("gpu_peak_memory_bytes") is not None
        )
        stats.append(
            {
                "sku_count": sku_count,
                "episode_count": episode_count,
                "cpu_seconds": _distribution(cpu_seconds),
                "gpu_seconds": _distribution(gpu_seconds),
                "cpu_eps_median": _float_or_none(summary.get("cpu_median_episodes_per_second")),
                "gpu_eps_median": _float_or_none(summary.get("gpu_median_episodes_per_second")),
                "throughput_ratio": ratio,
                "throughput_ratio_ci95": [ci_low, ci_high],
                "gpu_memory_gib": gpu_memory,
                "cpu_repeats": len(cpu_rows),
                "gpu_repeats": len(gpu_rows),
                "status": summary.get("status"),
            }
        )
    return stats


def _diagnostic_fixed_cpu_stats(
    run_dir: Path,
    workload_stats: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    diagnostic_rows = _read_jsonl(
        run_dir / "results" / "diagnostics" / "cpu_num_envs_128" / "timing_rows.jsonl"
    )
    rows = []
    for stat in workload_stats:
        cpu_rows = _timed_rows(
            diagnostic_rows,
            "cpu_single_process",
            stat["sku_count"],
            stat["episode_count"],
        )
        cpu_seconds = [float(row["wall_clock_seconds"]) for row in cpu_rows]
        rows.append(
            {
                "sku_count": stat["sku_count"],
                "episode_count": stat["episode_count"],
                "diagnostic_cpu_seconds_median": _median(cpu_seconds),
                "diagnostic_fixed_batch_ratio": _safe_ratio(
                    _median(cpu_seconds),
                    stat["gpu_seconds"]["median"],
                ),
                "diagnostic_cpu_repeats": len(cpu_rows),
            }
        )
    return rows


def _write_review(
    path: Path,
    *,
    run_dir: Path,
    workload_stats: list[dict[str, Any]],
    diagnostic_stats: list[dict[str, Any]],
    rank_rows: list[dict[str, Any]],
    semantic: dict[str, Any],
    distributed: dict[str, Any],
    cpu_tuning: dict[str, Any],
    validation: dict[str, Any],
) -> None:
    best = max(workload_stats, key=lambda item: item["throughput_ratio"] or float("-inf"))
    weakest = min(workload_stats, key=lambda item: item["throughput_ratio"] or float("inf"))
    memory_values = [
        item["gpu_memory_gib"] for item in workload_stats if item["gpu_memory_gib"] is not None
    ]
    selections = cpu_tuning.get("selected_configurations", {})
    lines = [
        "# TS1 SKU Sweep CPU vs 8-GPU Benchmark Review",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Result validation passed: `{validation.get('passed')}`",
        f"- Single-device semantic smoke passed: `{semantic.get('passed')}`",
        f"- Distributed semantic smoke passed: `{distributed.get('passed')}`",
        f"- GPU rank timing rows: `{len(rank_rows)}`",
        "",
        "## CPU Tuning Selections",
        "",
    ]
    for sku_key, selection in sorted(selections.items(), key=lambda item: int(item[0])):
        lines.append(
            "- "
            f"K={sku_key}: num_envs={selection.get('num_envs')}, "
            f"threads={selection.get('threads')}, "
            f"median_eps={_fmt(selection.get('median_episodes_per_second'))}"
        )
    lines.extend(
        [
            "",
            "## Tuned CPU Single-Process vs 8-GPU Saturation Throughput",
            "",
            "| SKU | Episodes | CPU median s | GPU median s | Ratio | 95% CI | GPU GiB |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stat in workload_stats:
        ci_low, ci_high = stat["throughput_ratio_ci95"]
        lines.append(
            f"| {stat['sku_count']} | {stat['episode_count']} | "
            f"{_fmt(stat['cpu_seconds']['median'])} | "
            f"{_fmt(stat['gpu_seconds']['median'])} | "
            f"{_fmt(stat['throughput_ratio'])} | "
            f"[{_fmt(ci_low)}, {_fmt(ci_high)}] | "
            f"{_fmt(stat['gpu_memory_gib'])} |"
        )
    lines.extend(
        [
            "",
            "## Diagnostic CPU num_envs=128 Context",
            "",
            "| SKU | Episodes | Diagnostic CPU median s | Diagnostic ratio | Repeats |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stat in diagnostic_stats:
        lines.append(
            f"| {stat['sku_count']} | {stat['episode_count']} | "
            f"{_fmt(stat['diagnostic_cpu_seconds_median'])} | "
            f"{_fmt(stat['diagnostic_fixed_batch_ratio'])} | "
            f"{stat['diagnostic_cpu_repeats']} |"
        )
    lines.extend(
        [
            "",
            "## Envelope",
            "",
            "- Best tuned CPU vs 8-GPU saturation throughput ratio: "
            f"{_fmt(best['throughput_ratio'])} at K={best['sku_count']}, "
            f"episodes={best['episode_count']}.",
            "- Weakest tuned CPU vs 8-GPU saturation throughput ratio: "
            f"{_fmt(weakest['throughput_ratio'])} at K={weakest['sku_count']}, "
            f"episodes={weakest['episode_count']}.",
            f"- GPU memory envelope: {_fmt(min(memory_values) if memory_values else None)} to "
            f"{_fmt(max(memory_values) if memory_values else None)} GiB.",
            "",
            "Semantic smoke rows are excluded from timing medians. Ratios are labeled as "
            "tuned CPU single-process vs 8-GPU saturation throughput, not like-for-like "
            "CPU/GPU speedups.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _plot_ratio_curve(stats: list[dict[str, Any]], path: Path) -> None:
    plt.figure(figsize=(8, 5))
    for sku in sorted({item["sku_count"] for item in stats}):
        items = sorted(
            [item for item in stats if item["sku_count"] == sku], key=lambda x: x["episode_count"]
        )
        plt.plot(
            [item["episode_count"] for item in items],
            [item["throughput_ratio"] for item in items],
            marker="o",
            label=f"K={sku}",
        )
    plt.xlabel("Episodes")
    plt.ylabel("Throughput ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_median_seconds(stats: list[dict[str, Any]], path: Path) -> None:
    plt.figure(figsize=(8, 5))
    for sku in sorted({item["sku_count"] for item in stats}):
        items = sorted(
            [item for item in stats if item["sku_count"] == sku], key=lambda x: x["episode_count"]
        )
        plt.plot(
            [item["episode_count"] for item in items],
            [item["cpu_seconds"]["median"] for item in items],
            marker="o",
            linestyle="-",
            label=f"CPU K={sku}",
        )
        plt.plot(
            [item["episode_count"] for item in items],
            [item["gpu_seconds"]["median"] for item in items],
            marker="s",
            linestyle="--",
            label=f"8-GPU K={sku}",
        )
    plt.xlabel("Episodes")
    plt.ylabel("Median seconds")
    plt.legend(ncols=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_heatmap(stats: list[dict[str, Any]], field: str, title: str, path: Path) -> None:
    sku_counts = sorted({item["sku_count"] for item in stats})
    episode_counts = sorted({item["episode_count"] for item in stats})
    values = [
        [
            next(
                (
                    item[field]
                    for item in stats
                    if item["sku_count"] == sku and item["episode_count"] == episode_count
                ),
                None,
            )
            for episode_count in episode_counts
        ]
        for sku in sku_counts
    ]
    plt.figure(figsize=(7, 4))
    image = plt.imshow(values, aspect="auto")
    plt.title(title)
    plt.xticks(range(len(episode_counts)), episode_counts)
    plt.yticks(range(len(sku_counts)), sku_counts)
    plt.xlabel("Episodes")
    plt.ylabel("SKU count")
    for row_idx, row in enumerate(values):
        for col_idx, value in enumerate(row):
            plt.text(col_idx, row_idx, _fmt(value), ha="center", va="center", color="white")
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _bootstrap_ratio_ci(
    cpu_seconds: list[float],
    gpu_seconds: list[float],
    samples: int,
) -> tuple[float | None, float | None]:
    if not cpu_seconds or not gpu_seconds:
        return None, None
    rng = random.Random(0)
    ratios = []
    for _ in range(samples):
        cpu_sample = [rng.choice(cpu_seconds) for _ in cpu_seconds]
        gpu_sample = [rng.choice(gpu_seconds) for _ in gpu_seconds]
        ratio = _safe_ratio(_median(cpu_sample), _median(gpu_sample))
        if ratio is not None:
            ratios.append(ratio)
    if not ratios:
        return None, None
    ratios.sort()
    low = ratios[int(0.025 * (len(ratios) - 1))]
    high = ratios[int(0.975 * (len(ratios) - 1))]
    return low, high


def _timed_rows(
    rows: list[dict[str, Any]],
    execution_mode: str,
    sku_count: int,
    episode_count: int,
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("execution_mode") == execution_mode
        and row.get("phase") == "timed"
        and row.get("status") == "success"
        and int(row["sku_count"]) == sku_count
        and int(row["num_episodes"]) == episode_count
    ]


def _distribution(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "iqr": None, "min": None, "max": None}
    ordered = sorted(values)
    q1 = ordered[int(0.25 * (len(ordered) - 1))]
    q3 = ordered[int(0.75 * (len(ordered) - 1))]
    return {
        "median": median(values),
        "iqr": q3 - q1,
        "min": min(values),
        "max": max(values),
    }


def _median(values: list[float]) -> float | None:
    return median(values) if values else None


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _max_optional(values: Any) -> float | None:
    collected = list(values)
    return max(collected) if collected else None


def _float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def _read_csv(path: Path) -> list[dict[str, str]]:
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


def _read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


if __name__ == "__main__":
    raise SystemExit(main())
