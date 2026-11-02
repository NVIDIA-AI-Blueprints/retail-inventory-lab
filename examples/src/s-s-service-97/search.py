# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run isolated GPU candidate processes; selection waits for complete stages."""

import argparse
import concurrent.futures
import itertools
import json
import os
import queue
import resource
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from common.evaluation import sha256, write_json


def _run(command: list[str], output: Path, gpu: str) -> None:
    """Bind one child process to one GPU and retain its command and timing."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    started = time.monotonic()
    with output.with_suffix(".log").open("w") as stream:
        process = subprocess.run(
            command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False
        )
    write_json(
        output.with_suffix(".command.json"),
        {
            "command": command,
            "CUDA_VISIBLE_DEVICES": gpu,
            "seconds": time.monotonic() - started,
            "returncode": process.returncode,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "process_peak_rss_kib_upper_bound": resource.getrusage(
                resource.RUSAGE_CHILDREN
            ).ru_maxrss,
        },
    )
    process.check_returncode()


def _evaluate(
    root: Path, name: str, config: Path, phase: str, gpu: str, untuned: bool = False
) -> Path:
    """Evaluate one fixed two-environment protocol in an isolated process."""
    output = root / name
    command = [
        sys.executable,
        "src/s-s-service-97/evaluate.py",
        "--device",
        "cuda",
        "--policy",
        str(config),
        "--evaluation",
        f"configs/evaluation/retail2000_restart_{phase}.yaml",
        "--output",
        str(output),
    ]
    if untuned:
        command.append("--untuned")
    _run(command, root / name, gpu)
    return output


def _verify(
    root: Path,
    name: str,
    reference: Path,
    candidate: Path,
    gpu: str,
    identical: bool = False,
) -> None:
    """Require native reconciliation, CUDA audit and exact exogenous pairing."""
    command = [
        sys.executable,
        "src/s-s-service-97/verify.py",
        str(reference),
        str(candidate),
        "--output",
        str(root / f"{name}.json"),
    ]
    if identical:
        command.append("--identical")
    _run(command, root / name, gpu)


def _coarse() -> list[tuple[float, float]]:
    """Preserve the original deterministic identifiers independently of finish order."""
    first = [(1.0, 1.0), (1.5, 1.0)]
    return first + [
        point
        for point in itertools.product([1.0, 1.5, 2.0, 3.0], [0.5, 1.0, 2.0])
        if point not in first
    ]


def _key(row: dict) -> tuple[float, float, float]:
    """Apply the declared mean-cost then parameter tie breaks."""
    return row["mean_total_cost"], row["reorder_scale"], row["gap_scale"]


def main() -> None:
    """Complete all grid points, refine once, freeze and confirm without retuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent-development", type=Path, required=True)
    parser.add_argument(
        "--devices", required=True, help="Visible GPU identifiers, comma separated"
    )
    args = parser.parse_args()
    devices = args.devices.split(",")
    if (
        len(devices) > 8
        or len(set(devices)) != len(devices)
        or torch.cuda.device_count() != len(devices)
    ):
        raise ValueError("Require one unique visible GPU per worker, at most eight")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "policies").mkdir()
    started = time.monotonic()
    slots: queue.Queue[str] = queue.Queue()
    for device in devices:
        slots.put(device)
    write_json(
        root / "runtime.json",
        {
            "devices": devices,
            "concurrency": len(devices),
            "torch_cuda_devices": torch.cuda.device_count(),
            "start_utc": datetime.now(timezone.utc).isoformat(),
            "parallelism": "independent candidates; each world_size=1, num_envs=2, one Torch thread",
        },
    )
    # Reuse only the unchanged evaluator/policy/shared-code and identical protocol.
    provenance = json.loads((args.parent_development / "provenance.json").read_text())
    relevant = [
        Path("src/s-s-service-97/evaluate.py"),
        Path("src/s-s-service-97/policy.py"),
        *Path("src/common").glob("*.py"),
    ]
    for path in relevant:
        if sha256(path) != provenance["source_sha256"][str(path)]:
            raise ValueError(f"Parent reuse source identity mismatch: {path}")
    for path in [
        Path("uv.lock"),
        Path("pyproject.toml"),
        Path("configs/evaluation/retail2000_restart_development.yaml"),
    ]:
        if sha256(path) != provenance["input_sha256"][str(path)]:
            raise ValueError(f"Parent reuse input identity mismatch: {path}")
    write_json(
        root / "parent-reuse.json",
        {
            "path": str(args.parent_development),
            "source_config_protocol_identity": True,
            "verification": "Parent is revalidated with every candidate; source search driver changes do not alter evaluation.",
        },
    )

    def candidate(index: int, point: tuple[float, float]) -> dict:
        """Run and verify one stable candidate while exclusively holding a GPU slot."""
        gpu = slots.get()
        try:
            name = f"candidate-{index:02d}"
            config = {"reorder_scale": point[0], "gap_scale": point[1]}
            path = root / "policies" / f"{name}.yaml"
            path.write_text(yaml.safe_dump(config))
            output = _evaluate(root, name, path, "development", gpu)
            _verify(
                root,
                name + "-verification",
                args.parent_development,
                output,
                gpu,
                identical=point == (1.0, 1.0),
            )
            row = {
                "name": name,
                **config,
                **json.loads((output / "metrics.json").read_text()),
                "policy_sha256": sha256(path),
            }
            write_json(root / f"{name}-result.json", row)
            print(json.dumps(row), flush=True)
            return row
        finally:
            slots.put(gpu)

    def stage(points: list[tuple[float, float]], offset: int, name: str) -> list[dict]:
        """Wait for every declared point; any failure prevents stage selection."""
        write_json(
            root / f"{name}-points.json",
            [
                {
                    "name": f"candidate-{offset + i:02d}",
                    "reorder_scale": p[0],
                    "gap_scale": p[1],
                }
                for i, p in enumerate(points)
            ],
        )
        rows = []
        failures = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(devices)
        ) as executor:
            futures = [
                executor.submit(candidate, offset + i, point)
                for i, point in enumerate(points)
            ]
            for index, future in enumerate(futures):
                try:
                    rows.append(future.result())
                except subprocess.CalledProcessError as error:
                    failures.append({"candidate": offset + index, "error": repr(error)})
        if failures:
            write_json(root / f"{name}-failures.json", failures)
            raise RuntimeError("Incomplete stage; selection prohibited")
        if len(rows) != len(points):
            raise RuntimeError("Missing candidate results")
        return rows

    launch_config = root / "policies/launch.yaml"
    launch_config.write_text("reorder_scale: 1.5\ngap_scale: 1.0\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        checks = [
            executor.submit(
                _evaluate, root, f"launch-{index}", launch_config, "smoke", gpu
            )
            for index, gpu in enumerate(devices)
        ]
        launch_outputs = [check.result() for check in checks]
    for index, output in enumerate(launch_outputs):
        _verify(
            root,
            f"launch-{index}-verification",
            launch_outputs[0],
            output,
            devices[index],
            identical=True,
        )

    coarse = _coarse()
    trace = stage(coarse, 0, "coarse")
    write_json(root / "search-trace.json", trace)
    feasible = [row for row in trace if row["mean_service_level_percentage"] >= 97]
    if not feasible:
        write_json(
            root / "selection.json",
            {"qualified": False, "reason": "No coarse candidate qualifies"},
        )
        return
    center = min(feasible, key=_key)
    points = sorted(
        {
            (
                max(1.0, min(3.0, center["reorder_scale"] + ds)),
                max(0.5, min(2.0, center["gap_scale"] + dq)),
            )
            for ds, dq in itertools.product([-0.25, 0.0, 0.25], repeat=2)
        }
        - set(coarse)
    )
    write_json(
        root / "refinement-center.json",
        {"center": center, "all_12_coarse_verified": True},
    )
    trace += stage(points, len(coarse), "refinement")
    write_json(root / "search-trace.json", trace)
    selected = min(
        [row for row in trace if row["mean_service_level_percentage"] >= 97], key=_key
    )
    frozen = root / "frozen-policy.yaml"
    shutil.copyfile(root / "policies" / f"{selected['name']}.yaml", frozen)
    write_json(
        root / "selection.json",
        {
            "qualified": True,
            "selected": selected,
            "candidate_count": len(trace),
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": sha256(frozen),
            "selection_data": "32 CUDA development episodes only; all required points verified",
        },
    )
    repeat = _evaluate(root, "frozen-repeat", frozen, "repeat", devices[0])
    _verify(
        root,
        "frozen-reload-verification",
        root / selected["name"],
        repeat,
        devices[0],
        identical=True,
    )
    control = root / "policies/candidate-00.yaml"
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(2, len(devices))
    ) as executor:
        parent_future = executor.submit(
            _evaluate,
            root,
            "parent-confirmation",
            control,
            "confirmation",
            devices[0],
            True,
        )
        child_future = executor.submit(
            _evaluate,
            root,
            "confirmation",
            frozen,
            "confirmation",
            devices[1] if len(devices) > 1 else devices[0],
        )
        parent_final, child_final = parent_future.result(), child_future.result()
    _verify(root, "confirmation-verification", parent_final, child_final, devices[0])
    shutil.copyfile(child_final / "metrics.json", root / "final-metrics.json")
    _run(
        [
            sys.executable,
            "src/s-s-service-97/analyze.py",
            "--candidate",
            str(child_final),
            "--parent",
            str(parent_final),
            "--output",
            str(root / "analysis"),
        ],
        root / "analysis",
        devices[0],
    )
    write_json(
        root / "campaign-completion.json",
        {"complete": True, "seconds": time.monotonic() - started},
    )


if __name__ == "__main__":
    main()
