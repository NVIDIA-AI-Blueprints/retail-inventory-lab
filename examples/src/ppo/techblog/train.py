# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train one bounded faithful learner; select only on original development labels."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import shutil
import sys
import time
from pathlib import Path

import torch
from artifacts import (
    INITIAL_ACTOR_SHA256,
    export_bundle,
    load_imitation,
    scenario_hashes,
    sha256,
    write_json,
)
from config import Recipe
from evaluation import evaluate
from inventory_lab.config import load_scenario_components, resolve_launcher_runtime
from learner import Trainer

from common.evaluation import read_protocol


def _checkpoint(trainer: Trainer, path: Path) -> None:
    """Persist complete boundary state and an independent portable inference bundle."""
    export_bundle(path, trainer.p, trainer.d, trainer.v, trainer.c)
    torch.save(
        {
            "distribution": trainer.d.state_dict(),
            "critic": trainer.v.state_dict(),
            "optimizer": trainer.opt.state_dict(),
            "collector": trainer.col.snapshot(),
            "sample_rng": trainer.rng.get_state(),
            "shuffle_rng": trainer.shuffle.get_state(),
            "device_rng": torch.cuda.get_rng_state()
            if trainer.c.graph.device.type == "cuda"
            else torch.get_rng_state(),
            "iteration": trainer.iteration,
            "transitions": trainer.transitions,
            "minibatches": trainer.minibatches,
            "used_seeds": trainer.used_seeds,
            "next_episode": trainer.next_episode,
            "support": trainer.support,
            "requested": trainer.requested,
            "realized": trainer.realized,
            "location_grad": trainer.location_grad,
            "head_grad": trainer.head_grad,
            "curves": trainer.curves,
            "kl_rejections": trainer.kl_rejections,
            "initial_actor": INITIAL_ACTOR_SHA256,
        },
        path.with_suffix(".trainer.pt"),
    )


def main() -> None:
    """Bound by completed work and wall time, then freeze the development winner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--catalog", type=Path, default=Path("configs/scenarios"))
    args = parser.parse_args()
    config = Recipe.read(args.config)
    runtime = resolve_launcher_runtime(config.runtime)
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        raise ValueError("Provide a positive finite resource bound")
    if config.runtime.num_envs != 32 or config.rollout_steps != 128:
        raise ValueError(
            "Serious reproduction requires 32 environments and 128-step rollouts"
        )
    protocol = read_protocol(args.evaluation)
    if (
        protocol.episode_seeds != list(range(71000, 71032))
        or protocol.warmup_steps != 180
        or protocol.measurement_steps != 365
    ):
        raise ValueError(
            "Checkpoint selection requires the original development protocol"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    components = load_scenario_components(
        config.scenario, catalog_root=args.catalog, device=runtime.device
    )
    started = time.perf_counter()
    trainer = Trainer(components, args.initial, config)
    provenance = {
        "command": sys.argv,
        "config": config.model_dump(mode="json"),
        "config_sha256": sha256(args.config),
        "initial_actor_sha256": sha256(args.initial / "actor.pt"),
        "scenario_files": scenario_hashes(components),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "inventory_lab": json.loads(
            importlib.metadata.distribution("inventory-lab").read_text(
                "direct_url.json"
            )
        ),
        "gpu_name": torch.cuda.get_device_name()
        if runtime.device.startswith("cuda")
        else None,
        "source_hashes": {
            path.name: sha256(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "max_seconds": args.max_seconds,
        "work_budget_includes_two_critic_warmups": True,
        "timing_deviation": "Validation follows recorded original iteration landmarks; wall time does not select additional checkpoints.",
        "original_test_streams": "reproduction data, not a newly unseen holdout",
    }
    write_json(args.output / "provenance.json", provenance)
    pristine = load_imitation(args.initial, components)
    baseline = evaluate(
        components,
        trainer.p,
        pristine,
        protocol.episode_seeds,
        args.output / "development-imitation",
    )
    records = []
    stop = "completed_404_iterations"

    def validate(tag: str, *, scheduled: bool, stable: bool) -> None:
        """Save and evaluate one declared checkpoint on development streams only."""
        path = args.output / "checkpoints" / tag
        _checkpoint(trainer, path)

        def policy(state):
            """Apply the ordinary deterministic trained distribution decoder."""
            return trainer.p.native(trainer.d.decode(trainer.p(state)))

        result = evaluate(
            components,
            trainer.p,
            policy,
            protocol.episode_seeds,
            args.output / "validation" / tag,
        )
        expected = json.loads(
            (args.output / "development-imitation/streams.json").read_text()
        )
        actual = json.loads(
            (args.output / "validation" / tag / "streams.json").read_text()
        )
        if expected != actual:
            raise RuntimeError("Development exogenous streams differ from imitation")
        records.append(
            {
                "tag": tag,
                "iteration": trainer.iteration,
                "scheduled": scheduled,
                "stable": stable,
                "trained": trainer.iteration > 2,
                "eligible": trainer.iteration > 2
                and stable
                and result["mean_fill_rate_percentage"]
                >= baseline["mean_fill_rate_percentage"] - 0.1
                and result["mean_service_level_percentage"]
                >= baseline["mean_service_level_percentage"] - 0.1,
                "environment_transitions": trainer.transitions,
                "optimizer_minibatches": trainer.minibatches,
                "elapsed_seconds": time.perf_counter() - started,
                **result,
            }
        )
        write_json(args.output / "validation_records.json", records)

    validate("initial", scheduled=True, stable=True)
    while trainer.iteration < config.iterations:
        iteration_start = time.perf_counter()
        if iteration_start - started >= args.max_seconds:
            stop = "profiled_wall_budget_reached"
            break
        trainer.collect()
        collected = time.perf_counter()
        result = trainer.update()
        result.update(
            collection_seconds=collected - iteration_start,
            update_seconds=time.perf_counter() - collected,
            elapsed_seconds=time.perf_counter() - started,
        )
        write_json(args.output / "learning_curves.json", trainer.curves)
        write_json(args.output / "kl_rejections.json", trainer.kl_rejections)
        print(json.dumps(result), flush=True)
        flags = [
            curve["kl_epoch_stop"]
            for curve in trainer.curves
            if not curve["critic_only"]
        ]
        saturated = len(flags) >= 3 and all(flags[-3:])
        if saturated:
            validate(f"instability-{trainer.iteration}", scheduled=False, stable=False)
            stop = "three_consecutive_KL_stop_iterations"
            break
        if trainer.iteration in config.validation_iterations:
            scheduled = trainer.iteration not in [3, 404]
            validate(f"iteration-{trainer.iteration}", scheduled=scheduled, stable=True)
            scheduled_records = [
                record
                for record in records
                if record["scheduled"] and record["trained"]
            ]
            best = baseline["mean_total_cost"]
            stale = 0
            for record in scheduled_records:
                if record["eligible"] and record["mean_total_cost"] <= best * 0.999:
                    best = record["mean_total_cost"]
                    stale = 0
                else:
                    stale += 1
            # Original 1,800-second landmark occurred at iteration 53.
            if trainer.iteration >= 53 and stale >= 6:
                stop = "six_scheduled_checks_without_0.1pct_service_preserving_gain"
                break
            if len(scheduled_records) >= 3 and all(
                record["mean_fill_rate_percentage"]
                < baseline["mean_fill_rate_percentage"] - 1
                or record["mean_service_level_percentage"]
                < baseline["mean_service_level_percentage"] - 1
                for record in scheduled_records[-3:]
            ):
                stop = "three_validation_service_regressions_over_1pp"
                break
    candidates = [record for record in records if record["eligible"]]
    fallback = not candidates
    if fallback:
        candidates = [
            record for record in records if record["trained"] and record["stable"]
        ]
    if not candidates:
        raise RuntimeError("No stable trained checkpoint; no new frozen policy exists")
    selected = min(
        candidates, key=lambda record: (record["mean_total_cost"], record["iteration"])
    )
    shutil.copytree(
        args.output / "checkpoints" / selected["tag"], args.output / "frozen"
    )
    write_json(
        args.output / "selection.json",
        {
            "selected": selected,
            "fallback_unsuitable": fallback,
            "stop_reason": stop,
            "policy_sha256": sha256(args.output / "frozen/policy.pt"),
            "test_streams_opened_for_this_learner": False,
            "completed_iterations": trainer.iteration,
            "environment_transitions": trainer.transitions,
            "optimizer_minibatches": trainer.minibatches,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
            if runtime.device.startswith("cuda")
            else None,
        },
    )
    write_json(args.output / "used_seeds.json", trainer.used_seeds)


if __name__ == "__main__":
    main()
