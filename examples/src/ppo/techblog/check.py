# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare reviewed original numerical definitions with the portable implementation."""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import hashlib
import math
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from artifacts import (
    INITIAL_ACTOR_SHA256,
    export_bundle,
    load_bundle,
    load_imitation,
    sha256,
    write_json,
)
from config import Recipe
from features import state_for
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.randomness import derive_rollout_group_seed, make_named_generator
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step
from learner import Trainer
from model import gae
from pydantic import ValidationError
from torch import nn
from torch.nn import functional as F


def _noop(**values: object) -> None:
    """Replace only archive budget/logging hooks, which own no numerical state."""


def _original(
    source: Path, initial: Path, device: str, environments: int
) -> SimpleNamespace:
    """Load reviewed definitions only, excluding all uploaded setup and imports.

    The recorded adapter changes device allocation and smoke environment count.
    It does not rewrite numerical expressions, distribution laws, or optimizers.
    """
    namespace = dict(
        torch=torch,
        nn=nn,
        F=F,
        math=math,
        copy=copy,
        dataclasses=dataclasses,
        hashlib=hashlib,
        SimState=SimState,
        StepBuffers=StepBuffers,
        CostModule=CostModule,
        resolve_policy_inputs=resolve_policy_inputs,
        derive_rollout_group_seed=derive_rollout_group_seed,
        make_named_generator=make_named_generator,
        step=step,
        Path=Path,
        save=write_json,
        compute_episode_kpis=compute_episode_kpis,
        boundary=_noop,
        progress=_noop,
        COUNTERS={
            "optimizer_minibatch_steps": 0,
            "environment_transitions": 0,
            "sku_transitions": 0,
            "ppo_updates": 0,
            "rollouts": 0,
        },
    )

    def definitions(filename: str, names: set[str], *, trainer: bool = False) -> None:
        """Compile explicitly selected original definitions with recorded adapters."""
        tree = ast.parse((source / filename).read_text())
        body = [
            node
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
        ]
        for node in body:
            for child in ast.walk(node):
                if isinstance(child, ast.Constant) and child.value == "cuda":
                    child.value = device
                if (
                    trainer
                    and isinstance(child, ast.Constant)
                    and type(child.value) is int
                    and child.value == 32
                ):
                    child.value = environments
        module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
        exec(compile(module, str(source / filename), "exec"), namespace)

    definitions(
        "parent_loader.py",
        {"Projection", "Actor", "Policy", "state_for", "state_for_from_graph"},
    )
    parent = SimpleNamespace(**namespace)
    namespace["parent"] = parent
    definitions(
        "core.py", {"Critic", "Distribution", "NativeCollector", "gae", "optimizer_for"}
    )
    original_optimizer = namespace["optimizer_for"]

    def optimizer(distribution, critic, lr=3e-5):
        """Keep original Adam; disable CUDA-only capture on CPU smoke."""
        value = original_optimizer(distribution, critic, lr)
        if device == "cpu":
            for group in value.param_groups:
                group["capturable"] = False
        return value

    def initialize(components, seed):
        """Reproduce original actor construction, weight load, and critic RNG order."""
        if sha256(initial / "actor.pt") != INITIAL_ACTOR_SHA256:
            raise ValueError("Original reference initialization hash mismatch")
        projection = parent.Projection(components)
        data = torch.load(initial / "actor.pt", map_location=device, weights_only=True)
        projection.load_state_dict(data["projection"])
        actor = parent.Actor(635)
        actor.load_state_dict(data["actor"])
        actor.eval()
        if device == "cuda":
            torch.cuda.manual_seed(seed)
        else:
            torch.manual_seed(seed)
        critic = namespace["Critic"](actor)
        distribution = namespace["Distribution"](
            parent.Policy(projection, actor), components
        )
        return projection, distribution, critic

    namespace["load_initial"] = initialize
    namespace["optimizer_for"] = optimizer
    definitions("train.py", {"Trainer", "evaluate"}, trainer=True)
    return SimpleNamespace(**namespace)


def _equal(left: object, right: object, location: str) -> int:
    """Require exact nested numerical state, reporting the first differing path."""
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or not torch.equal(left, right):
            raise AssertionError(f"Tensor parity failed: {location}")
        return 1
    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise AssertionError(f"Mapping keys differ: {location}")
        return sum(
            _equal(value, right[key], f"{location}.{key}")
            for key, value in left.items()
        )
    if isinstance(left, (list, tuple)):
        if not isinstance(right, (list, tuple)) or len(left) != len(right):
            raise AssertionError(f"Sequence lengths differ: {location}")
        return sum(
            _equal(a, b, f"{location}[{index}]")
            for index, (a, b) in enumerate(zip(left, right, strict=True))
        )
    if left != right:
        raise AssertionError(f"Value parity failed: {location}: {left!r} != {right!r}")
    return 0


def main() -> None:
    """Check CPU wiring or full-shape CUDA parity, then save measured timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-source", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--uploaded-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--full-shape", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    environments, steps = (32, 128) if args.full_shape else (2, 2)
    config = Recipe.model_validate(
        {
            "runtime": {
                "device": args.device,
                "num_envs": environments,
                "world_size": 1,
            },
            "rollout_steps": steps,
            "iterations": 3,
        }
    )
    components = load_scenario_components(
        config.scenario, catalog_root="configs/scenarios", device=args.device
    )
    # Fail before deserializing an unverified or substituted parent.
    invalid = args.output / "invalid-initialization"
    invalid.mkdir()
    shutil.copy2(args.initial / "actor.pt", invalid / "actor.pt")
    with (invalid / "actor.pt").open("r+b") as stream:
        stream.write(b"invalid")
    try:
        load_imitation(invalid, components)
    except ValueError as error:
        if "original imitation" not in str(error):
            raise
    else:
        raise AssertionError("Changed initialization was accepted")
    try:
        Recipe.model_validate({"minibatch": 2048000})
    except ValidationError:
        pass
    else:
        raise AssertionError("Inflated global minibatch was accepted")
    write_json(
        args.output / "rejections.json",
        {
            "changed_initialization_rejected_before_load": True,
            "inflated_global_minibatch_rejected": True,
        },
    )
    original = _original(args.original_source, args.initial, args.device, environments)
    trainer = Trainer(components, args.initial, config)
    reference = original.Trainer(components, final=True)
    count = _equal(
        trainer.d.state_dict(), reference.d.state_dict(), "initial.distribution"
    )
    count += _equal(trainer.v.state_dict(), reference.v.state_dict(), "initial.critic")
    count += _equal(
        trainer.p.state_dict(), reference.p.state_dict(), "initial.projection"
    )
    profile = []
    for iteration in range(3):
        start = time.perf_counter()
        trainer.collect()
        collected = time.perf_counter()
        reference.collect(steps=steps)
        count += _equal(trainer.pending, reference.pending, f"rollout.{iteration}")
        update_start = time.perf_counter()
        result = trainer.update()
        update_end = time.perf_counter()
        original_result = reference.update()
        count += _equal(result, original_result, f"curves.{iteration}")
        count += _equal(
            trainer.d.state_dict(),
            reference.d.state_dict(),
            f"distribution.{iteration}",
        )
        count += _equal(
            trainer.v.state_dict(), reference.v.state_dict(), f"critic.{iteration}"
        )
        count += _equal(
            trainer.opt.state_dict(),
            reference.opt.state_dict(),
            f"optimizer.{iteration}",
        )
        for name, module, other in [
            ("actor", trainer.d, reference.d),
            ("critic", trainer.v, reference.v),
        ]:
            for (key, value), (_, old) in zip(
                module.named_parameters(), other.named_parameters(), strict=True
            ):
                count += _equal(
                    value.grad, old.grad, f"gradients.{iteration}.{name}.{key}"
                )
        profile.append(
            {
                "iteration": iteration + 1,
                "collection_seconds": collected - start,
                "update_seconds": update_end - update_start,
                "optimizer_minibatches": trainer.minibatches,
                "kl_stopped": result["kl_epoch_stop"],
            }
        )
        write_json(args.output / "profile.partial.json", profile)
        print("parity iteration", iteration + 1, profile[-1], flush=True)
    # Exercise an administrative cutoff without spending 545 CPU days on a fixture.
    for value in [trainer, reference]:
        value.col.day = 544
        value.col.state.time_step.fill_(544)
    trainer.collect(steps=2)
    reference.collect(steps=2)
    count += _equal(trainer.pending, reference.pending, "cutoff.pre_reset_bootstrap")
    if not trainer.pending["reset"][0].all() or trainer.pending["reset"][1].any():
        raise AssertionError("Administrative cutoff did not stop recursion")
    reward = torch.tensor([[[1.0]], [[100.0]]], device=args.device)
    values = torch.zeros_like(reward)
    successor = torch.ones_like(reward) * 2
    reset = torch.tensor([[True], [False]], device=args.device)
    absorbing = torch.zeros_like(reset)
    advantage, _ = gae(reward, values, successor, reset, absorbing)
    torch.testing.assert_close(
        advantage[0], reward[0] + 0.999 * successor[0], rtol=0, atol=0
    )
    # Replay uploaded trained weights, separate from fresh-learner initialization.
    projection, distribution, critic = load_bundle(args.uploaded_bundle, components)
    old_projection = original.Projection(components)
    old_projection.load_state_dict(projection.state_dict())
    old_actor = original.Actor(635)
    old_distribution = original.Distribution(
        original.Policy(old_projection, old_actor), components
    )
    old_distribution.load_state_dict(distribution.state_dict())
    state = state_for(components, environments)
    features = projection(state)
    count += _equal(features, old_projection(state), "uploaded.features")
    count += _equal(
        distribution.parameters_at(features),
        old_distribution.parameters_at(features),
        "uploaded.distribution",
    )
    count += _equal(
        distribution.decode(features),
        old_distribution.decode(features),
        "uploaded.decode",
    )
    export_bundle(
        args.output / "exported", projection, distribution, critic, components
    )
    relocated = load_bundle(args.output / "exported", components)
    count += _equal(
        distribution.decode(features),
        relocated[1].decode(relocated[0](state)),
        "export.reload",
    )
    write_json(
        args.output / "parity.json",
        {
            "passed": True,
            "exact_tensor_comparisons": count,
            "device": args.device,
            "environments": environments,
            "rollout_steps": steps,
            "iterations": 3,
            "horizon_days": 545,
            "initial_sha256": sha256(args.initial / "actor.pt"),
            "original_source_hashes": {
                name: sha256(args.original_source / name)
                for name in ["parent_loader.py", "core.py", "train.py"]
            },
            "adapters": [
                "omit archive top-level hardware/budget setup",
                "device and smoke environment allocation",
                "current public native policy names",
                "CPU-only Adam capturable=false",
                "CPU projection restores uploaded constants",
            ],
            "profile": profile,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
            if args.device == "cuda"
            else None,
            "final_optimizer_minibatches": trainer.minibatches,
            "pre_reset_bootstrap_and_GAE": True,
            "uploaded_policy_replay": True,
            "bundle_reload": True,
        },
    )


if __name__ == "__main__":
    main()
