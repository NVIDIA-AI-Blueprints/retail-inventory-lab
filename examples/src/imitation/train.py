# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare fixed native teacher data, or train an imitation actor from explicit data."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
from config import ImitationConfig
from inventory_lab.config import (
    load_scenario_components,
    resolve_launcher_runtime,
    scenario_components_digest,
)
from inventory_lab.distributed import init_resolved_runtime
from inventory_lab.sim import SimState
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from torch.nn.parallel import DistributedDataParallel
from training import (
    ImitationDataset,
    collect_teacher_data,
    fit_feature_normalization,
    fit_imitation,
    save_dataset,
)

from common.evaluation import sha256, write_json
from common.gated_mlp_policy.model import GatedActorCritic
from common.policy_bundle import (
    load_policy_bundle,
    validate_policy_bundle_for_scenario,
)


def main() -> None:
    """Collect native teacher data or fit a fresh/refined actor on fixed shards."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional custom catalog; defaults to packaged scenarios",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--world-size", type=int)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Refine an imitation parent with a fresh optimizer and frozen normalization",
    )
    parser.add_argument(
        "--record-streams",
        action="store_true",
        help="Hash actual native teacher demand/lead-time trajectories",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-data", action="store_true")
    mode.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    if args.checkpoint is not None and args.prepare_data:
        raise ValueError("Imitation refinement requires an explicit fixed dataset")
    raw = ImitationConfig.read(args.config).model_dump()
    if args.seed is not None:
        raw["seed"] = args.seed
    raw["runtime"].update(
        {
            name: getattr(args, name)
            for name in ("device", "world_size")
            if getattr(args, name) is not None
        }
    )
    config = ImitationConfig.model_validate(raw)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    resolved = resolve_launcher_runtime(config.runtime)
    distributed = init_resolved_runtime(resolved)
    device, rank, world = resolved.device, resolved.rank, resolved.world_size
    settings = config.imitation
    if settings.train_episodes % world or settings.validation_episodes % world:
        raise ValueError("Teacher split sizes must divide world size")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if dist.is_initialized():
        dist.barrier()
    torch.manual_seed(config.seed)
    components = load_scenario_components(
        config.scenario, catalog_root=args.catalog, device=device
    )
    local_envs = resolved.local_num_envs
    state = SimState.zeros(
        local_envs,
        components.graph,
        components.lead_time_module.L_max,
        device,
        initial_inventory_template=components.initial_inventory_template,
    )
    resolve_policy_inputs(
        state,
        components.graph,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    model_settings = config.model.model_dump()
    model_settings["exploration_floor"] = model_settings.pop("unsupported_gate_floor")
    family = model_settings.pop("family")
    backend = model_settings.pop("backend")
    actor_normalization = model_settings.pop("actor_normalization")
    message_aggregation = model_settings.pop("message_aggregation")
    priority_strength = model_settings.pop("message_gate_priority_strength")
    if family == "per_sku_gated_gnn":
        from gnn.model import GatedGraphActorCritic

        model = GatedGraphActorCritic(
            components.graph,
            state,
            backend=backend,
            actor_normalization=actor_normalization,
            message_aggregation=message_aggregation,
            **model_settings,
        )
        if priority_strength:
            # Initialize a trainable semantic preference for native priority one.
            # This changes no route eligibility, action, or deployment rule. The
            # learned gate tensors are already part of the strict bundle state.
            with torch.no_grad():
                model.actor.message_gate.weight.zero_()
                model.actor.message_gate.weight[0, 5] = -priority_strength
                model.actor.message_gate.bias.fill_(1.5 * priority_strength)
    else:
        model = GatedActorCritic(components.graph, state, **model_settings)
    direct = importlib.metadata.distribution("inventory-lab").read_text(
        "direct_url.json"
    )
    metadata = {
        "config": config.model_dump(mode="json"),
        "config_sha256": sha256(args.config),
        "scenario_digest": scenario_components_digest(components),
        "initial_inventory": "native scenario initial_inventory_template",
        "policy_clock": "excluded",
        "world_size": world,
        "deployment": "deterministic gate threshold and quantity mean",
        "inventory_lab_version": importlib.metadata.version("inventory-lab"),
        "inventory_lab_direct_url": json.loads(direct) if direct else None,
        "torch_version": str(torch.__version__),
    }
    if args.prepare_data:
        for split, first, count in (
            ("train", 60001, settings.train_episodes),
            ("validation", 70001, settings.validation_episodes),
        ):
            per_rank = count // world
            labels = list(range(first + rank * per_rank, first + (rank + 1) * per_rank))
            data = collect_teacher_data(
                model,
                components,
                episode_labels=labels,
                num_envs=local_envs,
                horizon=config.horizon,
                record_streams=args.record_streams,
            )
            path = args.output / f"{split}-rank-{rank:03d}.pt"
            info = save_dataset(data, path)
            info["file_sha256"] = sha256(path)
            write_json(args.output / f"{split}-rank-{rank:03d}.json", info)
        if dist.is_initialized():
            dist.barrier()
        if rank == 0:
            write_json(
                args.output / "dataset.json",
                {
                    **metadata,
                    "shards": {
                        p.name: sha256(p) for p in sorted(args.output.glob("*.pt"))
                    },
                },
            )
        return
    dataset_info = json.loads((args.dataset / "dataset.json").read_text())
    if dataset_info["scenario_digest"] != metadata["scenario_digest"]:
        raise ValueError("Teacher dataset scenario mismatch")
    saved_config = dataset_info["config"]
    saved_runtime = saved_config.get("runtime") or {
        "num_envs": saved_config["global_num_envs"],
        "world_size": saved_config["world_size"],
    }
    if saved_config["horizon"] != config.horizon:
        raise ValueError("Teacher dataset horizon mismatch")
    for field in ("num_envs", "world_size"):
        if saved_runtime[field] != getattr(config.runtime, field):
            raise ValueError(f"Teacher dataset {field} mismatch")
    splits = []
    for split in ("train", "validation"):
        path = args.dataset / f"{split}-rank-{rank:03d}.pt"
        if sha256(path) != dataset_info["shards"][path.name]:
            raise ValueError(f"Teacher dataset hash mismatch: {path.name}")
        saved = torch.load(path, map_location=device, weights_only=True)
        splits.append(
            ImitationDataset(saved["features"], saved["requests"], saved["seed_groups"])
        )
    metadata["dataset_manifest_sha256"] = sha256(args.dataset / "dataset.json")
    metadata["dataset_shards"] = dataset_info["shards"]
    normalization_before = {}
    if args.checkpoint is None:
        fit_feature_normalization(model, splits[0])
    else:
        validate_policy_bundle_for_scenario(
            args.checkpoint, scenario_components=components
        )
        parent, parent_metadata = load_policy_bundle(args.checkpoint, device=device)
        if parent_metadata.get("phase") != "imitation":
            raise ValueError("Refinement requires an imitation parent")
        parent_config = ImitationConfig.model_validate(parent_metadata["config"])
        parent_model = parent_config.model.model_dump()
        requested_model = config.model.model_dump()
        # This setting initializes a fresh actor only. Refinement retains the
        # learned message-gate tensors from the exact parent bundle.
        parent_model.pop("message_gate_priority_strength")
        requested_model.pop("message_gate_priority_strength")
        if (
            parent_model != requested_model
            or parent_config.seed != config.seed
            or parent_config.horizon != config.horizon
            or parent_config.runtime != config.runtime
            or parent_metadata["dataset_manifest_sha256"]
            != metadata["dataset_manifest_sha256"]
        ):
            raise ValueError(
                "Refinement must preserve parent architecture, seed, horizon, runtime and dataset"
            )
        if family == "per_sku_gated_gnn":
            # CPU deployment loading uses the reference backend. Training has an
            # explicit backend configuration; honor it when refining/exporting.
            parent.actor.backend = backend
        model = parent
        normalization_before = {
            name: value.detach().clone()
            for name, value in model.named_buffers()
            if name.startswith("encoder.feature_") or name.startswith("actor_feature_")
        }
        metadata["imitation_parent"] = {
            "bundle_sha256": sha256(args.checkpoint),
            "selected_epoch": parent_metadata["selected_epoch"],
            "training_config": parent_metadata["config"],
            "optimizer_and_shuffle": "fresh AdamW and declared rank shuffle seeds",
            "normalization": "frozen parent statistics, not refitted",
        }
    critic_before = {
        k: v.detach().clone() for k, v in model.critic.state_dict().items()
    }
    torch.manual_seed(config.seed + 10_000 * rank + 100_000)
    training_model = model
    if distributed.is_distributed:
        training_model = DistributedDataParallel(
            model,
            device_ids=[distributed.local_rank]
            if torch.device(device).type == "cuda"
            else None,
            broadcast_buffers=False,
        )
    if rank == 0:
        write_json(args.output / "run-metadata.json", metadata)
    started = time.monotonic()
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    fit_imitation(
        model,
        training_model,
        *splits,
        settings=settings.model_dump(),
        output_dir=args.output,
        rank=rank,
        world_size=world,
        seed=config.seed,
        metadata=metadata,
    )
    if not all(
        torch.equal(critic_before[name], tensor)
        for name, tensor in model.critic.state_dict().items()
    ):
        raise RuntimeError("Imitation training changed the frozen critic")
    for name, expected in normalization_before.items():
        if not torch.equal(model.state_dict()[name], expected):
            raise RuntimeError(f"Imitation refinement changed normalization: {name}")
    # Verify selected parameters agree across ranks without accepting independent fits.
    if dist.is_initialized():
        for parameter in model.parameters():
            reference = parameter.detach().clone()
            dist.broadcast(reference, src=0)
            if not torch.equal(reference, parameter):
                raise RuntimeError(
                    "Trained parameters differ between distributed ranks"
                )
        dist.barrier()
    if rank == 0:
        write_json(
            args.output / "completed.json",
            {
                "exit_status": 0,
                "epochs": settings.epochs,
                "seconds": time.monotonic() - started,
                "rank_zero_peak_gpu_bytes": torch.cuda.max_memory_allocated()
                if torch.device(device).type == "cuda"
                else None,
                "critic_unchanged": True,
                "rank_parameters_identical": True,
                "policy_sha256": sha256(args.output / "policy.pt"),
            },
        )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
