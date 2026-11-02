# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit frozen raw teacher data, semantic distinctions, and a tiny gate fit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
from inventory_lab.config import RuntimeConfig, resolve_launcher_runtime
from inventory_lab.distributed import allreduce_sum, init_resolved_runtime
from torch.nn import functional as F

from common.evaluation import sha256
from common.gated_mlp_policy.features import FEATURE_BLOCKS, graph_from_contract
from common.policy_bundle import load_policy_bundle, save_policy_bundle
from gnn.model import GatedGraphActorCritic


def main() -> None:
    """Audit fixed teacher shards and fit a small, nondeployable gate diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--historical-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--fit-steps", type=int, default=200)
    parser.add_argument("--fit-examples-per-pair", type=int, default=64)
    parser.add_argument(
        "--message-aggregation", choices=("mean", "edge_gated_mean"), default="mean"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    runtime = resolve_launcher_runtime(
        RuntimeConfig(device=args.device, num_envs=32, world_size=args.world_size)
    )
    init_resolved_runtime(runtime)
    rank, device = runtime.rank, runtime.device
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.dataset / "dataset.json").read_text())
    if (
        manifest["config"]["horizon"] != 425
        or manifest["world_size"] != runtime.world_size
    ):
        raise ValueError("Audit requires the original 425-day rank grouping")
    historical, metadata = load_policy_bundle(args.historical_bundle, device=device)
    if manifest["scenario_digest"] != metadata["scenario_digest"]:
        raise ValueError("Dataset and historical bundle scenario differ")
    torch.manual_seed(42)
    model = GatedGraphActorCritic(
        graph_from_contract(historical.graph_contract, device),
        bounds=historical.bounds,
        prior_quantity=historical.prior_quantity,
        supported_mask=historical.supported_mask,
        actor_normalization="semantic_v2",
        message_aggregation=args.message_aggregation,
        backend="pyg" if args.device == "cuda" else "reference",
    )
    datasets, data_checks = {}, {}
    load_started = time.monotonic()
    for split in ("train", "validation"):
        path = args.dataset / f"{split}-rank-{rank:03d}.pt"
        if sha256(path) != manifest["shards"][path.name]:
            raise ValueError(f"Dataset file hash differs: {path}")
        info = json.loads(path.with_suffix(".json").read_text())
        if not info["stream_evidence"] or any(
            set(group["actual_stream_sha256"]) != {"demand", "lead_times"}
            for group in info["stream_evidence"]
        ):
            raise ValueError("Missing actual native random-stream hashes")
        saved = torch.load(path, weights_only=True, map_location=device)
        datasets[split] = saved
        data_checks[split] = {
            "sha256": manifest["shards"][path.name],
            "shape": list(saved["features"].shape),
            "seed_groups": saved["seed_groups"],
            "stream_evidence": info["stream_evidence"],
        }
    if args.device == "cuda":
        torch.cuda.synchronize()
    load_seconds = time.monotonic() - load_started
    raw = datasets["train"]["features"]
    values = raw.flatten(0, 1).double()
    moments = allreduce_sum(
        torch.cat(
            (
                values.sum(0),
                values.square().sum(0),
                values.new_tensor([values.shape[0]]),
            )
        )
    )
    del values
    width = raw.shape[-1]
    mean = moments[:width] / moments[-1]
    variance = (moments[width : 2 * width] / moments[-1] - mean.square()).clamp_min(0)
    scale = variance.sqrt()
    scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
    model.set_normalization(
        mean.float(), scale.float(), population_variance=variance.float()
    )
    torch.testing.assert_close(
        model.encoder.feature_mean, historical.encoder.feature_mean
    )
    torch.testing.assert_close(
        model.encoder.feature_std, historical.encoder.feature_std
    )
    # Hold learned actor weights fixed to isolate the normalization repair.
    incompatible = model.actor.load_state_dict(
        historical.actor.state_dict(), strict=False
    )
    allowed_new_keys = {
        "message_sku",
        "message_route",
        "incoming_degree",
        "outgoing_degree",
        "message_gate.weight",
        "message_gate.bias",
    }
    if (
        incompatible.unexpected_keys
        or set(incompatible.missing_keys) - allowed_new_keys
    ):
        raise RuntimeError("Unexplained architecture differences in route diagnostic")
    actor = model.actor
    pairs = [
        (first, second)
        for first in range(actor.edge_src.numel())
        for second in range(first + 1, actor.edge_src.numel())
    ]
    counts = torch.zeros(len(pairs), 3, device=device, dtype=torch.int64)
    captures = []
    hook = actor.decoder.register_forward_pre_hook(
        lambda module, inputs: captures.append(inputs[0].detach())
    )
    validation = datasets["validation"]
    examples = []
    with torch.no_grad():
        for start in range(0, len(validation["features"]), 8):
            batch = validation["features"][start : start + 8]
            labels = validation["requests"][start : start + 8] > 0
            model(batch)
            decoder = captures.pop()
            for index, (first, second) in enumerate(pairs):
                eligible = (
                    model.eligible_mask[:, first] & model.eligible_mask[:, second]
                )
                alias = (decoder[:, :, first] == decoder[:, :, second]).all(
                    -1
                ) & eligible
                conflict = alias & (labels[:, :, first] != labels[:, :, second])
                if len(examples) < 4 and bool(conflict.any()):
                    row, sku = conflict.nonzero()[0].tolist()
                    raw_nodes, raw_routes = actor.view(batch)
                    normalized_nodes, normalized_routes = actor.view(
                        model.actor_features(batch)
                    )
                    nodes = actor.edge_src.new_tensor(
                        [
                            int(actor.edge_src[first]),
                            int(actor.edge_dst[first]),
                            int(actor.edge_src[second]),
                            int(actor.edge_dst[second]),
                        ]
                    )
                    examples.append(
                        {
                            "row": start + row,
                            "sku": sku,
                            "routes": [first, second],
                            "source_destination_nodes": nodes.cpu().tolist(),
                            "raw_node_inputs": raw_nodes[row, sku, nodes]
                            .cpu()
                            .tolist(),
                            "raw_route_inputs": raw_routes[row, sku, [first, second]]
                            .cpu()
                            .tolist(),
                            "normalized_node_inputs": normalized_nodes[row, sku, nodes]
                            .cpu()
                            .tolist(),
                            "normalized_route_inputs": normalized_routes[
                                row, sku, [first, second]
                            ]
                            .cpu()
                            .tolist(),
                            "decoder_inputs": decoder[row, sku, [first, second]]
                            .cpu()
                            .tolist(),
                            "teacher_requests": validation["requests"][
                                start + row, sku, [first, second]
                            ]
                            .cpu()
                            .tolist(),
                        }
                    )
                counts[index] += torch.stack(
                    (eligible.sum() * len(batch), alias.sum(), conflict.sum())
                )
    hook.remove()
    global_counts = allreduce_sum(counts)
    alias_evidence = {
        "rank": rank,
        "examples": examples,
        "pairs": [
            dict(
                routes=list(pair),
                eligible=int(count[0]),
                aliases=int(count[1]),
                contradictory_aliases=int(count[2]),
            )
            for pair, count in zip(pairs, global_counts.cpu().tolist())
        ],
    }
    (args.output / f"aliases-rank-{rank:03d}.json").write_text(
        json.dumps(alias_evidence, indent=2) + "\n"
    )
    if bool(global_counts[:, 2].any()):
        raise RuntimeError("Contradictory shared-decoder aliases remain in validation")
    # One training row, only the former conflicting parallel route pairs. This
    # is a representability check, never a deployable training candidate.
    torch.manual_seed(42 + rank)
    fit_model = GatedGraphActorCritic(
        graph_from_contract(historical.graph_contract, device),
        bounds=historical.bounds,
        prior_quantity=historical.prior_quantity,
        supported_mask=historical.supported_mask,
        actor_normalization="semantic_v2",
        message_aggregation=args.message_aggregation,
        backend=actor.backend,
    )
    fit_model.set_normalization(
        mean.float(), scale.float(), population_variance=variance.float()
    )
    labels = datasets["train"]["requests"][:64] > 0
    fit_mask = torch.zeros_like(labels)
    fit_rows = []
    fit_pairs = []
    for first, second in ((0, 2), (1, 3), (4, 6), (5, 7), (0, 1), (4, 5)):
        conflict = (
            (labels[..., first] != labels[..., second])
            & model.eligible_mask[:, first]
            & model.eligible_mask[:, second]
        )
        fit_mask[..., first] |= conflict
        fit_mask[..., second] |= conflict
        if bool(conflict.any()):
            fit_rows.append(int(conflict.any(-1).nonzero()[0, 0]))
            fit_pairs.append((first, second))
    if not bool(fit_mask.any()):
        raise RuntimeError(
            "Tiny fit needs positive and negative conflicting training labels"
        )
    fit_rows = sorted(set(fit_rows))
    fit_raw = raw[fit_rows]
    labels = labels[fit_rows]
    fit_mask = fit_mask[fit_rows]
    optimizer = torch.optim.Adam(fit_model.actor_parameters(), lr=0.003)
    fit_curve = []
    pair_masks = [
        (labels[..., first] != labels[..., second])
        & model.eligible_mask[:, first]
        & model.eligible_mask[:, second]
        for first, second in fit_pairs
    ]
    for mask in pair_masks:
        positions = mask.nonzero()
        if len(positions) > args.fit_examples_per_pair:
            indices = torch.linspace(
                0, len(positions) - 1, args.fit_examples_per_pair, device=device
            ).long()
            chosen = positions[indices]
            mask.zero_()
            mask[chosen[:, 0], chosen[:, 1]] = True
    fit_mask.zero_()
    for (first, second), mask in zip(fit_pairs, pair_masks):
        fit_mask[..., first] |= mask
        fit_mask[..., second] |= mask

    def supervised_fit_loss() -> tuple[torch.Tensor, torch.Tensor]:
        """Weight each formerly conflicting route pair equally in the tiny fit."""
        gates = fit_model(fit_raw)[0]
        loss = torch.stack(
            [
                F.binary_cross_entropy_with_logits(
                    gates[..., [first, second]][mask],
                    labels[..., [first, second]][mask].float(),
                )
                for (first, second), mask in zip(fit_pairs, pair_masks)
            ]
        ).mean()
        return loss, gates

    for step in range(args.fit_steps):
        if step == args.fit_steps // 2:
            for group in optimizer.param_groups:
                group["lr"] = 0.0003
        optimizer.zero_grad(set_to_none=True)
        # Equal pair weight prevents the newly found, rarer DC conflicts from
        # being hidden by easy primary-versus-backup route examples.
        loss, gates = supervised_fit_loss()
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == args.fit_steps - 1:
            accuracy = ((gates >= 0)[fit_mask] == labels[fit_mask]).float().mean()
            fit_curve.append(
                {
                    "step": step + 1,
                    "loss": float(loss.detach()),
                    "accuracy": float(accuracy),
                }
            )
    # Full-batch quasi-Newton refinement separates representability from Adam's
    # conditioning on this tiny fixed problem. This optimizer is diagnostic only.
    refinement = torch.optim.LBFGS(
        list(fit_model.actor_parameters()),
        lr=0.5,
        max_iter=300,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
        tolerance_change=1e-10,
    )
    closure_calls = 0

    def closure() -> torch.Tensor:
        """Recompute the fixed diagnostic objective for bounded L-BFGS refinement."""
        nonlocal closure_calls
        refinement.zero_grad(set_to_none=True)
        loss, _ = supervised_fit_loss()
        loss.backward()
        closure_calls += 1
        return loss

    refinement.step(closure)
    pair_accuracy = {}
    with torch.no_grad():
        final_loss, final_gates = supervised_fit_loss()
        prediction = final_gates >= 0
        fit_curve.append(
            {
                "stage": "lbfgs_refinement",
                "closure_calls": closure_calls,
                "loss": float(final_loss),
                "accuracy": float(
                    (prediction[fit_mask] == labels[fit_mask]).float().mean()
                ),
            }
        )
        for (first, second), conflict in zip(fit_pairs, pair_masks):
            correct = (prediction[..., first] == labels[..., first]) & (
                prediction[..., second] == labels[..., second]
            )
            pair_accuracy[f"{first},{second}"] = float(correct[conflict].float().mean())
    fit_evidence = {
        "rows": fit_rows,
        "sample_rule": "Up to 64 equally spaced training conflict examples per route pair; selected before fitting",
        "examples_per_pair": [int(mask.sum()) for mask in pair_masks],
        "curve": fit_curve,
        "both_gates_correct_by_pair": pair_accuracy,
    }
    (args.output / f"small-fit-rank-{rank:03d}.json").write_text(
        json.dumps(fit_evidence, indent=2) + "\n"
    )
    if fit_curve[-1]["accuracy"] < 0.99 or min(pair_accuracy.values()) < 0.99:
        raise RuntimeError(f"Small-subset route-gate fit failed: {fit_evidence}")
    blocks = model.actor.view.block_sizes
    raw_blocks = raw[0, 0].split(blocks)
    normalized_blocks = model.actor_features(raw[:1])[0, 0].split(blocks)
    report = {
        "rank": rank,
        "dataset_checks": data_checks,
        "load_and_hash_seconds": load_seconds,
        "normalization_training_sku_rows": int(moments[-1]),
        "validation_environment_rows_local": len(validation["features"]),
        "validation_pair_counts_global": [
            dict(
                routes=list(pair),
                eligible=int(count[0]),
                aliases=int(count[1]),
                contradictory_aliases=int(count[2]),
            )
            for pair, count in zip(pairs, global_counts.cpu().tolist())
        ],
        "raw_route_attributes": {
            FEATURE_BLOCKS[i]: raw_blocks[i].cpu().tolist() for i in range(6, 15)
        },
        "normalized_route_attributes": {
            FEATURE_BLOCKS[i]: normalized_blocks[i].cpu().tolist() for i in range(6, 15)
        },
        "normalization": {
            "mean": model.actor_feature_mean.cpu().tolist(),
            "std": model.actor_feature_std.cpu().tolist(),
            "population_variance": variance.cpu().tolist(),
        },
        "small_training_subset": {
            "rows": fit_rows,
            "labels": int(fit_mask.sum()),
            "curve": fit_curve,
            "both_gates_correct_by_pair": pair_accuracy,
        },
        "historical_bundle_sha256": sha256(args.historical_bundle),
        "dataset_manifest_sha256": sha256(args.dataset / "dataset.json"),
    }
    (args.output / f"audit-rank-{rank:03d}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if rank == 0:
        save_policy_bundle(
            model,
            args.output / "repaired-diagnostic.pt",
            {
                **metadata,
                "phase": "representation_diagnostic",
                "not_a_training_parent": True,
                "historical_actor_weights_retained_for_normalization_isolation": True,
            },
        )
        print(
            json.dumps(
                {
                    "contradictory_aliases": int(global_counts[:, 2].sum()),
                    "small_fit": fit_curve[-1],
                    "load_seconds": load_seconds,
                }
            ),
            flush=True,
        )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
