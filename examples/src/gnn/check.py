# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused graph, distribution, gradient and portable-bundle checks."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from inventory_lab.config import (
    DEFAULT_SCENARIO_ID,
    load_scenario_components,
    scenario_components_digest,
)
from inventory_lab.sim import SimState
from inventory_lab.sim.policy_inputs import resolve_policy_inputs

from common.gated_mlp_policy.bundle import load_policy_bundle as load_mlp
from common.gated_mlp_policy.features import graph_from_contract
from common.gated_mlp_policy.model import GatedActorCritic
from common.policy_bundle import load_policy_bundle, save_policy_bundle
from gnn.bundle import validate_policy_bundle, validate_policy_bundle_for_scenario
from gnn.model import GatedGraphActorCritic


def permutation_check(model: GatedGraphActorCritic, raw: torch.Tensor) -> None:
    """Jointly permute nodes, routes, SKUs, retailer fields and native actions."""
    contract = copy.deepcopy(model.graph_contract)
    n, e, k = contract["num_nodes"], contract["num_edges"], contract["num_skus"]
    node_order, edge_order, sku_order = (torch.randperm(v) for v in (n, e, k))
    node_inverse, edge_inverse, sku_inverse = (
        torch.argsort(p) for p in (node_order, edge_order, sku_order)
    )
    retailer_order = torch.randperm(contract["retailer_indices"].numel())
    action_order = torch.randperm(contract["num_actions"])
    contract["edge_src"] = node_inverse[contract["edge_src"][edge_order]]
    contract["edge_dst"] = node_inverse[contract["edge_dst"][edge_order]]
    contract["edge_priority"] = contract["edge_priority"][edge_order]
    contract["edge_sku_mask"] = contract["edge_sku_mask"][edge_order][:, sku_order]
    contract["action_edge"] = edge_inverse[contract["action_edge"][action_order]]
    contract["action_sku"] = sku_inverse[contract["action_sku"][action_order]]
    contract["retailer_indices"] = node_inverse[
        contract["retailer_indices"][retailer_order]
    ]
    for name in ("supplier_mask", "retailer_mask"):
        contract[name] = contract[name][node_order]
    graph = graph_from_contract(contract, "cpu")
    r = retailer_order.numel()
    sizes = (n, n, r, r, n, r, e, e, e, e, e, e, e, e, e)
    orders = (
        node_order,
        node_order,
        retailer_order,
        retailer_order,
        node_order,
        retailer_order,
        *([edge_order] * 9),
    )

    def reorder(features: torch.Tensor) -> torch.Tensor:
        """Apply the same graph permutation to each raw semantic feature block."""
        return torch.cat(
            [
                block[..., order]
                for block, order in zip(features.split(sizes, -1), orders)
            ],
            -1,
        )

    permuted = GatedGraphActorCritic(
        graph,
        hidden_sizes=model.graph_hidden_sizes,
        bounds=model.bounds[sku_order][:, edge_order],
        prior_quantity=model.prior_quantity[sku_order][:, edge_order],
        supported_mask=model.supported_mask[sku_order][:, edge_order],
        backend="reference",
        actor_normalization=model.actor_normalization,
        message_aggregation=model.actor.message_aggregation,
    )
    with torch.no_grad():
        original_parameters = dict(model.actor.named_parameters())
        for name, parameter in permuted.actor.named_parameters():
            parameter.copy_(original_parameters[name])
    permuted.set_normalization(
        reorder(model.encoder.feature_mean),
        reorder(model.encoder.feature_std),
        **(
            {"population_variance": reorder(model.actor_feature_population_variance)}
            if model.actor_normalization == "semantic_v2"
            else {}
        ),
    )
    changed_raw = reorder(raw[:, sku_order])
    before, after = model(raw), permuted(changed_raw)
    for original, changed in zip(before[:2], after[:2]):
        torch.testing.assert_close(
            original[:, sku_order][:, :, edge_order], changed, rtol=2e-5, atol=2e-6
        )
    torch.testing.assert_close(
        model.sample(raw, deterministic=True)["action"][:, action_order],
        permuted.sample(changed_raw, deterministic=True)["action"],
        rtol=2e-5,
        atol=2e-4,
    )


def main() -> None:
    """Exercise graph, action, gradient and strict bundle contracts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO_ID)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument(
        "--message-aggregation", choices=("mean", "edge_gated_mean"), default="mean"
    )
    parser.add_argument(
        "--actor-normalization",
        choices=("position", "feature_type", "semantic_v2"),
        default="position",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    components = load_scenario_components(args.scenario, device="cpu")
    graph = components.graph
    state = SimState.zeros(
        2,
        graph,
        components.lead_time_module.L_max,
        "cpu",
        initial_inventory_template=components.initial_inventory_template,
    )
    resolve_policy_inputs(
        state,
        graph,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    torch.manual_seed(42)
    mlp = GatedActorCritic(graph, state)
    torch.manual_seed(42)
    model = GatedGraphActorCritic(
        graph,
        state,
        hidden_sizes=(args.width, args.width),
        backend="reference",
        actor_normalization=args.actor_normalization,
        message_aggregation=args.message_aggregation,
    )
    for name, value in mlp.critic.state_dict().items():
        torch.testing.assert_close(
            value, model.critic.state_dict()[name], rtol=0, atol=0
        )
    raw = model.features_from_state(state)
    torch.testing.assert_close(raw, mlp.features_from_state(state), rtol=0, atol=0)
    mean = torch.randn(raw.shape[-1])
    std = torch.rand(raw.shape[-1]) + 0.5
    model.set_normalization(mean, std)
    raw = torch.randn(3, graph.num_skus, raw.shape[-1])
    model.eval()
    outputs = model(raw)
    changed = raw.clone()
    changed[0, 0] += 7
    altered = model(changed)
    for before, after in zip(outputs, altered):
        torch.testing.assert_close(before[1:], after[1:], rtol=0, atol=0)
        torch.testing.assert_close(before[0, 1:], after[0, 1:], rtol=0, atol=0)
    hidden = torch.randn(2, graph.num_skus, graph.num_nodes, 4)
    expected_up, expected_down = torch.zeros_like(hidden), torch.zeros_like(hidden)
    weights = torch.rand(2, graph.num_skus, graph.num_edges, 1) * 2
    weighted_up, weighted_down = torch.zeros_like(hidden), torch.zeros_like(hidden)
    for sku in range(graph.num_skus):
        eligible = graph.edge_sku_mask[:, sku]
        for node in range(graph.num_nodes):
            incoming_edges = eligible & (graph.edge_dst == node)
            outgoing_edges = eligible & (graph.edge_src == node)
            incoming = graph.edge_src[incoming_edges]
            outgoing = graph.edge_dst[outgoing_edges]
            if incoming.numel():
                expected_up[:, sku, node] = hidden[:, sku, incoming].mean(1)
                weighted_up[:, sku, node] = (
                    hidden[:, sku, incoming] * weights[:, sku, incoming_edges]
                ).mean(1)
            if outgoing.numel():
                expected_down[:, sku, node] = hidden[:, sku, outgoing].mean(1)
                weighted_down[:, sku, node] = (
                    hidden[:, sku, outgoing] * weights[:, sku, outgoing_edges]
                ).mean(1)
    up, down = model.actor.aggregate(hidden)
    torch.testing.assert_close(up, expected_up)
    torch.testing.assert_close(down, expected_down)
    if args.message_aggregation == "edge_gated_mean":
        # Enumerating physical edges independently checks mask, direction and
        # degree semantics, including unequal weights on parallel connections.
        up, down = model.actor.aggregate(hidden, weights)
        torch.testing.assert_close(up, weighted_up)
        torch.testing.assert_close(down, weighted_down)
    permutation_check(model, raw)
    accelerator = copy.deepcopy(model).to(args.device)
    accelerator.actor.backend = "pyg"
    cpu_input = raw.clone().requires_grad_(True)
    gpu_input = raw.to(args.device).requires_grad_(True)
    reference = model(cpu_input)
    actual = accelerator(gpu_input)
    max_difference = 0.0
    for cpu, gpu in zip(reference, actual):
        torch.testing.assert_close(cpu, gpu.cpu(), rtol=3e-5, atol=3e-6)
        max_difference = max(
            max_difference, float((cpu - gpu.cpu()).detach().abs().max())
        )
    # Direct actor-head loss exercises the initially zero unsupported residual too.
    sum(
        (output + 0.5).square().sum()
        for output in model.actor(model.actor_features(cpu_input))
    ).backward()
    sum(
        (output + 0.5).square().sum()
        for output in accelerator.actor(accelerator.actor_features(gpu_input))
    ).backward()
    torch.testing.assert_close(
        cpu_input.grad, gpu_input.grad.cpu(), rtol=5e-4, atol=2e-5
    )
    for (name, reference_parameter), (other, actual_parameter) in zip(
        model.actor.named_parameters(), accelerator.actor.named_parameters()
    ):
        if (
            name != other
            or reference_parameter.grad is None
            or actual_parameter.grad is None
        ):
            raise RuntimeError(f"Missing intended actor gradient: {name}")
        if not bool((reference_parameter.grad != 0).any()):
            raise RuntimeError(f"Entire actor component has zero gradient: {name}")
        torch.testing.assert_close(
            reference_parameter.grad, actual_parameter.grad.cpu(), rtol=5e-4, atol=3e-4
        )
    gates_cpu = reference[0] >= 0
    gates_device = actual[0].cpu() >= 0
    if not torch.equal(gates_cpu, gates_device):
        raise RuntimeError("Backend changed deterministic gate decisions")
    action = model.sample(raw, deterministic=True)["action"]
    if not bool(torch.isfinite(action).all() & (action >= 0).all()):
        raise RuntimeError("Invalid action")
    routes = model.flat_to_routes(action)
    if bool((routes > model.bounds).any()) or bool(
        (routes[:, ~model.eligible_mask] != 0).any()
    ):
        raise RuntimeError("Invalid native route geometry")
    path = args.output / "policy.pt"
    metadata = {
        "scenario_digest": scenario_components_digest(components),
        "phase": "check",
    }
    rng_before = torch.get_rng_state().clone()
    save_policy_bundle(model, path, metadata)
    loaded, _ = load_policy_bundle(path)
    if not torch.equal(rng_before, torch.get_rng_state()):
        raise RuntimeError("GNN bundle save/load changed training RNG")
    torch.testing.assert_close(
        action, loaded.sample(raw, deterministic=True)["action"], rtol=0, atol=0
    )
    validate_policy_bundle_for_scenario(path, scenario_components=components)
    rejected = []
    bundle = torch.load(path, weights_only=True)
    rejection_cases = [
        "schema",
        "schema_1",
        "schema_2",
        "schema_3",
        "topology",
        "nonfinite",
        "normalization",
        "scenario",
        "mlp_loader",
        "nonfinite_config",
        "state_dtype",
        "backend_metadata",
    ]
    if args.actor_normalization != "position":
        rejection_cases.append("actor_normalization")
    if args.actor_normalization == "semantic_v2":
        rejection_cases.append("population_variance")
    for name in rejection_cases:
        bad = copy.deepcopy(bundle)
        try:
            if name == "schema":
                bad["surprise"] = True
            elif name == "topology":
                bad["state_dict"]["actor.message_edges"][0, 0] += 1
            elif name == "nonfinite":
                bad["state_dict"]["actor.gate_head.weight"][0, 0] = float("nan")
            elif name == "normalization":
                bad["state_dict"]["encoder.feature_std"][0] = 0
            elif name == "actor_normalization":
                bad["state_dict"]["actor_feature_mean"][0] += 1
            elif name == "population_variance":
                bad["state_dict"]["actor_feature_population_variance"][0] = -1
            elif name.startswith("schema_"):
                bad["schema_version"] = int(name.removeprefix("schema_"))
            elif name == "scenario":
                bad["metadata"]["scenario_digest"] = "wrong"
                validate_policy_bundle_for_scenario(bad, scenario_components=components)
            elif name == "mlp_loader":
                load_mlp(bad)
            elif name == "nonfinite_config":
                bad["model_config"]["bound_multiplier"] = float("nan")
            elif name == "state_dtype":
                bad["state_dict"]["actor.gate_head.weight"] = bad["state_dict"][
                    "actor.gate_head.weight"
                ].double()
            elif name == "backend_metadata":
                del bad["backend_metadata"]["torch_geometric"]
            validate_policy_bundle(bad)
        except (ValueError, RuntimeError):
            rejected.append(name)
        else:
            raise RuntimeError(f"Invalid bundle was accepted: {name}")
    summary = {
        "device": args.device,
        "scenario": args.scenario,
        "actor_normalization": args.actor_normalization,
        "message_aggregation": args.message_aggregation,
        "passed": True,
        "no_cross_graph_leakage": True,
        "directed_means_and_isolation": True,
        "joint_permutation": True,
        "critic_matches_parent_initialization": True,
        "raw_features_match_teacher_view": True,
        "backend_forward_max_abs": max_difference,
        "backend_gradients_match": True,
        "minimum_gate_distance_to_threshold": float(reference[0].detach().abs().min()),
        "gate_decisions_match": True,
        "bundle_rng_unchanged": True,
        "rejections": rejected,
        "actor_parameters": sum(p.numel() for p in model.actor.parameters()),
        "critic_parameters": sum(p.numel() for p in model.critic.parameters()),
        "adjacency_bytes": sum(
            v.numel() * v.element_size()
            for name, v in model.actor.named_buffers()
            if "mean" in name or "message_edges" in name
        ),
    }
    (args.output / "checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
