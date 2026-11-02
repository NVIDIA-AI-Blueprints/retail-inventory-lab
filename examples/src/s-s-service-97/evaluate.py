# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a threshold-scaled (s,S) policy on CUDA with native evidence."""

import argparse
from dataclasses import fields
from pathlib import Path

import torch
from inventory_lab.config import BaselineSSPolicyConfig, load_scenario_components
from inventory_lab.policies import BaselineSSPolicy, build_policy
from inventory_lab.sim.state import SimState
from policy import load_policy

from common.evaluation import evaluate, read_protocol, write_json


class DeviceAuditedPolicy:
    """Check live simulator/policy tensor placement without changing decisions."""

    def __init__(self, policy: BaselineSSPolicy, device: str) -> None:
        """Wrap the deterministic policy and require the requested device type."""
        self.policy = policy
        self.device = device
        self.calls = 0
        self.tensor_contract: dict[str, dict[str, object]] = {}

    def __call__(self, state: SimState) -> torch.Tensor:
        """Verify live state and action devices on every simulated decision."""
        actions = self.policy(state)
        tensors = {
            field.name: getattr(state, field.name)
            for field in fields(state)
            if isinstance(getattr(state, field.name), torch.Tensor)
        }
        tensors["actions"] = actions
        tensors["graph_action_edge"] = self.policy.graph.action_edge
        inputs = state.policy_inputs
        if inputs is None:
            raise ValueError("Native policy inputs missing")
        tensors["demand_forecast_mu"] = inputs.demand_forecast.mu
        tensors["lead_time_forecast_mu"] = inputs.lead_time_forecast.mu
        for name, tensor in tensors.items():
            if tensor.device.type != self.device:
                raise RuntimeError(
                    f"{name} is on {tensor.device}, expected {self.device}"
                )
        if not self.calls:
            self.tensor_contract = {
                name: {
                    "device": str(tensor.device),
                    "dtype": str(tensor.dtype),
                    "shape": list(tensor.shape),
                }
                for name, tensor in tensors.items()
            }
        self.calls += 1
        return actions


def main() -> None:
    """Reload YAML, require CUDA when requested, and run the shared evaluator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="retail_10n_2000sku_v1")
    parser.add_argument("--catalog", type=Path, default=Path("configs/scenarios"))
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--untuned", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is prohibited")
    components = load_scenario_components(
        args.scenario, catalog_root=args.catalog, device=args.device
    )
    configured = load_policy(args.policy, components.graph)
    if args.untuned:
        policy = build_policy(
            BaselineSSPolicyConfig(kind="baseline_ss_policy"), components.graph
        )
        identity = {
            "family": "native_baseline_ss",
            "untuned": True,
            "config": {"kind": "baseline_ss_policy"},
        }
    else:
        policy = configured
        identity = {
            "family": "threshold_scaled_native_ss",
            "config": configured.config.model_dump(),
        }
    audited = DeviceAuditedPolicy(policy, args.device)
    evaluate(
        components=components,
        policy=audited,
        protocol=read_protocol(args.evaluation),
        output=args.output,
        identity=identity,
        device=args.device,
        num_envs=2,
        input_paths=(
            args.policy,
            args.evaluation,
            Path("uv.lock"),
            Path("pyproject.toml"),
        ),
    )
    write_json(
        args.output / "device-audit.json",
        {
            "requested_device": args.device,
            "graph_device": str(components.graph.device),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "policy_calls_checked": audited.calls,
            "all_calls_device_check_passed": True,
            "live_tensor_contract": audited.tensor_contract,
            "num_envs": 2,
            "world_size": 1,
            "torch_threads": torch.get_num_threads(),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()
            if args.device == "cuda"
            else 0,
            "note": "Native rollout transfers retained trajectories to CPU after simulation; live state, forecast, graph, and policy action work was checked on the requested device.",
        },
    )


if __name__ == "__main__":
    main()
